"""Spec 16 (docs/tasks/16-l40s-a100-check.md): the analysis of the L40S/A100 folded-profile hardware check, and the only
place r is computed (after the run, once).

- prepare: tier (c)'s run-time step (runner.analyse_b18a with the tier (c) protocol: container_change, count_mismatch,
  wrong_gpu, region, the clock check) on a relabelled temporary copy. It computes no r.
- results: refuses (IncompleteRun) until every planned container of every cell has an outcome and every excluded one
  has had its replacement run, unless the run stopped at the cap. Then, per usable container and load, tier (c)'s
  end-to-end paired log ratio r = log(sim p95 / measured p95) with the graded folded table (folded_replay), grouped
  by GPU UUID; per (GPU, B, load) cell and pooled per GPU, the 90% t interval over the units
  (validate.equivalence_over_runs, alpha 0.05 per side); slowdown s = exp(-mean r); the decision rule.
- Report-only: the 0.860 comparison, the service-time rescale (tier (c) ruling R15), leave-one-unit-out, the host
  calibration against the graded table, batch sizes, and the stricter "upper end above 1.05" reading.

    python -m analysis.check16_analysis data/measured/check16/bge-reranker-v2-m3.json --out results/v2/check16
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

from capacitybench.generate_v2 import V2_REARM_MS
from modal_profiling import check16 as C
from modal_profiling import runner
from modal_profiling import specs as S
from modal_profiling import tierc as TC
from modal_profiling import validate as V

RULE = "check16-r1"
POINT_MAX, UPPER_MAX = 1.05, 1.10  # the decision thresholds on the slowdown (measured / simulated p95)
MIN_CELL_CONTAINERS, MIN_POOLED_UNITS = 2, 3
TIERC_B4_A100 = {"ratio": 0.860, "interval": [0.845, 0.875], "note": "tier (c) report-only B = 4, W = 20, rerank-std, "
                 "load 0.8, 4 hosts (data/v2/tierc_results.json b4_report)"}
RESCALE_STEP = (0.98, 1.02)


class IncompleteRun(ValueError):
    """Some planned container has no outcome, or an excluded one has not had its replacement, and the run did not stop
    at the cap: the analysis refuses."""


# ------------------------------------------------------------------------------------------------ run-time step
def prepare(doc: dict) -> dict:
    """Tier (c)'s run-time step on a copy of `doc` (check16 records relabelled as tier (c) pair records for
    runner.analyse_b18a, then relabelled back). Idempotent; computes no r."""
    d = copy.deepcopy(doc)
    for g in d.get("gpus", {}).values():
        for e in g.get("validation", []):
            if e.get("protocol") == C.PROTOCOL:
                e["protocol"] = S.TIERC_PROTOCOL
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "measured.json"
        p.write_text(json.dumps(d))
        runner.analyse_b18a(p, require_exact=True, protocol=S.TIERC_PROTOCOL)
        d = json.loads(p.read_text())
    for g in d.get("gpus", {}).values():
        for e in g.get("validation", []):
            if e.get("protocol") == S.TIERC_PROTOCOL:
                e["protocol"] = C.PROTOCOL
    return d


def cell_status(doc: dict) -> dict:
    """{(gpu, B): {container_index: "usable" | "excluded" | "error" | "incomplete"}} on a prepared doc."""
    groups: dict = {}
    for gpu, g in doc.get("gpus", {}).items():
        for e in g.get("validation", []):
            if e.get("protocol") != C.PROTOCOL or e.get("container_index") is None:
                continue
            groups.setdefault((gpu, int(e["max_batch"])), {}).setdefault(int(e["container_index"]), []).append(e)
    out: dict = {}
    for cell, by in groups.items():
        for ci, es in by.items():
            if any(e.get("excluded") for e in es):
                st = "excluded"
            elif any("b18_error" in e for e in es):
                st = "error"
            elif {e.get("load") for e in es if "tierc_check" in e} >= set(C.LOADS):
                st = "usable"
            else:
                st = "incomplete"
            out.setdefault(cell, {})[ci] = st
    return out


def check_complete(status: dict, k: int) -> list[str]:
    """What is missing: a planned container with no outcome, or an excluded planned container without its replacement."""
    return [f"{g} B{b} container {it.index}" for it in C.queue(status, k) for g, b in [it.cell]]


# ------------------------------------------------------------------------------------------------ the replay
def folded_replay(entry: dict, table: dict, nonblocking_ms: float, max_batch: int, wait_ms: float, line: dict | None,
                  n_boot: int = V.BOOT_N, rearm_ms: float = V2_REARM_MS, warmup_s: float = V.WARMUP_S,
                  block_s: float = V.BOOT_BLOCK_S, seed: int = V.BOOT_SEED) -> dict:
    """validate.end_to_end_check(accounting="v2b") for a folded table: the batch time is the graded latency_ms (the
    blocking overhead already in it) with no gap, the grader's non-blocking overhead is added to every request, and
    batching is simulate_many(rearm=True, rearm_ms) at (max_batch, wait_ms), exactly as sim.py (W = 0: no re-arm). The
    run's own arrival trace is replayed after warm-up; the SE is the paired block bootstrap. Deterministic: one
    replication. A record the clock rule excludes gives no value."""
    arr, dur, src = V.run_trace(entry)
    V._check_window(dur, warmup_s)
    base = {"check": "end_to_end_folded", "trace": src, "warmup_s": warmup_s, "window_s": dur - warmup_s}
    if line is not None and line.get("excluded"):
        return {**base, "excluded": True, "reason": line.get("reason", "fifo"), "detail": line.get("detail")}
    tab = {int(b): float(v) for b, v in table.items()}
    t, lat, _ = V.measured_requests(entry, arr, line)
    keep = t >= warmup_s
    meas_lat, tw = lat[keep], t[keep]
    sims = np.vstack(V.simulate_many([arr], [tab], max_batch, wait_ms, float(nonblocking_ms), rearm=True,
                                     rearm_ms=rearm_ms))[:, keep]
    sim_p95, meas_p95 = float(np.mean(V.p95(sims, axis=1))), V.p95(meas_lat)
    bt = V._paired_boot(sims, meas_lat, tw, warmup_s, block_s, n_boot, seed)
    lr = math.log(sim_p95 / meas_p95)
    return {**base, "excluded": False, "log_ratio": lr, "ratio": math.exp(lr), **bt, "sim_p95_ms": sim_p95,
            "measured_p95_ms": meas_p95, "nonblocking_ms": float(nonblocking_ms), "n_requests": int(keep.sum()),
            "max_batch": max_batch, "wait_ms": wait_ms, "rearm_ms": rearm_ms, "n_boot": n_boot}


# ------------------------------------------------------------------------------------------------ statistics
def _stats(units: list[dict]) -> dict:
    eq = V.equivalence_over_runs(units, alpha=S.TIERC_ALPHA)
    m = eq["mean_log_ratio"]
    iv = eq["interval"]
    return {"k_units": eq["k"], "mean_log_ratio": m, "between_unit_sd": eq["between_run_sd"], "interval_log": iv,
            "ratio": None if m is None else math.exp(m),
            "slowdown": None if m is None else math.exp(-m),
            "slowdown_lo": None if iv is None else math.exp(-iv[1]),
            "slowdown_hi": None if iv is None else math.exp(-iv[0]),
            "ratio_interval": None if iv is None else [math.exp(iv[0]), math.exp(iv[1])],
            "units": units}


def pooled_stats(units: list[dict]) -> dict:
    return _stats(units)


def _units(runs: list[dict]) -> list[dict]:
    """GPU-UUID units: each the mean of its runs' r (tier (c)'s primary)."""
    by: dict = {}
    for r in runs:
        by.setdefault(r["unit"], []).append(r)
    return [{"unit": u, "log_ratio": float(np.mean([r["log_ratio"] for r in m])), "excluded": False,
             "containers": sorted({r["container"] for r in m})} for u, m in sorted(by.items())]


def gpu_verdict(cells: dict, pooled: dict) -> dict:
    """The decision rule for one GPU. cells: {name: {"point_slowdown", "k_containers"}}; pooled: pooled_stats()."""
    reasons = []
    if (any(c["k_containers"] < MIN_CELL_CONTAINERS for c in cells.values())
            or pooled["k_units"] < MIN_POOLED_UNITS):
        reasons.append("not_enough_data")
    if any(c["point_slowdown"] is not None and c["point_slowdown"] > POINT_MAX for c in cells.values()):
        reasons.append("cell_point")
    if pooled["slowdown"] is not None and pooled["slowdown"] > POINT_MAX:
        reasons.append("pooled_point")
    if pooled["slowdown_hi"] is not None and pooled["slowdown_hi"] > UPPER_MAX:
        reasons.append("pooled_upper")
    return {"verdict": "unreliable" if reasons else "reliable", "reasons": reasons}


def _cell_name(gpu: str, batch: int, load: float) -> str:
    return f"{gpu} B{batch} load={load}"


def _evaluate(runs: list[dict], gpu: str, drop_unit: str | None = None) -> dict:
    """Cells, pooled statistics and the verdict of one GPU from its usable runs (optionally without one unit)."""
    rs = [r for r in runs if r["gpu"] == gpu and not r.get("excluded") and r["unit"] != drop_unit]
    cells = {}
    for b in C.BATCHES:
        for ld in C.LOADS:
            mine = [r for r in rs if r["batch"] == b and r["load"] == ld]
            st = _stats(_units(mine)) if mine else _stats([])
            cells[_cell_name(gpu, b, ld)] = {"gpu": gpu, "batch": b, "load": ld, "k_containers": len(mine),
                                             "k_units": st["k_units"], "point_slowdown": st["slowdown"], **st}
    by_c: dict = {}
    for r in rs:
        by_c.setdefault((r["batch"], r["container"]), []).append(r)
    cont = [{"unit": m[0]["unit"], "container": f"B{b}-c{ci}", "log_ratio": float(np.mean([x["log_ratio"] for x in m]))}
            for (b, ci), m in sorted(by_c.items()) if {x["load"] for x in m} >= set(C.LOADS)]
    pooled = pooled_stats(_units(cont))
    return {"cells": cells, "pooled": pooled, **gpu_verdict(cells, pooled)}


def _runs(view: dict, prof: dict, n_boot: int, scale: float | None = None) -> list[dict]:
    runs = []
    for gpu in C.GPUS:
        for b in C.BATCHES:
            sub = {"gpus": {gpu: {"validation": [e for e in view.get("gpus", {}).get(gpu, {}).get("validation", [])
                                                 if e.get("max_batch") == b]}}}
            for (g, ci, host), pr in sorted(V._b18a_pairs(sub).items()):
                for ld in C.LOADS:
                    e = pr[ld]
                    if e.get("wait_ms") != C.WAIT_MS:
                        raise ValueError(f"{g} B{b} container {ci}: stamped wait_ms {e.get('wait_ms')!r}")
                    tab = prof["tables"][gpu] if scale is None else {k: v * scale for k, v in prof["tables"][gpu].items()}
                    r = folded_replay(e, tab, prof["nb"], b, C.WAIT_MS, V.clock_line(e), n_boot=n_boot)
                    uuid = TC.uuid_of(e)
                    runs.append({"gpu": gpu, "batch": b, "container": ci, "host": host, "load": ld, "uuid": uuid,
                                 "unit": uuid if uuid is not None else f"missing:{host or ci}",
                                 "cal_ms": (e.get("host") or {}).get("cal_ms"),
                                 "batch_sizes": _batch_sizes(e), **r})
    return runs


def _batch_sizes(e: dict) -> dict:
    b = np.asarray(e.get("batches") or [[0, 0, 0, 0]], dtype=float)
    post = b[:, 0] - b[0, 0] >= V.WARMUP_S
    n = b[post, 2] if post.any() else b[:, 2]
    return {"mean": float(n.mean()), "full_share": float(np.mean(n == e.get("max_batch"))), "n_batches": int(len(n))}


def _view(doc: dict) -> dict:
    return TC.b18a_view(doc, C.PROTOCOL)


def results(doc: dict, prof: dict, planned_k: int = C.K, n_boot: int = V.BOOT_N, stopped: str | None = None) -> dict:
    """The check on a prepared doc (module docstring). stopped: the run's stop reason (e.g. "cap"), which lets an
    incomplete run be analysed; its cells then read whatever is usable."""
    status = cell_status(doc)
    missing = check_complete(status, planned_k)
    if missing and not stopped:
        raise IncompleteRun("not complete and not stopped; missing: " + ", ".join(missing))
    view = _view(doc)
    runs = _runs(view, prof, n_boot)
    gpus = {}
    cells = {}
    for gpu in C.GPUS:
        ev = _evaluate(runs, gpu)
        loo = {u["unit"]: _evaluate(runs, gpu, drop_unit=u["unit"])["verdict"] for u in ev["pooled"]["units"]}
        gpus[gpu] = {"verdict": ev["verdict"], "reasons": ev["reasons"], "pooled": ev["pooled"],
                     "leave_one_out": {"verdict_without": loo,
                                       "single_unit_decides": any(v != ev["verdict"] for v in loo.values())}}
        cells.update(ev["cells"])
    decision = "stop" if any(g["verdict"] == "unreliable" for g in gpus.values()) else "proceed"
    return {"rule": RULE, "stopped": stopped, "missing": missing, "status": {f"{g} B{b}": v for (g, b), v in
                                                                             sorted(status.items())},
            "runs": runs, "cells": cells, "gpus": gpus,
            "verdict": {"decision": decision,
                        "unreliable_gpus": sorted(g for g, v in gpus.items() if v["verdict"] == "unreliable"),
                        "text": ("frozen-v2's labels are declared unreliable for "
                                 + ", ".join(sorted(g for g, v in gpus.items() if v["verdict"] == "unreliable"))
                                 + "; the chain stops for the owner's v3 decision") if decision == "stop" else
                                "the scored run proceeds on frozen-v2 with the measured ratios disclosed"},
            "thresholds": {"point_max": POINT_MAX, "upper_max": UPPER_MAX, "min_cell_containers": MIN_CELL_CONTAINERS,
                           "min_pooled_units": MIN_POOLED_UNITS, "alpha_per_side": S.TIERC_ALPHA},
            "inputs": {"profiles": {"path": C.PROFILES, "sha256": prof["sha256"], "profile": C.PROFILE},
                       "replay": {"nonblocking_ms": prof["nb"], "rearm_ms": V2_REARM_MS, "wait_ms": C.WAIT_MS}}}


# ------------------------------------------------------------------------------------------------ report-only
def report_only(res: dict, doc: dict, prof: dict) -> dict:
    cells = res["cells"]
    a = cells.get(_cell_name("A100-40GB", 4, 0.8), {})
    iv = a.get("ratio_interval")
    if iv is None:
        cmp860 = "not_testable"
    elif iv[0] <= TIERC_B4_A100["ratio"] <= iv[1]:
        cmp860 = "consistent"
    elif iv[0] > TIERC_B4_A100["ratio"]:
        cmp860 = "refuted"
    else:
        cmp860 = "stronger"
    # tier (c) ruling R15: the table factor that would centre each cell (central difference on the folded table)
    view = _view(doc)
    lo, hi = (_runs(view, prof, n_boot=2, scale=s) for s in RESCALE_STEP)
    key = lambda r: (r["gpu"], r["batch"], r["container"], r["load"])  # noqa: E731
    lo_m, hi_m = {key(r): r for r in lo}, {key(r): r for r in hi}
    rescale = {}
    for name, c in cells.items():
        els = [(math.log(hi_m[key(r)]["sim_p95_ms"]) - math.log(lo_m[key(r)]["sim_p95_ms"]))
               / math.log(RESCALE_STEP[1] / RESCALE_STEP[0])
               for r in res["runs"] if (r["gpu"], r["batch"], r["load"]) == (c["gpu"], c["batch"], c["load"])
               and not r.get("excluded") and key(r) in lo_m and key(r) in hi_m]
        eps = float(np.mean(els)) if els else None
        m = c["mean_log_ratio"]
        rescale[name] = {"elasticity": eps, "table_factor": math.exp(-m / eps) if eps and m is not None else None}
    gpu_factor = {}
    for gpu in C.GPUS:
        fs = [-cells[n]["mean_log_ratio"] / rescale[n]["elasticity"] for n in cells
              if cells[n]["gpu"] == gpu and rescale[n]["elasticity"] and cells[n]["mean_log_ratio"] is not None]
        gpu_factor[gpu] = math.exp(float(np.mean(fs))) if fs else None
    calib = {}
    for r in res["runs"]:
        if r.get("excluded") or not r.get("cal_ms") or r["load"] != C.LOADS[0]:
            continue
        handler = {b: prof["tables"][r["gpu"]][b] - prof["blocking_ms"][r["gpu"]] for b in (1, 2, 4, 8, 16)}
        calib.setdefault(r["gpu"], []).append({"container": f"B{r['batch']}-c{r['container']}", "uuid": r["uuid"],
                                               "cal_over_graded_handler": {str(b): float(r["cal_ms"][str(b)]) / h
                                                                           for b, h in handler.items()
                                                                           if str(b) in r["cal_ms"]}})
    stricter = {g: any(c["slowdown_hi"] is not None and c["slowdown_hi"] > POINT_MAX
                       for c in cells.values() if c["gpu"] == g) for g in C.GPUS}
    return {"decides": False,
            "tierc_860": {**TIERC_B4_A100, "this_cell": _cell_name("A100-40GB", 4, 0.8),
                          "ratio_here": a.get("ratio"), "ratio_interval_here": iv, "reading": cmp860},
            "rescale": {"note": "tier (c) ruling R15: elasticity of the simulated p95 to the folded table (x0.98, "
                                "x1.02) and the table factor exp(-mean r / elasticity) that would centre each cell",
                        "cells": rescale, "gpu_factor": gpu_factor},
            "host_calibration": calib,
            "stricter_upper_above_1_05": {"note": "stated, not applied (spec 16 'Why these thresholds')",
                                          "would_stop": stricter}}


# ------------------------------------------------------------------------------------------------ CLI
def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _csv(res: dict, path: Path) -> None:
    cols = ["cell", "k_containers", "k_units", "mean_log_ratio", "ratio", "slowdown", "slowdown_lo", "slowdown_hi",
            "between_unit_sd"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for name, c in res["cells"].items():
            w.writerow([name] + [c.get(k) for k in cols[1:]])
        for g, v in res["gpus"].items():
            p = v["pooled"]
            w.writerow([f"{g} pooled", None, p["k_units"], p["mean_log_ratio"], p["ratio"], p["slowdown"],
                        p["slowdown_lo"], p["slowdown_hi"], p["between_unit_sd"]])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("measured")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--profiles", default=str(C.ROOT / C.PROFILES))
    ap.add_argument("--session", default=None, help="session.json (default: next to the measured file)")
    a = ap.parse_args(argv)
    try:
        prof = C.profile_inputs(a.profiles)
        sess_p = Path(a.session) if a.session else Path(a.measured).parent / "session.json"
        sess = json.loads(sess_p.read_text()) if sess_p.exists() else {}
        doc = prepare(json.loads(Path(a.measured).read_text()))
        res = results(doc, prof, planned_k=int(sess.get("k", C.K)), stopped=sess.get("stop"))
        res["report_only"] = report_only(res, doc, prof)
    except IncompleteRun as ex:
        print(f"refused: {ex}; nothing written", file=sys.stderr)
        return 2
    except Exception as ex:  # a refusal, never an exclusion
        print(f"refused: {type(ex).__name__}: {ex}; nothing written", file=sys.stderr)
        return 2
    res["inputs"]["measured"] = {"name": Path(a.measured).name, "sha256": _sha(a.measured)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "check16_results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    _csv(res, out / "check16_cells.csv")
    print(json.dumps({"decision": res["verdict"]["decision"], "gpus": {g: (v["verdict"], v["reasons"]) for g, v in
                                                                       res["gpus"].items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
