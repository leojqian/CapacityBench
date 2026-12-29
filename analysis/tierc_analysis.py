"""Tier (c) of the rebuilt rerank-std profile's validation (preregistration Addendum 4; design revision 3.1, D5): the
confirmatory analysis, and the only place r is computed (the single look, ruling R7).

- prepare: the run-time step (runner.analyse_b18a, both tier (c) protocols) on a temporary copy, so no pending record
  is left. It computes no r.
- results: refuses (IncompleteRun) until every GPU is exhausted (its planned containers and their one-time
  replacements have run) or the file holds a stop. Then, on the B1.8a view (tierc.b18a_view; never a raw tier (c)
  record, which a B1.8a reader would take down the legacy path), each usable container's two load phases are replayed
  through validate.end_to_end_check (v2b accounting, B = 16, W = 20, R = V2_REARM_MS, the profile's gap and nb).
  - primary (G3): per GPU and load, the runs grouped by GPU UUID (host.fp_before.uuid; a missing one is its own unit,
    "missing:<host>", flagged), each unit the mean of its containers' log r, then the TOST over the units
    (equivalence_over_runs, alpha = specs.TIERC_ALPHA per side, +-10%); k < 3 units is not_testable.
  - container_sensitivity: the same TOST over the containers.
  - claims (G2): a condition is established iff its primary passes and its GPU is not stopped_short (ruling R8: under a
    stop, a GPU not exhausted on the containers up to the stop); a GPU iff both its loads are.
  - sensitivity_rescale (report-only, ruling R15): for each not-established GPU, the h' rescale that would centre it.

    python -m analysis.tierc_analysis MEASURED_JSON --out data/v2/tierc_results.json \
        [--profiles data/v2/profiles_rebuilt.json] [--calibration data/measured/bge-reranker-v2-m3.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

from analysis import rebuild_tiers as RT
from capacitybench.generate_v2 import V2_REARM_MS
from capacitybench.schema import GapModel
from modal_profiling import runner
from modal_profiling import specs as S
from modal_profiling import tierc as TC
from modal_profiling import validate as V

RULE = "tierc-r3"
RESCALE_STEP = (0.98, 1.02)  # ruling R15: the central difference on h' (gap and nb fixed)
RESCALE_N_BOOT = 2  # the rescale reads only sim_p95_ms; the bootstrap is not used
UTIL_WINDOW_S = S.B18A_PHASE_S - V.WARMUP_S  # 600 s: the measured window of a 660 s phase


class IncompleteRun(ValueError):
    """The run is neither exhausted on every GPU nor stopped: the analysis refuses (ruling R7)."""


def prepare(doc: dict) -> dict:
    """The run-time step (exclusions before r, exact attribution, the clock check) on both tier (c) protocols, as
    runner.analyse_b18a applies it, on a temporary copy of `doc`; returns the copy. Idempotent; computes no r."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "measured.json"
        p.write_text(json.dumps(doc))
        for proto in (S.TIERC_PROTOCOL, S.TIERC_B4_PROTOCOL):
            runner.analyse_b18a(p, require_exact=True, protocol=proto)
        return json.loads(p.read_text())


def _check_prepared(doc: dict, planned_k: dict) -> None:
    for gpu, g in doc.get("gpus", {}).items():
        mine = [e for e in g.get("validation", []) if e.get("protocol") == S.TIERC_PROTOCOL]
        if mine and gpu not in planned_k:
            raise ValueError(f"{gpu} holds tier (c) records but has no planned k ({sorted(planned_k)})")
        if any(not e.get("excluded") and "tierc_check" not in e and "b18_error" not in e for e in mine):
            raise ValueError(f"{gpu}: a tier (c) record is pending its run-time step; run prepare(doc) first")


def _containers(view: dict, doc: dict, gpu: str) -> dict:
    """tierc.containers on the view, only those up to the doc's stop (all of them without one)."""
    return {k: c for k, c in V.b18a_containers(view, gpu).items() if V._before_stop(doc, gpu, k)}


def _table(prof: dict, gpu: str, scale: float | None = None) -> dict:
    t = prof["tables"][gpu]
    return t if scale is None else {b: v * scale for b, v in t.items()}


def _replay(e: dict, prof: dict, gpu: str, line: dict, scale: float | None = None, **kw) -> dict:
    """The pinned replay: end_to_end_check on a view record with the rebuilt profile (v2b, B = 16, W = 20)."""
    return V.end_to_end_check(e, _table(prof, gpu, scale), prof["blocking_ms"][gpu], GapModel(**prof["gap_model"]),
                              accounting="v2b", max_batch=S.TIERC_BATCH, wait_ms=S.TIERC_WAIT_MS,
                              rearm_ms=V2_REARM_MS, nonblocking_ms=prof["nb"], fifo=line, **kw)


def utilisation(e: dict, line: dict) -> float:
    """Measured utilisation of one phase: the handler time of every batch starting after warm-up on the record's
    clock line (client clock), divided by the 600 s measured window."""
    arr = V.run_trace(e)[0]
    b, _, _, off = V._fifo(arr, e["batches"], line)
    post = b[:, 0] - off >= V.WARMUP_S
    return float(np.sum((b[:, 1] - b[:, 0])[post])) / UTIL_WINDOW_S


def _runs(view: dict, prof: dict) -> tuple[list[dict], dict]:
    """Every usable container's two load phases replayed (validate._b18a_pairs on the view: a stop's last_index
    applies). Returns the runs and, per run key, the view record and its clock line (for the rescale)."""
    runs, src = [], {}
    for (gpu, ci, host), pr in sorted(V._b18a_pairs(view).items()):
        for load in S.VALIDATION_LOADS:
            e = pr[load]
            for k, want in (("max_batch", S.TIERC_BATCH), ("wait_ms", S.TIERC_WAIT_MS)):
                if e.get(k) != want:  # the container ran another batching than the one replayed (Review focus 5)
                    raise ValueError(f"{gpu} container {ci} load {load}: stamped {k} {e.get(k)!r}, the replay is "
                                     f"{want}")
            line = V.clock_line(e)
            uuid = TC.uuid_of(e)
            r = _replay(e, prof, gpu, line)
            run = {"gpu": gpu, "container": ci, "host": host, "load": load, **r, "uuid": uuid,
                   "uuid_missing": uuid is None, "unit": uuid if uuid is not None else f"missing:{host}",
                   "load_order": e.get("load_order"), "max_batch": S.TIERC_BATCH, "wait_ms": S.TIERC_WAIT_MS}
            if not r.get("excluded"):
                run["measured_utilisation"] = utilisation(e, line)
            runs.append(run)
            src[(gpu, ci, host, load)] = (e, line)
    return runs, src


def _condition(rs: list[dict], stopped_short: bool, exhausted: bool, pk: int) -> dict:
    used = [r for r in rs if not r.get("excluded")]
    by: dict[str, list[dict]] = {}
    for r in used:
        by.setdefault(r["unit"], []).append(r)
    units = [{"unit": u, "log_ratio": float(np.mean([r["log_ratio"] for r in m])), "excluded": False,
              "containers": [r["container"] for r in m], "uuid_missing": m[0]["uuid_missing"]}
             for u, m in sorted(by.items())]
    dropped = [{"excluded": True, "reason": r.get("reason"), "detail": r.get("detail")}
               for r in rs if r.get("excluded")]
    sizes = [len(u["containers"]) for u in units]
    return {"primary": V.equivalence_over_runs(units + dropped, alpha=S.TIERC_ALPHA),
            "container_sensitivity": V.equivalence_over_runs(rs, alpha=0.05),
            "k_containers": len(used), "k_uuid": len(units),
            "k_eff": sum(sizes) ** 2 / sum(n * n for n in sizes) if sizes else None,
            "uuid_sizes": {u["unit"]: n for u, n in zip(units, sizes)}, "units": units,
            "uuid_missing": [u["unit"] for u in units if u["uuid_missing"]],
            "stopped_short": stopped_short, "replacements_exhausted": exhausted, "planned_k": pk,
            "measured_utilisation": float(np.mean([r["measured_utilisation"] for r in used])) if used else None}


def _claims(conditions: dict, gpus: list[str]) -> dict:
    per = {}
    for c, v in conditions.items():
        o = v["primary"]["outcome3"]
        if o == "pass" and not v["stopped_short"]:
            per[c] = {"claim": "established", "outcome3": o}
        else:
            per[c] = {"claim": "not_established", "reason": "stopped_short" if v["stopped_short"] else o, "outcome3": o}
    ok = {g: all(per[RT.cond(g, ld)]["claim"] == "established" for ld in S.VALIDATION_LOADS) for g in gpus}
    return {"conditions": per, "gpus": {g: "established" if ok[g] else "not_established" for g in gpus},
            "headline": {"primary": "all_tasks",
                         "secondary_excludes_oracle_gpus": sorted(g for g in gpus if not ok[g])}}


def _rescale(conditions: dict, claims: dict, runs: list[dict], src: dict, prof: dict) -> dict:
    """Ruling R15, report-only. Per not-established GPU and load with a primary mean: the elasticity of the simulated
    p95 to h' (central difference at h' x 0.98 and x 1.02, the same replay, mean over the condition's runs) and the
    factor exp(-mean log r / elasticity); the GPU factor is exp of the mean of -mean log r / elasticity over its
    testable loads (primary not not_testable), None if it has none."""
    lo, hi = RESCALE_STEP
    out = {}
    for gpu, state in claims["gpus"].items():
        if state == "established":
            continue
        loads = {}
        for ld in S.VALIDATION_LOADS:
            p = conditions[RT.cond(gpu, ld)]["primary"]
            if p["mean_log_ratio"] is None:
                continue
            el = []
            for r in runs:
                if (r["gpu"], r["load"]) != (gpu, ld) or r.get("excluded"):
                    continue
                e, line = src[(r["gpu"], r["container"], r["host"], ld)]
                s_lo, s_hi = (_replay(e, prof, gpu, line, scale=s, n_boot=RESCALE_N_BOOT)["sim_p95_ms"]
                              for s in (lo, hi))
                el.append((math.log(s_hi) - math.log(s_lo)) / math.log(hi / lo))
            eps = float(np.mean(el))
            x = {"mean_log_ratio": p["mean_log_ratio"], "elasticity": eps, "testable": p["outcome3"] != "not_testable",
                 "factor": math.exp(-p["mean_log_ratio"] / eps) if eps > 0 else None}
            loads[str(ld)] = x
        use = [x for x in loads.values() if x["testable"] and x["factor"] is not None]
        out[gpu] = {"loads": loads, "factor": math.exp(float(np.mean([-x["mean_log_ratio"] / x["elasticity"]
                                                                      for x in use]))) if use else None}
    return {"decides": False,
            "note": "report-only (ruling R15): the h' rescale that would centre each not-established GPU; a central "
                    "difference of +-2% on h' through the same replay (gap and nb fixed)",
            "step": list(RESCALE_STEP), "gpus": out}


def results(doc: dict, prof: dict, calibration_doc: dict | None = None, planned_k: dict = S.TIERC_K) -> dict:
    """The confirmatory results on a prepared doc (module docstring). prof: tierc.profile_inputs' output.
    calibration_doc is not read here (Task 5b's diagnostics read it); the claims never depend on it."""
    _check_prepared(doc, planned_k)
    view = TC.b18a_view(doc)
    stopped = bool(doc.get(V.STOP_KEY))
    gpus = list(planned_k)
    exhausted = {g: V._exhausted(_containers(view, doc, g), planned_k[g]) for g in gpus}
    if not stopped and not all(exhausted.values()):
        raise IncompleteRun("the tier (c) run is neither exhausted nor stopped (ruling R7); not exhausted: "
                            + ", ".join(g for g in gpus if not exhausted[g]))
    runs, src = _runs(view, prof)
    conditions = {}
    for g in gpus:
        for ld in S.VALIDATION_LOADS:
            rs = [r for r in runs if (r["gpu"], r["load"]) == (g, ld)]
            conditions[RT.cond(g, ld)] = {"gpu": g, "load": ld,
                                          **_condition(rs, stopped and not exhausted[g], exhausted[g], planned_k[g])}
    claims = _claims(conditions, gpus)
    return {"rule": RULE, "stopped": stopped, "stop": doc.get(V.STOP_KEY), "runs": runs, "conditions": conditions,
            "claims": claims, "sensitivity_rescale": _rescale(conditions, claims, runs, src, prof),
            "inputs": {"rule": RULE, "profiles": {"sha256": prof["sha256"]},
                       "replay": {"accounting": "v2b", "max_batch": S.TIERC_BATCH, "wait_ms": S.TIERC_WAIT_MS,
                                  "rearm_ms": V2_REARM_MS, "nonblocking_ms": prof["nb"]}}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("measured")
    ap.add_argument("--out", required=True)
    ap.add_argument("--profiles", default=str(runner.TIERC_PROFILES))
    ap.add_argument("--calibration", default=str(runner.measurement_path(S.PRIMARY_MODEL, runner.MEASURED_DIR)))
    a = ap.parse_args(argv)
    for name, path, want in (("profiles", a.profiles, S.TIERC_PROFILES_SHA256),
                             ("calibration", a.calibration, S.TIERC_CALIBRATION_SHA256)):
        got = RT.sha256(path)
        if got != want:
            print(f"refused: the {name} file {Path(path).name} has sha256 {got}, not the registered {want}; "
                  "nothing written", file=sys.stderr)
            return 2
    prof = TC.profile_inputs(a.profiles, expected_sha256=S.TIERC_PROFILES_SHA256)
    cal = json.loads(Path(a.calibration).read_text())
    doc = prepare(json.loads(Path(a.measured).read_text()))
    try:
        out = results(doc, prof, cal, planned_k=dict(S.TIERC_K))
    except IncompleteRun as ex:
        print(f"refused: {ex}; nothing written", file=sys.stderr)
        return 2
    out["inputs"].update(measured={"name": Path(a.measured).name, "sha256": RT.sha256(a.measured)},
                         profiles={"name": Path(a.profiles).name, "sha256": prof["sha256"]},
                         calibration={"name": Path(a.calibration).name, "sha256": RT.sha256(a.calibration)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(RT.dumps(out))
    print(f"claims {out['claims']['gpus']}  headline {out['claims']['headline']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
