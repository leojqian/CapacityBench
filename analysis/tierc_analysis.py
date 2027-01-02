"""Tier (c) of the rebuilt rerank-std profile's validation (preregistration Addendum 4; design revision 3.1, D5): the
confirmatory analysis, and the only place r is computed (the single look, ruling R7).

- prepare: the run-time step (runner.analyse_b18a, both tier (c) protocols) on a temporary copy, so no pending record
  is left. It computes no r.
- results: refuses (IncompleteRun) until every GPU is exhausted (its planned containers and their one-time
  replacements have run) and every planned B = 4 item has a stored record of any outcome (usable, excluded or an
  error; B = 4 items are never replaced), or the file holds a stop. Then, on the B1.8a view (tierc.b18a_view; never a
  raw tier (c) record, which a B1.8a reader would take down the legacy path), each usable container's two load phases are replayed
  through validate.end_to_end_check (v2b accounting, B = 16, W = 20, R = V2_REARM_MS, the profile's gap and nb).
  - primary (G3): per GPU and load, the runs grouped by GPU UUID (host.fp_before.uuid; a missing one is its own unit,
    "missing:<host>", or "missing:c<container_index>" when the record has no host id; flagged), each unit the mean of its containers' log r, then the TOST over the units
    (equivalence_over_runs, alpha = specs.TIERC_ALPHA per side, +-10%); k < 3 units is not_testable.
  - container_sensitivity: the same TOST over the containers.
  - claims (G2): a condition is established iff its primary passes and its GPU is not stopped_short (ruling R8: under a
    stop, a GPU not exhausted on the containers up to the stop); a GPU iff both its loads are.
  - sensitivity_rescale (report-only, ruling R15): for each not-established GPU, the h' rescale that would centre it.
  - per condition, `run_time_excluded` and `run_time_errors`: the containers excluded at run time, with their reasons,
    and those whose run-time step stored an error, with its message (disclosure only).
- diagnostics (G4, report-only): checks 1, 2 and 2b at W = 20 per GPU (the sweep passed explicitly, ruling R25), the
  start-up h(16) drift against the calibration run, the full-batch share, the fill-start delay, the re-arm extra on
  the busy and idle paths, and the tier (c) GPUs also seen in the calibration run. A failure is stored, never raised.
- b4_report (report-only, ruling R24): the B = 4, W = 20 phase, selected directly; per container the full-batch
  share, the fill-start delay, the measured p95 and r; per GPU the TOST over the containers (k = 4: descriptive). A
  replay error is listed and withholds that GPU's TOST; it never blocks the confirmatory output.
- The CLI writes prepare -> results -> diagnostics -> b4_report as one file. It refuses (exit 2, nothing written) a
  registered input with another sha256, an incomplete run, a usable record stamped with another profiles_sha256, and
  any error raised on the way (naming the record when known).

    python -m analysis.tierc_analysis MEASURED_JSON --out data/v2/tierc_results.json \
        [--profiles data/v2/profiles_rebuilt.json] [--calibration data/measured/bge-reranker-v2-m3.json]
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

from analysis import rebuild_tiers as RT
from capacitybench.generate_v2 import V2_REARM_MS
from capacitybench.schema import GapModel
from modal_profiling import plan as P
from modal_profiling import runner
from modal_profiling import specs as S
from modal_profiling import tierc as TC
from modal_profiling import validate as V
from modal_profiling import inrun_rebuild as IR  # after tierc: the frozen build_profiles import cycle

RULE = "tierc-r3"
RESCALE_STEP = (0.98, 1.02)  # ruling R15: the central difference on h' (gap and nb fixed)
RESCALE_N_BOOT = 2  # the rescale reads only sim_p95_ms; the bootstrap is not used
UTIL_WINDOW_S = S.B18A_PHASE_S - V.WARMUP_S  # 600 s: the measured window of a 660 s phase


class IncompleteRun(ValueError):
    """The run is neither complete (every GPU exhausted, every B = 4 item recorded) nor stopped: the analysis refuses
    (ruling R7)."""


class RecordError(RuntimeError):
    """An error raised while one record was read, naming it (gpu, container, load); the CLI refuses on it."""

    def __init__(self, gpu, ci, load, ex: BaseException):
        super().__init__(f"{gpu} container {ci} load {load}: {type(ex).__name__}: {ex}")
        self.record = {"gpu": gpu, "container": ci, "load": load}


@contextlib.contextmanager
def _record(gpu, ci, load):
    try:
        yield
    except RecordError:
        raise
    except Exception as ex:  # never an exclusion: the CLI refuses and writes nothing (Task 5a review M1)
        raise RecordError(gpu, ci, load, ex) from ex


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


def _b4_unrecorded(doc: dict, planned_k: dict) -> list[str]:
    """The planned B = 4 items (plan.tierc_plan()'s, on the GPUs of planned_k) with no stored record, counted as
    runner.item_done counts one: a record of its protocol, container_index and 660 s phase at its load, of any outcome
    (usable, excluded or an error). B = 4 items are never replaced, so each planned one must be stored."""
    out = []
    for it in P.tierc_plan().items:
        if it.protocol != S.TIERC_B4_PROTOCOL or it.gpu not in planned_k:
            continue
        loads = {e.get("load") for e in doc.get("gpus", {}).get(it.gpu, {}).get("validation", [])
                 if e.get("protocol") == it.protocol and e.get("container_index") == it.container_index
                 and e.get("duration_s") == S.B18A_PHASE_S}
        if not set(runner._item_loads(it)) <= loads:
            out.append(f"{it.gpu} B = 4 container {it.container_index}")
    return out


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
            uuid = TC.uuid_of(e)
            with _record(gpu, ci, load):
                line = V.clock_line(e)
                r = _replay(e, prof, gpu, line)
            unit = uuid if uuid is not None else f"missing:{host}" if host else f"missing:c{ci}"  # review M3
            run = {"gpu": gpu, "container": ci, "host": host, "load": load, **r, "uuid": uuid,
                   "uuid_missing": uuid is None, "unit": unit,
                   "load_order": e.get("load_order"), "max_batch": S.TIERC_BATCH, "wait_ms": S.TIERC_WAIT_MS}
            if not r.get("excluded"):
                with _record(gpu, ci, load):
                    run["measured_utilisation"] = utilisation(e, line)
            runs.append(run)
            src[(gpu, ci, host, load)] = (e, line)
    return runs, src


def _run_time_exclusions(cont: dict) -> list[dict]:
    """The containers excluded at run time (wrong_gpu, region, count_mismatch, container_change, did_not_start, clock,
    ...: any stored cause), in stored order, with their reasons (Task 5a review M2; disclosure only)."""
    return [{"container": k, "host": c["label"], "reason": c["reason"], "detail": c["detail"]}
            for k, c in cont.items() if c["status"] == "excluded"]


def _run_time_errors(view: dict, gpu: str, cont: dict) -> list[dict]:
    """The containers whose run-time step stored an error (status "error"; B1.8a replaces them as it does an
    exclusion), in stored order, each with the b18_error message of every load phase that holds one (disclosure)."""
    recs = [e for e in view.get("gpus", {}).get(gpu, {}).get("validation", [])
            if e.get("duration_s") == S.B18A_PHASE_S and "b18_error" in e and not e.get("excluded")]
    out = []
    for k, c in cont.items():
        if c["status"] != "error":
            continue
        # the label is the host, or "container <i>" for a record without one (host "")
        mine = [e for e in recs if e.get("container_index") == k and _host(e) in (c["label"], "")]
        out.append({"container": k, "host": c["label"],
                    "errors": [{"load": e.get("load"), "error": e["b18_error"]} for e in mine]})
    return out


def _host(e: dict) -> str:
    return ",".join(((e.get("where") or {}).get("fixed") or {}).get("container_ids") or [])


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
                with _record(gpu, r["container"], ld):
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
    cont = {g: _containers(view, doc, g) for g in gpus}
    exhausted = {g: V._exhausted(cont[g], planned_k[g]) for g in gpus}
    if not stopped and not all(exhausted.values()):
        raise IncompleteRun("the tier (c) run is neither exhausted nor stopped (ruling R7); not exhausted: "
                            + ", ".join(g for g in gpus if not exhausted[g]))
    b4_missing = [] if stopped else _b4_unrecorded(doc, planned_k)
    if b4_missing:  # final review Minor 2: no r is computed while a B = 4 item may still run
        raise IncompleteRun("the tier (c) run's B = 4 items are not all recorded and no stop is stored (ruling R7); "
                            "no record: " + ", ".join(b4_missing))
    runs, src = _runs(view, prof)
    conditions = {}
    for g in gpus:
        for ld in S.VALIDATION_LOADS:
            rs = [r for r in runs if (r["gpu"], r["load"]) == (g, ld)]
            conditions[RT.cond(g, ld)] = {"gpu": g, "load": ld,
                                          **_condition(rs, stopped and not exhausted[g], exhausted[g], planned_k[g]),
                                          "run_time_excluded": _run_time_exclusions(cont[g]),
                                          "run_time_errors": _run_time_errors(view, g, cont[g])}
    claims = _claims(conditions, gpus)
    return {"rule": RULE, "stopped": stopped, "stop": doc.get(V.STOP_KEY), "runs": runs, "conditions": conditions,
            "claims": claims, "sensitivity_rescale": _rescale(conditions, claims, runs, src, prof),
            "inputs": {"rule": RULE, "profiles": {"sha256": prof["sha256"]},
                       "replay": {"accounting": "v2b", "max_batch": S.TIERC_BATCH, "wait_ms": S.TIERC_WAIT_MS,
                                  "rearm_ms": V2_REARM_MS, "nonblocking_ms": prof["nb"]}}}


# --------------------------------------------------------------------------------- G4 diagnostics (report-only)
def fill_stats(rows: list[dict], full_b: int) -> dict:
    """Over one container's _phase_rows: the full-batch share (rows of size full_b among all) and the fill-start delay
    of the full batches that filled after the previous handler ended (last_ms >= 0): gap_ms - last_ms, the time from
    the last member's arrival (on the clock line) to the batch's start."""
    delays = [r["gap_ms"] - r["last_ms"] for r in rows
              if r["b"] == full_b and r["last_ms"] is not None and r["last_ms"] >= 0]
    return {"full_share": sum(r["b"] == full_b for r in rows) / len(rows) if rows else None,
            "n_rows": len(rows), "delays_ms": delays,
            "fill_start_delay_ms": float(np.median(delays)) if delays else None, "n_fill": len(delays)}


def rearm_extra(rows: list[dict], gamma: float, wait_ms: float = S.TIERC_WAIT_MS) -> dict:
    """One container's re-arm extra at W = wait_ms. Busy: median over partial-queued rows of (gap + gamma (16 - b))
    minus the median full-queued gap minus W (at least 3 full-queued and 5 partial-queued rows, else None with a
    reason). Idle: median over idle b = 1 rows of start_minus_first_ms minus W (None with a reason if there are none)."""
    full = [r["gap_ms"] for r in rows if r["kind"] == IR.FULL]
    part = [r["gap_ms"] + gamma * (IR.B_MAX - r["b"]) for r in rows if r["kind"] == IR.PARTIAL]
    idle = [r["start_minus_first_ms"] for r in rows if r["kind"] == IR.IDLE and r["b"] == 1]
    busy_ok = len(full) >= IR.CHECK1_MIN_FULL and len(part) >= IR.MIN_BATCHES
    return {"busy_ms": float(np.median(part) - np.median(full) - wait_ms) if busy_ok else None,
            "busy_reason": None if busy_ok else
            (f"{len(full)} full-queued and {len(part)} partial-queued rows; the busy path needs at least "
             f"{IR.CHECK1_MIN_FULL} and {IR.MIN_BATCHES}"),
            "idle_ms": float(np.median(idle) - wait_ms) if idle else None,
            "idle_reason": None if idle else "no idle b = 1 row",
            "n_full_queued": len(full), "n_partial_queued": len(part), "n_idle1": len(idle)}


def _cal16(e: dict) -> float | None:
    v = ((e.get("host") or {}).get("cal_ms") or {}).get("16")
    return None if v is None else float(v)


def _calibration_ref(calibration_doc: dict | None) -> dict:
    """Per GPU, the start-up h(16) (host.cal_ms["16"]) of each of the calibration run's usable containers."""
    ref: dict = {}
    for (gpu, ci, _), pr in sorted((calibration_doc and V._b18a_pairs(calibration_doc) or {}).items()):
        v = _cal16(pr[S.VALIDATION_LOADS[0]])
        if v is not None:
            ref.setdefault(gpu, []).append(v)
    return ref


def _cal_drift(c16: float | None, ref: list[float] | None) -> dict:
    if c16 is None or not ref:
        return {"cal16_ms": c16, "log_ratio": None, "within_range": None,
                "reason": "no start-up h(16) on the record" if c16 is None else "no calibration reference"}
    return {"cal16_ms": c16, "log_ratio": math.log(c16 / float(np.median(ref))),
            "within_range": bool(min(ref) <= c16 <= max(ref))}


DIAG_NOTE = ("report-only (G4): diagnostics to attribute a miss; no drift sentinel, no day selection. The idle "
             "re-arm extra reads about R, not R plus the forward delay: the clock line sits at the smallest "
             "send-to-start time, so it absorbs the 2-4 ms forward delay")


def _diag_gpu(view: dict, gpu: str, pairs: dict, prof: dict, ref: dict, has_cal: bool, cal_err: str) -> dict:
    out: dict = {}
    rows, phases = IR.collect(view, select=lambda g, *_: g == gpu)
    if not phases:
        raise ValueError(f"{gpu}: no usable tier (c) container")
    try:  # (a) checks 1, 2 and 2b at W = 20, this GPU alone, the sweep passed explicitly (ruling R25)
        est = IR.estimate(rows, phases, rearm_ms=V2_REARM_MS, wait_ms=S.TIERC_WAIT_MS, sweep=prof["sweep"])
        out["checks"] = dict(est["checks"][gpu])
    except Exception as ex:  # a missing check is reported as missing
        out["checks"] = {"error": f"{type(ex).__name__}: {ex}"}
    gamma = prof["gamma"].get(gpu)
    conts = {}
    for (g, ci, host), pr in sorted(pairs.items()):
        if g != gpu:
            continue
        mine = [r for r in rows if (r["container"], r["host"]) == (ci, host)]
        fs = fill_stats(mine, IR.B_MAX)
        conts[str(ci)] = {
            "host": host, "uuid": TC.uuid_of(pr[S.VALIDATION_LOADS[0]]),
            "cal_drift": _cal_drift(_cal16(pr[S.VALIDATION_LOADS[0]]), ref.get(gpu)),  # (b)
            "full_share": {str(ld): fill_stats([r for r in mine if r["load"] == ld], IR.B_MAX)["full_share"]
                           for ld in S.VALIDATION_LOADS},  # (c)
            "fill_start_delay_ms": fs["fill_start_delay_ms"], "n_fill": fs["n_fill"],  # (d)
            "rearm_extra": rearm_extra(mine, gamma) if gamma is not None else {"error": f"no gamma for {gpu}"}}  # (e)
    out["containers"] = conts
    med = [c["fill_start_delay_ms"] for c in conts.values() if c["fill_start_delay_ms"] is not None]
    out["fill_start_delay_ms"] = float(np.median(med)) if med else None  # (d) the median of the container medians
    if not has_cal:
        out["cal_drift"] = {"error": cal_err}
    elif not ref.get(gpu):
        out["cal_drift"] = {"error": f"the calibration run has no usable {gpu} container with a start-up h(16)"}
    else:
        lr = [c["cal_drift"]["log_ratio"] for c in conts.values() if c["cal_drift"]["log_ratio"] is not None]
        out["cal_drift"] = {"median_log_ratio": float(np.median(lr)) if lr else None, "n_containers": len(lr),
                            "n_calibration": len(ref[gpu]), "calibration_median_ms": float(np.median(ref[gpu])),
                            "calibration_range_ms": [min(ref[gpu]), max(ref[gpu])]}
    return out


def diagnostics(doc: dict, prof: dict, calibration_doc: dict | None = None) -> dict:
    """G4 (report-only, decides nothing): per GPU of the tier (c) pair records, on the usable containers of the B1.8a
    view (validate._b18a_pairs; a stop's last_index applies):
    (a) checks 1, 2 and 2b at W = 20 (inrun_rebuild.estimate on this GPU's rows and phases alone, rearm V2_REARM_MS,
        sweep = prof["sweep"], so profiles_measured.json is never read: ruling R25);
    (b) per container, the start-up host.cal_ms["16"] against the calibration run's usable containers of that GPU:
        the log ratio to their median and whether it lies in their [min, max]; per GPU the median log ratio;
    (c) per container and load, the full-batch share (b = 16 among the phase's rows);
    (d) the fill-start delay (fill_stats) per container, and per GPU the median of the container medians;
    (e) the re-arm extra per container (rearm_extra, gamma = prof["gamma"][gpu]);
    (f) the tier (c) GPU UUIDs also seen in the calibration run's usable containers.
    Nothing is raised: a GPU that fails is stored as {"error": ...}, a calibration file that cannot be read as an
    error in (b) and (f), and a doc whose view cannot be built as a top-level "error"."""
    base = {"decides": False, "note": DIAG_NOTE, "wait_ms": S.TIERC_WAIT_MS, "rearm_ms": V2_REARM_MS}
    try:
        view = TC.b18a_view(doc)
        pairs = V._b18a_pairs(view)
    except Exception as ex:
        return {**base, "error": f"{type(ex).__name__}: {ex}", "gpus": {}, "uuid_overlap": None}
    try:
        ref, cal_ok = _calibration_ref(calibration_doc), calibration_doc is not None
    except Exception as ex:
        ref, cal_ok = {}, False
        calibration_doc = None
        cal_err = f"the calibration file cannot be read: {type(ex).__name__}: {ex}"
    else:
        cal_err = "no calibration file given"
    gpus = sorted(g for g, x in doc.get("gpus", {}).items()
                  if any(e.get("protocol") == S.TIERC_PROTOCOL for e in x.get("validation", [])))
    out = {}
    for gpu in gpus:
        try:
            out[gpu] = _diag_gpu(view, gpu, pairs, prof, ref, cal_ok, cal_err)
        except Exception as ex:
            out[gpu] = {"error": f"{type(ex).__name__}: {ex}"}
    if calibration_doc is None:
        overlap = {"error": cal_err}
    else:
        try:
            seen: dict = {}
            for side, d in (("tierc", pairs), ("calibration", V._b18a_pairs(calibration_doc))):
                for (gpu, ci, _), pr in sorted(d.items()):
                    u = TC.uuid_of(pr[S.VALIDATION_LOADS[0]])
                    if u is not None:
                        seen.setdefault(u, {"tierc": [], "calibration": []})[side].append([gpu, ci])
            overlap = [{"uuid": u, **v} for u, v in sorted(seen.items()) if v["tierc"] and v["calibration"]]
        except Exception as ex:
            overlap = {"error": f"{type(ex).__name__}: {ex}"}
    return {**base, "gpus": out, "uuid_overlap": overlap}


# ------------------------------------------------------------------------------- the B = 4 report (report-only)
def _b4_records(doc: dict):
    """Every tierc-b4 record as (gpu, view record, raw record), from tierc.b18a_view (B1.8a-shaped, in stored order)."""
    view = TC.b18a_view(doc, S.TIERC_B4_PROTOCOL)
    for gpu, g in sorted(doc.get("gpus", {}).items()):
        raw = [e for e in g.get("validation", []) if e.get("protocol") == S.TIERC_B4_PROTOCOL]
        for v, e in zip(view["gpus"][gpu]["validation"], raw):
            yield gpu, v, e


def _b4_selected(e: dict) -> str | None:
    """None if a B = 4 record is selected (ruling R24), else why not."""
    if e.get("duration_s") != S.B18A_PHASE_S:
        return f"duration_s {e.get('duration_s')!r}, not {S.B18A_PHASE_S}"
    if V._run_region(e) != S.B18A_REGION:
        return f"recorded GPU region {V._run_region(e)}"
    if "tierc_check" not in e:
        return "pending: no tierc_check (run prepare first)"
    return None


def b4_report(doc: dict, prof: dict) -> dict:
    """The B = 4, W = 20 phase (ruling R24; report-only, decides nothing), on a prepared doc. Selected directly, since
    the B1.8a readers need both loads: protocol tierc-b4, duration_s 660, us-west, not excluded, no b18_error and a
    tierc_check. The stop's last_index (pair containers) is not applied. Per GPU: the excluded containers with their
    reasons, the errors with their messages and any record not selected; per usable container the full-batch share
    (b = 4), the fill-start delay (fill_stats on inrun_rebuild._phase_rows, full = b 4), the measured p95 and r
    (end_to_end_check, v2b, B = 4, W = 20, R = V2_REARM_MS, the profile's gap and nb); the TOST over the containers' r
    at TIERC_ALPHA, labelled descriptive (k = 4). A selected record whose replay raises is listed in `errors` (stage
    "replay") and withholds its GPU's TOST, so no computed statistic drops it; it never blocks the confirmatory output.
    A record stamped with another batching, or two selected records of one container, raises (integrity)."""
    gpus: dict = {g: {"containers": {}, "excluded": [], "errors": [], "not_selected": []} for g in S.TIERC_B4_GPUS}
    for gpu, v, e in _b4_records(doc):
        out = gpus.setdefault(gpu, {"containers": {}, "excluded": [], "errors": [], "not_selected": []})
        ci, host = e.get("container_index"), ",".join(((e.get("where") or {}).get("fixed") or {}).get("container_ids")
                                                      or [])
        if e.get("excluded"):
            out["excluded"].append({"container": ci, "host": host, "reason": e.get("reason"), "detail": e.get("detail")})
            continue
        if "b18_error" in e:
            out["errors"].append({"container": ci, "host": host, "stage": "run_time", "error": e["b18_error"]})
            continue
        why = _b4_selected(e)
        if why is not None:
            out["not_selected"].append({"container": ci, "host": host, "why": why})
            continue
        load = e.get("load")
        for k, want in (("max_batch", S.TIERC_B4_BATCH), ("wait_ms", S.TIERC_WAIT_MS)):
            if e.get(k) != want:
                raise ValueError(f"{gpu} container {ci} load {load}: stamped {k} {e.get(k)!r}, the B = 4 replay is "
                                 f"{want}")
        if str(ci) in out["containers"]:
            raise ValueError(f"{gpu} container {ci}: two selected B = 4 records")
        try:  # report-only: a replay error is disclosed, never a refusal of the confirmatory output (review I1)
            line = V.clock_line(v)
            r = V.end_to_end_check(v, _table(prof, gpu), prof["blocking_ms"][gpu], GapModel(**prof["gap_model"]),
                                   accounting="v2b", max_batch=S.TIERC_B4_BATCH, wait_ms=S.TIERC_WAIT_MS,
                                   rearm_ms=V2_REARM_MS, nonblocking_ms=prof["nb"], fifo=line)
            rows, _ = IR._phase_rows(gpu, ci, host, load, e.get("session_id"), v)
        except Exception as ex:
            out["errors"].append({"container": ci, "host": host, "stage": "replay",
                                  "error": f"{type(ex).__name__}: {ex}"})
            continue
        fs = fill_stats(rows, S.TIERC_B4_BATCH)
        out["containers"][str(ci)] = {
            "host": host, "uuid": TC.uuid_of(e), "load": load, "full_share": fs["full_share"],
            "fill_start_delay_ms": fs["fill_start_delay_ms"], "n_fill": fs["n_fill"],
            "excluded": bool(r.get("excluded")), "reason": r.get("reason"),
            "log_ratio": r.get("log_ratio"), "measured_p95_ms": r.get("measured_p95_ms"),
            "sim_p95_ms": r.get("sim_p95_ms"), "n_requests": r.get("n_requests"),
            "max_batch": S.TIERC_B4_BATCH, "wait_ms": S.TIERC_WAIT_MS}
    for out in gpus.values():
        bad = [x["container"] for x in out["errors"] if x["stage"] == "replay"]
        if bad:
            out["equivalence"] = {"withheld": f"replay error on container(s) {bad}", "label": "descriptive"}
            continue
        eq = V.equivalence_over_runs([{"log_ratio": c["log_ratio"], "excluded": c["excluded"], "reason": c["reason"]}
                                      for _, c in sorted(out["containers"].items())], alpha=S.TIERC_ALPHA)
        out["equivalence"] = {**eq, "label": "descriptive"}
    return {"decides": False,
            "note": "report-only (ruling R24): the B = 4, W = 20 phase; with k = 4 containers the TOST is descriptive",
            "replay": {"accounting": "v2b", "max_batch": S.TIERC_B4_BATCH, "wait_ms": S.TIERC_WAIT_MS,
                       "rearm_ms": V2_REARM_MS, "nonblocking_ms": prof["nb"]},
            "gpus": dict(sorted(gpus.items()))}


def check_profile_stamps(doc: dict, sha256: str) -> None:
    """Task 5a review M4: every usable record (the pair records the analysis replays, the B = 4 records the report
    selects) must carry the profiles_sha256 of the profile file in use; a mismatch or a missing stamp raises."""
    recs = [(gpu, ci, ld, e) for (gpu, ci, _), pr in sorted(V._b18a_pairs(TC.b18a_view(doc)).items())
            for ld, e in sorted(pr.items())]
    recs += [(gpu, e.get("container_index"), e.get("load"), e) for gpu, _, e in _b4_records(doc)
             if not e.get("excluded") and "b18_error" not in e and _b4_selected(e) is None]
    for gpu, ci, ld, e in recs:
        if e.get("profiles_sha256") != sha256:
            raise ValueError(f"{gpu} container {ci} load {ld}: stamped profiles_sha256 {e.get('profiles_sha256')!r}, "
                             f"the profile file used has {sha256}")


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
    try:
        prof = TC.profile_inputs(a.profiles, expected_sha256=S.TIERC_PROFILES_SHA256)
        cal = json.loads(Path(a.calibration).read_text())
        doc = prepare(json.loads(Path(a.measured).read_text()))
        check_profile_stamps(doc, prof["sha256"])
        out = results(doc, prof, cal, planned_k=dict(S.TIERC_K))
        out["diagnostics"] = diagnostics(doc, prof, cal)
        out["b4_report"] = b4_report(doc, prof)
    except IncompleteRun as ex:
        print(f"refused: {ex}; nothing written", file=sys.stderr)
        return 2
    except Exception as ex:  # Task 5a review M1: a refusal, never an exclusion; RecordError names the record
        print(f"refused: {type(ex).__name__}: {ex}; nothing written (no registered cause covers this: it needs the "
              "deviation process)", file=sys.stderr)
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
