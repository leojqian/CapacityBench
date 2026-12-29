"""Tiers (a) and (b) of the rebuilt rerank-std profile's validation (design revision 3.1, D5): report-only.

Every tier replays the grader on each usable B1.8a phase (validate.end_to_end_check, v2b accounting: the rebuilt h'
table, the constant gap g_common, the profile nb, rearm_ms, B = specs.VALIDATION_BATCH, W = specs.VALIDATION_WAIT_MS,
which the B1.8a driver ran by construction) and judges each condition (GPU, load) by the TOST over its phases at +-10%
(validate.equivalence_over_runs: mean log r, interval, outcome3).
- (a): every phase predicted by the full-data rebuild (inrun_rebuild.rebuild). stop_a: some condition's mean log r lies
  outside [log 0.9, log 1.1] (in-sample, a weak stop by design).
- (b): every held-out phase predicted by the rebuild fitted without it.
  - loco: one fold per container (gpu, container_index), which it predicts at both loads; the fold's key floor is
    min(3, k - 1), k the GPU's containers in the full data.
  - cross_load: one fit on the load-0.5 phases predicts every load-0.8 phase (key floor 3: no container is held out).
    Keys above the largest load-0.5 key reaching the floor take the sweep ratio (rebuild extrapolate_top, ruling R5).
    A container with no load-0.5 size of at least 5 partial-queued batches falls back to all its phases, is listed,
    and its load-0.8 run (then partly in-sample) is tagged `fallback` and excluded ("fallback_in_sample").
  - loso: one fold per (GPU, session), leaving out every phase of that session; a GPU whose containers span fewer than
    2 distinct stored sessions is "not_testable" (the record's own `session` field; the B1.8a file stores none).
  - go_no_go: True if some LOCO or cross-load mean log r lies outside [log 0.95, log 1.05] (the owner decides; point
    estimates); else None if some LOCO or cross-load condition has no estimate (go_no_go_missing); else False.
A fold whose rebuild raises gives its phases excluded with reason "fold_error". Only the held-out GPU's predictions are
read from a fold. The module decides nothing.

    python -m analysis.rebuild_tiers MEASURED_JSON --out data/v2/rebuild_tiers.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from capacitybench.generate_v2 import V2_REARM_MS
from capacitybench.schema import GapModel
from modal_profiling import inrun_rebuild as IR
from modal_profiling import specs as S
from modal_profiling import validate as V
from modal_profiling.build_profiles import OUT_PATH as PROFILES_PATH

TIERS_RULE = "b18a-rebuild-tiers-rev3.1"
KEY_FLOOR = 3
FIT_LOAD, PREDICT_LOAD = 0.5, 0.8  # cross-load (D5)
STOP_A_LOG = (math.log(0.9), math.log(1.1))
GO_NO_GO_LOG = (math.log(0.95), math.log(1.05))
RUN_KEYS = ("excluded", "reason", "detail", "log_ratio", "sim_p95_ms", "measured_p95_ms", "n_requests")


def fold_floor(k: int) -> int:
    """The key floor of a fold that holds out one of the GPU's k containers: min(3, k - 1)."""
    return min(KEY_FLOOR, k - 1)


def cond(gpu: str, load) -> str:
    return f"{gpu} load={load}"  # validate.condition_verdicts' key


def _fit(doc, rearm_ms, wait_ms, select, key_floor, sweep, extrapolate_top=False) -> tuple[dict, GapModel]:
    """A rebuild and its gap model (validated as the graded artifact's)."""
    built = IR.rebuild(doc, rearm_ms, wait_ms, select=select, key_floor=key_floor, sweep=sweep,
                       extrapolate_top=extrapolate_top)
    return built, GapModel(**built["gap_model"])


def _fold(doc, rearm_ms, wait_ms, select, key_floor, sweep, extrapolate_top=False) -> tuple[tuple | None, str | None]:
    try:
        return _fit(doc, rearm_ms, wait_ms, select, key_floor, sweep, extrapolate_top), None
    except ValueError as exc:  # a fold that cannot be fitted is reported, not fatal (pydantic's error is a ValueError)
        return None, str(exc)


def _predict(phase: tuple, fit: tuple | None, rearm_ms: float, error: str | None = None) -> dict:
    """One phase's end-to-end replay under a fit (v2b accounting), trimmed to the run fields."""
    gpu, ci, host, load, session, e = phase
    run = {"gpu": gpu, "container": ci, "host": host, "load": load, "session": session}
    if fit is None:
        return {**run, "excluded": True, "reason": "fold_error", "detail": error}
    built, gm = fit
    g = built["gpus"][gpu]
    r = V.end_to_end_check(e, g["latency_ms"], g["overhead_blocking_ms"], gm, accounting="v2b",
                           max_batch=S.VALIDATION_BATCH, wait_ms=S.VALIDATION_WAIT_MS, rearm_ms=rearm_ms,
                           nonblocking_ms=built["nonblocking_overhead_ms"])
    return {**run, **{k: r[k] for k in RUN_KEYS if k in r}}


def _conditions(runs: list[dict]) -> dict:
    """Per condition: equivalence_over_runs over its runs, with the runs."""
    by: dict[str, list[dict]] = {}
    for r in runs:
        by.setdefault(cond(r["gpu"], r["load"]), []).append(r)
    return {c: {**V.equivalence_over_runs(rs), "runs": rs} for c, rs in sorted(by.items())}


def outside(conditions: dict, margin: tuple[float, float]) -> list[str]:
    """The conditions whose mean log r lies outside [margin]."""
    return sorted(c for c, v in conditions.items()
                  if v.get("mean_log_ratio") is not None and not margin[0] <= v["mean_log_ratio"] <= margin[1])


def _loco(doc, phases, k, rearm_ms, wait_ms, sweep) -> dict:
    runs, folds = [], []
    for gpu, ci, host in sorted({p[:3] for p in phases}):
        floor = fold_floor(k[gpu])
        fit, err = _fold(doc, rearm_ms, wait_ms, lambda g, c, ld, s, x=(gpu, ci): (g, c) != x, floor, sweep)
        folds.append({"held_out": [gpu, ci, host], "key_floor": floor, "error": err})
        runs += [_predict(p, fit, rearm_ms, err) for p in phases if p[:2] == (gpu, ci)]
    return {"conditions": _conditions(runs), "folds": folds}


def _cross_load(doc, phases, rearm_ms, wait_ms, sweep) -> dict:
    n: dict[tuple, dict[int, int]] = {}
    for r in IR.batch_rows(doc, select=lambda g, c, ld, s: ld == FIT_LOAD):
        if r["kind"] == IR.PARTIAL:
            cnt = n.setdefault((r["gpu"], r["container"]), {})
            cnt[r["b"]] = cnt.get(r["b"], 0) + 1
    fallback = sorted({p[:2] for p in phases} - {c for c, v in n.items() if max(v.values()) >= IR.MIN_BATCHES})
    fit, err = _fold(doc, rearm_ms, wait_ms, lambda g, c, ld, s: ld == FIT_LOAD or (g, c) in fallback, KEY_FLOOR,
                     sweep, extrapolate_top=True)
    runs = []
    for p in phases:
        if p[3] == PREDICT_LOAD:
            r = _predict(p, fit, rearm_ms, err)
            if p[:2] in fallback:  # its load-0.8 phase is in the fit: reported, kept out of the condition mean
                r.update(fallback=True, excluded=True, reason=r["reason"] if r["excluded"] else "fallback_in_sample",
                         detail=r.get("detail") or "cross-load fallback: this phase is in the fit that predicts it")
            runs.append(r)
    extrap = None if fit is None else {g: {"top_key": v["top_key"], "extrapolated_keys": v["extrapolated_keys"]}
                                       for g, v in sorted(fit[0]["gpus"].items())}
    return {"fit_load": FIT_LOAD, "predict_load": PREDICT_LOAD, "key_floor": KEY_FLOOR, "error": err,
            "extrapolation": extrap, "fallback_containers": [list(c) for c in fallback],
            "conditions": _conditions(runs)}


def _loso(doc, phases, rearm_ms, wait_ms, sweep) -> dict:
    runs, folds, conditions = [], [], {}
    for gpu in sorted({p[0] for p in phases}):
        mine = [p for p in phases if p[0] == gpu]
        sessions = sorted({p[4] for p in mine if p[4] is not None})
        if len(sessions) < 2:
            for load in S.VALIDATION_LOADS:
                conditions[cond(gpu, load)] = {
                    "verdict": "not_testable", "outcome3": "not_testable",
                    "reason": f"{gpu}'s containers span {len(sessions)} stored session(s); leave-one-session-out "
                              "needs at least 2"}
            continue
        for s in sessions:
            floor = min(KEY_FLOOR, len({p[1] for p in mine if p[4] != s}))
            fit, err = _fold(doc, rearm_ms, wait_ms, lambda g, c, ld, ss, x=s: ss != x, floor, sweep)
            folds.append({"gpu": gpu, "session": s, "key_floor": floor, "error": err})
            runs += [_predict(p, fit, rearm_ms, err) for p in mine if p[4] == s]
    return {"conditions": {**conditions, **_conditions(runs)}, "folds": folds}


def tiers(doc: dict, rearm_ms: float = V2_REARM_MS, wait_ms: float = 10.0, sweep: dict | None = None) -> dict:
    """Tiers (a) and (b) on a B1.8a measurement file (module docstring). rearm_ms and wait_ms are the rebuild's R and W
    (rearm_ms is also the replay's); sweep: {gpu: {b: h}}, the full pre-rebuild sweep handler table passed to every
    rebuild (default: inrun_rebuild.sweep_handler of data/v2/profiles_measured.json, read once)."""
    if sweep is None:
        sweep = IR.sweep_handler(json.loads(PROFILES_PATH.read_text()))
    phases = IR._phases(doc)  # (gpu, container_index, host, load, session, record): the rebuild's own phase set
    k: dict[str, int] = {}
    for gpu, _, _ in {p[:3] for p in phases}:
        k[gpu] = k.get(gpu, 0) + 1
    full = _fit(doc, rearm_ms, wait_ms, None, KEY_FLOOR, sweep)  # tier (a) cannot proceed without it
    a = _conditions([_predict(p, full, rearm_ms) for p in phases])
    loco = _loco(doc, phases, k, rearm_ms, wait_ms, sweep)
    cross = _cross_load(doc, phases, rearm_ms, wait_ms, sweep)
    loso = _loso(doc, phases, rearm_ms, wait_ms, sweep)
    go = {"loco": outside(loco["conditions"], GO_NO_GO_LOG), "cross_load": outside(cross["conditions"], GO_NO_GO_LOG)}
    missing = sorted(f"{name}: {c}" for name, t in (("loco", loco), ("cross_load", cross))
                     for c, v in t["conditions"].items() if v.get("mean_log_ratio") is None)
    stop = outside(a, STOP_A_LOG)
    return {"note": "report-only (design revision 3.1, D5): tiers (a) and (b) decide nothing; the flags are for the owner",
            "rule": TIERS_RULE, "inrun_rule": IR.INRUN_RULE, "rearm_ms": rearm_ms, "wait_ms": wait_ms,
            "replay": {"accounting": "v2b", "max_batch": S.VALIDATION_BATCH, "wait_ms": S.VALIDATION_WAIT_MS,
                       "rearm_ms": rearm_ms},
            "containers_per_gpu": dict(sorted(k.items())), "key_floor": KEY_FLOOR,
            "a": {"conditions": a, "stop_a": bool(stop), "stop_a_conditions": stop, "stop_a_margin_log": list(STOP_A_LOG)},
            "b": {"loco": loco, "cross_load": cross, "loso": loso,
                  "go_no_go": True if go["loco"] or go["cross_load"] else None if missing else False,
                  "go_no_go_conditions": go, "go_no_go_missing": missing, "go_no_go_margin_log": list(GO_NO_GO_LOG)}}


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dumps(out: dict) -> str:
    return json.dumps(out, indent=1, sort_keys=True, allow_nan=False) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("measured")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sweep = IR.sweep_handler(json.loads(Path(PROFILES_PATH).read_text()))
    out = tiers(json.loads(Path(a.measured).read_text()), sweep=sweep)
    out["inputs"] = {"measured": {"name": Path(a.measured).name, "sha256": sha256(a.measured)},
                     "profiles_measured": {"name": Path(PROFILES_PATH).name, "sha256": sha256(PROFILES_PATH)},
                     "sweep_h_ms": {g: {str(b): v for b, v in sorted(t.items())} for g, t in sorted(sweep.items())}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(dumps(out))
    print(f"stop_a {out['a']['stop_a']} {out['a']['stop_a_conditions']}  go_no_go {out['b']['go_no_go']} "
          f"{out['b']['go_no_go_conditions']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
