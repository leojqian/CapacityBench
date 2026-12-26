"""Pooled non-blocking overhead: the estimate, the oracle sensitivity on the dev8 draws, the echo probe's cost.

Validation prerequisites Task 7. Writes data/v2/overhead_estimate.json:
1. `estimate`: build_profiles.nonblocking_estimate on the stored rerank-std O1/O3 values (data/measured);
2. `sensitivity`: every accepted dev8 draw re-drawn at each overhead c (same seed 1008, slot index, attempt and
   tightness; only the snapped target moves) and its oracle re-solved, at c = 0, the shipped pooled value, the t-interval
   bounds; c = 16.1 (the value dev8 was drawn at) uses the stored dev8 oracles. Lists every task whose oracle GPU changes.
3. `echo_probe`: the cost estimate of plan.probe_plan("echo"). It needs the owner's go-ahead before any run.

Development seeds only; a sensitivity, not a re-tune. CPU only, no Modal.

    python analysis/overhead_sensitivity.py --workers 8 [--progress PATH] [--limit N --out PATH]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from capacitybench import generate as gen
from capacitybench import generate_v2 as g2
from capacitybench import oracle
from modal_profiling import build_profiles as bp
from modal_profiling import plan as P
from modal_profiling import specs as S

NS, SEED, BASE_C = "dev8", 1008, 16.1  # dev8 was drawn at 16.1 ms, the largest per-GPU value (Task 5 ruling)
TASKS = Path("results") / "v2" / "tuning" / NS / "tasks.jsonl"
LOG = Path("results") / "v2" / "tuning" / NS / "generation_log.jsonl"
PROFILES = Path("data") / "v2" / "profiles_measured.json"
MEASURED = Path("data") / "measured" / f"{S.PRIMARY_MODEL}.json"
OUT = Path("data") / "v2" / "overhead_estimate.json"
BASE = "16.1"


def c_grid(est: dict) -> dict[str, float]:
    """label -> c (ms, 0.1 ms resolution like the generator): 0, the shipped pooled value, the t-interval bounds, 16.1."""
    if est.get("ci95_ms") is None:
        raise ValueError("the estimate has no ci95_ms (the t interval needs exactly 5 GPUs with O1 and O3); "
                         "the sensitivity grid cannot be built")
    lo, hi = est["ci95_ms"]
    return {"0": 0.0, "pooled": bp.shipped_nonblocking_ms(est["pooled_ms"]), "ci_low": round(lo, 1),
            "ci_high": round(hi, 1), BASE: BASE_C}


def redraw(row: dict, c: float, profiles: Path = PROFILES):
    """The dev8 attempt `row` re-drawn with the overhead set to c (Task 5 probe method)."""
    parts = row["slot"].split("-")  # dev8-<scenario>-<p1>-<p2>-t..-k..
    scenario, profile = parts[1], "-".join(parts[2:4])
    st = {**g2.profile_settings(profile), "nonblocking_overhead_ms": c}
    return g2.sample_task_v2(np.random.default_rng([SEED, row["slot_index"], row["attempt"]]), scenario, profile,
                             row["tightness"], task_id=row["task_id"], settings=st, profiles_path=profiles)


def _solve(job: tuple) -> dict:
    row, label, c = job
    t0 = time.process_time()
    t = redraw(row, c)
    res = {"task_id": row["task_id"], "label": label, "p95_ms": t.targets.p95_ms, "gpu": None, "config": None}
    if math.isfinite(t.targets.p95_ms):
        o = oracle.solve(t)
        if o is not None:
            res["gpu"], res["config"] = o.config.gpu, o.config.model_dump()
    res["cpu_s"] = time.process_time() - t0
    return res


def summarise(grid: dict[str, float], by_task: dict[str, dict[str, dict]]) -> dict:
    """by_task: task -> label -> {"p95_ms", "gpu"} (gpu None: no finite target or no oracle). Changes are against
    the shipped pooled value."""
    changes = {lab: [] for lab in grid if lab != "pooled"}
    for tid in sorted(by_task):
        ref = by_task[tid]["pooled"]["gpu"]
        for lab in changes:
            g = by_task[tid][lab]["gpu"]
            if g != ref:
                changes[lab].append({"task_id": tid, "gpu_at_pooled": ref, "gpu_at_c": g})
    return {
        "c_ms": grid,
        "gpu_mix": {lab: dict(sorted(Counter(by_task[t][lab]["gpu"] or "none" for t in by_task).items())) for lab in grid},
        "gpu_changes_vs_pooled": changes,
        "tasks_whose_oracle_gpu_changes": sorted(t for t in by_task
                                                 if len({by_task[t][lab]["gpu"] for lab in grid}) > 1),
        "no_finite_target": {lab: sorted(t for t in by_task if not math.isfinite(by_task[t][lab]["p95_ms"]))
                             for lab in grid},
        "n_tasks": len(by_task),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="first N accepted tasks only (throughput check)")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--progress", default=None, help="JSONL of finished jobs (appended; resumed from on a rerun)")
    a = ap.parse_args(argv)
    est = bp.nonblocking_estimate(json.loads(MEASURED.read_text())["gpus"])
    grid = c_grid(est)
    accepted = {t.task_id: t for t in gen.read_jsonl(TASKS)}
    rows = {r["task_id"]: r for r in map(json.loads, LOG.read_text().splitlines())
            if r.get("task_id") in accepted and "slot_index" in r}
    ids = sorted(accepted)[: a.limit]
    for tid in ids:  # the redraw at 16.1 must reproduce the stored draw, or the stored oracle is not the c = 16.1 one
        if redraw(rows[tid], BASE_C).targets != accepted[tid].targets:
            raise SystemExit(f"{tid}: the redraw at {BASE_C} ms does not reproduce the stored targets")
    jobs = [(rows[tid], lab, c) for tid in ids for lab, c in grid.items() if lab != BASE]
    t_wall = time.time()
    res = []  # per-job results are appended to --progress as they finish; a rerun skips the jobs already there
    prog = Path(a.progress) if a.progress else None
    if prog and prog.exists():
        res = [json.loads(ln) for ln in prog.read_text().splitlines() if ln.strip()]
    done = {(r["task_id"], r["label"]) for r in res}
    todo = [j for j in jobs if (j[0]["task_id"], j[1]) not in done]
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(_solve, j) for j in todo]):
            r = f.result()
            res.append(r)
            if prog:
                with prog.open("a") as fh:
                    fh.write(json.dumps(r) + "\n")
            print(f"{len(res)}/{len(jobs)} {r['task_id']} c={r['label']} gpu={r['gpu']} cpu_s={r['cpu_s']:.0f}",
                  file=sys.stderr, flush=True)
    wall_s, cpu_s = time.time() - t_wall, sum(r["cpu_s"] for r in res)
    by_task = {tid: {BASE: {"p95_ms": accepted[tid].targets.p95_ms, "gpu": accepted[tid].oracle.config.gpu}}
               for tid in ids}
    for r in res:
        by_task[r["task_id"]][r["label"]] = {"p95_ms": r["p95_ms"], "gpu": r["gpu"]}
    sens = summarise(grid, by_task)
    sens.update({
        "tasks": str(TASKS), "generation_log": str(LOG), "profiles": str(PROFILES), "seed": SEED,
        "method": "each accepted dev8 draw re-drawn at c (same rng [seed, slot_index, attempt], tightness, reference "
                  "and idle multiplier; only the snapped target moves) and its oracle re-solved (oracle.solve, no "
                  f"acceptance); c = {BASE_C} uses the stored dev8 oracles (drawn at {BASE_C}, redraw verified to "
                  "reproduce every stored target)",
        "by_task": {t: {lab: v["gpu"] for lab, v in sorted(d.items())} for t, d in sorted(by_task.items())},
        "end_to_end_target_ms": {t: {lab: (round(v["p95_ms"] + grid[lab], 1) if math.isfinite(v["p95_ms"]) else None)
                                     for lab, v in sorted(d.items())} for t, d in sorted(by_task.items())},
    })
    echo = P.probe_plan("echo")
    doc = {
        "source": str(MEASURED),
        "estimate": est,
        "shipped_nonblocking_overhead_ms": bp.shipped_nonblocking_ms(est["pooled_ms"]),
        "shipped_rule": "pooled_ms clipped at 0, rounded up to 0.1 ms; written as the profile-level "
                        "nonblocking_overhead_ms of every profile in data/v2/profiles_measured.json",
        "sensitivity": sens,
        "echo_probe": {
            "status": "code only; needs the owner's go-ahead before any run",
            "plan": echo.name, "gpus": [i.gpu for i in echo.items], "containers_per_gpu": S.ECHO_CONTAINERS,
            "calls_per_container": S.ECHO_CALLS, "region": S.PROBE_REGION,
            "cost_usd_per_session": round(P.probe_cost_usd("echo"), 4),
            "sessions_for_the_separability_rule": 2,
            "cost_usd_two_sessions": round(2 * P.probe_cost_usd("echo"), 4),
        },
    }
    Path(a.out).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"c_ms": grid, "cpu_min": round(cpu_s / 60, 1), "wall_min": round(wall_s / 60, 1),
                      "jobs": len(jobs), "changed": sens["tasks_whose_oracle_gpu_changes"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
