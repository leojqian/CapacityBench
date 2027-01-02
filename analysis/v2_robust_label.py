"""Spec 15 robustness label for the amended V3 and V4 (docs/tasks/15-prerun-amendments.md; prereg Deviations
"spec 15 row (a)"). Pre-registered before any v2 model output. Analysis-only: the label is printed beside V3 and V4
and never changes their confirmatory verdict, the grading, the oracle or the task file.

The arms (LABEL_ARMS; the spec gives the reason each arm of the external-validity note is in or out):
  - `null`: the null arm, the noise reference. Nothing changes but the 5 grading traces, which become
    `derive_seed(task_id, "robust", i)`, i = 0..4 (robust_regrade's first 5 seeds). The oracle config is unchanged
    (its oracle and validation seeds are), and its held-out cost and passes are recomputed on those traces.
  - `a100-b4`: the A100-40GB table x 1/0.860, tier (c)'s report-only B = 4 reading (every host 0.83-0.87).
  - `latency-L40S-x0.9`: the registered arm (`robustness_arms.apply_arm`); tier (c)'s L40S readings 1.079 (load 0.5)
    and 1.082 (B = 4) put the simulator about 8% slow on L40S.
  - `latency-L40S+A100-40GB-x1.1`: the registered combined arm, tier (c)'s +-10% margin on the two GPUs it did not
    establish.
  - `resplit`: folded profiles only; the blocking overhead above rerank-std's rebuilt blocking part (per GPU, from
    data/v2/profiles_v2b.json) is moved out of the tables, and the simulated p95 target falls by its mean, so the
    end-to-end target is unchanged. This is the split the rerank-std rebuild measured.
  - `arrival-gamma`: the registered arm; the only arrival arm in the direction the realism check measured (real
    sub-second traffic is burstier than the fitted layer). Only the 15 sub-second tasks change.
Per arm other than `null`, the oracle is re-solved (analysis/sensitivity.py's solver with the validation check) on
every task the arm changes; an unchanged task keeps its frozen oracle, which is what the deterministic solver returns
for it. A task is kept only if its oracle passes >= 4 of 5 validation seeds. Opus 5.5's answers and the comparator
configs (template_probe, plan_probe, queueing_v2, trivial_rule), held fixed, are re-graded on the kept tasks.

Rule: for V3 the estimate is the amended V3 point estimate; for V4 there are two, against queueing_v2 and against
trivial_rule. A hypothesis is "robust" if every one of its estimates is > 0 on the primary (the registered grading)
and on every listed arm; "not robust" if any is <= 0 (the arms and comparators are named); otherwise "not
evaluable" (an estimate is missing). The null arm's shift from the primary is printed as the noise reference.

Usage:
  python analysis/v2_robust_label.py logs-v2 --tasks data/v2/tasks.jsonl --baselines results/v2/search_baselines.csv \\
      --trivial results/v2/trivial_rule_baselines.csv --slots data/v2/generation_log.jsonl --workers 8 \\
      --out results/v2/robust_label
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

import numpy as np  # noqa: E402

import robustness_arms as RA  # noqa: E402
import sensitivity as S  # noqa: E402
import v2_amended as A  # noqa: E402
import v2_report as V  # noqa: E402
from capacitybench import generate as gen  # noqa: E402
from capacitybench import grade as G  # noqa: E402
from capacitybench.schema import TaskSpec  # noqa: E402
from capacitybench.sim import meets, model_tables_sha256  # noqa: E402

LABEL_ARMS = ("null", "a100-b4", "latency-L40S-x0.9", "latency-L40S+A100-40GB-x1.1", "resplit", "arrival-gamma")
A100_B4_RATIO = 0.860  # tier (c) B = 4 phase, A100 simulated / measured p95 (data/v2/tierc_results.json, report-only)
NULL_ROLE = "robust"  # analysis/robust_regrade.py's fresh-trace seeds
KEYS = {"V3": ("V3",), "V4": tuple(f"V4 vs {a}" for a in A.V4_ARMS)}
PROFILES = _HERE.parent / "data" / "v2" / "profiles_v2b.json"
STD = "rerank-std"
_PROF_CACHE: dict = {}


def _profiles() -> dict:
    if "p" not in _PROF_CACHE:
        _PROF_CACHE["p"] = json.loads(PROFILES.read_text())
    return _PROF_CACHE["p"]


def resplit_deltas(profile: str) -> dict[str, float]:
    """Per GPU: the folded profile's blocking overhead minus rerank-std's rebuilt blocking overhead (ms)."""
    p = _profiles()
    return {g: float(v["overhead_blocking_ms"]) - float(p[STD]["gpus"][g]["overhead_blocking_ms"])
            for g, v in p[profile]["gpus"].items()}


def resplit_mean_delta() -> float:
    """The mean of the per-GPU deltas over rerank-std's GPUs (the folded profiles share one overhead table)."""
    p = _profiles()
    folded = next(k for k in p if not k.startswith("_") and k != STD)
    d = resplit_deltas(folded)
    return float(np.mean([d[g] for g in p[STD]["gpus"]]))


def apply_label_arm(task: TaskSpec, arm: str) -> TaskSpec:
    """The arm's version of `task` with its oracle cleared (re-solved per arm). Not for `null` (see null_task)."""
    if arm in RA.arm_names():
        return RA.apply_arm(task, arm)
    if arm == "a100-b4":
        gpus = {n: (g.model_copy(update={"latency_ms": {b: v / A100_B4_RATIO for b, v in g.latency_ms.items()}})
                    if n == "A100-40GB" else g) for n, g in task.gpus.items()}
        return task.model_copy(update={"gpus": gpus, "oracle": None})
    if arm == "resplit":
        if task.profile == STD:
            return task.model_copy(update={"oracle": None})
        d = resplit_deltas(task.profile)
        gpus = {n: g.model_copy(update={"latency_ms": {b: v - d[n] for b, v in g.latency_ms.items()}})
                for n, g in task.gpus.items()}
        dm = resplit_mean_delta()
        targets = task.targets.model_copy(update={"p95_ms": task.targets.p95_ms - dm})
        return task.model_copy(update={"gpus": gpus, "targets": targets, "oracle": None,
                                       "nonblocking_overhead_ms": (task.nonblocking_overhead_ms or 0.0) + dm})
    raise ValueError(f"unknown arm {arm!r}; label arms: {', '.join(LABEL_ARMS)}")


def null_seeds(task_id: str, n: int) -> list[int]:
    from capacitybench.schema import derive_seed

    return [derive_seed(task_id, NULL_ROLE, i) for i in range(n)]


def null_task(task: TaskSpec) -> TaskSpec:
    """`task` graded on fresh traces: held-out seeds replaced (hashes added in memory), oracle config kept, its
    held-out cost and passes recomputed on the new traces (full simulations, as oracle.solve does)."""
    seeds = null_seeds(task.task_id, len(task.heldout_seeds))
    clash = set(seeds) & {task.dev_seed, *task.oracle_seeds, *task.heldout_seeds, *task.validation_seeds}
    if clash:
        raise ValueError(f"{task.task_id}: null-arm seeds collide with task seeds {sorted(clash)}")
    upd = {"heldout_seeds": seeds,
           "trace_sha256": {**task.trace_sha256, **{s: gen.trace_sha256(task.traffic, s) for s in seeds}}}
    if G._has_models(task):
        upd["gap_sha256"] = {**task.gap_sha256, **{s: model_tables_sha256(task, s) for s in seeds}}
    t = task.model_copy(update=upd)
    held = G.evaluate(t, task.oracle.config, seeds, fail_fast=False)
    oracle = task.oracle.model_copy(update={"heldout_cost_usd": float(np.mean([r.cost_usd for r in held])),
                                            "heldout_passes": sum(all(meets(t, r).values()) for r in held)})
    return t.model_copy(update={"oracle": oracle})


def solve_label_arm(tasks: dict[str, TaskSpec], arm: str, workers: int) -> dict[str, dict]:
    """task id -> {oracle, validation_passes, changed}. Changed tasks are re-solved with the validation check;
    an unchanged task keeps its frozen oracle (validation_passes None: it was accepted at generation)."""
    arm_tasks = {t: apply_label_arm(task, arm) for t, task in tasks.items()}
    changed = {t for t, a in arm_tasks.items() if a != tasks[t].model_copy(update={"oracle": None})}
    out = S.solve_all([arm_tasks[t] for t in sorted(changed)], 0.0, workers, shift=False, validate=True) if changed else {}
    return {t: (dict(oracle=out[t]["oracle"], validation_passes=out[t]["validation_passes"], changed=True)
                if t in changed else dict(oracle=tasks[t].oracle, validation_passes=None, changed=False))
            for t in sorted(tasks)}


def arm_task_set(tasks: dict[str, TaskSpec], arm: str, workers: int) -> tuple[dict[str, TaskSpec], dict[str, dict]]:
    """(kept arm tasks carrying their oracle, per-task solve info)."""
    if arm == "null":
        return {t: null_task(task) for t, task in sorted(tasks.items())}, {}
    solved = solve_label_arm(tasks, arm, workers)
    kept = S.feasible_ids(solved)
    return {t: apply_label_arm(tasks[t], arm).model_copy(update={"oracle": solved[t]["oracle"]}) for t in kept}, solved


def arm_estimates(records: list[dict], base_records: list[dict], arm_tasks: dict[str, TaskSpec],
                  clusters: dict[str, str], workers: int) -> dict:
    """The amended point estimates with Opus's answers and the comparator configs re-graded on the arm's tasks."""
    recs = RA.regrade(records, arm_tasks, workers)
    base = RA.regrade(RA.baseline_answers(base_records), arm_tasks, workers)
    return dict(A.point_estimates(recs, base, clusters), n_tasks=len(arm_tasks),
                n_cells=len({clusters.get(t, t) for t in arm_tasks}))


def robust_label(primary: dict, arms: dict[str, dict], hyp: str) -> tuple[str, list[str]]:
    """("robust" | "not robust" | "not evaluable", failing entries). Robust: every estimate of `hyp` is > 0 on the
    primary and on every arm in `arms`. Any estimate <= 0 makes it not robust; else a missing one, not evaluable."""
    bad, missing = [], []
    for arm, est in [("primary", primary), *arms.items()]:
        for k in KEYS[hyp]:
            v = est.get(k, float("nan"))
            if v is None or (isinstance(v, float) and math.isnan(v)):
                missing.append(f"{arm} ({k})")
            elif v <= 0:
                bad.append(f"{arm} ({k} {v:+.3f})")
    return ("not robust", bad) if bad else ("not evaluable", missing) if missing else ("robust", [])


def opus_records(records: list[dict]) -> list[dict]:
    """Only Opus 5.5's loadtest and oneshot records enter V3 and V4."""
    models = sorted({r["model"] for r in records if not r["model"].startswith("baseline:")})
    opus = V.report._match(models, A.OPUS)
    return [r for r in records if r["model"] == opus and r["mode"] in ("loadtest", "oneshot")]


def comparator_rows(base_records: list[dict]) -> list[dict]:
    names = {f"baseline:{n}" for n in (*A.V3_ARMS, *A.V4_ARMS)}
    return [r for r in base_records if r["model"] in names]


COLS = ["arm", "n_tasks", "n_cells", "n_changed", "n_resolved_dropped", "V3", "V4 vs queueing_v2", "V4 vs trivial_rule"]


def _f(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.3f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    A.add_input_args(ap)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/v2/robust_label")
    a = ap.parse_args(argv)
    if not a.logs and not a.stand_in:
        ap.error("give log directories, or --stand-in for a dry run")
    tasks, clusters, records, _brows, base = A.load_inputs(a)
    records, base = opus_records(records), comparator_rows(base)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    primary = dict(A.point_estimates(records, base, clusters), n_tasks=len(tasks),
                   n_cells=len({clusters.get(t, t) for t in tasks}))
    rows = [dict(arm="primary", n_changed=0, n_resolved_dropped=0, **primary)]
    arms: dict[str, dict] = {}
    L = ["# CapacityBench v2: spec 15 robustness label for the amended V3 and V4 (reported beside them; it never "
         "changes their verdict)"]
    if a.stand_in:
        L.append(A.DRY_RUN.format(", ".join(a.stand_in)))
    for arm in LABEL_ARMS:
        arm_tasks, solved = arm_task_set(tasks, arm, a.workers)
        with open(out / f"solved_{arm}.jsonl", "w") as f:
            for t in sorted(arm_tasks):
                o = arm_tasks[t].oracle
                f.write(json.dumps(dict(task_id=t, changed=solved.get(t, {}).get("changed", arm == "null"),
                                        validation_passes=solved.get(t, {}).get("validation_passes"),
                                        config=o.config.model_dump(), heldout_cost_usd=o.heldout_cost_usd,
                                        heldout_passes=o.heldout_passes)) + "\n")
        est = arm_estimates(records, base, arm_tasks, clusters, a.workers)
        arms[arm] = est
        n_changed = len(tasks) if arm == "null" else sum(s["changed"] for s in solved.values())
        rows.append(dict(arm=arm, n_changed=n_changed, n_resolved_dropped=len(tasks) - len(arm_tasks), **est))
        V._write(out / "robust_label_arms.csv", COLS, rows)  # after every arm, so a time-out keeps the finished ones
    for r in rows:
        L.append(f"{r['arm']}: {r['n_tasks']} tasks in {r['n_cells']} cells ({r['n_changed']} changed, "
                 f"{r['n_resolved_dropped']} dropped); V3 {_f(r['V3'])}; V4 vs queueing_v2 {_f(r['V4 vs queueing_v2'])}; "
                 f"V4 vs trivial_rule {_f(r['V4 vs trivial_rule'])}")
    labels = []
    for hyp in ("V3", "V4"):
        lab, why = robust_label(primary, arms, hyp)
        noise = "; ".join(f"{k} {_f(arms['null'][k] - primary[k])}" for k in KEYS[hyp])
        labels.append(dict(hypothesis=hyp, label=lab, failing="; ".join(why)))
        L.append(f"{hyp} robustness label: {lab}" + (f" ({'; '.join(why)})" if why else "")
                 + f"; null-arm shift from the primary (noise reference): {noise}")
    V._write(out / "robust_label.csv", ["hypothesis", "label", "failing"], labels)
    (out / "robust_label.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
