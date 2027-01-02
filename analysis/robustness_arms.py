"""Robustness arms (docs/tasks/10-frozen-v2.md step 1c; prereg section 6.2). Analysis-only and report-only: no
arm changes grading, the oracle or task generation, and no arm enters Addendum 6 item 6's claim label.

Each arm is built in memory from the scored tasks:
  - `identity`: the task unchanged (the anchor: its re-solved oracles and re-graded scores equal the frozen ones);
  - `latency-<GPU>-x<f>`: the whole `latency_ms` table of L40S, of A100-40GB, or of both (`L40S+A100-40GB`), times
    f = 0.9 or 1.1, in every profile, targets unchanged. For folded profiles the table includes the folded overhead,
    which is scaled with it; for rerank-std the table is h, and the gap model is not scaled. Tier (c)'s A100 point at
    load 0.8 (0.791) lies outside +-10%: these arms do not cover it;
  - `arrival-off`: every sub-second task's traffic becomes the registered MMPP steady process (dev7's "off") with top
    rate equal to its base_rps, drawn from np.random.default_rng(derive_seed(task_id, "stability", 0));
  - `arrival-tick`, `arrival-gamma`: every sub-second task's `traffic.subsecond` becomes
    generate_v2.subsecond_spec(base_rps, mode). Only sub-second tasks change in an arrival arm.
A changed traffic gets its trace hashes recomputed in memory (the frozen file is never touched).

Per arm: the oracle is re-solved on every task (analysis/sensitivity.py's solver, with the validation check), and a
task is kept only if its re-solved oracle passes >= 4 of 5 validation seeds. The answers (log samples, or an answers
file such as `generate --check --oracle-answers` writes) and the baseline configs, held fixed, are re-graded on the
kept tasks. Reported per arm, one by one and with no summary label: V3-V5 with Holm (v2_report.build_headlines,
with the primary's V3 comparator), and per mode Kendall tau-a and the largest rank shift of the models against the
identity arm, and the task and cell counts. The latency arms of section 6.2's V2 are
`analysis/sensitivity.py --deltas 0 45 90 --shift-target`, not this script.

Usage:
  python analysis/robustness_arms.py [LOGS] [--answers FILE] --tasks data/v2/tasks.jsonl \\
      --slots data/v2/generation_log.jsonl [--baselines results/v2/search_baselines.csv] [--arms A ...] \\
      [--workers 8] [--reps 2000] [--models-file models_v2.txt] --out results/v2/robustness
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

import numpy as np  # noqa: E402

import sensitivity as S  # noqa: E402
import v2_report as V  # noqa: E402
from capacitybench import generate as gen  # noqa: E402
from capacitybench import generate_v2 as g2  # noqa: E402
from capacitybench.schema import TaskSpec, TrafficSpec, derive_seed  # noqa: E402

LATENCY_GPUS = (("L40S",), ("A100-40GB",), ("L40S", "A100-40GB"))
LATENCY_FACTORS = (0.9, 1.1)
ARRIVAL_MODES = ("off", "tick", "gamma")
DISCLOSURE = ("Tier (c)'s A100 point at load 0.8 (0.791) lies outside +-10%: the latency arms do not cover it. "
              "The arms are reported one by one, with no summary label, and do not enter Addendum 6 item 6's claim label.")


def arm_names() -> list[str]:
    return (["identity"] + [f"latency-{'+'.join(gs)}-x{f:g}" for gs in LATENCY_GPUS for f in LATENCY_FACTORS]
            + [f"arrival-{m}" for m in ARRIVAL_MODES])


def _latency_arm(arm: str) -> tuple[tuple[str, ...], float] | None:
    for gs in LATENCY_GPUS:
        for f in LATENCY_FACTORS:
            if arm == f"latency-{'+'.join(gs)}-x{f:g}":
                return gs, f
    return None


def off_traffic(task: TaskSpec) -> TrafficSpec:
    """The registered MMPP steady process (generate_v2._draw_realistic's steady branch at >= 10 req/s) with top rate
    the task's base_rps, from the task's "stability" stream."""
    rng = np.random.default_rng(derive_seed(task.task_id, "stability", 0))
    top, horizon = task.traffic.base_rps, task.traffic.horizon_s
    c = math.sqrt(float(rng.uniform(*g2.MMPP_K)))
    a = min(g2.MMPP_MAX_CONTRAST, c / math.sqrt(g2._mean_for_peak(top, c)))
    mean = top / (1 + a)
    return TrafficSpec(kind="burst", horizon_s=horizon, base_rps=round(mean * (1 - a), 2), peak_rps=round(top, 2),
                       bursts=g2._mmpp_windows(rng, horizon))


def apply_arm(task: TaskSpec, arm: str) -> TaskSpec:
    """The arm's version of `task`, oracle cleared (re-solved per arm). An arrival arm leaves a task without
    sub-second traffic as it is."""
    if arm == "identity":
        return task.model_copy(update={"oracle": None})
    lat = _latency_arm(arm)
    if lat is not None:
        gs, f = lat
        gpus = {n: (g.model_copy(update={"latency_ms": {b: v * f for b, v in g.latency_ms.items()}}) if n in gs else g)
                for n, g in task.gpus.items()}
        return task.model_copy(update={"gpus": gpus, "oracle": None})
    if arm.startswith("arrival-") and arm[len("arrival-"):] in ARRIVAL_MODES:
        if task.traffic.subsecond is None:
            return task.model_copy(update={"oracle": None})
        mode = arm[len("arrival-"):]
        traffic = (off_traffic(task) if mode == "off" else
                   task.traffic.model_copy(update={"subsecond": g2.subsecond_spec(task.traffic.base_rps, mode)}))
        hashes = gen.trace_hashes(traffic, gen.task_seeds(task.task_id))
        return task.model_copy(update={"traffic": traffic, "trace_sha256": hashes, "oracle": None})
    raise ValueError(f"unknown arm {arm!r}; arms: {', '.join(arm_names())}")


def solve_arm(tasks: dict[str, TaskSpec], arm: str, workers: int) -> dict[str, dict]:
    """task id -> {oracle, validation_passes, changed}: the oracle re-solved on every arm task (sensitivity's solver
    at delta 0 on the arm's task, with the validation check); `changed` marks the tasks the arm altered."""
    arm_tasks = {t: apply_arm(task, arm) for t, task in tasks.items()}
    out = S.solve_all(list(arm_tasks.values()), 0.0, workers, shift=False, validate=True)
    return {t: dict(oracle=out[t]["oracle"], validation_passes=out[t]["validation_passes"],
                    changed=a != tasks[t].model_copy(update={"oracle": None})) for t, a in arm_tasks.items()}


def kept_ids(solved: dict[str, dict]) -> list[str]:
    """Tasks whose re-solved oracle exists and passes >= 4 of 5 validation seeds."""
    return S.feasible_ids(solved)


def with_oracles(tasks: dict[str, TaskSpec], arm: str, solved: dict[str, dict]) -> dict[str, TaskSpec]:
    """The kept arm tasks, each carrying its re-solved oracle."""
    return {t: apply_arm(tasks[t], arm).model_copy(update={"oracle": solved[t]["oracle"]}) for t in kept_ids(solved)}


def baseline_answers(base_records: list[dict]) -> list[dict]:
    """Baseline records with their config as an answer, so the grader re-grades them as it grades a log answer."""
    out = []
    for r in base_records:
        cfg = r.get("config")
        ans = None
        if cfg:
            d = json.loads(cfg)
            ans = json.dumps({"config": d.get("config", d)})
        out.append({**r, "answer": ans, "errored": bool(r.get("errored"))})
    return out


def regrade(records: list[dict], arm_tasks: dict[str, TaskSpec], workers: int) -> list[dict]:
    """Every record of a kept task re-graded on its arm task (sensitivity.regrade_all: errored or missing answers
    score 0); records of dropped tasks are left out."""
    return S.regrade_all([r for r in records if r["task_id"] in arm_tasks], arm_tasks, workers)


def model_means(records: list[dict], mode: str) -> dict[str, float]:
    llm = [r for r in records if not r["model"].startswith("baseline:") and r["mode"] == mode]
    return {m: V._mean(V.report.task_means(llm, m, mode, "score")) for m in sorted({r["model"] for r in llm})}


def rank_compare(ref: dict[str, float], arm: dict[str, float]) -> tuple[float, int]:
    """(Kendall tau-a, largest absolute rank shift) between two orderings of the models both hold, by mean score
    (v2_report.kendall_tau; rank 1 = highest, ties share the better rank)."""
    ms = sorted(set(ref) & set(arm))
    if len(ms) < 2:
        return float("nan"), 0
    a, b = np.array([ref[m] for m in ms]), np.array([arm[m] for m in ms])
    return V.kendall_tau(a, b), int(np.abs(V._ranks(a) - V._ranks(b)).max())


def _confirm_cols(confirm: dict) -> dict:
    verdicts = V.confirmatory_verdicts(confirm)
    out = {}
    for h in ("V3", "V4", "V5"):
        est, p = confirm.get(h) or (float("nan"), float("nan"))
        out.update({f"{h}_estimate": est, f"{h}_p": p, f"{h}_verdict": verdicts[h]})
    return out


def run_arm(arm: str, tasks: dict[str, TaskSpec], records: list[dict], base_records: list[dict],
            clusters: dict[str, str], arm3: str | None, ref_means: dict | None, workers: int, reps: int) -> tuple[dict, list[str], dict]:
    """(row, report lines, per-mode model means) of one arm."""
    solved = solve_arm(tasks, arm, workers)
    arm_tasks = with_oracles(tasks, arm, solved)
    recs = regrade(records, arm_tasks, workers)
    base = regrade(baseline_answers(base_records), arm_tasks, workers)
    kept = sorted(arm_tasks)
    h = V.build_headlines(recs, base, [], clusters, sens=None, v1_reps=reps, maxt_reps=reps, boot_reps=reps,
                          v3_arm=arm3)
    row = dict(arm=arm, n_tasks=len(tasks), n_kept=len(kept), n_dropped=len(tasks) - len(kept),
               n_changed=sum(o["changed"] for o in solved.values()),
               n_cells=len({clusters.get(t, t) for t in kept}), **_confirm_cols(h["confirm"]))
    means = {mode: model_means(recs, mode) for mode in ("oneshot", "loadtest")}
    for mode in ("oneshot", "loadtest"):
        tau, shift = rank_compare((ref_means or means)[mode], means[mode])
        row.update({f"{mode}_kendall_tau_a": tau, f"{mode}_max_rank_shift": shift})
    lines = [f"## Arm {arm}: {len(kept)} of {len(tasks)} tasks kept in {row['n_cells']} cells "
             f"({row['n_changed']} changed by the arm, {row['n_dropped']} dropped: no oracle passing >= 4 of 5 "
             "validation seeds)"]
    lines += [x for x in h["lines"] if x.startswith(("V3", "V4", "V5", "Confirmatory", "  V3", "  V4", "  V5"))]
    lines += [f"Ranking against the identity arm, {mode}: Kendall tau-a={_fmt(row[f'{mode}_kendall_tau_a'])}, "
              f"largest rank shift={row[f'{mode}_max_rank_shift']} ({len(means[mode])} models)"
              for mode in ("oneshot", "loadtest")]
    return row, lines, means


def _fmt(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def load_answers(path, tasks: dict[str, TaskSpec]) -> list[dict]:
    """An answers file ({"task_id", "answer"} per line) as one pseudo-model's oneshot records, graded on the frozen
    tasks (for the rehearsal on oracle answers)."""
    from capacitybench.grade import grade

    out = []
    for ln in Path(path).read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            g = grade(tasks[r["task_id"]], r["answer"])
            out.append(dict(model=f"answers/{Path(path).stem}", mode="oneshot", task_id=r["task_id"], epoch=1,
                            answer=r["answer"], errored=False, score=float(g.score), passed=bool(g.passed),
                            valid=bool(g.valid), tightness=None, efficiency=float(g.efficiency)))
    return out


COLS = (["arm", "n_tasks", "n_kept", "n_dropped", "n_changed", "n_cells"]
        + [f"{h}_{k}" for h in ("V3", "V4", "V5") for k in ("estimate", "p", "verdict")]
        + [f"{m}_{k}" for m in ("oneshot", "loadtest") for k in ("kendall_tau_a", "max_rank_shift")])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="?", default=None, help="Inspect log directory (v2 logs; admitted as v2_report admits)")
    ap.add_argument("--answers", default=None, help="answers JSONL instead of logs (rehearsal)")
    ap.add_argument("--tasks", default="data/v2/tasks.jsonl")
    ap.add_argument("--slots", required=True)
    ap.add_argument("--baselines", default=None)
    ap.add_argument("--arms", nargs="+", default=None, help="default: every arm, identity first")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reps", type=int, default=V.report.N_BOOT)
    ap.add_argument("--models-file", default=None)
    ap.add_argument("--allow-extra-log", action="append", default=[], metavar="FILE")
    ap.add_argument("--out", default="results/v2/robustness")
    a = ap.parse_args(argv)
    if (a.logs is None) == (a.answers is None):
        ap.error("give either LOGS or --answers")
    arms = a.arms or arm_names()
    bad = [x for x in arms if x not in arm_names()]
    if bad or arms[0] != "identity":
        ap.error(f"arms must be among {arm_names()} with identity first; got {arms}")
    tasks = {t.task_id: t for t in gen.read_jsonl(a.tasks)}
    _sl, clusters, _full = V.v2_cluster_map(a.slots, tasks, a.tasks,  # a dev10 log is at R = 4
                                            replicates=V.slot_replicates(a.slots, a.tasks))
    if a.logs:
        from _logs import load_samples

        V.require_v2_logs([a.logs], a.tasks, 0, a.allow_extra_log, a.models_file)
        records, _adm = V.admit_v2(load_samples(a.logs), sorted(tasks), 0, V.is_v2_tasks(a.tasks))
        records = [r for r in records if r["task_id"] in tasks]
        # the registered family only, as v2_report.main: secondary models stay out of the arms
        models = V.load_models_file(a.models_file or V._ROOT / V.V2_MODELS_FILE)
        records, _secondary = V.split_family(records, models["registered"])
    else:
        records = load_answers(a.answers, tasks)
    brows: list[dict] = []
    if a.baselines:
        with open(a.baselines, newline="") as f:
            brows = V.filter_baseline_delta([r for r in csv.DictReader(f) if r["task_id"] in tasks], V._delta_star())
    base = V.baseline_records(brows)
    arm3 = V.v3_comparator(base)  # the primary's comparator, held fixed in every arm
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, lines, ref = [], ["# CapacityBench v2 robustness arms (analysis-only, report-only)", DISCLOSURE, ""], None
    for arm in arms:
        row, ls, means = run_arm(arm, tasks, records, base, clusters, arm3, ref, a.workers, a.reps)
        ref = ref or means
        rows.append(row)
        lines += ls + [""]
        V._write(out / "robustness_arms.csv", COLS, rows)  # after every arm, so a time-out keeps the finished ones
        (out / "robustness_arms.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(ls), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
