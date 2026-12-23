"""Calibrate planner v2's margin and plan_probe's choose-margin delta on the 24 v1 tasks only
(Amendment A, Task 11). Never reads data/v2: the tuned values must be frozen before any v2 run.

Grades, on each v1 task's 5 held-out traces (search.grade_config):
- `queueing` (v1 formula), once;
- `queueing_v2` for each margin in MARGINS;
- `plan_probe` (budget 8 on the dev trace) for each margin x delta in search.DELTAS.
PLANNER_MARGIN = margin with the highest mean v1 score of queueing_v2; DELTA_STAR = delta with the
highest mean v1 score of plan_probe at that margin. Ties go to the smaller value.

    python analysis/calibrate_v1.py --tasks data/tasks.jsonl --out-dir results/v2 --workers 8
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from capacitybench import analytic, search
from capacitybench.generate import read_jsonl

MARGINS = (1.0, 1.1, 1.25, 1.5, 2.0)
BUDGET = 8


def pick(means: dict[float, float]) -> float:
    """Key with the highest mean; ties go to the smaller key."""
    return min(means, key=lambda k: (-means[k], k))


def _task_rows(task) -> list[dict]:
    graded: dict = {}

    def row(arm, margin, delta, c):
        if c not in graded:
            graded[c] = search.grade_config(task, c)
        g = graded[c]
        return dict(task_id=task.task_id, arm=arm, margin=margin, delta=delta, config=json.dumps(c.model_dump()),
                    valid=g.valid, passed=g.passed, efficiency=g.efficiency, score=g.score)

    probe = search.dev_probe(task)
    rows = [row("queueing", "", "", analytic.queueing_planner(task))]
    for m in MARGINS:
        rows.append(row("queueing_v2", m, "", analytic.queueing_planner_v2(task, m)))
        hist = search.plan_probe_search(task, probe, BUDGET, m)
        rows.extend(row("plan_probe", m, d, search.choose(task, hist, d)) for d in search.DELTAS)
    return rows


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs)


def _tables(rows: list[dict]) -> tuple[list[str], float, float]:
    """Markdown tables of one calibration pass, and the margin and delta the rule picks from it."""
    def sel(arm, m="", d=""):
        return [r for r in rows if r["arm"] == arm and str(r["margin"]) == str(m) and str(r["delta"]) == str(d)]

    def score(r):
        return float(r["score"])

    def passed(r):
        return r["passed"] in (True, "True")

    q1 = sel("queueing")
    qv2 = {m: sel("queueing_v2", m) for m in MARGINS}
    pp = {(m, d): sel("plan_probe", m, d) for m in MARGINS for d in search.DELTAS}
    margin = pick({m: _mean(score(r) for r in rs) for m, rs in qv2.items()})
    delta = pick({d: _mean(score(r) for r in pp[(margin, d)]) for d in search.DELTAS})

    def cell(rs):
        return f"{_mean(score(r) for r in rs):.4f} ({sum(passed(r) for r in rs)}/{len(rs)})"

    L = ["| arm | mean score (passed) |", "|---|---|", f"| queueing (v1 formula, unchanged) | {cell(q1)} |", "",
         "queueing_v2 by margin (p95 x margin <= target):", "", "| margin | mean score (passed) |", "|---|---|"]
    L += [f"| {m:g} | {cell(qv2[m])} |" for m in MARGINS]
    L += ["", f"plan_probe (budget {BUDGET} dev probes) by margin x delta:", "",
          "| margin | " + " | ".join(f"delta={d:g}" for d in search.DELTAS) + " |",
          "|---|" + "---|" * len(search.DELTAS)]
    L += [f"| {m:g} | " + " | ".join(cell(pp[(m, d)]) for d in search.DELTAS) + " |" for m in MARGINS]
    q2cfg = {(r["task_id"], str(r["margin"])): r["config"] for r in rows if r["arm"] == "queueing_v2"}
    ppr = [r for r in rows if r["arm"] == "plan_probe"]
    same = sum(r["config"] == q2cfg[(r["task_id"], str(r["margin"]))] for r in ppr)
    L += ["", f"plan_probe chose queueing_v2's own config in {same} of {len(ppr)} task x margin x delta rows.",
          f"The rule would pick margin {margin:g} (queueing_v2 {_mean(score(r) for r in qv2[margin]):.4f}) and "
          f"delta {delta:g} (plan_probe {_mean(score(r) for r in pp[(margin, delta)]):.4f})."]
    return L, margin, delta


def report(rows: list[dict], n_tasks: int, tasks_arg: str, pass1: list[dict] | None) -> tuple[str, float, float]:
    t2, margin, delta = _tables(rows)
    L = ["# Planner v2 and plan_probe calibration on v1 (Amendment A, Task 11)", "",
         "**Tuned on v1 only, frozen before any v2 model run.** "
         f"Input: `{tasks_arg}` ({n_tasks} v1 tasks); `data/v2` is never read. "
         "Each cell is the mean v1 score over tasks on the 5 held-out traces, with the number of tasks passed.", "",
         "**The planner had two v1-only development passes.** Pass 1 implemented the plan's Step 3-4. After its "
         "calibration (plan_probe identical to queueing_v2; diagnosed blind spots), Step 5b added "
         "distinct-prediction probing, on-demand start billing with keep-alive, and a residual-service p95 term, "
         "then re-ran the same grid. The tuned values come from pass 2.", "",
         "Command: `python analysis/calibrate_v1.py --tasks data/tasks.jsonl --out-dir results/v2`", ""]
    if pass1 is not None:
        t1, m1, d1 = _tables(pass1)
        L += ["## Pass 1 (commit 8b08fb3; rows in `results/v2/calibration_v1_pass1.csv`)", "", *t1, ""]
    L += ["## Pass 2 (this code; rows in `results/v2/calibration_v1.csv`)", "", *t2, "",
          "## Chosen values (from pass 2)", "",
          f"- `analytic.PLANNER_MARGIN = {margin:g}`: highest mean v1 score of queueing_v2; ties to the smaller margin.",
          f"- `search.DELTA_STAR = {delta:g}`: highest mean v1 score of plan_probe at margin {margin:g}; "
          "ties to the smaller delta.",
          "", "Rule fixed in the plan before running (Amendment A, Task 11, step 5). Grid: margin in "
          f"{{{', '.join(f'{m:g}' for m in MARGINS)}}}, delta in {{{', '.join(f'{d:g}' for d in search.DELTAS)}}}.", ""]
    return "\n".join(L), margin, delta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out-dir", default="results/v2")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--pass1", default="results/v2/calibration_v1_pass1.csv",
                    help="pass-1 rows (commit 8b08fb3), reported alongside; skipped if missing")
    a = ap.parse_args(argv)
    if "v2" in Path(a.tasks).parts:
        raise SystemExit(f"refusing {a.tasks}: calibration runs on the v1 tasks only, never data/v2")
    tasks = list(read_jsonl(a.tasks))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = [r for rs in ex.map(_task_rows, tasks) for r in rs]
    wall = time.perf_counter() - t0
    p1 = Path(a.pass1)
    pass1 = list(csv.DictReader(p1.open())) if p1.exists() else None
    md, margin, delta = report(rows, len(tasks), a.tasks, pass1)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "calibration_v1.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "calibration_v1.md").write_text(md)
    print(md)
    print(f"PLANNER_MARGIN={margin:g} DELTA_STAR={delta:g} wall={wall:.1f}s workers={a.workers}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
