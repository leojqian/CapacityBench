"""Oracle structure: which knobs are pinned in the near-optimal set (v2 Task 3).

A config is near-optimal if it passes >= 4 of 5 oracle seeds and its mean oracle-seed cost is within
`rtol` of the oracle's. A knob is pinned for a task when every near-optimal config shares one value.
Usage: python analysis/oracle_structure.py --tasks data/tasks.jsonl --workers 8 --out results/v2/oracle_structure
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from capacitybench import oracle  # noqa: E402
from capacitybench.generate import read_jsonl  # noqa: E402
from capacitybench.schema import KNOBS, Config, TaskSpec  # noqa: E402

_TOL = 1 + 1e-9


def near_optimal(task: TaskSpec, rtol: float = 0.01) -> list[Config]:
    """Every config passing >= 4 of 5 oracle seeds at mean cost <= oracle_cost * (1 + rtol)."""
    limit = task.oracle.oracle_cost_usd * (1 + rtol) * _TOL
    n_min = oracle.measured_n_min(task)
    cands = [c for c in task.space.enumerate(task.gpus) if oracle.lower_bound_cost(task, c, n_min) <= limit]
    costs = oracle.config_costs(task, cands)
    return [c for c, x in zip(cands, costs) if x is not None and x <= limit]


def knob_freedom(task: TaskSpec, near: list[Config]) -> dict[str, list]:
    """Knob -> sorted distinct values seen in `near`."""
    return {k: sorted({getattr(c, k) for c in near}) for k in KNOBS}


def structure_rows(tasks) -> list[dict]:
    rows = []
    for t in tasks:
        near = near_optimal(t)
        free = knob_freedom(t, near)
        rank = sorted(t.gpus, key=lambda g: (t.gpus[g].price_per_s, g)).index(t.oracle.config.gpu)
        row = dict(task_id=t.task_id, n_near=len(near))
        row.update({f"pinned_{k}": len(free[k]) == 1 for k in KNOBS})
        row.update({f"values_{k}": "|".join(map(str, free[k])) for k in KNOBS})
        row["oracle_gpu"] = t.oracle.config.gpu
        row["oracle_gpu_rank"] = rank
        row["t4_ever_near"] = "T4" in free["gpu"]
        row["_gpus_near"] = "|".join(free["gpu"])
        rows.append(row)
    return rows


def _one(t):
    return structure_rows([t])[0]


def summarize(rows: list[dict], tasks) -> str:
    n = len(rows)
    out = [f"# Oracle structure ({n} tasks, near-optimal = within 1% of oracle cost, passes >= 4/5 oracle seeds)", "",
           "## Pinned knobs", "", "| knob | pinned in | share | modal pinned value | modal share |", "|---|---|---|---|---|"]
    for k in KNOBS:
        pinned = [r for r in rows if r[f"pinned_{k}"]]
        modal = Counter(r[f"values_{k}"] for r in pinned).most_common(1)
        mv, mc = (modal[0] if modal else ("-", 0))
        out.append(f"| {k} | {len(pinned)}/{n} | {len(pinned)/n:.0%} | {mv} | {mc/n:.0%} |")
    out += ["", "## GPUs appearing in any near-optimal config", "", "| GPU | tasks | share |", "|---|---|---|"]
    names = sorted({g for t in tasks for g in t.gpus})
    for g in names:
        c = sum(g in r["_gpus_near"].split("|") for r in rows)
        out.append(f"| {g} | {c}/{n} | {c/n:.0%} |")
    out += ["", f"Median near-optimal set size: {sorted(r['n_near'] for r in rows)[n // 2]}", ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="data/tasks.jsonl")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="results/v2/oracle_structure")
    a = ap.parse_args()
    tasks = [t for t in read_jsonl(a.tasks) if t.oracle is not None]
    t0 = time.time()
    if a.workers > 1:
        with Pool(a.workers) as p:
            rows = p.map(_one, tasks, chunksize=1)
    else:
        rows = [_one(t) for t in tasks]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "oracle_structure.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = summarize(rows, tasks)
    (out / "oracle_structure.md").write_text(md)
    print(md)
    print(f"wall time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
