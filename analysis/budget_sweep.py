"""Baseline budget sweep (spec 13 item 1): the budget-dependent search baselines at other load-test budgets.

`capacitybench/search.py` is frozen, so this driver imports its searchers, `choose`, `grade_config`, `DELTAS` and
`STOCHASTIC` (nothing is copied or edited) and re-runs only the methods whose result depends on the budget B, with
search.run_task's reps, seeds (`derive_seed(task_id, "search:<name>", rep)`) and delta rows. The budget-independent
methods keep their rows from the B = 8 CSV (`results/v2/search_baselines.csv`):
- `dev_exhaustive` probes the whole grid, whatever B is;
- `queueing`, `queueing_v2`, `constant`, `sibling`, `fixed_template` and `reference_rule` make no probe.

Probes (dev-trace simulations) and grades (held-out simulations) are deterministic per config, so each task caches
them across searchers, reps and budgets; the result is the same as search.run_task's, which the B = 8 test pins.

    python analysis/budget_sweep.py --tasks data/v2/tasks.jsonl --budgets 1 2 4 16 --workers 4 \
      --out-dir results/v2/budget_curve
writes `search_B<B>.csv` per budget, in search_baselines.csv's schema and row order.
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from capacitybench import search as S
from capacitybench.generate import read_jsonl
from capacitybench.schema import derive_seed

# explicit lists, checked against search.py and the B = 8 CSV by tests/test_budget_sweep.py
STOCHASTIC = ("random", "tpe", "tpe_warm", "local_rs", "gpbo")  # = search.STOCHASTIC: 10 reps each
DETERMINISTIC = ("local", "plan_probe", "template_probe", "template_probe_long")  # rep 0
BUDGET_DEPENDENT = STOCHASTIC + DETERMINISTIC
BUDGET_INDEPENDENT = ("dev_exhaustive", "queueing", "queueing_v2", "constant", "sibling", "fixed_template",
                      "reference_rule")
BASE_CSV = "results/v2/search_baselines.csv"


def task_rows(task, budgets, reps: int = 10) -> dict[int, list[dict]]:
    """{B: rows of every budget-dependent method}, each row as search._row writes it."""
    from capacitybench import analytic  # late import, as in search.run_task

    raw, probes, grades = S.dev_probe(task), {}, {}

    def probe(c):
        if c not in probes:
            probes[c] = raw(c)
        return probes[c]

    def row(name, rep, hist, delta):
        c = S.choose(task, hist, delta)
        if c not in grades:
            grades[c] = S.grade_config(task, c)
        g = grades[c]
        return dict(task_id=task.task_id, baseline=name, rep=rep, delta=delta, config=json.dumps(c.model_dump()),
                    n_probes=len(hist), valid=g.valid, passed=g.passed, efficiency=g.efficiency, score=g.score)

    out = {}
    for b in budgets:
        rows: list[dict] = []

        def add(name, rep, hist):
            rows.extend(row(name, rep, hist, d) for d in S.DELTAS)

        for name in STOCHASTIC:
            for rep in range(reps):
                rng = np.random.default_rng(derive_seed(task.task_id, f"search:{name}", rep))
                add(name, rep, S.SEARCHERS[name](task, probe, b, rng))
        add("local", 0, S.local_search(task, probe, b))
        add("plan_probe", 0, S.plan_probe_search(task, probe, b, analytic.PLANNER_MARGIN))
        add("template_probe", 0, S.template_probe_search(task, probe, b))
        add("template_probe_long", 0, S.template_probe_long_search(task, probe, b))
        out[b] = rows
    return out


def _run(args):
    return task_rows(*args)


def _key(r: dict):
    return (r["task_id"], r["baseline"], int(r["rep"]), float(r["delta"]))


def merged(computed: list[dict], base_rows: list[dict]) -> list[dict]:
    """Computed rows plus the budget-independent rows of the B = 8 CSV (copied verbatim), in search.main's order."""
    rows = computed + [r for r in base_rows if r["baseline"] in BUDGET_INDEPENDENT]
    return sorted(rows, key=_key)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--budgets", type=int, nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--base-csv", default=BASE_CSV)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    if any(b < 1 for b in a.budgets):
        raise SystemExit("budgets must be at least 1")
    tasks = list(read_jsonl(a.tasks))
    with open(a.base_csv, newline="") as f:
        rd = csv.DictReader(f)
        cols, base = rd.fieldnames, list(rd)
    ids = {t.task_id for t in tasks}
    base = [r for r in base if r["task_id"] in ids]
    if {r["baseline"] for r in base} != set(BUDGET_DEPENDENT) | set(BUDGET_INDEPENDENT):
        raise SystemExit(f"{a.base_csv} baselines differ from BUDGET_DEPENDENT + BUDGET_INDEPENDENT")
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        per_task = list(ex.map(_run, [(t, a.budgets, a.reps) for t in tasks]))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for b in a.budgets:
        rows = merged([r for d in per_task for r in d[b]], base)
        with open(out / f"search_B{b}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"B={b}: {len(rows)} rows -> {out / f'search_B{b}.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
