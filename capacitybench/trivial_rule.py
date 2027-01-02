"""The trivial zero-probe rule, V4's co-comparator (spec 15, `docs/tasks/15-prerun-amendments.md`; prereg Deviations
"spec 15 row (a)"). No LLM, no probe, no held-out information: the config is a function of the prompt's facts only.

The rule: `search.template_config(task, search.template_gpus(task)[0], 2)`. In words:
  - gpu: the fastest GPU, the lowest batch-32 latency in the stated table (`generate.fastest_gpu`, the first of
    `search.template_gpus`);
  - max_batch_size: the largest grid batch that GPU allows;
  - wait_ms, buffer_containers, scaledown_window_s: the grid minimum of each;
  - min_containers: 2;
  - max_containers: the smallest grid value >= 2.
On the scored set this is A100-40GB, batch 32, wait 0, min 2, buffer 0, max 4, scaledown 10 s on every task. It is
the measurement note's rule `template_gpu0_m2` (the best of 48 fixed zero-probe template rules, 0.375).

Rows are written in `results/v2/search_baselines.csv`'s format (`search._row`), so `v2_report.baseline_records`
reads them; `n_probes` is 0 and `delta` 0.0.

Usage:
  python -m capacitybench.trivial_rule --tasks data/v2/tasks.jsonl --workers 8 --out results/v2/trivial_rule_baselines.csv
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from capacitybench.generate import read_jsonl
from capacitybench.schema import Config, TaskSpec
from capacitybench.search import _row, template_config, template_gpus

NAME = "trivial_rule"
MIN_CONTAINERS = 2


def trivial_rule_config(task: TaskSpec) -> Config:
    """The rule's config for `task`. A grid without min_containers 2 is refused (every scored task has it)."""
    if MIN_CONTAINERS not in task.space.min_containers:
        raise ValueError(f"{task.task_id}: min_containers {MIN_CONTAINERS} is not on the grid "
                         f"{list(task.space.min_containers)}; the trivial rule is undefined")
    return template_config(task, template_gpus(task)[0], MIN_CONTAINERS)


def trivial_rule_row(task: TaskSpec) -> dict:
    """The rule's graded row (held-out seeds, the registered grader), in search_baselines.csv's columns."""
    return _row(task, NAME, 0, [(trivial_rule_config(task), None)], probed=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    tasks = list(read_jsonl(a.tasks))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(trivial_rule_row, tasks))
    rows.sort(key=lambda r: r["task_id"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
