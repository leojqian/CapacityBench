"""Fresh-trace robustness re-grading (no LLM; fail_fast=False, because this is grading).

Each answer's config is re-simulated on `n` fresh traces with seeds `derive_seed(task_id, "robust", i)`,
which are disjoint from the task's dev, oracle, validation and held-out seeds. Reported per answer:
the share of fresh traces on which every target is met, and the verdict on the first 5 under pass rules
3/5, 4/5 and 5/5.

Inputs (either or both):
  --baselines CSV   columns: task_id plus either a `config` JSON column or the seven knob columns
                    (gpu, max_batch_size, wait_ms, min_containers, buffer_containers, max_containers,
                    scaledown_window_s). Any other columns (name, rep, ...) are copied through.
  --logs DIR        Inspect log directory; each scored sample's parsed answer is re-graded.

Usage:
  python analysis/robust_regrade.py --tasks data/v2/tasks.jsonl --baselines results/v2/baselines.csv \
      [--logs logs/] [--n 50] [--workers 8] --out results/v2/robust.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from capacitybench.grade import AnswerError, evaluate, parse_answer  # noqa: E402
from capacitybench.schema import KNOBS, Config, TaskSpec, derive_seed  # noqa: E402
from capacitybench.sim import meets  # noqa: E402

ROLE = "robust"
RULES = (3, 4, 5)


def robust_seeds(task_id: str, n: int) -> list[int]:
    return [derive_seed(task_id, ROLE, i) for i in range(n)]


def regrade(task: TaskSpec, config: Config, n: int = 50) -> dict:
    """Pass rate over n fresh traces plus the first-5 verdict under 3/5, 4/5 and 5/5."""
    res = evaluate(task, config, robust_seeds(task.task_id, n), fail_fast=False)
    ok = [all(meets(task, r).values()) for r in res]
    first5 = sum(ok[:5])
    n_pass = sum(ok)
    return {
        "n": n,
        "n_pass": n_pass,
        "pass_rate": n_pass / n if n else float("nan"),
        "first5_passes": first5,
        "pass_3of5": first5 >= 3,
        "pass_4of5": first5 >= 4,
        "pass_5of5": first5 >= 5,
        "mean_cost_usd": float(np.mean([r.cost_usd for r in res])) if res else float("nan"),
    }


def _row_config(row: dict) -> Config:
    if row.get("config"):
        d = json.loads(row["config"])
        return Config.model_validate(d.get("config", d))
    return Config.model_validate({k: row[k] for k in KNOBS})


def read_baselines(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def read_log_answers(log_dir: str, tasks: dict[str, TaskSpec]) -> list[dict]:
    import _logs  # lazy: needs inspect_ai

    out = []
    for rec in _logs.load_samples(log_dir):
        if rec.get("answer") is None or rec["task_id"] not in tasks:
            continue
        try:
            cfg = parse_answer(rec["answer"], tasks[rec["task_id"]]).config
        except AnswerError:
            continue  # invalid answers score 0 already; there is no config to re-grade
        out.append({"task_id": rec["task_id"], "model": rec["model"], "mode": rec["mode"],
                    "epoch": rec["epoch"], "config": cfg.model_dump_json()})
    return out


def _job(args):
    task, row, n = args
    return {**row, **regrade(task, _row_config(row), n)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python analysis/robust_regrade.py")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--baselines")
    ap.add_argument("--logs")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="re-grade only the first N answers (smoke test)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not (a.baselines or a.logs):
        ap.error("give --baselines and/or --logs")
    with open(a.tasks) as f:
        tasks = {t.task_id: t for t in (TaskSpec.model_validate_json(l) for l in f if l.strip())}
    rows: list[dict] = []
    if a.baselines:
        rows += [{"source": "baseline", **r} for r in read_baselines(a.baselines)]
    if a.logs:
        rows += [{"source": "log", **r} for r in read_log_answers(a.logs, tasks)]
    rows = [r for r in rows if r["task_id"] in tasks][: a.limit]
    jobs = [(tasks[r["task_id"]], r, a.n) for r in rows]
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as pool:
            out = list(pool.map(_job, jobs))
    else:
        out = [_job(j) for j in jobs]
    fields = list(dict.fromkeys(k for r in out for k in r))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    print(f"re-graded {len(out)} answers on {a.n} fresh traces each")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
