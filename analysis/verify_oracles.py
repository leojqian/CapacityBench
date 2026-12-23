"""CPU-only exhaustive verification of the stored oracles (no LLM, no Modal).

For each task, every grid config is evaluated under the oracle's own rule (`oracle._evaluate_config`:
>= 4 of 5 oracle seeds, mean cost over full simulations, fail-fast only inside that oracle-type check)
and the argmin is taken with the oracle's tie-break (mean cost, then `ConfigSpace.enumerate` index).
"Verified" means that argmin equals the stored oracle config and its stored oracle-seed cost.

Held-out passes are reported (tasks whose oracle passes < 4 of 5 held-out traces are listed), never
used to reject (AGENTS.md rule 14).

Usage:
  python analysis/verify_oracles.py --tasks data/v2/tasks.jsonl --workers 8 \
      --out results/v2/oracle_verification.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from capacitybench.oracle import _evaluate_config  # noqa: E402
from capacitybench.schema import TaskSpec  # noqa: E402

COST_RTOL = 1e-9
FIELDS = ["task_id", "verified", "config_match", "cost_match", "n_passing", "n_configs",
          "stored_oracle_cost", "exhaustive_cost", "stored_config", "exhaustive_config",
          "heldout_passes", "heldout_below_4", "seconds"]


def verify(task: TaskSpec) -> dict:
    """Exhaustive argmin over the grid under the oracle's rule, compared with the stored oracle."""
    t0 = time.perf_counter()
    configs = list(task.space.enumerate(task.gpus))
    best: tuple[float, int] | None = None
    n_passing = 0
    for i, c in enumerate(configs):
        cost = _evaluate_config(task, c)
        if cost is None:
            continue
        n_passing += 1
        if best is None or (cost, i) < best:
            best = (cost, i)
    o = task.oracle
    found = configs[best[1]] if best else None
    cost = best[0] if best else None
    config_match = (found == o.config) if (o and found) else (o is None and found is None)
    cost_match = (
        math.isclose(cost, o.oracle_cost_usd, rel_tol=COST_RTOL, abs_tol=0.0)
        if (o and cost is not None) else (o is None and cost is None)
    )
    hp = o.heldout_passes if o else None
    return {
        "task_id": task.task_id,
        "verified": bool(config_match and cost_match),
        "config_match": bool(config_match),
        "cost_match": bool(cost_match),
        "n_passing": n_passing,
        "n_configs": len(configs),
        "stored_oracle_cost": o.oracle_cost_usd if o else None,
        "exhaustive_cost": cost,
        "stored_config": o.config.model_dump_json() if o else None,
        "exhaustive_config": found.model_dump_json() if found else None,
        "heldout_passes": hp,
        "heldout_below_4": (hp < 4) if hp is not None else None,
        "seconds": round(time.perf_counter() - t0, 2),
    }


def load_tasks(path: str) -> list[TaskSpec]:
    with open(path) as f:
        return [TaskSpec.model_validate_json(l) for l in f if l.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python analysis/verify_oracles.py")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="verify only the first N tasks (smoke test)")
    a = ap.parse_args(argv)
    tasks = load_tasks(a.tasks)[: a.limit]
    t0 = time.perf_counter()
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as pool:
            rows = list(pool.map(verify, tasks))
    else:
        rows = [verify(t) for t in tasks]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    bad = [r["task_id"] for r in rows if not r["verified"]]
    below = [(r["task_id"], r["heldout_passes"]) for r in rows if r["heldout_below_4"]]
    print(f"verified {len(rows) - len(bad)}/{len(rows)} in {time.perf_counter() - t0:.1f}s wall")
    for tid in bad:
        print(f"  NOT VERIFIED: {tid}")
    print(f"oracle passes < 4 of 5 held-out traces (report only): {len(below)}")
    for tid, hp in below:
        print(f"  {tid}: {hp}/5")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
