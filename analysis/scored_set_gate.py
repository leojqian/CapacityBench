"""F3 on the scored set (docs/tasks/10-frozen-v2.md step 8; prereg F3). Descriptive; no model log is read.

Gamma is recomputed on the scored draw from the baseline CSV and the task file, with v2_report's own
`resolve_family` and `gate_report`: every member's mean, the arg-max member F*, the portfolio VBS and the
selection-aware 95% interval (resample the non-empty cells, B = 2000, seed 0, maximum redone inside each replicate).
F4 applies if Gamma > 0.60 (a Deviations row and an A8 entry; no re-tune, no re-draw).

Usage:
  python analysis/scored_set_gate.py --tasks data/v2/tasks.jsonl --baselines results/v2/search_baselines.csv \\
      --slots data/v2/generation_log.jsonl --json results/v2/scored_set_gate.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

import v2_report as V  # noqa: E402
from capacitybench import generate as gen  # noqa: E402

B, SEED = 2000, 0


def scored_set_gate(tasks_path, baselines_path, slots_path) -> dict:
    tasks = {t.task_id: t for t in gen.read_jsonl(tasks_path)}
    sl, clusters, _full = V.v2_cluster_map(slots_path, tasks, tasks_path,  # a dev10 log is at R = 4
                                           replicates=V.slot_replicates(slots_path, tasks_path))
    with open(baselines_path, newline="") as f:
        rows = V.filter_baseline_delta([r for r in csv.DictReader(f) if r["task_id"] in tasks], V._delta_star())
    base = V.baseline_records(rows)
    scores, sources, missing = V.resolve_family(base, V.taskfile_scores(tasks), sorted(tasks), tasks=tasks, cells=sl)
    g = V.gate_report(scores, missing, clusters, sorted(tasks), reps=B, seed=SEED, sources=sources)
    return dict(gamma=g["gamma"], fstar=g["fstar"], vbs=g["vbs"], ci=list(g["ci"]), members=g["rows"],
                missing=missing, f4_applies=bool(g["gamma"] > V.GATE_LIMIT), gate_limit=V.GATE_LIMIT, B=B, seed=SEED,
                n_tasks=len(tasks), n_cells=len({clusters[t] for t in tasks}), lines=g["lines"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="data/v2/tasks.jsonl")
    ap.add_argument("--baselines", default="results/v2/search_baselines.csv")
    ap.add_argument("--slots", default="data/v2/generation_log.jsonl")
    ap.add_argument("--json", default="results/v2/scored_set_gate.json")
    a = ap.parse_args(argv)
    out = scored_set_gate(a.tasks, a.baselines, a.slots)
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("\n".join(out["lines"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
