"""Task 5 measured-profile reading (plan 2026-12-25, Step 2): a reading, not a re-tune. Development seeds only.

After `python -m capacitybench.tune_v2 --round 8 --profiles data/v2/profiles_measured.json
--profile-set rerank-std,rerank-deep` has drawn `dev8` (profile set by controller ruling P8, sub-second off), this
script writes `dev8/reading.json` with:

1. the realism report of dev8 (`capacitybench.realism`, dev traces only), and the same for the reference round
   (`--compare`, default dev7) so the label counts can be compared;
2. counts: tasks per (profile, scenario), substitutions, oracle GPU shares;
3. `set_diagnostics.reliability_audit` and `resolve_spread` on 6 tasks: the first task with an oracle per
   (profile, scenario), in slot order, on stability seeds.

    python results/v2/tuning/probes/measured_profiles_reading.py --ns dev8 --workers 14
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from capacitybench import generate as gen
from capacitybench import realism
from capacitybench import set_diagnostics as sd
from capacitybench import tune_v2 as tune

TUNING = Path("results") / "v2" / "tuning"


def _diag(task) -> dict:
    return {"task_id": task.task_id, "peak_rps": gen.traffic_rates(task.traffic)[1],
            "p95_target_ms": task.targets.p95_ms, "oracle": task.oracle.config.model_dump(),
            "audit": sd.reliability_audit(task), "resolve": sd.resolve_spread(task)}


def _realism(tasks: list) -> dict:
    rep = realism.report(tasks)
    return {"label_counts": rep["label_counts"], "layer5_counts": rep["layer5_counts"], "classes": rep["classes"],
            "cell_failures": rep["cell_failures"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", required=True)
    ap.add_argument("--compare", default="dev7")
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    assert a.ns.startswith("dev") and a.ns != tune.SCORED_NAMESPACE, "development namespaces only"
    tasks = gen.read_jsonl(TUNING / a.ns / "tasks.jsonl")
    with_o = [t for t in tasks if t.oracle is not None]
    reading = {
        "n_tasks": len(tasks), "n_with_oracle": len(with_o),
        "substitutions": sum(t.substituted_from is not None for t in tasks),
        "cells": {f"{p} {s}": n for (p, s), n in sorted(Counter((t.profile, t.scenario) for t in tasks).items())},
        "oracle_gpu": dict(sorted(Counter(t.oracle.config.gpu for t in with_o).items())),
        "oracle_gpu_by_profile": {p: dict(sorted(Counter(t.oracle.config.gpu for t in with_o if t.profile == p).items()))
                                  for p in sorted({t.profile for t in tasks})},
        "realism": _realism(tasks),
        "realism_compare": {a.compare: _realism(gen.read_jsonl(TUNING / a.compare / "tasks.jsonl"))},
    }
    picks, seen = [], set()
    for t in with_o:  # tasks.jsonl is in slot order
        if (t.profile, t.scenario) not in seen:
            seen.add((t.profile, t.scenario))
            picks.append(t)
    with ProcessPoolExecutor(min(a.workers, len(picks))) as ex:
        reading["diagnostics"] = list(ex.map(_diag, picks))
    path = TUNING / a.ns / "reading.json"
    path.write_text(json.dumps(reading, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in reading.items() if k != "diagnostics"}, indent=1, sort_keys=True))
    for d in reading["diagnostics"]:
        au, rs = d["audit"], d["resolve"]
        o = au["configs"][0]
        print(f"{d['task_id']:<44} peak={d['peak_rps']:<7} target={d['p95_target_ms']:<7} oracle={d['oracle']['gpu']} "
              f"p_hat={o['p_hat']:.2f} ci={o['ci95'][0]:.2f}-{o['ci95'][1]:.2f} P4of5={o['p_4of5']:.3f} "
              f"near={len(au['configs'])} ceiling={au['ceiling']:.3f} | changed={rs['changed_frac']:.2f} "
              f"score mean={rs['score_mean']:.3f} min={rs['score_min']:.3f}")


if __name__ == "__main__":
    main()
