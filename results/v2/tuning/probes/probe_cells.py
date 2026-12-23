"""Pre-round probe (plan Task 6; controller lever c): one attempt per (scenario, profile, tightness) cell in a
throwaway development namespace `devx<K>` (seeds disjoint from v2b and from every dev<N> round), run
through generate's real per-attempt path (sample with the v2 sampler, then accept). Prints the oracle and
the timings per attempt and writes them as JSONL. A probe never feeds a round or the scored draw; it only
checks a mechanism and the compute cost before a full round.

    python results/v2/tuning/probes/probe_cells.py --ns devx1 --seed 901 --tightness 0.8 1.0 --out PATH
"""
from __future__ import annotations

import argparse
import functools
import json
from concurrent.futures import ProcessPoolExecutor

from capacitybench import generate as gen
from capacitybench import generate_v2 as g2


def _job(args):
    slot, seed, arm = args
    kw = {"A": {}, "B": {"warm_start": True}, "C": {"warm_start": True, "gap_bands": True}}[arm]
    sampler = functools.partial(g2.sample_task_v2, params=g2.V2Params(**kw)) if kw else g2.sample_task_v2
    rec = gen._run_attempt({"slot": slot, "attempt": 0, "seed": seed, "sampler": sampler})
    t = rec.pop("task", None)
    if t is not None:
        tr = t.traffic
        rec["traffic"] = tr.model_dump()
        rec["oracle"] = t.oracle.config.model_dump()
        rec["task_json"] = t.model_dump_json()
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tightness", type=float, nargs="+", default=[1.0])
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks-out", default=None, help="also write the accepted tasks as TaskSpec JSONL")
    ap.add_argument("--scenarios", nargs="+", default=list(g2.SCENARIOS))
    ap.add_argument("--arm", choices="ABC", default="A",
                    help="A: PARAMS; B: + warm start and warm reference; C: B + gap bands and sized bursts")
    a = ap.parse_args()
    assert a.ns.startswith("devx"), "probes use devx<K> namespaces only"
    cells = [(sc, pr, t) for t in a.tightness for sc in a.scenarios for pr in g2.PROFILES_V2]
    slots = [gen.Slot(900 + j, sc, pr, t, replicate=0, namespace=a.ns) for j, (sc, pr, t) in enumerate(cells)]
    tasks = []
    with ProcessPoolExecutor(a.workers) as ex, open(a.out, "w") as f:
        for rec in ex.map(_job, [(s, a.seed, a.arm) for s in slots]):
            tj = rec.pop("task_json", None)
            if tj is not None:
                tasks.append(tj)
            f.write(json.dumps(rec, default=str) + "\n")
            o = rec.get("oracle")
            oc = tuple(o.values()) if o else None
            print(f"{rec['task_id']:<44} {'ACCEPT' if rec['accepted'] else 'reject@' + str(rec['step']):<18} "
                  f"frac={rec.get('grid_pass_frac')} p95={rec.get('targets', {}).get('p95_ms')} oracle={oc} "
                  f"timing={rec.get('timing_s')} wall={rec['wall_s']}", flush=True)
    if a.tasks_out:
        with open(a.tasks_out, "w") as f:
            f.writelines(tj + "\n" for tj in tasks)


if __name__ == "__main__":
    main()
