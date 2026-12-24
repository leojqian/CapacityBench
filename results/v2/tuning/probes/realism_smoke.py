"""Realism smoke draw: sample one task per (scenario, profile, tightness) cell with the v2 sampler in a throwaway
development namespace (`devr<K>`; `devs<K>`, the stress stratum, with --stress), without acceptance or an oracle, and write them as TaskSpec JSONL for
`python -m capacitybench.realism`. Only traffic and dev-trace targets are drawn; no oracle, validation or held-out
seed is used. Not a tuning round and not a scored draw.

    python results/v2/tuning/probes/realism_smoke.py --ns devr1 --seed 903 --replicates 2 --out PATH [--stress]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from capacitybench import generate as gen
from capacitybench import generate_v2 as g2


def _one(args):
    ns, seed, idx, sc, pr, t, k, stress = args
    tid = gen.make_task_id(sc, pr, t, 0, replicate=k, namespace=ns)
    params = g2.STRESS if stress else g2.PARAMS
    task = g2.sample_task_v2(np.random.default_rng([seed, idx, 0]), sc, pr, t, task_id=tid, params=params)
    return task.model_dump_json()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--replicates", type=int, default=1)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--stress", action="store_true", help="draw with g2.STRESS (round 6 arm B) instead of PARAMS")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert a.ns.startswith("devs" if a.stress else "devr"), "realism smoke: devr<K> namespaces (devs<K> with --stress)"
    jobs = [(a.ns, a.seed, 950 + k * len(g2.cells()) + j, sc, pr, t, k, a.stress)
            for k in range(a.replicates) for j, (sc, pr, t) in enumerate(g2.cells())]
    with ProcessPoolExecutor(a.workers) as ex, open(a.out, "w") as f:
        for line in ex.map(_one, jobs):
            f.write(line + "\n")


if __name__ == "__main__":
    main()
