"""Task 5 dev-arm reading (plan 2026-12-24, Step 4): a reading, not a re-tune. Development seeds only.

After `python -m capacitybench.tune_v2 --round 7 --subsecond default` has drawn `dev7` (sub-second layer on, the
decided mode), this script:

1. re-draws the 32 steady slots of the same namespace and rng seed under each other arm (`tick`, `gamma`, and `off` =
   PARAMS, the current generator with its rate-modulated steady). Slot rngs depend only on (seed, slot index,
   attempt), so every arm has the same task IDs, seeds and top rates; only the steady traffic differs;
2. reports the oracle's wait_ms = 20 share on the steady tasks of each arm (all steady, and those at 10-100 req/s);
3. runs `set_diagnostics.reliability_audit` and `resolve_spread` on 6 sub-second tasks of dev7 (the first 2 per rate
   band in slot order with an oracle), on stability seeds.

    python results/v2/tuning/probes/subsecond_reading.py --ns dev7 --seed 1007 --workers 14
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from capacitybench import generate as gen
from capacitybench import generate_v2 as g2
from capacitybench import set_diagnostics as sd
from capacitybench import tune_v2 as tune

TUNING = Path("results") / "v2" / "tuning"
ARMS = ("tick", "gamma", "off")


def _arm_tasks(ns: str, seed: int, arm: str, workers: int) -> list:
    out = TUNING / ns / "arms" / arm
    out.mkdir(parents=True, exist_ok=True)
    slots = [s for s in g2.main_slots_v2b(namespace=ns) if s.scenario == "steady"]
    gen.generate(slots, [], seed=seed, out=out / "tasks.jsonl", workers=workers, log_path=out / "generation_log.jsonl",
                 sampler=tune.sampler_for(None if arm == "off" else arm))
    return gen.read_jsonl(out / "tasks.jsonl")


def _wait20(tasks: list) -> dict:
    def share(ts):
        o = [t.oracle.config for t in ts if t.oracle is not None]
        return {"n": len(o), "wait20": sum(c.wait_ms == 20 for c in o),
                "share": round(sum(c.wait_ms == 20 for c in o) / len(o), 3) if o else None,
                "wait_hist": {w: sum(c.wait_ms == w for c in o) for w in (0, 20, 50, 100)}}
    steady = [t for t in tasks if t.scenario == "steady"]
    mid = [t for t in steady if 10 <= gen.traffic_rates(t.traffic)[1] <= 100]
    return {"steady": share(steady), "steady_10_100": share(mid)}


def _diag(task) -> dict:
    return {"task_id": task.task_id, "base_rps": task.traffic.base_rps, "oracle": task.oracle.config.model_dump(),
            "audit": sd.reliability_audit(task), "resolve": sd.resolve_spread(task)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    assert a.ns.startswith("dev") and a.ns != tune.SCORED_NAMESPACE, "development namespaces only"
    base = gen.read_jsonl(TUNING / a.ns / "tasks.jsonl")
    arms = {"default": [t for t in base if t.scenario == "steady"]}
    for arm in ARMS:
        arms[arm] = _arm_tasks(a.ns, a.seed, arm, a.workers)
    reading = {"wait20": {arm: _wait20(ts) for arm, ts in arms.items()}}
    picks = []
    for band in ("10-25", "25-50", "50-100"):
        picks += [t for t in base if t.traffic.subsecond is not None and t.oracle is not None
                  and g2.subsecond_band(t.traffic.base_rps) == band][:2]
    with ProcessPoolExecutor(min(a.workers, len(picks))) as ex:
        reading["diagnostics"] = list(ex.map(_diag, picks))
    path = TUNING / a.ns / "arms" / "reading.json"
    path.write_text(json.dumps(reading, indent=1, sort_keys=True) + "\n")
    print(json.dumps(reading["wait20"], indent=1, sort_keys=True))
    for d in reading["diagnostics"]:
        au, rs = d["audit"], d["resolve"]
        o = au["configs"][0]
        print(f"{d['task_id']:<40} rps={d['base_rps']:<6} oracle p_hat={o['p_hat']:.2f} "
              f"ci={o['ci95'][0]:.2f}-{o['ci95'][1]:.2f} P4of5={o['p_4of5']:.3f} near={len(au['configs'])} "
              f"ceiling={au['ceiling']:.3f} | resolves changed={rs['changed_frac']:.2f} "
              f"score mean={rs['score_mean']:.3f} min={rs['score_min']:.3f}")


if __name__ == "__main__":
    main()
