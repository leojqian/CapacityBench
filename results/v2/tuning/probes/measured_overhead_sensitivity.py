"""Task 5 fix round 1: a sensitivity of the dev8 reading to the non-blocking overhead ruling (16.1 ms, the largest
per-GPU value). A sensitivity, not a re-tune: development seeds only, no tuned parameter changed.

The same dev8 draws (seed 1008; every attempt in dev8/generation_log.jsonl, at its own slot index, attempt and
tightness) are re-drawn with the overhead set to 0, which bounds the bias from the other side (the real per-GPU
overheads are 0-16.05 ms). Traffic, reference and idle multiplier are unchanged by the overhead; only the snapped
target moves.

1. targets: for every attempt, the overhead-0 target; per slot, whether any attempt has a finite target (an upper
   bound on the slots that could fill: acceptance is not re-run);
2. with --oracles: the oracle of each of dev8's 45 accepted draws re-solved at its overhead-0 target (oracle only, no
   acceptance, no reliability_audit or resolve_spread), and the oracle GPU mix, largest share and effective GPUs.
   --oracle-menu M restricts this to the accepted draws whose end-to-end menu target is M ms at both overheads (the
   subset where the overhead is the largest share of the target), to fit the CPU budget.

    python results/v2/tuning/probes/measured_overhead_sensitivity.py --ns dev8 --seed 1008 [--oracles [--oracle-menu 200]]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from capacitybench import generate as gen
from capacitybench import generate_v2 as g2
from capacitybench import oracle
from capacitybench import set_diagnostics as sd

TUNING = Path("results") / "v2" / "tuning"
PROFILES = Path("data") / "v2" / "profiles_measured.json"


def _redraw(args) -> dict:
    seed, row, scenario, profile = args
    st = {**g2.profile_settings(profile), "nonblocking_overhead_ms": 0.0}
    t = g2.sample_task_v2(np.random.default_rng([seed, row["slot_index"], row["attempt"]]), scenario, profile,
                          row["tightness"], task_id=row["task_id"], settings=st, profiles_path=PROFILES)
    return {"task_id": row["task_id"], "slot": row["slot"], "p95_ms_0": t.targets.p95_ms,
            "p95_ms_16": row.get("targets", {}).get("p95_ms"), "task": t.model_dump_json()}


def _solve(task_json: str) -> dict:
    from capacitybench.schema import TaskSpec
    t = TaskSpec.model_validate_json(task_json)
    t0 = time.process_time()
    o = oracle.solve(t)
    return {"task_id": t.task_id, "config": o.config.model_dump() if o else None, "cpu_s": time.process_time() - t0}


def _mix(gpus: list[str]) -> dict:
    n = Counter(gpus)
    share = {g: c / len(gpus) for g, c in sorted(n.items())}
    return {"counts": dict(sorted(n.items())), "largest": max(share.items(), key=lambda kv: kv[1]),
            "effective": sd.gpu_effective_n(share)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--oracles", action="store_true")
    ap.add_argument("--oracle-menu", type=float, default=None)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    assert a.ns.startswith("dev"), "development namespaces only"
    log = [json.loads(ln) for ln in (TUNING / a.ns / "generation_log.jsonl").read_text().splitlines() if ln.strip()]
    rows = [r for r in log if "slot_index" in r and "attempt" in r]
    parts = lambda r: r["slot"].split("-")  # noqa: E731  dev8-<scenario>-<p1>-<p2>-t..-k..
    jobs = [(a.seed, r, parts(r)[1], "-".join(parts(r)[2:4])) for r in rows]
    with ProcessPoolExecutor(a.workers) as ex:
        red = list(ex.map(_redraw, jobs))
    accepted = {t.task_id: t for t in gen.read_jsonl(TUNING / a.ns / "tasks.jsonl")}
    slots = sorted({r["slot"] for r in red})
    finite0 = {s for s in slots if any(math.isfinite(r["p95_ms_0"]) for r in red if r["slot"] == s)}
    filled16 = {r["slot"] for r in rows if r.get("accepted") and r["task_id"] in accepted}  # substitutions included
    out = {
        "overhead_ms": 0.0, "n_attempts": len(red),
        "finite_targets": {"overhead_16.1": sum(r["p95_ms_16"] is not None and math.isfinite(r["p95_ms_16"]) for r in red),
                           "overhead_0": sum(math.isfinite(r["p95_ms_0"]) for r in red)},
        "slots": {"total": len(slots), "filled_at_16.1": len(filled16 & set(slots)),
                  "with_a_finite_target_at_0": len(finite0),
                  "empty_at_16.1_with_a_finite_target_at_0": sorted(finite0 - filled16)},
        "accepted_targets": {r["task_id"]: [r["p95_ms_16"], r["p95_ms_0"]] for r in red if r["task_id"] in accepted},
    }
    if a.oracles:
        acc = [r["task"] for r in red if r["task_id"] in accepted and (
            a.oracle_menu is None or round(r["p95_ms_16"] + 16.1, 1) == a.oracle_menu == r["p95_ms_0"])]
        with ProcessPoolExecutor(min(a.workers, len(acc))) as ex:
            sol = list(ex.map(_solve, acc))
        found = [s for s in sol if s["config"] is not None]
        out["oracles"] = {
            "menu_ms": a.oracle_menu, "n": len(sol), "found": len(found), "cpu_s": round(sum(s["cpu_s"] for s in sol), 1),
            "mix_at_0": _mix([s["config"]["gpu"] for s in found]),
            "mix_at_16.1": _mix([accepted[s["task_id"]].oracle.config.gpu for s in found]),
            "gpu_changed": sum(s["config"]["gpu"] != accepted[s["task_id"]].oracle.config.gpu for s in found),
            "config_changed": sum(s["config"] != accepted[s["task_id"]].oracle.config.model_dump() for s in found),
            "by_task": {s["task_id"]: [accepted[s["task_id"]].oracle.config.gpu, s["config"] and s["config"]["gpu"]]
                        for s in sol},
        }
    path = TUNING / a.ns / "overhead_sensitivity.json"
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("accepted_targets",)}, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
