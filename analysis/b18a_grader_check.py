"""B1.8a report-only grader check ($0): does the B1.8a mechanism result hold under the grader's own batching rule?

B1.8a judged validate.simulate, whose batch, when its oldest request arrived while the container was busy, starts the
moment the container frees. The grader (capacitybench/sim.py) instead opens that batch when the container frees and
waits up to wait_ms more unless it is already full (validate.simulate(rearm=True) reproduces it exactly on one
container: tests/test_b18a_grader_check.py). This script recomputes every usable B1.8a phase's paired log ratio with
rearm=True, everything else as registered (clock line, seed base, in-run table and gap, jitter, bootstrap), and judges
the conditions by the registered rule (condition_verdicts). It also recomputes rearm=False and checks it reproduces the
stored value. Report-only: it changes no B1.8a verdict. Writes data/v2/b18a_grader_check.json.

    PYTHONPATH=. python analysis/b18a_grader_check.py
"""
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from modal_profiling import specs as S
from modal_profiling import validate as V

ROOT = Path(__file__).resolve().parent.parent
MEASURED, OUT = ROOT / "data/measured/bge-reranker-v2-m3.json", ROOT / "data/v2/b18a_grader_check.json"


def _phase(e: dict) -> tuple[dict, dict]:
    fifo, base = V.clock_line(e), V.pit_seed_base(e)
    return (V.paired_log_ratio(e, fifo=fifo, seed_base=base),
            V.paired_log_ratio(e, fifo=fifo, seed_base=base, rearm=True))


def main() -> dict:
    doc = json.loads(MEASURED.read_text())
    todo = [(gpu, j, e) for gpu, g in doc["gpus"].items() for j, e in enumerate(g.get("validation", []))
            if e.get("protocol") == S.B18A_PROTOCOL and not (e.get("paired") or {}).get("excluded", True)]
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        res = list(ex.map(_phase, [e for _, _, e in todo]))
    grader = copy.deepcopy(doc)
    phases = []
    for (gpu, j, e), (reg, rearm) in zip(todo, res):
        grader["gpus"][gpu]["validation"][j]["paired"] = rearm
        phases.append({"gpu": gpu, "container_index": e["container_index"], "load": e["load"],
                       "stored_log_ratio": e["paired"]["log_ratio"], "recomputed_log_ratio": reg["log_ratio"],
                       "grader_log_ratio": rearm["log_ratio"], "shift": rearm["log_ratio"] - reg["log_ratio"]})
    repro = max(abs(p["stored_log_ratio"] - p["recomputed_log_ratio"]) for p in phases)
    out = {"note": "report-only; rearm=True is the grader's batching rule (capacitybench/sim.py), all else as registered",
           "n_phases": len(phases), "max_abs_reproduction_error": repro,
           "registered": V.condition_verdicts(doc), "grader_rule": V.condition_verdicts(grader), "phases": phases}
    OUT.write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


if __name__ == "__main__":
    r = main()
    print("phases", r["n_phases"], "max |stored - recomputed|", r["max_abs_reproduction_error"])
    for c in sorted(r["registered"]):
        a, b = r["registered"][c], r["grader_rule"][c]
        print(f"{c:22s} registered {a.get('state')} {a.get('mean_log_ratio', float('nan')):+.4f}"
              f"  grader {b.get('state')} {b.get('mean_log_ratio', float('nan')):+.4f} {b.get('interval')}")
