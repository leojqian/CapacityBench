"""B1.8a addendum 3, $0 method check: does the exact-attribution analysis (send-side envelope, busy pairs by measured
membership) reproduce the registered analysis where both apply?

On every pilot phase the registered FIFO rule kept (data/measured/b18a_pilot.json), the FIFO assignment is taken as the
true membership and the record is rewritten in the exact shape: batch ids in order, each row naming its FIFO batch,
t_send = t_sched (pilot rows have no actual send time). Both analyses then compute paired_log_ratio. The clock check is
reported, not used: where it fires, `two_sided_objective_ms` > 0 shows that no line at all fits the batch's bounds
(so it is not an artifact of the envelope's skew), i.e. the FIFO assignment put a row in a batch that could not have
served it, or the client was late. Reported, whichever way it falls; it changes no rule. Writes
data/v2/b18a_method_check.json.

    PYTHONPATH=. python analysis/b18a_method_check.py
"""
import json
from pathlib import Path

import numpy as np

from modal_profiling import validate as V

ROOT = Path(__file__).resolve().parent.parent
PILOT, OUT = ROOT / "data/measured/b18a_pilot.json", ROOT / "data/v2/b18a_method_check.json"
N_SIM, N_BOOT = 200, 2000  # as registered (PIT_MIN_DRAWS, BOOT_N)


def as_exact(e: dict) -> dict:
    """The pilot record in the exact shape, its membership from the FIFO assignment."""
    rows = sorted(e["requests"], key=lambda x: x[0])
    sizes = [int(b[2]) for b in e["batches"]]
    k_of = np.repeat(np.arange(len(sizes)), sizes)
    return {**{k: v for k, v in e.items() if k not in ("paired", "mechanism", "pit")}, "attribution": V.EXACT,
            "container_ids": ((e.get("where") or {}).get("fixed") or {}).get("container_ids") or [], "reply_mismatch": 0,
            "batches": [[b[0], b[1], int(b[2]), k] for k, b in enumerate(e["batches"])],
            "requests": [[t, lat, int(k), t, i] for i, ((t, lat), k) in enumerate(zip(rows, k_of))]}


def two_sided(x: dict) -> dict:
    """The receive- and send-side bounds of every batch (exact_line's lo and hi) and validate._fifo_fit on them: its
    objective is 0 when one line fits every batch's band."""
    b, r = np.asarray(x["batches"], dtype=float), V._requests(x)
    k = r[:, 2].astype(int)
    hi, lo = np.full(len(b), np.inf), np.full(len(b), -np.inf)
    np.minimum.at(hi, k, (b[k, 0] - r[:, 3]) * 1000)
    np.maximum.at(lo, k, (b[k, 1] - (r[:, 3] + r[:, 1] / 1000)) * 1000)
    f = V._fifo_fit(b[:, 0] - b[0, 0], lo, hi)
    return {"two_sided_objective_ms": f["objective_ms"], "min_band_ms": float(np.min(hi - lo))}


def main() -> dict:
    doc = json.loads(PILOT.read_text())
    out = []
    for gpu, g in doc["gpus"].items():
        for e in g["validation"]:
            if e.get("excluded") or (e.get("paired") or {}).get("excluded", True):
                continue
            old = V.paired_log_ratio(e, n_sim=N_SIM, n_boot=N_BOOT)
            x = as_exact(e)
            line = V.clock_line(x)
            new = V.paired_log_ratio(x, n_sim=N_SIM, n_boot=N_BOOT, fifo={**line, "excluded": False})
            arr = V.run_trace(e)[0]
            busy_old = V._busy(arr, e["batches"], V.clock_line(e, arr))[2]
            busy_new = V._busy(arr, x["batches"], line)[2]
            out.append({"gpu": gpu, "container_index": e["container_index"], "load": e["load"],
                        "ratio_registered": old["ratio"], "ratio_exact": new["ratio"],
                        "log_ratio_diff": new["log_ratio"] - old["log_ratio"],
                        "host_gap_ms": [old["host_gap_ms"], new["host_gap_ms"]],
                        "n_busy_gaps": [old["n_busy_gaps"], new["n_busy_gaps"]],
                        "busy_pairs_disagree": float(np.mean(busy_old != busy_new)),
                        "clock_check_on_t_sched": {"excluded": line["excluded"], "n_violating": line["n_violating"],
                                                   "max_violation_ms": line["max_violation_ms"], **two_sided(x)},
                        "envelope_minus_fifo_offset_ms": line["theta0_ms"] - V.clock_line(e, arr)["theta0_ms"]})
    d = [r["log_ratio_diff"] for r in out]
    res = {"phases": out, "max_abs_log_ratio_diff": float(np.max(np.abs(d))), "mean_log_ratio_diff": float(np.mean(d)),
           "note": "pilot phases the registered FIFO rule kept; membership from the FIFO assignment; t_send = t_sched"}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    return res


if __name__ == "__main__":
    r = main()
    for p in r["phases"]:
        print(p["gpu"], p["container_index"], p["load"], f"{p['ratio_registered']:.4f} -> {p['ratio_exact']:.4f}",
              f"gap {p['host_gap_ms'][0]:.1f}/{p['host_gap_ms'][1]:.1f}", f"busy disagree {p['busy_pairs_disagree']:.4f}",
              f"offset diff {p['envelope_minus_fifo_offset_ms']:.2f} ms", p["clock_check_on_t_sched"])
    print("max |d log r|", r["max_abs_log_ratio_diff"])
