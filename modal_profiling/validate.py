"""Tier-1 validation helpers: simulate one fixed container behind a batching queue and compare p95.

This is a self-contained check of the measured table plus the overhead split, not the grader's simulator.
Pure Python + numpy; no Modal import.
"""
from __future__ import annotations

import bisect

import numpy as np

try:
    from modal_profiling import specs as S
except ImportError:  # inside the Modal container the module sits next to specs.py
    import specs as S


def poisson_arrivals(rate_rps: float, duration_s: float, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    t, out = 0.0, []
    while True:
        t += rng.exponential(1 / rate_rps)
        if t >= duration_s:
            return out
        out.append(t)


def interp(table_ms: dict[int, float], b: int) -> float:
    ks = sorted(table_ms)
    return float(np.interp(b, ks, [table_ms[k] for k in ks]))


def simulate(arrivals_s: list[float], table_ms: dict[int, float], max_batch: int, wait_ms: float,
             nonblocking_ms: float = 0.0) -> list[float]:
    """One container, FIFO batches: start when max_batch are queued or wait_ms after the oldest arrival.

    table_ms already holds the blocking overhead; the non-blocking part is added to every request's latency.
    Returns per-request latency in ms.
    """
    lat, i, free_at, n = [], 0, 0.0, len(arrivals_s)
    while i < n:
        t_full = arrivals_s[i + max_batch - 1] if i + max_batch - 1 < n else float("inf")
        start = max(free_at, min(t_full, arrivals_s[i] + wait_ms / 1000))
        j = max(i + 1, min(bisect.bisect_right(arrivals_s, start, lo=i), i + max_batch))
        end = start + interp(table_ms, j - i) / 1000
        lat += [(end - arrivals_s[k]) * 1000 + nonblocking_ms for k in range(i, j)]
        free_at, i = end, j
    return lat


def p95(lat: list[float]) -> float:
    return float(np.percentile(lat, 95, method="inverted_cdf"))


def compare(sim_p95_ms: float, measured_p95_ms: float, tol: float = S.VALIDATION_TOL) -> dict:
    rel = sim_p95_ms / measured_p95_ms - 1
    return {"sim_p95_ms": sim_p95_ms, "measured_p95_ms": measured_p95_ms, "rel_error": rel, "ok": abs(rel) <= tol}


def gap_stats(batches: list[dict], full_n: int) -> dict:
    """Idle gap between consecutive full batches of one container (inside-container timestamps, seconds in, ms out)."""
    bs = sorted(batches, key=lambda b: b["start"])
    full = [b for b in bs if b["n"] == full_n]
    gaps = sorted((b2["start"] - b1["end"]) * 1000 for b1, b2 in zip(bs, bs[1:]) if b1["n"] == full_n and b2["n"] == full_n)
    n = len(gaps)
    q = (lambda p: gaps[min(n - 1, int(round(p * (n - 1))))]) if n else (lambda p: None)
    return {"n_batches": len(bs), "full_frac": len(full) / len(bs) if bs else 0.0, "n_gaps": n,
            "median_gap_ms": q(0.5), "iqr_ms": (q(0.75) - q(0.25)) if n else None, "p90_gap_ms": q(0.9)}


def host_table(cal_ms: dict, blocking_ms: float) -> dict[int, float]:
    """The validation host's own table: its timed handler per key plus the blocking overhead."""
    return {int(b): float(v) + blocking_ms for b, v in cal_ms.items()}


def capacity_rps(table_ms: dict[int, float], max_batch: int) -> float:
    return max_batch / (interp(table_ms, max_batch) / 1000)
