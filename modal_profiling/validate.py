"""Tier-1 validation helpers: simulate one fixed container behind a batching queue and compare p95.

This is a self-contained check of the measured table plus the overhead split, not the grader's simulator.
Pure Python + numpy; no Modal import.
"""
from __future__ import annotations

import bisect
import math
import re
from functools import lru_cache
from typing import Literal

import numpy as np

try:
    from modal_profiling import specs as S
except ImportError:  # inside the Modal container the module sits next to specs.py
    import specs as S


_ARRIVAL_CHUNK = None  # draws per chunk; None: the expected count plus 6 SD (tests force small chunks)


def _arrivals(rate_rps: float, duration_s: float, seed: int) -> np.ndarray:
    """Poisson arrival times (s) as an array: the same values as one exponential draw at a time, t += draw, stopping
    at the first t >= duration_s (the generator fills a chunk with consecutive draws; np.cumsum adds sequentially)."""
    rng = np.random.default_rng(seed)
    mu = rate_rps * duration_s
    chunk = _ARRIVAL_CHUNK or int(mu + 6 * math.sqrt(mu)) + 16
    parts, last = [], 0.0
    while True:
        t = np.cumsum(np.concatenate([[last], rng.exponential(1 / rate_rps, chunk)]))[1:]
        k = int(np.searchsorted(t, duration_s, side="left"))
        parts.append(t[:k])
        if k < len(t):
            return np.concatenate(parts)
        last = float(t[-1])


def poisson_arrivals(rate_rps: float, duration_s: float, seed: int) -> list[float]:
    return _arrivals(rate_rps, duration_s, seed).tolist()


def interp(table_ms: dict[int, float], b: int) -> float:
    ks = sorted(table_ms)
    return float(np.interp(b, ks, [table_ms[k] for k in ks]))


def _eff_wait(wait_ms: float, rearm: bool, rearm_ms: float | None) -> float:
    """The batch-close wait in seconds: wait_ms, plus rearm_ms when wait_ms > 0 and rearm_ms is set."""
    if rearm_ms is not None and not rearm:
        raise ValueError("rearm_ms needs rearm=True")
    return (wait_ms + rearm_ms if rearm_ms is not None and wait_ms > 0 else wait_ms) / 1000


def simulate(arrivals_s: list[float], table_ms: dict[int, float], max_batch: int, wait_ms: float,
             nonblocking_ms: float = 0.0, jitter_ms=None, rearm: bool = False,
             rearm_ms: float | None = None) -> list[float]:
    """One container, FIFO batches: start when max_batch are queued or wait_ms after the oldest arrival.

    table_ms already holds the blocking overhead; the non-blocking part is added to every request's latency.
    jitter_ms (optional): one extra service time per batch, in batch order (B1.8 PIT draws).
    rearm=True: the grader's rule (capacitybench/sim.py) for a batch whose oldest request arrived while the container
    was busy: it opens when the container frees, starts at once if max_batch are queued, and otherwise waits wait_ms
    from that moment (or until full). rearm=False (B1.8a as registered): such a batch starts when the container frees.
    rearm_ms (needs rearm=True): the measured re-arm delay R; a non-full batch closes at open + wait_ms + R (only when
    wait_ms > 0), on the idle path and the re-armed busy path alike.
    Returns per-request latency in ms.
    """
    w = _eff_wait(wait_ms, rearm, rearm_ms)
    lat, i, free_at, n, nb = [], 0, 0.0, len(arrivals_s), 0
    while i < n:
        t_full = arrivals_s[i + max_batch - 1] if i + max_batch - 1 < n else float("inf")
        if rearm and free_at > arrivals_s[i]:
            start = free_at if t_full <= free_at else min(t_full, free_at + w)
        else:
            start = max(free_at, min(t_full, arrivals_s[i] + w))
        j = max(i + 1, min(bisect.bisect_right(arrivals_s, start, lo=i), i + max_batch))
        end = start + (interp(table_ms, j - i) + (jitter_ms[nb] if jitter_ms is not None else 0.0)) / 1000
        nb += 1
        lat += [(end - arrivals_s[r]) * 1000 + nonblocking_ms for r in range(i, j)]
        free_at, i = end, j
    return lat


def simulate_many(arrivals, table_ms, max_batch: int, wait_ms: float, nonblocking_ms: float = 0.0,
                  jitter_ms=None, rearm: bool = False, rearm_ms: float | None = None) -> list[np.ndarray]:
    """simulate() on several arrival traces at once, stepping all of them one batch at a time: the same floating-point
    operations in the same order, so each result equals simulate()'s exactly (B1.8a PIT draws). table_ms: one table
    for every trace, or a list with one table per trace. jitter_ms: one array per trace, one value per batch in batch
    order (at least as many as that trace has batches). A trace that has run out keeps stepping on its +inf padding;
    those steps are never read. rearm and rearm_ms as in simulate()."""
    w = _eff_wait(wait_ms, rearm, rearm_ms)
    R = len(arrivals)
    n = np.array([len(a) for a in arrivals], dtype=np.int64)
    N = int(n.max()) if R else 0
    A = np.full((R, N + max_batch), np.inf)
    J = np.zeros((R, N + 1))
    for r, a in enumerate(arrivals):
        A[r, :n[r]] = a
        if jitter_ms is not None:
            m = min(len(jitter_ms[r]), N + 1)
            J[r, :m] = np.asarray(jitter_ms[r], dtype=float)[:m]
    tables = table_ms if isinstance(table_ms, (list, tuple)) else [table_ms] * R
    tab = np.array([[0.0] + [interp(t, b) for b in range(1, max_batch + 1)] for t in tables]).reshape(R, max_batch + 1)
    ends, sizes = np.empty((R, N)), np.empty((R, N), dtype=np.int64)
    i, free, lane, step = np.zeros(R, dtype=np.int64), np.zeros(R), np.arange(max_batch), 0
    flat, row0 = A.ravel(), np.arange(R, dtype=np.int64)[:, None] * (N + max_batch) + lane
    row1 = np.arange(R)
    while step < N and np.any(i < n):
        win = flat.take(row0 + i[:, None])
        start = np.maximum(free, np.minimum(win[:, -1], win[:, 0] + w))
        if rearm:
            start = np.where(free > win[:, 0], np.where(win[:, -1] <= free, free, np.minimum(win[:, -1], free + w)), start)
        size = np.maximum(1, (win <= start[:, None]).sum(axis=1))
        free = start + (tab[row1, size] + (J[:, step] if jitter_ms is not None else 0.0)) / 1000
        ends[:, step], sizes[:, step] = free, size
        i, step = np.minimum(i + size, N), step + 1
    out = []
    for r in range(R):
        nb = int(np.searchsorted(np.cumsum(sizes[r, :step]), n[r])) + 1 if n[r] else 0
        out.append((np.repeat(ends[r, :nb], sizes[r, :nb]) - A[r, :n[r]]) * 1000 + nonblocking_ms)
    return out


def p95(lat, axis=None):
    """Nearest-rank p95 (AGENTS.md rule 3). With axis, one value per row (an array)."""
    if axis is None:
        return float(np.percentile(lat, 95, method="inverted_cdf"))
    return np.percentile(lat, 95, axis=axis, method="inverted_cdf")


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


# ---------------------------------------------------------------------------------------------- B1.8 validation rules
# Prereg B1.8 replaces the point check: a TOST mechanism check per host and load, conditional on that host's measured
# in-run gap, plus one PIT value per condition pooled under a single Kolmogorov-Smirnov rule.
TOST_MARGIN, TOST_ALPHA, BOOT_BLOCK_S, BOOT_N, BOOT_SEED = 0.10, 0.05, 10.0, 2000, 0
PIT_MIN_DRAWS, PIT_ALPHA = 200, 0.05
GAP_BOUNDS_MS, GAP_EXPECTED_OUTSIDE = (111.0, 159.0), 0.20
# The nine us-west containers behind the pre-registered gap model (B1.4): four CPU probe cells at the 40 KB payload,
# the T4/A10/L4/A100 O3 runs and the region-experiment T4 validation host. Any other us-west gap is out of sample.
PREREG_GAP_CONTAINERS = frozenset({
    "ta-01MAK4PTK7CEKBEGVHDHA5YNRR", "ta-01MAK4V9C73RFEG705NYHSKSWR", "ta-01MAKDN9T0CCSE1XZ9AVXA0EKR",
    "ta-01MAKDSX8XW89KMQ8X1YCE97AR", "ta-01MAKGQVGK992ZWXH0R2AD1BNR", "ta-01MAMK4SKY16JM71EVKB9MH14R",
    "ta-01MAM2NWSW7AS8SVS720BKC74R", "ta-01MAJX2VZPBZ0JPMDG90APAVNR", "ta-01MAKF6ANH8567934DH0C2893R"})


def _fifo(arrivals_s, batches, line: dict | None = None):
    """Assign the scheduled arrivals to the container's batches in FIFO order; returns (batches, sizes, first index, clock offset).

    The offset maps client schedule time to container clock: the tightest bound min_k(start_k - last member's arrival).
    With `line` (a B1.8a record's fifo_consistency result) it is instead the fitted line theta0 + delta t, one value
    per batch (s), so a skewed container clock does not bias what is read off the offset (busy pairs, the warm-up cut).
    """
    b = np.asarray(batches, dtype=float)
    sizes = b[:, 2].astype(int)
    if line is not None and line.get("exact"):  # addendum 3: membership is measured (exact_line); no FIFO assignment
        off = (line["theta0_ms"] + line["delta_ppm"] * _PPM_S_TO_MS * (b[:, 0] - b[0, 0])) / 1000
        return b, sizes, None, off
    if sizes.sum() != len(arrivals_s):
        raise ValueError(f"batch sizes cover {sizes.sum()} requests, the run sent {len(arrivals_s)}")
    arr = np.asarray(arrivals_s, dtype=float)
    first = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    if line is None:
        off = float(np.min(b[:, 0] - arr[first + sizes - 1]))
    else:
        off = (line["theta0_ms"] + line["delta_ppm"] * _PPM_S_TO_MS * (b[:, 0] - b[0, 0])) / 1000
    return b, sizes, first, off


def _busy(arrivals_s, batches, line: dict | None = None):
    """Pairs (k, k+1) where batch k+1's first request was already queued when batch k's handler ended. Exact records
    (addendum 3): its earliest cited send, mapped by the send-side envelope, and only for consecutive batch ids."""
    b, sizes, first, off = _fifo(arrivals_s, batches, line)
    if first is None:
        busy = (line["_first_send_s"][1:] + off[1:] < b[:-1, 1]) & line["_consecutive"]
        return b, sizes, busy
    arr = np.asarray(arrivals_s, dtype=float)
    busy = arr[first[1:]] + np.broadcast_to(off, len(b))[1:] < b[:-1, 1]
    return b, sizes, busy


def busy_gaps_ms(arrivals_s, batches, line: dict | None = None) -> np.ndarray:
    """The host's in-run blocking gaps: idle time between back-to-back batches (no wait for arrivals), in ms."""
    b, _, busy = _busy(arrivals_s, batches, line)
    return ((b[1:, 0] - b[:-1, 1]) * 1000)[busy]


def _requests(entry: dict) -> np.ndarray:
    """The stored per-request [t_sched_s, latency_ms] rows, sorted by arrival once (run_trace and measured_requests
    agree); their count must be the record's n."""
    r = np.asarray(sorted(entry["requests"], key=lambda x: x[0]), dtype=float)
    if "n" in entry and len(r) != entry["n"]:
        raise ValueError(f"the record stores {len(r)} requests; it sent {entry['n']}")
    return r


def measured_requests(entry: dict, arrivals_s, line: dict | None = None) -> tuple[np.ndarray, np.ndarray, str]:
    """(scheduled arrival s, client latency ms, source) for every request of one validation run.

    Runs from this commit on store `requests` [[t_sched_s, latency_ms], ...]. Older runs kept only the batch records:
    their per-request latency is rebuilt by FIFO assignment (container side: handler end - arrival), shifted by one
    constant so its nearest-rank p95 equals the recorded client p95 (the return path is not in the batch records).
    """
    if entry.get("requests"):
        r = _requests(entry)
        return r[:, 0], r[:, 1], "requests"
    b, sizes, first, off = _fifo(arrivals_s, entry["batches"], line)
    arr = np.asarray(arrivals_s, dtype=float)
    lat = (np.repeat(b[:, 1], sizes) - arr - np.repeat(np.broadcast_to(off, len(b)), sizes)) * 1000
    return arr, lat + (entry["measured_p95_ms"] - p95(lat)), "batch_reconstruction"


def block_bootstrap_p95(t_s, lat_ms, block_s: float = BOOT_BLOCK_S, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> np.ndarray:
    """Non-overlapping blocks of block_s seconds of arrival time, drawn with replacement; nearest-rank p95 per replicate."""
    t, lat = np.asarray(t_s, dtype=float), np.asarray(lat_ms, dtype=float)
    idx = np.floor((t - t.min()) / block_s).astype(int)
    blocks = [lat[idx == k] for k in np.unique(idx)]
    rng = np.random.default_rng(seed)
    return np.array([p95(np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]))
                     for _ in range(n_boot)])


def tost(sim_p95_ms: float, boot_p95_ms, margin: float = TOST_MARGIN, alpha: float = TOST_ALPHA) -> dict:
    """Two one-sided tests of |sim / measured - 1| < margin, measurement variance from the bootstrap replicates."""
    rel = sim_p95_ms / np.asarray(boot_p95_ms, dtype=float) - 1
    p_lo, p_hi = float(np.mean(rel <= -margin)), float(np.mean(rel >= margin))
    return {"p_lower": p_lo, "p_upper": p_hi, "margin": margin, "alpha": alpha, "ok_tost": bool(max(p_lo, p_hi) < alpha)}


WARMUP_S, INRUN_MIN_BATCHES = 60.0, 5
# Records written before `duration_s` was stored all ran S.VALIDATION_S = 120 s; their own `n` confirms it (run_trace).
LEGACY_VALIDATION_S, MIN_WINDOW_S, FIFO_TOL_MS = 120.0, 60.0, 2.0


def run_trace(entry: dict) -> tuple[list[float], float, str]:
    """The run's own arrival trace (scheduled s, sorted), its length (s) and its source: the stored `requests`, else the
    seeded Poisson schedule rebuilt from the record's own rate, seed and duration ("reconstructed"). Never the current
    S.VALIDATION_S: a record without `duration_s` is a 120 s run, and its `n` must match the rebuilt trace."""
    dur = float(entry.get("duration_s", LEGACY_VALIDATION_S))
    if entry.get("requests"):
        return _requests(entry)[:, 0].tolist(), dur, "requests"
    arr = poisson_arrivals(entry["rate_rps"], dur, entry["seed"])
    if "n" in entry and len(arr) != entry["n"]:
        raise ValueError(f"a {dur:g} s trace at {entry['rate_rps']:.3f} req/s, seed {entry['seed']} has {len(arr)} "
                         f"requests; the record sent {entry['n']}")
    return arr, dur, "reconstructed"


def _check_window(duration_s: float, warmup_s: float) -> None:
    if duration_s - warmup_s < MIN_WINDOW_S:
        raise ValueError(f"run of {duration_s:g} s leaves {duration_s - warmup_s:g} s after the {warmup_s:g} s warm-up; "
                         f"at least {MIN_WINDOW_S:g} s are needed")


def fifo_slack_ms(arrivals_s, batches, max_batch: int = S.VALIDATION_BATCH) -> float:
    """Feasibility of the FIFO assignment, ms: the clock offset's upper bound (every member had arrived when its batch
    started) minus its lower bound (a batch that was not full started before the next request arrived). Negative means
    infeasible by that much; the existing runs sit at -0.5 to -1.7 ms (batch formation precedes the handler start)."""
    b, sizes, first, off = _fifo(arrivals_s, batches)
    arr = np.asarray(arrivals_s, dtype=float)
    nf = np.flatnonzero(sizes[:-1] < max_batch)
    return float((off - np.max(b[nf, 0] - arr[first[nf + 1]])) * 1000) if len(nf) else float("inf")


# ------------------------------------------------------- B1.8a FIFO consistency: skew-fitted share of violating batches
FIFO_WINDOW_S, FIFO_CLUSTER_ALPHA, FIFO_CLUSTER_MIN = 60.0, 0.01, 3  # "clustered": >= 3 violators in one window
FIFO_SKEW_FLAG_PPM, FIFO_DELTA_TOL_PPM = 50.0, 0.01
_PPM_S_TO_MS = 1e-3  # delta ppm x t s = delta x 1e-6 x t s = delta x 1e-3 x t ms


def fifo_bounds(arrivals_s, batches, max_batch: int = S.VALIDATION_BATCH) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per batch i, the FIFO-implied interval [lo_i, hi_i] (ms) of the clock offset (container - client) at its start,
    and t_i (s since the first batch start, container clock). hi_i = start_i - arrival of its last member (every member
    had arrived); lo_i = start_i - arrival of the next batch's first member, only for a batch that was not full and is
    not the last (it started before that request arrived), else -inf. lo_i <= hi_i always."""
    b, sizes, first, _ = _fifo(arrivals_s, batches)
    arr = np.asarray(arrivals_s, dtype=float)
    hi = (b[:, 0] - arr[first + sizes - 1]) * 1000
    lo = np.full(len(b), -np.inf)
    nf = np.flatnonzero(sizes[:-1] < max_batch)
    lo[nf] = (b[nf, 0] - arr[first[nf + 1]]) * 1000
    return b[:, 0] - b[0, 0], lo, hi


def _theta_set(lo, hi) -> tuple[float, float, float]:
    """min over theta of g = sum max(0, lo_i - theta) + max(0, theta - hi_i), evaluated exactly at every breakpoint
    (g is convex and piecewise linear); returns (g_min, a, b), [a, b] the set of minimisers (a = -inf with no lo)."""
    ls, us = np.sort(lo[np.isfinite(lo)]), np.sort(hi)
    cand = np.concatenate([ls, us])
    cl, cu = np.concatenate([[0.0], np.cumsum(ls)]), np.concatenate([[0.0], np.cumsum(us)])
    i, j = np.searchsorted(ls, cand, side="right"), np.searchsorted(us, cand, side="left")
    g = (cl[-1] - cl[i]) - (len(ls) - i) * cand + j * cand - cu[j]
    gmin = float(g.min())
    at = cand[g <= gmin + 1e-9 * (1 + abs(gmin))]
    return gmin, (float(at.min()) if len(ls) else -math.inf), float(at.max())


def _fifo_fit(t_s, lo, hi, delta_max_ppm: float = 100.0) -> dict:
    """(theta0, delta) minimising sum_i max(0, lo_i - theta(t_i), theta(t_i) - hi_i), theta(t) = theta0 + delta t,
    |delta| <= delta_max_ppm. The objective is convex in (theta0, delta): for each delta, theta0 is exact over the
    breakpoints; delta by ternary search to FIFO_DELTA_TOL_PPM, then the edges of its minimising set by bisection, and
    delta-hat is that set's midpoint (theta0-hat the midpoint of its own set): a deterministic choice when a clean run
    leaves a whole band of lines feasible. Returns the fit and v_i, each batch's violation (ms) of the fitted line."""
    ref = float(np.median(hi))  # centre the ms values: the cumulative sums stay exact to well below 1e-9 ms
    lo_c, hi_c, k = lo - ref, hi - ref, _PPM_S_TO_MS * np.asarray(t_s, dtype=float)

    def F(d):
        return _theta_set(lo_c - d * k, hi_c - d * k)[0]

    a, b = -delta_max_ppm, delta_max_ppm
    while b - a > FIFO_DELTA_TOL_PPM:
        m1, m2 = a + (b - a) / 3, b - (b - a) / 3
        a, b = (a, m2) if F(m1) <= F(m2) else (m1, b)
    d0 = (a + b) / 2
    level = F(d0)
    level += 1e-9 * (1 + abs(level))

    def edge(inside, outside):
        if F(outside) <= level:
            return outside
        while abs(outside - inside) > FIFO_DELTA_TOL_PPM:
            mid = (inside + outside) / 2
            inside, outside = (mid, outside) if F(mid) <= level else (inside, mid)
        return inside

    d_lo, d_hi = edge(d0, -delta_max_ppm), edge(d0, delta_max_ppm)
    delta = (d_lo + d_hi) / 2
    gmin, t_a, t_b = _theta_set(lo_c - delta * k, hi_c - delta * k)
    theta0 = (t_a + t_b) / 2 if math.isfinite(t_a) else t_b
    line = theta0 + delta * k
    v = np.maximum(0.0, np.maximum(lo_c - line, line - hi_c))
    flo = np.isfinite(lo)
    slack = float(np.min(hi_c - delta * k) - np.max((lo_c - delta * k)[flo])) if flo.any() else math.inf
    return {"theta0_ms": theta0 + ref, "delta_ppm": delta, "delta_range_ppm": [d_lo, d_hi], "objective_ms": gmin,
            "v_ms": v, "min_max_slack_detrended_ms": slack}


def _cp_bisect(f, target: float) -> float:
    """The p in [0, 1] where the increasing function f crosses target, by bisection."""
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return (lo + hi) / 2


def cp_lower(k: int, n: int, conf: float = 0.99) -> float:
    """One-sided lower Clopper-Pearson bound on a binomial share: the p with P(X >= k | n, p) = 1 - conf."""
    return 0.0 if k <= 0 else _cp_bisect(lambda p: _betainc(k, n - k + 1, p), 1 - conf)


def cp_upper(k: int, n: int, conf: float = 0.95) -> float:
    """One-sided upper Clopper-Pearson bound on a binomial share: the p with P(X <= k | n, p) = 1 - conf."""
    return 1.0 if k >= n else _cp_bisect(lambda p: _betainc(k + 1, n - k, p), conf)


def fifo_consistency(arrivals_s, batches, max_batch: int = S.VALIDATION_BATCH, *, tau_ms: float, p_max: float,
                     delta_max_ppm: float = 100.0) -> dict:
    """B1.8a FIFO-consistency exclusion (prerequisites report, rule 2): fit the clock offset line theta(t) = theta0 +
    delta t to the batches' FIFO intervals (_fifo_fit), count the batches that miss it by more than tau_ms, and exclude
    the run when the one-sided 99% lower Clopper-Pearson bound on that share exceeds p_max. Its false-exclusion rate
    is at most 1% at every run length when the per-batch glitch rate is at most p_max.

    review_flags (manual review, never an exclusion): "skew_gt_50ppm" (|delta| > 50 ppm); "window_step" (some fixed
    60 s window's offset, refitted at the global delta, departs from the global line by more than tau_ms: a step or a
    slew); "clustered" (some fixed 60 s window holds at least 3 of the violators, more than a binomial spread over
    the batches allows, p < 0.01 over the windows, Bonferroni). min_max_slack_detrended_ms, the old statistic after
    the fit, is a diagnostic. Every batch counts, the warm-up's included."""
    t, lo, hi = fifo_bounds(arrivals_s, batches, max_batch)
    fit = _fifo_fit(t, lo, hi, delta_max_ppm)
    viol = fit.pop("v_ms") > tau_ms
    n, m = len(t), int(viol.sum())
    line = fit["theta0_ms"] + _PPM_S_TO_MS * fit["delta_ppm"] * t
    lo_r, hi_r = lo - line, hi - line  # offsets about the fitted line: _theta_set stays exact on any container clock
    win = np.floor(t / FIFO_WINDOW_S).astype(int)
    departure, p_cluster = 0.0, 1.0
    for w in np.unique(win):
        sel = win == w
        _, a, b = _theta_set(lo_r[sel], hi_r[sel])
        departure = max(departure, a, -b)  # distance from the global line (0) to the window's minimisers
        mw = int(viol[sel].sum())
        if mw >= FIFO_CLUSTER_MIN:
            p_cluster = min(p_cluster, _betainc(mw, m - mw + 1, sel.sum() / n))  # P(Bin(m, n_w / n) >= m_w)
    flags = [name for name, on in (("skew_gt_50ppm", abs(fit["delta_ppm"]) > FIFO_SKEW_FLAG_PPM),
                                   ("window_step", departure > tau_ms),
                                   ("clustered", p_cluster < FIFO_CLUSTER_ALPHA / len(np.unique(win)))) if on]
    cp = cp_lower(m, n)
    return {"theta0_ms": fit["theta0_ms"], "delta_ppm": fit["delta_ppm"], "delta_range_ppm": fit["delta_range_ppm"],
            "n_batches": n, "n_violating": m, "share": m / n, "cp_lower_99": cp, "excluded": bool(cp > p_max),
            "review_flags": flags, "max_window_departure_ms": float(departure),
            "min_max_slack_detrended_ms": fit["min_max_slack_detrended_ms"], "objective_ms": fit["objective_ms"],
            "tau_ms": tau_ms, "p_max": p_max, "delta_max_ppm": delta_max_ppm}


def clock_line(entry: dict, arrivals_s=None) -> dict | None:
    """A B1.8a record's fifo_consistency result at the registered tau and p_max: its fitted line theta0 + delta t is
    the client-to-container clock offset everywhere that record is read (_fifo). None for a legacy record, which keeps
    the single tightest offset (B1.8 as registered)."""
    if entry.get("protocol") != S.B18A_PROTOCOL:
        return None
    if is_exact(entry):  # addendum 3: measured attribution, the send-side envelope and the clock check
        return exact_line(entry)
    if S.B18A_FIFO_TAU_MS is None or S.B18A_FIFO_PMAX is None:
        raise RuntimeError("the B1.8a FIFO rule needs data/v2/fifo_rule_sizing.json (specs.B18A_FIFO_TAU_MS)")
    arr = run_trace(entry)[0] if arrivals_s is None else arrivals_s
    return fifo_consistency(arr, entry["batches"], tau_ms=S.B18A_FIFO_TAU_MS, p_max=S.B18A_FIFO_PMAX)


# ---------------------------------------- B1.8a addendum 3: exact attribution (each row names the batch that served it)
EXACT = "exact"
LATENESS_FLAG_P99_MS = 10.0  # review flag only; the project's own choice (no published threshold)


def is_exact(entry: dict) -> bool:
    return entry.get("attribution") == EXACT


def batches_from_replies(replies: list[dict]) -> list[list]:
    """One phase's batches from its replies (addendum 3): every batch a reply cites, plus each cited batch's
    predecessor (`prev`) from the phase's lowest cited id on, keyed by container (a restarted container reuses ids).
    A batch neither cited nor the predecessor of a cited one stays unseen. Rows [start, end, n, batch_id], sorted."""
    batches = {(r["container_id"], r["batch_id"]): [round(r["start"], 4), round(r["end"], 4), r["n"], r["batch_id"]]
               for r in replies}
    lo_id = {}
    for c, b in batches:
        lo_id[c] = min(lo_id.get(c, b), b)
    for r in replies:
        k = (r["container_id"], r["batch_id"] - 1)
        if r.get("prev") is not None and k[1] >= lo_id[k[0]] and k not in batches:
            batches[k] = [round(r["prev"][0], 4), round(r["prev"][1], 4), r["prev"][2], k[1]]
    return sorted(batches.values())


def envelope_line(t_s, h_ms, delta_max_ppm: float = 100.0) -> tuple[float, float]:
    """(theta0_ms, delta_ppm) of the line theta0 + delta t under every (t_i, h_i) that minimises sum(h_i - line(t_i)),
    |delta| <= delta_max_ppm: the linear-programming skew estimator of Moon, Skelly & Towsley (1999). The optimum is
    the lower convex hull's edge over mean(t) (its slope clamped to the bound), theta0 then the largest feasible."""
    t, h = np.asarray(t_s, dtype=float), np.asarray(h_ms, dtype=float)
    hull = []
    for i in np.lexsort((h, t)):  # by t, the lowest h first at a tie
        x, y = float(t[i]), float(h[i])
        if hull and hull[-1][0] == x:
            continue
        while len(hull) >= 2 and ((hull[-1][0] - hull[-2][0]) * (y - hull[-2][1])
                                  - (hull[-1][1] - hull[-2][1]) * (x - hull[-2][0])) <= 0:
            hull.pop()
        hull.append((x, y))
    delta = 0.0
    if len(hull) >= 2:
        j = min(max(int(np.searchsorted([p[0] for p in hull], float(t.mean()), side="right")) - 1, 0), len(hull) - 2)
        slope = (hull[j + 1][1] - hull[j][1]) / (hull[j + 1][0] - hull[j][0])  # ms per s
        delta = float(np.clip(slope / _PPM_S_TO_MS, -delta_max_ppm, delta_max_ppm))
    return float(np.min(h - delta * _PPM_S_TO_MS * t)), delta


def exact_line(entry: dict, tau_ms: float = FIFO_TOL_MS, delta_max_ppm: float = 100.0) -> dict:
    """B1.8a addendum 3. Rows [t_sched s, latency ms, batch_id, t_send s, request id]; batches [start, end, n,
    batch_id] on the container clock, ids strictly increasing with start.

    Attribution check (raises ValueError, an analysis error): no reply mismatch, every row names a stored batch, no
    batch cited by more rows than its n, ids increasing with start. Duplicates = sum(n - cited), exact; missing ids
    are unseen batches. Arrival mapping: per batch hi = min(start - t_send) over its rows (ms), an upper bound on the
    offset plus the forward delay; envelope_line under the hi of the cited batches gives theta0 + delta t, and a
    request reaches the container at t_send + that line (the same reference as the FIFO offset). Clock check: lo =
    max(end - (t_send + latency)) is a valid lower bound on the offset, so lo above the line by more than tau_ms is
    a clock fault: excluded, reason "clock". Reported only: reorder share (requests whose batch started after a
    later-sent request's), lateness quantiles (t_send - t_sched), max_window_residual_ms (the largest per-60 s
    minimum of hi - line). Keys starting with "_" are arrays for the analysis, not for storage (line_summary)."""
    if entry.get("reply_mismatch"):
        raise ValueError(f"{entry['reply_mismatch']} replies carry another request's id: attribution is unreliable")
    b = np.asarray(entry["batches"], dtype=float)
    ids = b[:, 3].astype(int)
    if np.any(np.diff(ids) <= 0) or np.any(np.diff(b[:, 0]) <= 0):
        raise ValueError("batch ids must increase strictly with start time (one container, one sequence)")
    r = _requests(entry)
    pos = {int(x): k for k, x in enumerate(ids)}
    k_of = np.array([pos.get(int(x), -1) for x in r[:, 2]])
    if np.any(k_of < 0):
        raise ValueError(f"{int(np.sum(k_of < 0))} rows name no stored batch")
    cited = np.bincount(k_of, minlength=len(b))
    if np.any(cited > b[:, 2]):
        raise ValueError(f"{int(np.sum(cited > b[:, 2]))} batches are cited by more rows than they served")
    t_send, recv = r[:, 3], r[:, 3] + r[:, 1] / 1000
    hi, lo, first = np.full(len(b), np.inf), np.full(len(b), -np.inf), np.full(len(b), np.inf)
    np.minimum.at(hi, k_of, (b[k_of, 0] - t_send) * 1000)
    np.maximum.at(lo, k_of, (b[k_of, 1] - recv) * 1000)
    np.minimum.at(first, k_of, t_send)
    c = cited > 0
    t = b[:, 0] - b[0, 0]
    ref = float(np.median(hi[c]))  # centred ms values: the hull stays exact on any container clock origin
    theta0, delta = envelope_line(t[c], hi[c] - ref, delta_max_ppm)
    theta0 += ref
    line = theta0 + delta * _PPM_S_TO_MS * t
    v = (lo - line)[c]
    m = int(np.sum(v > tau_ms))
    resid = (hi - line)[c]
    win = np.floor(t[c] / FIFO_WINDOW_S).astype(int)
    window_resid = max(float(np.min(resid[win == w])) for w in np.unique(win))
    order = np.argsort(t_send, kind="stable")
    s = b[k_of[order], 0]
    later_min = np.minimum.accumulate(s[::-1])[::-1]
    overtaken = s[:-1] > later_min[1:]
    late = (r[:, 3] - r[:, 0]) * 1000
    dup = b[:, 2] - cited
    flags = [name for name, on in (("skew_gt_50ppm", abs(delta) > FIFO_SKEW_FLAG_PPM),
                                   ("lateness_p99", float(np.percentile(late, 99)) > LATENESS_FLAG_P99_MS)) if on]
    out = {"exact": True, "theta0_ms": theta0, "delta_ppm": delta, "n_batches": int(len(b)), "n_violating": m,
           "max_violation_ms": float(v.max()), "tau_ms": tau_ms, "delta_max_ppm": delta_max_ppm,
           "max_window_residual_ms": window_resid, "duplicates": int(dup.sum()),
           "duplicate_gpu_ms": float(np.sum(dup / b[:, 2] * (b[:, 1] - b[:, 0])) * 1000),
           "unseen_batches": int(ids[-1] - ids[0] + 1 - len(ids)), "reorder_share": float(np.mean(overtaken)),
           "lateness_ms": {q: float(np.percentile(late, p)) for q, p in (("p50", 50), ("p99", 99))}
           | {"max": float(late.max())}, "review_flags": flags, "excluded": m > 0,
           "_first_send_s": first, "_consecutive": np.diff(ids) == 1}
    if m:
        out.update(reason="clock", detail=f"clock fault: {m} of {len(b)} batches end after their replies arrived by "
                                          f"more than {tau_ms:g} ms on the send-side line (worst {v.max():.1f} ms)")
    return out


def line_summary(line: dict | None) -> dict | None:
    """A clock line without its analysis arrays (the "_" keys), as stored in a record."""
    return None if line is None else {k: v for k, v in line.items() if not k.startswith("_")}


def _inrun(entry: dict, warmup_s: float, line: dict | None = None):
    """(sizes, handler ms, gap ms before it) of the back-to-back batches (queued behind their predecessor) that start
    after warm-up, on the client's schedule clock (`line`: the B1.8a fitted clock line, see _fifo)."""
    arr, _, _ = run_trace(entry)
    b, sizes, _, off = _fifo(arr, entry["batches"], line)
    _, _, busy = _busy(arr, entry["batches"], line)
    keep = np.concatenate([[False], busy]) & (b[:, 0] - off >= warmup_s)
    gaps = np.concatenate([[np.nan], (b[1:, 0] - b[:-1, 1]) * 1000])
    return sizes[keep], ((b[:, 1] - b[:, 0]) * 1000)[keep], gaps[keep]


def _inrun_jitter(entry: dict, warmup_s: float, line: dict | None = None) -> np.ndarray:
    """Measured in-run jitter per back-to-back batch after warm-up: gap minus the median gap, plus handler time minus
    the median handler time at that batch size (medians over the same batches)."""
    sizes, h, gaps = _inrun(entry, warmup_s, line)
    med_h = {s: float(np.median(h[sizes == s])) for s in np.unique(sizes)}
    return (gaps - np.median(gaps)) + (h - np.array([med_h[s] for s in sizes]))


def inrun_handler_table(entry: dict, warmup_s: float = WARMUP_S, line: dict | None = None) -> dict[int, float]:
    """Median handler ms per batch size from back-to-back batches after warm-up; sizes with < 5 batches are omitted."""
    sizes, h, _ = _inrun(entry, warmup_s, line)
    return {int(s): float(np.median(h[sizes == s])) for s in np.unique(sizes) if np.sum(sizes == s) >= INRUN_MIN_BATCHES}


def profile_check(entry: dict, profile_table: dict[int, float], warmup_s: float = WARMUP_S,
                  fifo: dict | None = None) -> dict:
    """Ratio of a profile table (handler only: the blocking overhead removed) to the in-run handler median, per batch
    size in the in-run table (the profile linearly interpolated there), and the mean log ratio weighted two ways: by
    the batches at each size (batch_weighted_*: the decision rule) and by the requests each size served
    (weighted_*: n_batches x size). n_sizes == 0 means the in-run table is empty (the means are then NaN)."""
    line = fifo if fifo is not None else clock_line(entry)  # B1.8a: the fitted clock line
    sizes, _, _ = _inrun(entry, warmup_s, line)
    inrun = inrun_handler_table(entry, warmup_s, line)
    prof = {int(k): float(v) for k, v in profile_table.items()}
    per = {s: {"profile_ms": interp(prof, s), "inrun_ms": v, "ratio": interp(prof, s) / v,
               "n_batches": int(np.sum(sizes == s))} for s, v in inrun.items()}
    nb = np.array([p["n_batches"] for p in per.values()], dtype=float)
    lr = np.log([p["ratio"] for p in per.values()])
    mean = lambda w: float(np.sum(w * lr) / np.sum(w)) if len(w) else float("nan")  # noqa: E731
    wlr, blr = mean(nb * np.array(list(per), dtype=float)), mean(nb)
    return {"per_size": per, "n_sizes": len(per), "batch_weighted_log_ratio": blr,
            "batch_weighted_ratio": float(np.exp(blr)), "weighted_log_ratio": wlr, "weighted_ratio": float(np.exp(wlr)),
            "warmup_s": warmup_s}


def _conditional(entry: dict, calibration: str = "startup", warmup_s: float = WARMUP_S, line: dict | None = None):
    """The run's arrivals, the host's in-run gap, its table with that gap, and the non-blocking remainder.

    calibration "startup": the host's start-up timings (cal_ms) and the median gap over all back-to-back batches (the
    registered B1.8 behaviour). "inrun": its in-run handler medians and gap, both from back-to-back batches after
    warm-up, with the start-up timings for the sizes the in-run table omits.
    """
    if calibration not in ("inrun", "startup"):
        raise ValueError(f"calibration must be 'inrun' or 'startup', got {calibration!r}")
    arr, _, _ = run_trace(entry)
    gaps = busy_gaps_ms(arr, entry["batches"], line) if calibration == "startup" else _inrun(entry, warmup_s, line)[2]
    if not len(gaps):
        raise ValueError("no back-to-back batches: the host's in-run gap cannot be measured")
    gap = float(np.median(gaps))
    nonblock = max(0.0, entry["overheads"]["o1_driver_ms"] - gap)  # same split as the driver (blocking part in the table)
    return arr, gaps, gap, host_table(_handler_cal(entry, calibration, warmup_s, line), gap), nonblock


def _handler_cal(entry: dict, calibration: str, warmup_s: float, line: dict | None) -> dict[int, float]:
    """The handler table _conditional uses: start-up timings, overwritten in-run by the in-run medians."""
    cal = {int(b): float(v) for b, v in entry["host"]["cal_ms"].items()}
    if calibration == "inrun":
        cal.update(inrun_handler_table(entry, warmup_s, line))
    return cal


def mechanism_check(entry: dict, block_s: float = BOOT_BLOCK_S, n_boot: int = BOOT_N, seed: int = BOOT_SEED,
                    calibration: Literal["inrun", "startup"] = "inrun", warmup_s: float = WARMUP_S,
                    fifo: dict | None = None) -> dict:
    """B1.8 mechanism check for one host and load: simulated p95 with the host's own table and measured in-run gap,
    against a block-bootstrap interval of the measured p95, decided by TOST (+-10%, alpha 0.05 each side).
    calibration "inrun" (default) times the table and gap from the run's own back-to-back batches after warm-up, and
    compares the simulated and measured p95 over the requests arriving after warm-up; "startup" uses the host's start-up
    calibration over the whole run (the registered B1.8 behaviour, kept for the record). A B1.8a record is read on
    its fitted clock line (clock_line; `fifo` if already computed)."""
    line = fifo if fifo is not None else clock_line(entry)
    arr, gaps, gap, table, nonblock = _conditional(entry, calibration, warmup_s, line)
    sim_lat = np.asarray(simulate(arr, table, S.VALIDATION_BATCH, S.VALIDATION_WAIT_MS, nonblock))
    t, lat, src = measured_requests(entry, arr, line)
    if calibration == "startup":
        keep, meas, warmup_s = np.ones(len(t), dtype=bool), float(entry["measured_p95_ms"]), 0.0
    else:
        _check_window(run_trace(entry)[1], warmup_s)
        keep = t >= warmup_s
        meas = p95(lat[keep])
    sim = p95(sim_lat[keep])
    boot = block_bootstrap_p95(t[keep], lat[keep], block_s, n_boot, seed)
    return {"calibration": calibration, "warmup_s": warmup_s, "host_gap_ms": gap, "n_busy_gaps": int(len(gaps)),
            "nonblocking_ms": nonblock, "sim_p95_ms": sim, "measured_p95_ms": meas, "rel_error": sim / meas - 1,
            "latency_source": src, "block_s": block_s,
            "n_boot": n_boot, "boot_interval_90": [float(np.percentile(boot, 5)), float(np.percentile(boot, 95))],
            **tost(sim, boot)}


def _pit_legacy(entry: dict, n_draws: int, warmup_s: float, calibration: str, fifo: dict | None) -> dict:
    """B1.8 PIT (legacy records, b18_report): share of simulated p95 draws below the measured p95, both over requests
    arriving after warm-up. Draw i: a trace of the run's own length from derive_seed("validate", "stability", i), the
    host's table and gap (`calibration` as in the mechanism check), and per-batch jitter resampled i.i.d. from the
    run's in-run residuals."""
    from capacitybench.schema import derive_seed  # local import: this module also runs inside the Modal image

    arr, dur, _ = run_trace(entry)
    _check_window(dur, warmup_s)
    line = fifo if fifo is not None else clock_line(entry, arr)  # B1.8a: the fitted clock line
    _, _, gap, table, nonblock = _conditional(entry, calibration, warmup_s, line)
    resid = _inrun_jitter(entry, warmup_s, line)
    t, lat, _ = measured_requests(entry, arr, line)
    meas = p95(lat[t >= warmup_s])
    draws = []
    for i in range(n_draws):
        s = derive_seed("validate", "stability", i)
        a = poisson_arrivals(entry["rate_rps"], dur, s)
        jit = np.random.default_rng(np.random.SeedSequence(s, spawn_key=(1,))).choice(resid, size=len(a))
        sl = np.asarray(simulate(a, table, S.VALIDATION_BATCH, S.VALIDATION_WAIT_MS, nonblock, jitter_ms=jit))
        draws.append(p95(sl[np.asarray(a) >= warmup_s]))
    d = np.array(draws)
    return {"pit": float(np.mean(d < meas)), "warmup_s": warmup_s, "n_draws": n_draws,
            "jitter_n": int(len(resid)), "jitter_sd_ms": float(np.std(resid)),
            "draw_p95_ms": [float(np.percentile(d, 5)), float(np.percentile(d, 95))]}


# ---------------------------------------------------------------------------------------------- B1.8a PIT (Task 5)
# Randomised PIT u = (r + V) / (M + 1), r = #{simulated p95 < measured p95}, M = n_draws; cross-fitted: calibrated on
# the other load of the same container; jitter by a moving-block bootstrap of the calibrating load's residuals.
# Pooled: Anderson-Darling primary (critical value from the synthetic null, data/v2/pit_null.json), KS secondary.
PIT_CALIBRATIONS = ("crossfit", "inrun", "startup")
PIT_BLOCK_MAX, AD_TEXTBOOK_CRITICAL, AD_TEXTBOOK_CRITICAL_025 = 50, 2.492, 3.070  # AD: Stephens (1974), case 0, 5%, 2.5%
PIT_PER_LOAD_ALPHA = PIT_ALPHA / len(S.VALIDATION_LOADS)  # per-load tests: Bonferroni over the loads
PIT_NULL_JSON = "data/v2/pit_null.json"


def pit_seed_base(entry: dict, seed_base: str | None = None) -> str:
    """The PIT and jitter seed base: `seed_base` if given; a B1.8a record's own `pit_seed_base` (b18a_seeds); else the
    legacy shared base "validate"."""
    if seed_base is not None:
        return seed_base
    if entry.get("protocol") == S.B18A_PROTOCOL:
        if not entry.get("pit_seed_base"):
            raise ValueError("a B1.8a record needs its pit_seed_base (validate.b18a_seeds); this one stores none")
        return entry["pit_seed_base"]
    return "validate"


def _jitter_rng(seed: int) -> np.random.Generator:
    """The jitter stream of draw (or replication) i: SeedSequence(derive_seed(base, "stability", i), spawn_key=(1,))."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))


def jitter_block_len(resid, cap: int = PIT_BLOCK_MAX) -> int:
    """Moving-block length for the jitter bootstrap: the first lag k >= 1 at which the residuals' sample ACF falls
    below 2 / sqrt(n), capped at `cap` (and at n - 1). 1 (i.i.d.) for fewer than 3 residuals or no variation."""
    x = np.asarray(resid, dtype=float)
    x = x - x.mean() if len(x) else x
    n, den = len(x), float(np.dot(x, x))
    if n < 3 or den == 0:
        return 1
    thr = 2 / math.sqrt(n)
    for k in range(1, min(cap, n - 1) + 1):
        if float(np.dot(x[:-k], x[k:])) / den < thr:
            return k
    return min(cap, n - 1)


def block_jitter(resid, size: int, rng: np.random.Generator, block: int) -> np.ndarray:
    """`size` jitter values by a moving-block bootstrap of the residual series: blocks of `block` consecutive
    residuals from uniform start points, concatenated in draw order and cut to `size`."""
    r = np.asarray(resid, dtype=float)
    b = max(1, min(int(block), len(r)))
    starts = rng.integers(0, len(r) - b + 1, -(-size // b))
    return r[(starts[:, None] + np.arange(b)).ravel()[:size]]


def _startup_line(x: np.ndarray, y: np.ndarray, form: str) -> tuple[float, float] | None:
    """h_start = a + beta h_inrun by least squares: `additive` fixes beta = 1 (a = mean difference); `affine` needs
    2 points with distinct in-run values."""
    if form == "additive":
        return float(np.mean(y - x)), 1.0
    sxx = float(np.sum((x - x.mean()) ** 2))
    if len(x) < 2 or sxx <= 0:
        return None
    beta = float(np.sum((x - x.mean()) * (y - y.mean())) / sxx)
    return float(y.mean() - beta * x.mean()), beta


def startup_fit(startup_ms: dict, inrun_ms: dict) -> dict:
    """The per-container start-up calibration used by cross-fitting, h_start = a + beta h_inrun over the batch sizes
    both tables hold (start-up costs are largely a fixed cost per new shape, so the start-up / in-run ratio is largest
    at small b and one scale factor over-corrects the large sizes). Two forms: additive (beta = 1) and affine; each
    is scored by leave-one-batch-size-out prediction error, the RMS over the shared sizes of log((h_start(b) - a) /
    beta / h_inrun(b)) with (a, beta) fitted on the other sizes (affine only where 2 remain, i.e. 3 or more shared
    sizes), and the lower error wins (a None score counts as +inf; a tie, or neither scored: additive, the form the mechanism predicts). `flag`
    (no rescale): fewer than 2 shared sizes, or the chosen fit gives a non-positive or degenerate timing."""
    st = {int(b): float(v) for b, v in startup_ms.items()}
    shared = sorted(set(st) & set(int(b) for b in inrun_ms))
    out = {"form": None, "a_ms": None, "beta": None, "sizes": shared, "loo_rmse": {"additive": None, "affine": None},
           "flag": True, "reason": None}
    if len(shared) < 2:
        return {**out, "reason": f"{len(shared)} batch size(s) in both the start-up and in-run tables (need 2)"}
    x = np.array([float(inrun_ms[b]) for b in shared])
    y = np.array([st[b] for b in shared])
    loo = {}
    for form in ("additive", "affine"):
        errs = []
        for i in range(len(shared)):
            keep = np.arange(len(shared)) != i
            line = _startup_line(x[keep], y[keep], form)
            if line is None or line[1] <= 0 or y[i] - line[0] <= 0:
                errs = None
                break
            errs.append(math.log((y[i] - line[0]) / line[1] / x[i]))
        loo[form] = float(np.sqrt(np.mean(np.square(errs)))) if errs else None
    score = {f: math.inf if v is None else v for f, v in loo.items()}  # no leave-one-out score: never preferred
    form = "affine" if score["affine"] < score["additive"] else "additive"
    line = _startup_line(x, y, form)
    out = {**out, "loo_rmse": loo, "form": form}
    if line is None or line[1] <= 0 or any(v - line[0] <= 0 for v in st.values()):
        return {**out, "reason": f"the {form} fit gives a non-positive or degenerate rescaled timing"}
    return {**out, "a_ms": line[0], "beta": line[1], "flag": False}


def crossfit_calibration(other: dict, warmup_s: float = WARMUP_S, fifo: dict | None = None) -> dict:
    """B1.8a cross-fit: the in-run calibration of one load phase, used to score the other load of the same container.
    Its handler table: its in-run medians (sizes with at least 5 back-to-back batches) wherever they exist, else its
    start-up timings mapped to in-run speed by startup_fit (additive or affine, chosen by leave-one-size-out error)
    on this phase's own shared sizes, (h_start - a) / beta (the start-up timings run slow on real hosts, and the
    scored phase falls back on them for the sizes this phase rarely ran); no fit (startup_scale_flag True): the raw
    start-up timings. Also its in-run gap,
    non-blocking remainder, jitter residuals and their block length (jitter_block_len), read on its own fitted
    clock line."""
    arr, dur, _ = run_trace(other)
    _check_window(dur, warmup_s)
    line = fifo if fifo is not None else clock_line(other, arr)
    _, gaps, gap, _, nonblock = _conditional(other, "inrun", warmup_s, line)
    resid = _inrun_jitter(other, warmup_s, line)
    inrun = inrun_handler_table(other, warmup_s, line)
    fit = startup_fit(other["host"]["cal_ms"], inrun)
    cal = {int(b): float(v) if fit["flag"] else (float(v) - fit["a_ms"]) / fit["beta"]
           for b, v in other["host"]["cal_ms"].items()}
    cal.update(inrun)
    return {"load": other.get("load"), "cal_ms": cal, "gap_ms": gap, "nonblocking_ms": nonblock, "resid": resid,
            "block": jitter_block_len(resid), "n_busy_gaps": int(len(gaps)), "startup_fit": fit,
            "startup_scale_flag": fit["flag"]}


def pit_from_calibration(entry: dict, cal: dict, n_draws: int = PIT_MIN_DRAWS, warmup_s: float = WARMUP_S,
                         seed_base: str | None = None, fifo: dict | None = None, drift: dict | None = None) -> dict:
    """Randomised PIT of one load phase under the calibration `cal` (crossfit_calibration). Draw i: a Poisson trace at
    the run's rate and length from s_i = derive_seed(base, "stability", i) (base: pit_seed_base), jitter by
    block_jitter from _jitter_rng(s_i); the simulated and measured p95 over requests arriving after warm-up.
    u = (r + V (t + 1)) / (M + 1) with r draws below and t draws equal to the measured p95 (t = 0 almost surely:
    then u = (r + V) / (M + 1)); V ~ U(0, 1) from SeedSequence(s_0, spawn_key=(2,)). drift (drift_law, the phase drift
    law of the other containers): draw i multiplies the calibrated handler times by exp(sign d_i), d_i ~ N(mu, s^2)
    from SeedSequence(s_i, spawn_key=(3,)), sign + when the lower load calibrates the higher (d = log(h at the higher
    load / at the lower)), - the other way; a flagged law (fewer than 3 containers) or None: no drift."""
    from capacitybench.schema import derive_seed  # local import: this module also runs inside the Modal image

    if n_draws < PIT_MIN_DRAWS:
        raise ValueError(f"B1.8 needs at least {PIT_MIN_DRAWS} draws, got {n_draws}")
    base = pit_seed_base(entry, seed_base)
    arr, dur, _ = run_trace(entry)
    _check_window(dur, warmup_s)
    line = fifo if fifo is not None else clock_line(entry, arr)
    t, lat, _ = measured_requests(entry, arr, line)
    meas = p95(lat[t >= warmup_s])
    seeds = [derive_seed(base, "stability", i) for i in range(n_draws)]
    arrs = [_arrivals(entry["rate_rps"], dur, s) for s in seeds]
    jit = [block_jitter(cal["resid"], len(a), _jitter_rng(s), cal["block"]) for a, s in zip(arrs, seeds)]
    use = drift is not None and not drift["flag"]
    if use:
        sign = 1.0 if float(cal["load"]) < float(entry["load"]) else -1.0
        ds = [float(np.random.default_rng(np.random.SeedSequence(x, spawn_key=(3,))).normal(drift["mu"], drift["s"]))
              for x in seeds]
        tables = [host_table({b: v * math.exp(sign * d) for b, v in cal["cal_ms"].items()}, cal["gap_ms"]) for d in ds]
    else:
        tables = host_table(cal["cal_ms"], cal["gap_ms"])
    lats = simulate_many(arrs, tables, S.VALIDATION_BATCH, S.VALIDATION_WAIT_MS, cal["nonblocking_ms"], jit)
    d = np.array([p95(x[a >= warmup_s]) for x, a in zip(lats, arrs)])
    below, ties = int(np.sum(d < meas)), int(np.sum(d == meas))
    v = float(np.random.default_rng(np.random.SeedSequence(seeds[0], spawn_key=(2,))).random())
    return {"pit": (below + v * (ties + 1)) / (n_draws + 1), "rank": below, "ties": ties, "v": v,
            "calibration": "crossfit", "calibration_load": cal.get("load"), "excluded": False, "seed_base": base,
            "startup_fit": cal.get("startup_fit"), "startup_scale_flag": cal.get("startup_scale_flag"),
            "drift": None if drift is None else {k: drift[k] for k in ("mu", "s", "n", "flag")},
            "warmup_s": warmup_s, "n_draws": n_draws, "measured_p95_ms": float(meas),
            "jitter_n": int(len(cal["resid"])), "jitter_sd_ms": float(np.std(cal["resid"])),
            "jitter_block": int(cal["block"]), "draw_p95_ms": [float(np.percentile(d, 5)), float(np.percentile(d, 95))]}


def pit_value(entry: dict, n_draws: int = PIT_MIN_DRAWS, warmup_s: float = WARMUP_S, calibration: str = "crossfit",
              seed_base: str | None = None, fifo: dict | None = None, other: dict | None = None,
              other_fifo: dict | None = None, drift: dict | None = None) -> dict:
    """PIT of one load phase. "crossfit" (B1.8a, the default): calibrate on `other`, the other load of the same
    container, and score this one (pit_from_calibration), with the phase drift law of the other containers (`drift`,
    drift_law); without `other` the record is excluded with reason "incomplete_trace". "inrun" and "startup": the
    legacy B1.8 PIT, unchanged (_pit_legacy). `fifo` / `other_fifo`: the records' clock lines, if already fitted."""
    if calibration not in PIT_CALIBRATIONS:
        raise ValueError(f"calibration must be one of {PIT_CALIBRATIONS}, got {calibration!r}")
    if n_draws < PIT_MIN_DRAWS:
        raise ValueError(f"B1.8 needs at least {PIT_MIN_DRAWS} draws, got {n_draws}")
    if calibration != "crossfit":
        return _pit_legacy(entry, n_draws, warmup_s, calibration, fifo)
    _check_window(run_trace(entry)[1], warmup_s)
    if other is None:  # reason: a registered cause (specs.B18A_REASONS); the free text goes in `detail`
        return {"pit": None, "calibration": "crossfit", "excluded": True, "reason": "incomplete_trace",
                "detail": f"cross-fit: no other load phase of this container to calibrate load {entry.get('load')} on"}
    if other.get("container_index") != entry.get("container_index") or other.get("load") == entry.get("load"):
        raise ValueError(f"cross-fit needs the other load of the same container: got container "
                         f"{other.get('container_index')} load {other.get('load')} for container "
                         f"{entry.get('container_index')} load {entry.get('load')}")
    return pit_from_calibration(entry, crossfit_calibration(other, warmup_s, other_fifo), n_draws, warmup_s,
                                seed_base, fifo, drift)


# ---------------------------------------------------------------------------------------------- paired test over k runs
EQ_MARGIN_LOG = (math.log(1 - TOST_MARGIN), math.log(1 + TOST_MARGIN))  # [log 0.90, log 1.10]
OC_RATIOS, EQ_MIN_RUNS = (0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15), 3


def paired_log_ratio(entry: dict, n_sim: int = PIT_MIN_DRAWS, warmup_s: float = WARMUP_S, block_s: float = BOOT_BLOCK_S,
                     n_boot: int = BOOT_N, seed: int = BOOT_SEED, fifo: dict | None = None,
                     seed_base: str | None = None, rearm: bool = False) -> dict:
    """One run's paired, trace-driven log(sim p95 / measured p95) over the requests arriving after warm-up.
    rearm: simulate()'s batching rule (False as registered; True, the grader's, for the report-only grader check).

    The simulator replays the run's own arrival trace (`trace`: "requests", or "reconstructed" for records without
    them) with the host's in-run table and gap; its n_sim replications differ only in the per-batch jitter draw
    (seeds derive_seed("validate", "stability", i)), and the sim p95 is their mean. Within-run SE: a paired block
    bootstrap, the same 10 s blocks of the post-warm-up window drawn for the simulated and the measured latencies.
    se_unpaired draws the simulated blocks independently (for comparison only). A run whose FIFO reconstruction is
    infeasible beyond FIFO_TOL_MS is returned with excluded=True and a reason; a window under 60 s raises. A B1.8a
    record (`protocol`) is judged instead by fifo_consistency at specs.B18A_FIFO_TAU_MS and B18A_FIFO_PMAX (stored as
    `fifo`; passed in when already computed), and its min/max slack is only reported; its in-run calibration and
    busy pairs are read on that fitted clock line. A B1.8a record's jitter replication i uses its own seed base
    (pit_seed_base: derive_seed(base, "stability", i), addendum item 8(b)) and a moving-block bootstrap of the
    residuals (block_jitter, block length jitter_block_len), as its PIT draws do; legacy records keep the shared
    base "validate" and i.i.d. resampling.
    """
    from capacitybench.schema import derive_seed  # local import: this module also runs inside the Modal image

    arr, dur, src = run_trace(entry)
    _check_window(dur, warmup_s)
    slack = None if is_exact(entry) else fifo_slack_ms(arr, entry["batches"])  # exact: no FIFO assignment exists
    base = {"trace": src, "calibration": "inrun", "warmup_s": warmup_s, "window_s": dur - warmup_s,
            "fifo_slack_ms": slack}
    line, b18a = None, entry.get("protocol") == S.B18A_PROTOCOL
    if b18a:  # B1.8a: the skew-fitted share rule; the slack is a diagnostic only
        base["seed_base"] = pit_seed_base(entry, seed_base)
        fifo = line = fifo if fifo is not None else clock_line(entry, arr)
        base["fifo"] = line_summary(fifo)
        if fifo["excluded"] and fifo.get("exact"):  # addendum 3: the clock check (reason "clock")
            return {**base, "excluded": True, "reason": fifo["reason"], "detail": fifo["detail"]}
        if fifo["excluded"]:  # reason: a registered cause (specs.B18A_REASONS); the free text goes in `detail`
            return {**base, "excluded": True, "reason": "fifo",
                    "detail": f"FIFO: {fifo['n_violating']} of {fifo['n_batches']} batches miss the skew-fitted offset "
                              f"line ({fifo['delta_ppm']:.1f} ppm) by more than {fifo['tau_ms']:g} ms; the 99% lower "
                              f"bound on that share, {fifo['cp_lower_99']:.4f}, exceeds p_max {fifo['p_max']:g}"}
    elif slack < -FIFO_TOL_MS:  # reason: a registered cause (specs.B18A_REASONS); the free text goes in `detail`
        return {**base, "excluded": True, "reason": "fifo",
                "detail": f"FIFO reconstruction infeasible by {-slack:.1f} ms, beyond the {FIFO_TOL_MS:g} ms bracket: "
                          "arrival trace and batch records disagree"}
    _, gaps, gap, table, nonblock = _conditional(entry, "inrun", warmup_s, line)
    resid = _inrun_jitter(entry, warmup_s, line)
    t, lat, _ = measured_requests(entry, arr, line)
    keep = t >= warmup_s
    meas_lat, tw = lat[keep], t[keep]
    sims = np.empty((n_sim, len(meas_lat)))
    if b18a:
        base["jitter_block"] = jitter_block_len(resid)
    for i in range(n_sim):
        if b18a:
            jit = block_jitter(resid, len(arr), _jitter_rng(derive_seed(base["seed_base"], "stability", i)),
                               base["jitter_block"])
        else:
            jit = np.random.default_rng(np.random.SeedSequence(derive_seed("validate", "stability", i), spawn_key=(1,))
                                        ).choice(resid, size=len(arr))
        sims[i] = np.asarray(simulate(arr, table, S.VALIDATION_BATCH, S.VALIDATION_WAIT_MS, nonblock, jitter_ms=jit,
                                      rearm=rearm))[keep]
    sim_p95, meas_p95 = float(np.mean(p95(sims, axis=1))), p95(meas_lat)
    bt = _paired_boot(sims, meas_lat, tw, warmup_s, block_s, n_boot, seed)
    lr = math.log(sim_p95 / meas_p95)
    return {**base, "excluded": False, "log_ratio": lr, "ratio": math.exp(lr), "se": bt["se"],
            "interval_90": bt["interval_90"], "se_unpaired": bt["se_unpaired"], "sim_p95_ms": sim_p95,
            "measured_p95_ms": meas_p95, "host_gap_ms": gap, "n_busy_gaps": int(len(gaps)), "nonblocking_ms": nonblock,
            "jitter_n": int(len(resid)), "n_requests": int(keep.sum()), "n_sim": n_sim, "block_s": block_s,
            "n_blocks": bt["n_blocks"], "n_boot": n_boot}


def _paired_boot(sims: np.ndarray, meas_lat: np.ndarray, tw: np.ndarray, warmup_s: float, block_s: float, n_boot: int,
                 seed: int) -> dict:
    """The paired block bootstrap of log(mean simulated p95 / measured p95) over the post-warm-up window: the same
    block_s blocks of arrival time drawn for the simulated rows (`sims`, one per replication) and the measured
    latencies. se_unpaired draws the simulated blocks independently (for comparison only)."""
    blk = np.floor((tw - warmup_s) / block_s).astype(int)
    blocks = [np.flatnonzero(blk == k) for k in np.unique(blk)]
    rng = np.random.default_rng(seed)
    rng_u = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))

    def draw(g):
        return np.concatenate([blocks[j] for j in g.integers(0, len(blocks), len(blocks))])

    paired, unpaired = np.empty(n_boot), np.empty(n_boot)
    for r in range(n_boot):
        j, ju = draw(rng), draw(rng_u)
        m = p95(meas_lat[j])
        paired[r] = math.log(float(np.mean(p95(sims[:, j], axis=1))) / m)
        unpaired[r] = math.log(float(np.mean(p95(sims[:, ju], axis=1))) / m)
    return {"se": float(np.std(paired, ddof=1)),
            "interval_90": [float(np.percentile(paired, 5)), float(np.percentile(paired, 95))],
            "se_unpaired": float(np.std(unpaired, ddof=1)), "n_blocks": len(blocks)}


def end_to_end_check(entry: dict, profile_table: dict[int, float], blocking_ms: float, gap_model,
                     n_sim: int = PIT_MIN_DRAWS, warmup_s: float = WARMUP_S, block_s: float = BOOT_BLOCK_S,
                     n_boot: int = BOOT_N, seed: int = BOOT_SEED, fifo: dict | None = None,
                     handler_model=None, accounting: str = "b18a", max_batch: int = S.VALIDATION_BATCH,
                     wait_ms: float = S.VALIDATION_WAIT_MS, rearm_ms: float | None = None,
                     nonblocking_ms: float | None = None) -> dict:
    """B1.8a end-to-end check for one run (reported, never decides): paired_log_ratio's r with the graded profile in
    place of the host's in-run calibration, so nothing in it is fitted on the scored run.

    profile_table: the graded rerank-std latency_ms table (blocking overhead folded in); blocking_ms: that overhead.
    gap_model / handler_model: the graded profile's own (generate_v2.profile_models; None when it has none), applied
    as the grader applies them (sim._simulate_run, preregistration B1.4-B1.5): a batch of b takes h(b) * m_i + g_i,
    where h is profile_table - blocking_ms with a gap model (latency_ms then holds handler time) and profile_table
    itself without one, and replication i takes container i's entries of the grader's tables for this run's arrival
    seed (sim.gap_table, sim.handler_table; an absent model gives g = 0, m = 1). The simulated p95 is the mean over
    n_sim replications; with neither model, the folded table as it is (one deterministic replication). There is no
    per-batch jitter (the grader has none). The non-blocking remainder is o1_driver_ms - blocking_ms, the driver's
    own split. The run's arrival trace is replayed after warm-up and the SE comes from the paired block bootstrap
    (_paired_boot), as in paired_log_ratio. A B1.8a record is read on its fitted clock line (clock_line; `fifo` if
    already computed) and gives no value when that rule excludes it; a legacy record is excluded past FIFO_TOL_MS.

    accounting="v2b" (rebuilt profile, revision 3.1): profile_table holds h'(b) as it is (no blocking_ms subtraction);
    every replication's gap is the constant gap_model.median_ms and the non-blocking tail is `nonblocking_ms` (required);
    batching is simulate_many(rearm=True, rearm_ms) at the given max_batch and wait_ms. The simulation is then
    deterministic, so there is one replication (n_sim 1); handler_model is not used."""
    if accounting not in ("b18a", "v2b"):
        raise ValueError(f"accounting must be 'b18a' or 'v2b', got {accounting!r}")
    v2b = accounting == "v2b"
    if v2b and (nonblocking_ms is None or rearm_ms is None or gap_model is None):
        raise ValueError("v2b accounting needs nonblocking_ms, rearm_ms and a gap_model (the profile's)")
    arr, dur, src = run_trace(entry)
    _check_window(dur, warmup_s)
    base = {"check": "end_to_end", "decides": False, "trace": src, "warmup_s": warmup_s, "window_s": dur - warmup_s,
            "blocking_ms": float(blocking_ms), "gap_model": None if gap_model is None else gap_model.model_dump(),
            "handler_model": None if handler_model is None else handler_model.model_dump()}
    line = None
    if entry.get("protocol") == S.B18A_PROTOCOL:
        line = fifo if fifo is not None else clock_line(entry, arr)
        if line["excluded"]:
            return {**base, "excluded": True, "reason": line.get("reason", "fifo"),
                    "detail": line.get("detail", "the B1.8a FIFO rule excludes the run")}
    elif fifo_slack_ms(arr, entry["batches"]) < -FIFO_TOL_MS:
        return {**base, "excluded": True, "reason": "fifo", "detail": "FIFO reconstruction infeasible"}
    prof = {int(b): float(v) for b, v in profile_table.items()}
    if v2b:
        tables = [{b: v + float(gap_model.median_ms) for b, v in prof.items()}]
    elif gap_model is None and handler_model is None:
        tables = [prof]
    else:
        from capacitybench.sim import gap_table, handler_table  # local import: this module also runs in the Modal image

        h = {b: v - blocking_ms for b, v in prof.items()} if gap_model is not None else prof
        gs = gap_table(gap_model, int(entry["seed"]))[:n_sim] if gap_model is not None else np.zeros(n_sim)
        ms = handler_table(handler_model, int(entry["seed"]))[:n_sim] if handler_model is not None else np.ones(n_sim)
        tables = [{b: v * float(m) + float(g) for b, v in h.items()} for g, m in zip(gs, ms)]
    nonblock = float(nonblocking_ms) if v2b else max(0.0, entry["overheads"]["o1_driver_ms"] - blocking_ms)
    t, lat, _ = measured_requests(entry, arr, line)
    keep = t >= warmup_s
    meas_lat, tw = lat[keep], t[keep]
    batching = {"rearm": True, "rearm_ms": rearm_ms} if v2b else {}
    sims = np.vstack(simulate_many([arr] * len(tables), tables, max_batch, wait_ms, nonblock, **batching))[:, keep]
    sim_p95, meas_p95 = float(np.mean(p95(sims, axis=1))), p95(meas_lat)
    bt = _paired_boot(sims, meas_lat, tw, warmup_s, block_s, n_boot, seed)
    lr = math.log(sim_p95 / meas_p95)
    res = {**base, "excluded": False, "log_ratio": lr, "ratio": math.exp(lr), **bt, "sim_p95_ms": sim_p95,
           "measured_p95_ms": meas_p95, "nonblocking_ms": nonblock, "n_requests": int(keep.sum()),
           "n_sim": len(tables), "block_s": block_s, "n_boot": n_boot}
    if v2b:
        res.update(accounting="v2b", max_batch=max_batch, wait_ms=wait_ms, rearm_ms=rearm_ms)
    return res


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularised incomplete beta function (modified Lentz)."""
    tiny, c, d = 1e-300, 1.0, 1.0 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1 + num * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0 or x >= 1:
        return float(x >= 1)
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    return front * _betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - front * _betacf(b, a, 1 - x) / b


def t_cdf(x: float, df: int) -> float:
    tail = 0.5 * _betainc(df / 2, 0.5, df / (df + x * x))
    return 1 - tail if x > 0 else tail


def t_ppf(q: float, df: int) -> float:
    """Student t quantile by bisection on t_cdf (scipy is not a dependency)."""
    lo, hi = -1e4, 1e4
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_cdf(mid, df) < q else (lo, mid)
    return (lo + hi) / 2


def _norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def equivalence_over_runs(ratios: list[dict], alpha: float = TOST_ALPHA) -> dict:
    """TOST on the mean log ratio over k runs: a t interval on k - 1 df from the between-run variance, at confidence
    1 - 2 alpha, against [log 0.90, log 1.10]. Runs flagged `excluded` are left out and listed. k < 3: "not_testable".
    oc: P(pass) at true ratios 0.85 ... 1.15, by normal approximation of the mean at the observed SE, with the test's
    own critical value. outcome3: "pass" as the verdict; "fail" when the whole interval lies outside the margin;
    "inconclusive" when it straddles a margin edge; "not_testable" below EQ_MIN_RUNS. The verdict keeps pass/fail."""
    used = [r for r in ratios if not r.get("excluded")]
    x = np.array([r["log_ratio"] for r in used], dtype=float)
    k, (lo_m, hi_m) = len(x), EQ_MARGIN_LOG
    out = {"k": k, "n_excluded": len(ratios) - k, "excluded_reasons": [r.get("reason") for r in ratios if r.get("excluded")],
           "excluded_details": [r.get("detail") for r in ratios if r.get("excluded")],
           "alpha": alpha, "confidence": 1 - 2 * alpha, "margin_log": [lo_m, hi_m],
           "mean_log_ratio": float(x.mean()) if k else None, "between_run_sd": float(x.std(ddof=1)) if k >= 2 else None}
    if k < EQ_MIN_RUNS:
        return {**out, "verdict": "not_testable", "outcome3": "not_testable",
                "reason": f"{k} usable run(s); the across-run interval needs at least {EQ_MIN_RUNS}",
                "df": None, "se": None, "interval": None, "oc": None}
    se, c = out["between_run_sd"] / math.sqrt(k), t_ppf(1 - alpha, k - 1)
    ci = [out["mean_log_ratio"] - c * se, out["mean_log_ratio"] + c * se]

    def p_pass(mu):
        if se == 0:
            return float(lo_m < mu < hi_m)
        return max(0.0, _norm_cdf((hi_m - c * se - mu) / se) - _norm_cdf((lo_m + c * se - mu) / se))

    inside = lo_m < ci[0] and ci[1] < hi_m
    outcome3 = "pass" if inside else "fail" if ci[1] <= lo_m or ci[0] >= hi_m else "inconclusive"
    return {**out, "verdict": "pass" if inside else "fail", "outcome3": outcome3, "df": k - 1, "se": se, "t_crit": c,
            "interval": ci, "oc": {f"{r:.2f}": p_pass(math.log(r)) for r in OC_RATIOS}}


# ---------------------------------------------------------------------------------------------- B1.8a condition states
B18A_TARGET = 0.80 ** (1 / 10)  # per-condition TOST power at true r = 0 (family m10)
STOP_KEY = "b18a_stop"  # doc-level session stop record: runner.post_checks writes it at the error stop or the abort
TOPUP_KEY = "b18a_topup"  # doc-level top-up decision record: topup_plan's result, stored when the decision is made
TOPUP_MIN, TOPUP_K_MAX, TOPUP_MULT = 2, 20, 3  # top-up: +2 at least, total k <= 3 x planned; underpowered past k 20
POWER_JSON, POWER_VARIANT = "data/v2/validation_power.json", "L10_potvinB"


def planned_containers(path=None) -> dict[str, int]:
    """Planned containers per GPU: variant L10_potvinB (alpha 0.0294, L = 10, family m10) of validation_power.json."""
    import json
    from pathlib import Path

    p = Path(path) if path else Path(__file__).resolve().parent.parent / POWER_JSON
    return {g: int(k) for g, k in json.loads(p.read_text())["variants"][POWER_VARIANT]["summary"]["m10"]["k"].items()}


def _potvin_power(within: float, between: float, k: int) -> float:
    """TOST power at alpha 0.0294 and true r = 0 with k containers of per-run SD sqrt(within^2 + between^2)."""
    from analysis.validation_power import tost_power  # local import: analysis imports this module; not in the image

    sd = math.sqrt(within ** 2 + between ** 2)
    return 1.0 if sd == 0 else tost_power(sd / math.sqrt(k), k - 1, alpha=S.B18A_ALPHA)


def condition_state(ratios: list[dict], planned_k: int, topped_up: bool, stopped: bool = False,
                    first_look_final: bool | None = None) -> dict:
    """B1.8a state of one (GPU, load) condition over its usable hosts' log ratios (Potvin Method B, two looks).

    NONEQUIV (terminal): the first prefix k = 3..n of `ratios` (in the order given: run order) whose 90% interval (t at
    0.95) lies wholly outside the margin; `noneq_at_k` is that k and `noneq_interval` its interval (else the interval
    at the current k). Once hit it wins over PASS, PENDING and FAIL, as in analysis/two_stage_sim.py.
    PASS: at the planned k, or once the top-up decision is made, the 94.12% interval (alpha 0.0294) lies inside.
    FAIL: `topped_up` (the top-up ran, was refused by the cap, or the GPU is underpowered) and neither of the above;
    or at the planned k when the power at the observed SD already meets B18A_TARGET (the first look is final); or,
    under a session stop (`stopped`), any condition short of its planned k ("stopped_short", owner decision 2), and
    one at its planned k awaiting a top-up, which can then never run ("stopped_awaiting_topup").
    PENDING: otherwise, never FAIL at an interim k; at the planned k it is `awaiting_topup`.
    The observed SD (B1.8a top-up step 1): w = RMS of the runs' within-run SEs (`se`, 0 if absent), between-host SD
    sqrt(max(0, s^2 - w^2)); condition_verdicts sets `first_look_final` per GPU (the larger SD over its loads, every
    load powered), as analysis/two_stage_sim.py does. The fields of equivalence_over_runs are at alpha 0.0294."""
    eq, ne = equivalence_over_runs(ratios, alpha=S.B18A_ALPHA), equivalence_over_runs(ratios, alpha=TOST_ALPHA)
    k, (lo_m, hi_m) = eq["k"], EQ_MARGIN_LOG
    used = [r for r in ratios if not r.get("excluded")]
    w = math.sqrt(sum((r.get("se") or 0.0) ** 2 for r in used) / len(used)) if used else 0.0
    noneq_at_k, noneq_iv = None, ne["interval"]
    for j in range(EQ_MIN_RUNS, k + 1):  # every prefix of the usable runs, in run order
        iv = ne["interval"] if j == k else equivalence_over_runs(used[:j], alpha=TOST_ALPHA)["interval"]
        if iv[1] < lo_m or iv[0] > hi_m:
            noneq_at_k, noneq_iv = j, iv
            break
    out = {**eq, "noneq_interval": noneq_iv, "noneq_at_k": noneq_at_k, "planned_k": planned_k, "topped_up": topped_up,
           "awaiting_topup": False, "within_se_rms": w, "between_sd_hat": None, "power_at_sd": None, "state_reason": None}
    first_look = k >= max(planned_k, EQ_MIN_RUNS)
    if first_look:
        out["between_sd_hat"] = math.sqrt(max(0.0, eq["between_run_sd"] ** 2 - w ** 2))
        out["power_at_sd"] = _potvin_power(w, out["between_sd_hat"], k)
    if noneq_at_k is not None:
        return {**out, "state": "NONEQUIV", "state_reason": "90% interval wholly outside the margin"}
    if eq["verdict"] == "pass" and (first_look or topped_up):
        return {**out, "state": "PASS"}
    if stopped and k < planned_k:
        return {**out, "state": "FAIL", "state_reason": "stopped_short"}
    if topped_up:
        return {**out, "state": "FAIL", "state_reason": "equivalence not demonstrated"}
    if not first_look:
        return {**out, "state": "PENDING"}
    final = out["power_at_sd"] >= B18A_TARGET if first_look_final is None else first_look_final
    if final:
        return {**out, "state": "FAIL", "state_reason": "equivalence not demonstrated"}
    if stopped:
        return {**out, "state": "FAIL", "state_reason": "stopped_awaiting_topup"}
    return {**out, "state": "PENDING", "awaiting_topup": True}


_GPU_NAME_ALIASES = {"A10": ("A10", "A10G")}  # Modal's A10 class is the A10G (nvidia-smi "NVIDIA A10G")


def gpu_name_matches(label: str, name: str) -> bool:
    """Is `name` (nvidia-smi's GPU name, e.g. "Tesla T4", "NVIDIA A100-SXM4-40GB") the plan's GPU `label`? By whole
    tokens: every "-"-separated token of the label (A100-40GB: "A100" and "40GB") must be a token of the name (split on
    anything not a letter or digit), so "A10" never matches "A100", "L4" never matches "L40S", and an 80GB A100 is not
    the A100-40GB. The A10 label also accepts "A10G"."""
    toks = set(re.split(r"[^A-Z0-9]+", name.upper()))
    return all(any(a in toks for a in _GPU_NAME_ALIASES.get(t, (t,))) for t in label.upper().split("-"))


def _run_region(e: dict) -> str | None:
    """The recorded GPU region of a run: the fixed container's response regions, else the probe's gpu_region."""
    regs = ((e.get("where") or {}).get("fixed") or {}).get("regions") or []
    return ",".join(regs) if regs else (e.get("regions") or {}).get("gpu_region")


def b18a_containers(doc: dict, gpu: str) -> dict:
    """The B1.8a containers of one GPU, keyed by container_index (else by host: container_ids, else "entry <i>"), in
    the order their first record was stored. Records are grouped by container_index and host, as analyse_b18a pairs
    them: a container_index run on several hosts (a --resume rerun after a failed host left a partial phase) is the
    one host group with every load phase recorded, the others listed in `superseded` (two complete host groups of
    one index raise). Per container: `label` (the host), `loads` {load: [paired, ...]},
    `complete` (every load phase recorded) and `status`, decided over all its entries (one container is one replicate
    across its two loads; addendum item 4): "excluded" (a stored exclusion record, a GPU region other than us-west, or
    a paired exclusion; `reason` must be one of specs.B18A_REASONS, free text in `detail`), else "error" (an analysis
    error), else "pending" (recorded, not analysed yet), else "usable". Only protocol B1.8a records of 660 s phases
    (duration_s == specs.B18A_PHASE_S) are read: legacy entries (no protocol) and any other run length never are."""
    groups: dict = {}
    for i, e in enumerate(doc.get("gpus", {}).get(gpu, {}).get("validation", [])):
        if e.get("protocol") != S.B18A_PROTOCOL or e.get("duration_s") != S.B18A_PHASE_S:
            continue
        ci = e.get("container_index")
        host = ",".join(((e.get("where") or {}).get("fixed") or {}).get("container_ids") or [])
        label = host or (f"container {ci}" if ci is not None else f"entry {i}")
        c = groups.setdefault((ci if ci is not None else label, host),
                              {"label": label, "loads": {}, "status": "usable", "reason": None, "detail": None,
                               "_err": False, "_pend": False})
        if e.get("excluded"):
            why = (e.get("reason"), e.get("detail"))
        elif _run_region(e) != S.B18A_REGION:
            why = ("region", f"recorded GPU region {_run_region(e)}")
        elif (e.get("paired") or {}).get("excluded"):
            why = (e["paired"].get("reason"), e["paired"].get("detail"))
        elif (e.get("pit") or {}).get("excluded"):  # cross-fit found no other load phase: "incomplete_trace"
            why = (e["pit"].get("reason"), e["pit"].get("detail"))
        else:
            why = None
            if e.get("paired"):
                c["loads"].setdefault(e.get("load"), []).append(e["paired"])
            else:
                c["_err" if e.get("b18_error") else "_pend"] = True
                c["loads"].setdefault(e.get("load"), [])
        if why is not None:
            if why[0] not in S.B18A_REASONS:
                raise ValueError(f"{gpu} container {ci}: exclusion reason {why[0]!r} is not a registered cause "
                                 f"{S.B18A_REASONS}; put free text in `detail`")
            c["loads"].setdefault(e.get("load"), [])
            if c["status"] != "excluded":
                c["status"], c["reason"], c["detail"] = "excluded", why[0], why[1]
    for c in groups.values():
        if c["status"] != "excluded":
            c["status"] = "error" if c.pop("_err") else "pending" if c["_pend"] else "usable"
        c.pop("_err", None)
        c.pop("_pend", None)
        c["complete"] = all(ld in c["loads"] for ld in S.VALIDATION_LOADS)
    out: dict = {}
    for key in dict.fromkeys(k for k, _ in groups):
        gs = [c for (k, _), c in groups.items() if k == key]
        full = [c for c in gs if c["complete"]]
        if len(full) > 1:
            raise ValueError(f"{gpu} container {key}: complete B1.8a records on {len(full)} hosts "
                             f"({', '.join(c['label'] for c in full)}); one container index is one container")
        chosen = full[0] if full else gs[-1]
        out[key] = {**chosen, "superseded": [c["label"] for c in gs if c is not chosen]}
    return out


def _before_stop(doc: dict, gpu: str, ci) -> bool:
    """Does container `ci` of `gpu` count under the doc's stop record? Every container counts without a stop (or under
    one stored without `last_index`); under one, only those up to the GPU's last container_index at the stop."""
    last = (doc.get(STOP_KEY) or {}).get("last_index")
    return last is None or not isinstance(ci, int) or ci <= last.get(gpu, -1)


def _exhausted(cont: dict, pk: int, start: int = 0) -> bool:
    """Every planned container (indices start..pk - 1; a top-up's are its own range) and the one replacement each
    excluded or errored one calls for (pk + j) have both load phases recorded and analysed (B1.8a top-up step 3): the
    GPU will get no further containers."""
    def done(ci):
        return ci in cont and cont[ci]["complete"] and cont[ci]["status"] != "pending"

    if not all(done(ci) for ci in range(start, pk)):
        return False
    bad = sum(cont[ci]["status"] in ("excluded", "error") for ci in range(start, pk))
    return all(done(pk + j) for j in range(bad))


def condition_verdicts(doc: dict, planned_k: dict[str, int] | None = None) -> dict[str, dict]:
    """condition_state per B1.8a condition (GPU, load), keyed "<GPU> load=<load>". Only entries with protocol B1.8a
    count; legacy entries are ignored here (b18_report reads them). The containers come from b18a_containers: an
    excluded container (reason "region" for a GPU region other than us-west) is listed as excluded in both of its
    GPU's conditions and forms no condition of its own; a container with an analysis error or still pending analysis
    gives no value at either load (abort.check_analysis_errors counts the errors). One value per container and load:
    repeated entries are averaged. planned_k: per GPU, None reads L10_potvinB. Once a GPU's planned containers and
    their one-time replacements have all run (`replacements_exhausted`), it is analysed with the usable containers it
    has (planned_k = that k, registered_k = the plan); below 3 the condition is NOT_TESTABLE (gpu_verdicts None).
    Under a session stop (doc[STOP_KEY]) every planned condition is listed, judged only on the containers up to the
    stop (its `last_index`; a container recorded later never counts), those short of their planned k FAIL
    ("stopped_short"), and those at it awaiting a top-up FAIL ("stopped_awaiting_topup").
    The stored top-up decision (doc[TOPUP_KEY], topup_plan's result; `topup` per condition: its GPU's status) sets
    topped_up. "refused" (the cap) or "underpowered": topped_up now, so a condition that did not pass is FAIL
    ("topup_refused" or "underpowered"). "topup": a condition that was PASS or NONEQUIV at the first look (its
    containers before the top-up's start_index) keeps that state; the others are judged on all their containers at
    the planned plus top-up k (the usable k they have once the top-up containers and their one-time replacements have
    all run), PENDING below it and topped_up at it."""
    pk = planned_containers() if planned_k is None else planned_k
    stopped = bool(doc.get(STOP_KEY))
    top = (doc.get(TOPUP_KEY) or {}).get("gpus", {})
    groups: dict = {}
    exhausted: dict = {}
    top_exh: dict = {}
    for gpu in doc.get("gpus", {}):
        cont = {k: c for k, c in b18a_containers(doc, gpu).items() if _before_stop(doc, gpu, k)}
        rec = top.get(gpu) or {}
        if rec.get("status") == "topup":
            top_exh[gpu] = _exhausted(cont, rec["start_index"] + rec["extra_k"], rec["start_index"])
        for key, c in cont.items():
            if c["status"] in ("error", "pending"):
                continue
            ex = c["status"] == "excluded"
            for load in (S.VALIDATION_LOADS if ex else c["loads"]):
                groups.setdefault((gpu, load), []).append(
                    (key, c["label"], {"excluded": True, "reason": c["reason"], "detail": c["detail"]} if ex
                     else c["loads"][load]))
        if cont:
            exhausted[gpu] = _exhausted(cont, pk[gpu])
    if stopped:
        for gpu in pk:
            for load in S.VALIDATION_LOADS:
                groups.setdefault((gpu, load), [])
    per = {}
    for (gpu, load), rows in groups.items():
        # Run order for the NONEQUIV prefixes: by container_index when every container carries it (B1.8a records
        # from Task 3 on; it increases in run order on every GPU), otherwise the entries' stored order.
        if all(isinstance(key, int) for key, _, _ in rows):
            rows = sorted(rows, key=lambda r: r[0])
        vals = []
        for _, _, rs in rows:
            if isinstance(rs, dict):
                vals.append(rs)
                continue
            v = {"log_ratio": float(np.mean([r["log_ratio"] for r in rs])), "excluded": False}
            if all(r.get("se") is not None for r in rs):
                v["se"] = math.sqrt(sum(r["se"] ** 2 for r in rs)) / len(rs)
            vals.append(v)
        per[(gpu, load)] = ([label for _, label, _ in rows], vals, [key for key, _, _ in rows])

    def look_k(gpu, vals):
        k = sum(not v.get("excluded") for v in vals)
        return min(pk[gpu], k) if exhausted.get(gpu) else pk[gpu]

    first = {key: condition_state(vals, look_k(key[0], vals), False, stopped) for key, (_, vals, _) in per.items()}
    final = {}
    for gpu in dict.fromkeys(key[0] for key in per):  # the first look is per GPU: the larger SD over its loads, every load powered
        cs = [first.get((gpu, load)) for load in S.VALIDATION_LOADS]
        if all(c is not None and c["power_at_sd"] is not None for c in cs):
            b = max(c["between_sd_hat"] for c in cs)
            final[gpu] = all(_potvin_power(c["within_se_rms"], b, c["k"]) >= B18A_TARGET for c in cs)
    out = {}
    for (gpu, load), (hosts, vals, keys) in per.items():
        status = (top.get(gpu) or {}).get("status")
        if status == "topup":
            st = _topup_state(top[gpu], vals, keys, look_k, gpu, stopped, top_exh.get(gpu, False))
        else:
            tu = status in ("refused", "underpowered")
            st = condition_state(vals, look_k(gpu, vals), tu, stopped, final.get(gpu, False))
            if tu and st["state_reason"] == "equivalence not demonstrated":
                st["state_reason"] = "topup_refused" if status == "refused" else "underpowered"
        st.update(registered_k=pk[gpu], replacements_exhausted=bool(exhausted.get(gpu)), topup=status)
        if exhausted.get(gpu) and st["k"] < EQ_MIN_RUNS:
            st.update(state="NOT_TESTABLE", state_reason=f"{st['k']} usable container(s) after replacement; the "
                                                         f"across-run interval needs at least {EQ_MIN_RUNS}")
        out[f"{gpu} load={load}"] = {"gpu": gpu, "load": load, "hosts": hosts, **st}
    return out


def _topup_state(rec: dict, vals: list[dict], keys: list, look_k, gpu: str, stopped: bool, exhausted: bool) -> dict:
    """condition_state of one condition of a GPU whose top-up was planned (status "topup"): its first-look state
    (containers before rec["start_index"]) if that was PASS or NONEQUIV, else the second look over all its containers
    at rec["k"] + rec["extra_k"] (the usable k once the top-up is exhausted, if fewer), topped_up when reached."""
    v1 = [v for key, v in zip(keys, vals) if isinstance(key, int) and key < rec["start_index"]]
    st = condition_state(v1, look_k(gpu, v1), False, stopped, False)
    if st["state"] in ("PASS", "NONEQUIV"):
        return st
    k = sum(not v.get("excluded") for v in vals)
    target = rec["k"] + rec["extra_k"]
    lk = min(target, k) if exhausted else target
    return condition_state(vals, lk, k >= lk, stopped, False)


def topup_plan(doc: dict, power_json, budget_usd: float | None, spent_usd: float) -> dict:
    """The B1.8a one-stage top-up (internal-pilot re-estimate, Potvin Method B), decided once every planned condition
    has had its first look (condition_verdicts: none PENDING short of its planned k). Per GPU (planned k from
    `power_json`, variant L10_potvinB; None reads the registered file), "status":
    - "not_testable": a condition is NOT_TESTABLE (fewer than 3 usable containers): no top-up, no cost;
    - "none": no condition awaits a top-up (PASS, NONEQUIV or a final first look);
    - else the between-host SD is re-estimated as the larger over its loads of between_sd_hat, and required_k is the
      smallest k above the usable k at which every load meets B18A_TARGET (_potvin_power: tost_power at alpha 0.0294,
      as analysis/validation_power.py and two_stage_sim.py); "underpowered" when no k <= TOPUP_K_MAX (20) does (no
      top-up, no cost); otherwise "topup" to the total k min(max(required_k, usable k + TOPUP_MIN), TOPUP_MULT x
      planned k), as two_stage_sim.py (the plan's cap min(budget, 3 x planned k)): extra_k = that total - usable k
      containers from start_index (one past the GPU's last container_index, replacements included).
    All or none: the top-ups run (`runs`) only if their total cost (plan.b18a_item cost, the B1.8a billing formula)
    is at most budget_usd (None: specs.B18A_BUDGET_USD) minus spent_usd (required: the billed B1.8a spend so far, from
    the ledger); otherwise none runs and those GPUs are "refused" (their conditions "topup_refused"). `extra_k`:
    {gpu: k or "underpowered"} for every GPU that needed one. A session stop means no top-up. The decision is made once:
    a doc that already stores one (TOPUP_KEY) is refused. plan.b18a_topup_plan turns the result into run items; runs
    only after the owner's go-ahead at cost_usd."""
    from modal_profiling import plan as P  # local import: plan imports this module lazily too

    if doc.get(TOPUP_KEY):
        raise ValueError("the B1.8a top-up is decided once (one stage, no second re-estimate); this doc stores it")
    pk = planned_containers(power_json)
    budget = S.B18A_BUDGET_USD if budget_usd is None else float(budget_usd)
    out = {"budget_usd": budget, "spent_usd": float(spent_usd), "remaining_usd": budget - float(spent_usd),
           "planned_k": dict(pk), "alpha": S.B18A_ALPHA, "target_power": B18A_TARGET, "k_max": TOPUP_K_MAX,
           "min_extra": TOPUP_MIN, "max_multiple": TOPUP_MULT, "stored": False, "decided": False, "reason": None,
           "runs": False, "cost_usd": 0.0, "extra_k": {}, "gpus": {}}
    if doc.get(STOP_KEY):
        return {**out, "reason": f"session stopped ({doc[STOP_KEY].get('reason')}): no top-up can run"}
    cv = condition_verdicts(doc, pk)
    short = [f"{g} load={ld}" for g in pk for ld in S.VALIDATION_LOADS
             if f"{g} load={ld}" not in cv or (cv[f"{g} load={ld}"]["state"] == "PENDING"
                                               and not cv[f"{g} load={ld}"]["awaiting_topup"])]
    if short:
        return {**out, "reason": f"not every condition has had its first look: {short}"}
    for g in pk:
        cs = [cv[f"{g} load={ld}"] for ld in S.VALIDATION_LOADS]
        last = max(e["container_index"] for e in doc["gpus"][g]["validation"]
                   if e.get("protocol") == S.B18A_PROTOCOL and isinstance(e.get("container_index"), int))
        r = {"status": "none", "k": min(c["k"] for c in cs), "planned_k": pk[g], "between_sd_hat": None,
             "within_se_rms": {str(c["load"]): c["within_se_rms"] for c in cs}, "required_k": None, "extra_k": 0,
             "start_index": last + 1, "cost_usd": 0.0, "reason": None}
        if any(c["state"] == "NOT_TESTABLE" for c in cs):
            r.update(status="not_testable", reason="fewer than 3 usable containers")
        elif any(c["awaiting_topup"] for c in cs):
            b = max(c["between_sd_hat"] for c in cs)
            req = next((k for k in range(r["k"] + 1, TOPUP_K_MAX + 1)
                        if all(_potvin_power(c["within_se_rms"], b, k) >= B18A_TARGET for c in cs)), None)
            r.update(between_sd_hat=b, required_k=req)
            if req is None:
                r.update(status="underpowered", reason=f"required k > {TOPUP_K_MAX} (the registered grid)")
            else:
                n = min(max(req, r["k"] + TOPUP_MIN), TOPUP_MULT * pk[g]) - r["k"]
                r.update(status="topup", extra_k=n,
                         cost_usd=sum(P.b18a_item(g, r["start_index"] + j).cost_usd() for j in range(n)))
            out["extra_k"][g] = r["extra_k"] if r["status"] == "topup" else "underpowered"
        out["gpus"][g] = r
    cost = sum(r["cost_usd"] for r in out["gpus"].values() if r["status"] == "topup")
    runs = 0 < cost <= out["remaining_usd"]
    if cost > 0 and not runs:
        for r in out["gpus"].values():
            if r["status"] == "topup":
                r.update(status="refused", reason=f"all-or-none top-up ${cost:.2f} over the "
                                                  f"${out['remaining_usd']:.2f} left under the ${budget:.2f} cap")
    return {**out, "decided": True, "runs": runs, "cost_usd": cost}


def gpu_verdicts(doc: dict, conditions: dict | None = None) -> dict[str, bool | None]:
    """Family verdict per GPU (with validation runs, or with a B1.8a condition): False if any condition is NONEQUIV or
    FAIL, True only if every condition is PASS, otherwise None (pending, or no B1.8a runs). None never aborts."""
    cv = condition_verdicts(doc) if conditions is None else conditions
    gpus = [g for g, x in doc.get("gpus", {}).items() if x.get("validation")]
    gpus += [c["gpu"] for c in cv.values() if c["gpu"] not in gpus]
    out = {}
    for gpu in dict.fromkeys(gpus):
        st = [c["state"] for c in cv.values() if c["gpu"] == gpu]
        out[gpu] = False if {"NONEQUIV", "FAIL"} & set(st) else (True if st and all(s == "PASS" for s in st) else None)
    return out


def b18a_seeds(gpu: str, load: float, run_index: int) -> tuple[int, str]:
    """(arrival seed, PIT seed base) of one B1.8a load phase (addendum items 8(b) and 9; round tag "r2" from addendum
    3, the restart): the arrival seed is derive_seed(f"validate:r2:{gpu}:{load}", "run", run_index); PIT draw i (and
    jitter replication i of the paired ratio) uses derive_seed(base, "stability", i) with base
    f"validate:r2:{gpu}:{load}:{run_index}". The pilot's records store their own (untagged) seeds. The legacy runs
    used base "validate", shared by every run."""
    from capacitybench.schema import derive_seed

    return derive_seed(f"validate:r2:{gpu}:{load}", "run", run_index), f"validate:r2:{gpu}:{load}:{run_index}"


def next_run(prior_entries: list[dict], gpu: str | None = None, container_index: int | None = None):
    """Legacy (gpu None): (run_index, arrival seed) for the next validation run of one GPU, one past the highest stored
    run_index (entries from before run_index was recorded, all seed 7, do not count), seed
    derive_seed("validate", "run", run_index); both loads rescale that one draw.
    B1.8a (gpu and container_index given): (run_index, {load: (arrival seed, PIT seed base)}) with run_index =
    container_index, one seed pair per (GPU, load, run index) from b18a_seeds."""
    from capacitybench.schema import derive_seed

    if gpu is not None:
        if container_index is None or container_index < 0:
            raise ValueError("a B1.8a run needs its container_index (the plan item's)")
        return container_index, {ld: b18a_seeds(gpu, ld, container_index) for ld in S.VALIDATION_LOADS}
    idx = max([e["run_index"] for e in prior_entries if e.get("run_index") is not None] + [-1]) + 1
    return idx, derive_seed("validate", "run", idx)


def apply_b18(entry: dict, other: dict | None = None) -> dict:
    """R13: the old point check is kept as `ok_point`; `ok` is None on a single run (not decided per run: the family
    verdict over k runs is gpu_verdicts). Stores the mechanism check, the PIT and the paired log ratio. A B1.8a record
    uses its own seed base (pit_seed_base) for the paired jitter replications; its cross-fitted PIT needs the drift
    law of the other containers, so it is computed over the whole validation by b18a_pits (here it is marked
    deferred, or excluded with reason "incomplete_trace" when `other`, the other load phase of its container, is
    None). A legacy record keeps the B1.8 in-run PIT. A B1.8a record's paired ratio (the decision) is computed first,
    and each diagnostic (the mechanism check, the PIT) is guarded on its own: one that raises stores {"error": ...} in
    its own field and never fails the record, so it never becomes b18_error. Mutates and returns entry."""
    entry["ok_point"] = entry.get("ok_point", entry["ok"])
    fifo = clock_line(entry)  # B1.8a: fitted once, shared by the three checks; None for a legacy record
    if entry.get("protocol") == S.B18A_PROTOCOL:
        base = pit_seed_base(entry)
        entry["paired"] = paired_log_ratio(entry, fifo=fifo, seed_base=base)
        try:
            entry["mechanism"] = mechanism_check(entry, fifo=fifo)
        except Exception as ex:  # a diagnostic: reported, never decides
            entry["mechanism"] = {"error": repr(ex)}
        try:
            entry["pit"] = (pit_value(entry, fifo=fifo, seed_base=base) if other is None else
                            {"pit": None, "calibration": "crossfit", "excluded": False, "deferred": True,
                             "detail": "computed over the whole validation by b18a_pits "
                                       "(leave-one-container-out drift)"})
        except Exception as ex:
            entry["pit"] = {"pit": None, "calibration": "crossfit", "excluded": False, "error": repr(ex)}
    else:
        entry["mechanism"] = mechanism_check(entry, fifo=fifo)
        entry["pit"] = pit_value(entry, calibration="inrun", fifo=fifo)
        entry["paired"] = paired_log_ratio(entry, fifo=fifo)
    entry["ok"] = None
    return entry


def _kolmogorov_cdf(n: int, d: float) -> float:
    """P(D_n < d) for the one-sample two-sided KS statistic (Marsaglia, Tsang & Wang 2003, exact)."""
    if d <= 0:
        return 0.0
    if d >= 1:
        return 1.0
    k = int(n * d) + 1
    m, h = 2 * k - 1, k - n * d
    H = np.array([[1.0 if i - j + 1 >= 0 else 0.0 for j in range(m)] for i in range(m)])
    for i in range(m):
        H[i, 0] -= h ** (i + 1)
        H[m - 1, i] -= h ** (m - i)
    H[m - 1, 0] += (2 * h - 1) ** m if 2 * h - 1 > 0 else 0.0
    for i in range(m):
        for j in range(m):
            if i - j + 1 > 0:
                H[i, j] /= math.factorial(i - j + 1)
    s = np.linalg.matrix_power(H, n)[k - 1, k - 1]
    for i in range(1, n + 1):
        s = s * i / n
    return float(s)


def ks_uniform(values) -> dict:
    """Two-sided one-sample KS test against Uniform(0, 1), exact p-value."""
    x = np.sort(np.asarray(values, dtype=float))
    n = len(x)
    i = np.arange(1, n + 1)
    d = float(max((i / n - x).max(), (x - (i - 1) / n).max()))
    return {"n": n, "D": d, "p": 1.0 - _kolmogorov_cdf(n, d)}


def pooled_pit_ks(pits, alpha: float = PIT_ALPHA) -> dict:
    """B1.8 family-wise rule (legacy records, b18_report): one KS test against uniform over every condition's PIT."""
    r = ks_uniform(pits)
    return {**r, "alpha": alpha, "ok": bool(r["p"] >= alpha)}


def anderson_darling_uniform(u) -> float:
    """Anderson-Darling A^2 of u against U(0, 1): -n - (1/n) sum_i (2i - 1) [ln u_(i) + ln(1 - u_(n+1-i))]; inf when
    a value is 0 or 1."""
    x = np.sort(np.asarray(u, dtype=float))
    n = len(x)
    if n == 0:
        raise ValueError("Anderson-Darling needs at least one value")
    if x[0] <= 0 or x[-1] >= 1:
        return math.inf
    i = np.arange(1, n + 1)
    return float(-n - np.sum((2 * i - 1) * (np.log(x) + np.log1p(-x[::-1]))) / n)


def binomial_band(n: int, p: float, conf: float = 0.99) -> tuple[int, int]:
    """Central binomial band for one bin of a rank histogram (Talts et al.): (lo, hi) with lo the smallest x where
    P(X <= x) >= (1 - conf) / 2 and hi the smallest x where P(X <= x) >= (1 + conf) / 2, X ~ Bin(n, p)."""
    a, c, lo = (1 - conf) / 2, 0.0, None
    for x in range(n + 1):
        c += math.exp(math.lgamma(n + 1) - math.lgamma(x + 1) - math.lgamma(n - x + 1)
                      + x * math.log(p) + (n - x) * math.log1p(-p))
        if lo is None and c >= a:
            lo = x
        if c >= 1 - a:
            return lo, x
    return lo, n


def rank_histogram(u, bins: int = 10, conf: float = 0.99) -> dict:
    """Counts of u in `bins` equal bins, with each bin's central binomial band (the rank-histogram diagnostic)."""
    x = np.asarray(u, dtype=float)
    counts = np.histogram(x, bins=bins, range=(0.0, 1.0))[0]
    return {"bins": bins, "counts": [int(c) for c in counts], "conf": conf,
            "band_99": list(binomial_band(len(x), 1 / bins, conf)) if len(x) else None}


def pit_null_registered(path: str | None = None) -> dict:
    """The registered PIT values, `registered` of data/v2/pit_null.json (analysis/pit_null.py): `dispersion` (the
    secondary test's T_critical) and `diagnostics` (the report-only reference values: pooled ad_critical and
    ks_critical_d, per_load_ad_critical and per_load_ks_critical_d by load as strings, use_synthetic_critical)."""
    import json
    from pathlib import Path

    p = Path(path or PIT_NULL_JSON)
    p = p if p.is_absolute() else Path(__file__).resolve().parent.parent / p
    if not p.exists():
        raise RuntimeError(f"no registered PIT critical value: {p} is missing (python -m analysis.pit_null)")
    return json.loads(p.read_text())["registered"]


_ACKLAM = ((-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
            -3.066479806614716e+01, 2.506628277459239e+00),
           (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
            -1.328068155288572e+01),
           (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
            4.374664141464968e+00, 2.938163982698783e+00),
           (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00))


def norm_ppf(p) -> np.ndarray:
    """The standard normal quantile function: Acklam's rational approximation, refined by one Halley step on
    math.erfc (relative error about 1e-15 on (0, 1)). numpy only; p must lie strictly inside (0, 1)."""
    a, b, c, d = _ACKLAM
    q = np.atleast_1d(np.asarray(p, dtype=float))
    if np.any((q <= 0) | (q >= 1)):
        raise ValueError("norm_ppf needs 0 < p < 1")
    x = np.empty_like(q)
    lo, hi = q < 0.02425, q > 1 - 0.02425
    mid = ~(lo | hi)
    r = q[mid] - 0.5
    t = r * r
    x[mid] = ((((((a[0] * t + a[1]) * t + a[2]) * t + a[3]) * t + a[4]) * t + a[5]) * r /
              (((((b[0] * t + b[1]) * t + b[2]) * t + b[3]) * t + b[4]) * t + 1))
    for m, sign, pp in ((lo, 1.0, q[lo]), (hi, -1.0, 1 - q[hi])):
        t = np.sqrt(-2 * np.log(pp))
        x[m] = sign * ((((((c[0] * t + c[1]) * t + c[2]) * t + c[3]) * t + c[4]) * t + c[5]) /
                       ((((d[0] * t + d[1]) * t + d[2]) * t + d[3]) * t + 1))
    e = np.array([0.5 * math.erfc(-v / math.sqrt(2)) for v in x]) - q
    u = e * math.sqrt(2 * math.pi) * np.exp(x * x / 2)
    return x - u / (1 + x * u / 2)


def u_pooled_area(u) -> float:
    """The u-pooled area metric: the integral over (0, 1) of |G_n(x) - x|, G_n the empirical CDF of u (exact)."""
    x = np.concatenate([[0.0], np.sort(np.asarray(u, dtype=float)), [1.0]])
    n, area = len(x) - 2, 0.0
    for i in range(n + 1):
        lo, hi, c = x[i], x[i + 1], i / n
        if c <= lo:
            area += ((hi - c) ** 2 - (lo - c) ** 2) / 2
        elif c >= hi:
            area += ((c - lo) ** 2 - (c - hi) ** 2) / 2
        else:
            area += ((c - lo) ** 2 + (hi - c) ** 2) / 2
    return float(area)


def _pit_stats(u: np.ndarray) -> dict:
    return {"n": int(len(u)), "ad": anderson_darling_uniform(u), "ks": ks_uniform(u), "area": u_pooled_area(u),
            "mean_u_minus_half": float(u.mean() - 0.5), "histogram": rank_histogram(u)}


def _pit_rows(pits) -> list[dict]:
    rows = list(pits)
    if not rows or not all(isinstance(r, dict) and {"container", "load", "pit"} <= set(r) for r in rows):
        raise ValueError("the PIT family takes one {container, load, pit} row per container and load")
    keys = [(r["container"], r["load"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("one u per container and load: never average a container's PIT values (duplicate rows)")
    return rows


def pit_statistics(pits) -> dict:
    """The report-only PIT statistics over one {container, load, pit} row per container and load (never averaged):
    pooled and per load, Anderson-Darling and KS against U(0, 1), the u-pooled area, mean(u) - 0.5 and the rank
    histogram."""
    rows = _pit_rows(pits)
    u = np.array([float(r["pit"]) for r in rows])
    per = {str(ld): _pit_stats(np.array([float(r["pit"]) for r in rows if r["load"] == ld]))
           for ld in S.VALIDATION_LOADS if any(r["load"] == ld for r in rows)}
    return {"n": int(len(u)), "n_containers": len({r["container"] for r in rows}), "pooled": _pit_stats(u),
            "per_load": per}


def _judge(st: dict, ad_crit: float, ks_crit_d: float, alpha: float, ad_textbook: float, synthetic: bool) -> None:
    ks = st["ks"]
    st.update({"ad_reference_critical": float(ad_crit), "ad_reference_reject": bool(st["ad"] > ad_crit),
               "ad_textbook_critical": ad_textbook, "ad_reject_textbook": bool(st["ad"] > ad_textbook)})
    ks.update({"alpha": alpha, "reject_textbook": bool(ks["p"] < alpha), "basis": "synthetic" if synthetic else "textbook",
               "critical_d": float(ks_crit_d) if synthetic else None})
    ks["reference_reject"] = bool(ks["D"] > ks_crit_d) if synthetic else ks["reject_textbook"]


def pooled_pit(pits, registered: dict | None = None) -> dict:
    """The B1.8a PIT report-only diagnostics (preregistered; they never fail a condition or the validation and feed
    no verdict): pit_statistics, set against the reference critical values of the (mu, s) = (0, 0) synthetic null
    (`registered`["diagnostics"], else pit_null_registered). Pooled: AD against its reference value, KS at the textbook
    5% p-value, or against the reference D when use_synthetic_critical is true. Per load (Bonferroni over the loads,
    2.5% each): the same against the per-load values. The registered secondary test is dispersion_check."""
    out = pit_statistics(pits)
    reg, src = (registered, "given") if registered is not None else (pit_null_registered(), PIT_NULL_JSON)
    dg = reg["diagnostics"]
    syn = bool(dg["use_synthetic_critical"])
    _judge(out["pooled"], dg["ad_critical"], dg["ks_critical_d"], PIT_ALPHA, AD_TEXTBOOK_CRITICAL, syn)
    for ld, st in out["per_load"].items():
        _judge(st, dg["per_load_ad_critical"][ld], dg["per_load_ks_critical_d"][ld], PIT_PER_LOAD_ALPHA,
               AD_TEXTBOOK_CRITICAL_025, syn)
    return {**out, "role": "report_only", "decides": False, "critical_source": src}


def dispersion_statistic(pits) -> dict:
    """The registered secondary statistic: z = norm_ppf(u), centred within each condition (GPU, load), v = the pooled
    within-condition variance (sum of squares over sum of n - 1), T = |ln v|. Location-free by construction: a level
    bias per condition (the TOST's business) does not move it. v > 1: the measured p95s spread wider than the
    predictive (the predictive is too narrow); v < 1: too wide. Rows carry `gpu` (else one condition per load)."""
    rows = _pit_rows(pits)
    groups: dict = {}
    for r in rows:
        groups.setdefault((r.get("gpu"), r["load"]), []).append(float(r["pit"]))
    ss, df = 0.0, 0
    for us in groups.values():
        z = norm_ppf(us)
        ss += float(np.sum((z - z.mean()) ** 2))
        df += len(z) - 1
    if df < 1:
        raise ValueError("the dispersion statistic needs a condition with at least 2 values")
    v = ss / df
    return {"T": abs(math.log(v)), "v": v, "df": df, "n_conditions": len(groups),
            "direction": "predictive too narrow" if v > 1 else "predictive too wide"}


DISPERSION_CLAIMS = {True: "p95 level within +-10% and trace-to-trace spread consistent with measurement",
                     False: "p95 level within +-10% (the spread of p95 across traces is not consistent with "
                            "measurement: disclosed with its direction; the TOST verdict stands)"}


DISPERSION_Q = 0.95
DISPERSION_MC_DRAWS = 1_000_000
DISPERSION_MC_BASE = "pit_dispersion_critical"


@lru_cache(maxsize=None)
def dispersion_q95(df: int) -> float:
    """The 95th percentile of |ln(X / df)|, X ~ chi^2_df: T's null distribution when every condition's z values
    are iid N(0, sigma^2 = 1) and centred within the condition (df = values - conditions). Fixed-seed Monte Carlo of
    1,000,000 draws (default_rng(derive_seed('pit_dispersion_critical', 'stability', df))), inverted-CDF quantile;
    its Monte Carlo SE is under 0.1% of the value at df >= 12."""
    from capacitybench.schema import derive_seed  # local import: this module also runs inside the Modal image

    if int(df) != df or df < 1:
        raise ValueError(f"df must be a positive integer, got {df!r}")
    x = np.random.default_rng(derive_seed(DISPERSION_MC_BASE, "stability", int(df))).chisquare(int(df),
                                                                                               DISPERSION_MC_DRAWS)
    return float(np.quantile(np.abs(np.log(x / df)), DISPERSION_Q, method="inverted_cdf"))


def dispersion_critical(df: int, registered: dict | None = None) -> float:
    """T's critical value at the gatekept subset's df: T_crit(df) = dispersion_q95(df) x scale, scale = the
    registered T_critical (the synthetic null's, at the full design) / dispersion_q95(full-design df), so T_crit
    equals the registered value at the full design and grows as df falls."""
    d = (registered if registered is not None else pit_null_registered())["dispersion"]
    if d.get("T_critical") is None:
        raise RuntimeError("no registered dispersion critical value (the null arms disagreed; see pit_null.json)")
    return dispersion_q95(int(df)) * float(d["df_scale"])


def dispersion_check(pits, passed, registered: dict | None = None) -> dict:
    """The gatekept secondary test (registered): evaluated only on the rows of conditions (GPU, load) whose TOST
    passed (`passed`: a set of (gpu, load)). T (dispersion_statistic) against T_crit at those rows' df
    (dispersion_critical: values - conditions); a
    failure narrows the claim to the p95 level (DISPERSION_CLAIMS) with a disclosure. It never changes the TOST
    verdict, condition_state, gpu verdicts or the abort."""
    rows = [r for r in _pit_rows(pits) if (r.get("gpu"), r["load"]) in set(passed)]
    if not rows:
        return {"evaluated": False, "decides": False, "reason": "no condition passed the TOST"}
    reg = registered if registered is not None else pit_null_registered()
    st = dispersion_statistic(rows)
    crit = dispersion_critical(st["df"], reg)
    ok = bool(st["T"] <= crit)
    return {"evaluated": True, "decides": False, **st, "T_critical": crit,
            "T_critical_full_design": float(reg["dispersion"]["T_critical"]), "pass": ok,
            "conditions": sorted({(r.get("gpu"), r["load"]) for r in rows}, key=str), "claim": DISPERSION_CLAIMS[ok]}


def container_drift(pair, warmup_s: float = WARMUP_S, fifos: dict | None = None) -> float | None:
    """One container's phase drift, a statistic separate from the tested latency: the mean over the batch sizes both
    load phases ran in-run (inrun_handler_table; never start-up timings) of log(median handler time at the higher
    load / at the lower). None without a shared size. fifos: {load: fitted clock line} (else fitted here)."""
    recs = sorted(pair, key=lambda e: e["load"])
    tabs = [inrun_handler_table(e, warmup_s, fifos[e["load"]] if fifos is not None else None) for e in recs]
    shared = sorted(set(tabs[0]) & set(tabs[1]))
    return float(np.mean([math.log(tabs[1][b] / tabs[0][b]) for b in shared])) if shared else None


DRIFT_MIN_CONTAINERS = 3


def drift_law(ds) -> dict:
    """The drift law handed to a container's PIT draws, from the OTHER containers' drifts: d ~ N(mu, s^2), mu their
    mean, s their SD (n - 1). Fewer than DRIFT_MIN_CONTAINERS usable: no drift, flag set."""
    d = [float(x) for x in ds if x is not None]
    if len(d) < DRIFT_MIN_CONTAINERS:
        return {"mu": None, "s": None, "n": len(d), "flag": True}
    return {"mu": float(np.mean(d)), "s": float(np.std(d, ddof=1)), "n": len(d), "flag": False}


def phase_drift(pairs, warmup_s: float = WARMUP_S, fifos=None) -> dict:
    """The phase drift across containers, its own reported finding: container_drift per pair (loads 0.5, 0.8);
    mu_hat = mean d, s_hat = SD of d (n - 1), se = s_hat / sqrt(n). fifos: per container {load: line} (else fitted)."""
    all_d = [container_drift(pr, warmup_s, fifos[i] if fifos is not None else None) for i, pr in enumerate(pairs)]
    ds = [d for d in all_d if d is not None]
    n = len(ds)
    s_hat = float(np.std(ds, ddof=1)) if n > 1 else None
    return {"n_containers": n, "n_no_shared": len(all_d) - n, "d": ds, "mu_hat": float(np.mean(ds)) if n else None,
            "s_hat": s_hat, "se_mu": s_hat / math.sqrt(n) if s_hat is not None else None,
            "method": "per container, the mean over the batch sizes both load phases ran in-run (at least 5 "
                      "back-to-back batches after warm-up) of log(median handler time at the higher load / at the "
                      "lower); mean and SD (n - 1) across containers"}


def _b18a_pairs(doc: dict) -> dict:
    """The usable B1.8a load-phase pairs of a measurement file: {(gpu, container_index, host): {load: record}} for
    records recorded in us-west, not excluded, analysed without error, with a usable paired result; both loads. Under
    a stop record, only the containers up to the stop (_before_stop)."""
    out: dict = {}
    for gpu, g in doc.get("gpus", {}).items():
        for e in g.get("validation", []):
            if (e.get("protocol") != S.B18A_PROTOCOL or e.get("excluded") or e.get("container_index") is None
                    or "b18_error" in e or not e.get("paired") or e["paired"].get("excluded")
                    or _run_region(e) != S.B18A_REGION or not _before_stop(doc, gpu, e["container_index"])):
                continue
            host = ",".join(((e.get("where") or {}).get("fixed") or {}).get("container_ids") or [])
            out.setdefault((gpu, e["container_index"], host), {})[e.get("load")] = e
    return {k: v for k, v in out.items() if all(ld in v for ld in S.VALIDATION_LOADS)}


def b18a_pits(doc: dict, n_draws: int = PIT_MIN_DRAWS, warmup_s: float = WARMUP_S) -> int:
    """The B1.8a cross-fitted PITs over the whole validation (rerun on the full file; deterministic): every usable
    container's phase drift (container_drift), then each phase's PIT (pit_value) with the drift law of the OTHER
    containers (drift_law, leave one container out). Mutates the records' `pit` (an error is stored in it, never
    raised); returns the number of records handled."""
    pairs, lines, ds = _b18a_pairs(doc), {}, {}
    for key, pr in pairs.items():
        try:
            lines[key] = {ld: clock_line(e) for ld, e in pr.items()}
            ds[key] = container_drift(list(pr.values()), warmup_s, lines[key])
        except Exception:  # no drift from this container; its PIT below records the error
            lines[key], ds[key] = None, None
    n = 0
    for key, pr in pairs.items():
        law = drift_law([d for k, d in ds.items() if k != key])
        for ld, e in pr.items():
            other = next(x for l2, x in pr.items() if l2 != ld)
            try:
                fl = lines[key] or {}
                e["pit"] = pit_value(e, n_draws, warmup_s, fifo=fl.get(ld), other=other,
                                     other_fifo=fl.get(other["load"]), seed_base=pit_seed_base(e), drift=law)
            except Exception as ex:  # never lose a paid record: the PIT is a diagnostic, its error is stored
                e["pit"] = {"pit": None, "calibration": "crossfit", "excluded": False, "error": repr(ex)}
            n += 1
    return n


def _b18a_pit_rows(doc: dict) -> list[dict]:
    """One {gpu, container, load, pit} row per computed B1.8a PIT of the usable load-phase pairs (_b18a_pairs)."""
    return [{"gpu": gpu, "container": f"{gpu}:{ci}:{host}", "load": ld, "pit": e["pit"]["pit"]}
            for (gpu, ci, host), pr in _b18a_pairs(doc).items() for ld, e in pr.items()
            if (e.get("pit") or {}).get("pit") is not None]


def b18a_secondary(doc: dict, planned_k: dict[str, int] | None = None, registered: dict | None = None) -> dict:
    """The gatekept dispersion check of a measurement file (after b18a_pits): the rows of every computed PIT, tested
    only on the conditions condition_verdicts marks PASS (dispersion_check). Reporting only: no verdict reads it."""
    passed = {(v["gpu"], v["load"]) for v in condition_verdicts(doc, planned_k).values() if v["state"] == "PASS"}
    rows = _b18a_pit_rows(doc)
    if not rows:
        return {"evaluated": False, "decides": False, "reason": "no computed B1.8a PIT (run b18a_pits)"}
    return dispersion_check(rows, passed, registered)


PROFILES_JSON = "data/v2/profiles_measured.json"  # the graded rerank-std profile (runner.PROFILES_PATH)


def b18a_analysis(doc: dict, power_json=None, profiles=None, registered: dict | None = None,
                  budget_usd: float | None = None, spent_usd: float | None = None, n_sim: int = PIT_MIN_DRAWS,
                  n_boot: int = BOOT_N) -> dict:
    """Every B1.8a statistic of a stored measurement file, from the file alone (a session that ended early leaves its
    PITs deferred): on a copy of `doc` (never changed), b18a_pits, then the condition states and GPU
    verdicts (condition_verdicts, planned k from `power_json`), the gatekept dispersion test (b18a_secondary: T only
    on the conditions whose TOST passed, against dispersion_critical at that subset's df), the report-only pooled
    diagnostics (pooled_pit over every computed PIT), the phase drift, the end-to-end check per usable record and
    its per-condition summary (equivalence_over_runs at alpha 0.0294 over the containers in run order), and the
    top-up: the stored decision (TOPUP_KEY, "stored": True), else topup_plan at budget_usd and spent_usd (not decided
    without spent_usd). The end-to-end check reads the graded rerank-std profile in `profiles` (None:
    PROFILES_JSON): each GPU's latency_ms and overhead_blocking_ms, with the gap_model and handler_model the grader's
    own loader returns for it (generate_v2.profile_models; none means the folded table, as the grader). Reporting
    only: the PIT statistics, T and the end-to-end check never change a TOST verdict, condition state, GPU verdict
    or the abort."""
    import copy
    import json
    from pathlib import Path

    from capacitybench.generate_v2 import profile_models  # local import: this module also runs in the Modal image

    d = copy.deepcopy(doc)
    root = Path(__file__).resolve().parent.parent
    pk = planned_containers(power_json)
    reg = registered if registered is not None else pit_null_registered()
    b18a_pits(d)
    cv = condition_verdicts(d, pk)
    rows = _b18a_pit_rows(d)
    pairs, lines = _b18a_pairs(d), {}
    for key, pr in pairs.items():
        try:
            lines[key] = {ld: clock_line(e) for ld, e in pr.items()}
        except Exception:  # its end-to-end values below record the error; no drift from this container
            lines[key] = None
    ppath = Path(profiles) if profiles else root / PROFILES_JSON
    prof = json.loads(ppath.read_text())["rerank-std"]
    models = profile_models("rerank-std", ppath)
    e2e, by_cond = {}, {}
    for (gpu, ci, host), pr in sorted(pairs.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        for ld, e in sorted(pr.items()):
            name = f"{gpu}:{ci}:{host} load={ld}"
            try:
                g = prof["gpus"][gpu]
                r = end_to_end_check(e, {int(b): float(v) for b, v in g["latency_ms"].items()},
                                     float(g["overhead_blocking_ms"]), models.get("gap_model"), n_sim,
                                     n_boot=n_boot, fifo=(lines[(gpu, ci, host)] or {}).get(ld),
                                     handler_model=models.get("handler_model"))
            except Exception as ex:  # reported, never decides: an error is stored
                r = {"check": "end_to_end", "decides": False, "excluded": True, "reason": "error", "detail": repr(ex)}
            e2e[name] = r
            by_cond.setdefault(f"{gpu} load={ld}", []).append(r)
    ok = [(list(pr.values()), lines[k]) for k, pr in pairs.items() if lines[k] is not None]
    if spent_usd is None and not d.get(TOPUP_KEY):
        top = {"stored": False, "decided": False, "reason": "pass spent_usd (the billed B1.8a spend, from the ledger) "
                                                            "to size the top-up"}
    else:
        top = {**d[TOPUP_KEY], "stored": True} if d.get(TOPUP_KEY) else topup_plan(d, power_json, budget_usd, spent_usd)
    return {"conditions": cv, "gpu_verdicts": gpu_verdicts(d, cv), "pits": rows,
            "secondary": b18a_secondary(d, pk, reg),
            "diagnostics": pooled_pit(rows, reg) if rows else {"evaluated": False, "decides": False,
                                                               "reason": "no computed B1.8a PIT"},
            "phase_drift": phase_drift([p for p, _ in ok], WARMUP_S, [f for _, f in ok]),
            "end_to_end": e2e,
            "end_to_end_summary": {c: {**equivalence_over_runs(rs, alpha=S.B18A_ALPHA), "decides": False}
                                   for c, rs in by_cond.items()},
            "topup": top}


def b18_report(doc: dict, region: str = "us-west") -> dict:
    """Offline B1.8 verdicts for every pinned `region` validation entry that kept its batch records."""
    conds = []
    for gpu, g in doc.get("gpus", {}).items():
        for idx, e in enumerate(g.get("validation", [])):
            if e.get("protocol") == S.B18A_PROTOCOL or e.get("pinned_region") != region or not e.get("batches"):
                continue  # B1.8a records are reported by condition_verdicts and never pooled here
            conds.append({"gpu": gpu, "index": idx, "load": e["load"], "rate_rps": e["rate_rps"],
                          "ok_point": e.get("ok_point", e["ok"]),
                          "rel_error_point": e.get("rel_error"), **mechanism_check(e),
                          **pit_value(e, calibration="inrun")})
    fam = pooled_pit_ks([c["pit"] for c in conds])
    all_tost = all(c["ok_tost"] for c in conds)
    failed = sorted({c["gpu"] for c in conds if not c["ok_point"]})
    return {"conditions": conds, "family": fam, "all_tost_ok": all_tost, "b18_ok": bool(all_tost and fam["ok"]),
            "old_point_rule": {"failed_gpus": failed, "abort": len(failed) >= S.VALIDATION_FAIL_GPUS}}


def gap_report(gaps_ms: dict, bounds=GAP_BOUNDS_MS, expected: float = GAP_EXPECTED_OUTSIDE) -> dict:
    """Share of newly measured gaps outside the pre-registered envelope, against the ~20% expected at n = 9 (B1.8)."""
    lo, hi = bounds
    out = {k: v for k, v in gaps_ms.items() if not lo <= v <= hi}
    n = len(gaps_ms)
    return {"n": n, "n_outside": len(out), "share_outside": len(out) / n if n else None, "expected_share": expected,
            "bounds_ms": [float(lo), float(hi)], "outside": out, "gaps_ms": dict(gaps_ms)}


def new_uswest_gaps(doc: dict) -> dict:
    """us-west gaps from containers outside the pre-registered nine: O3 blocking gaps and validation hosts' in-run gaps
    (one per container, the median over all its back-to-back batches)."""
    out, hosts = {}, {}
    for gpu, g in doc.get("gpus", {}).items():
        o3 = (g.get("overhead") or {}).get("o3") or {}
        w = o3.get("where") or {}
        cids = w.get("o3_container_ids") or []
        if o3.get("blocking_ms") is not None and w.get("o3") == ["us-west"] and not set(cids) & PREREG_GAP_CONTAINERS:
            out[f"o3 {gpu} {','.join(cids)}"] = float(o3["blocking_ms"])
        for e in g.get("validation", []):
            cid = ",".join(((e.get("where") or {}).get("fixed") or {}).get("container_ids") or [])
            if e.get("excluded") or (e.get("paired") or {}).get("excluded"):
                continue  # an excluded phase (clock, container_change, ...) gives no gap
            if e.get("pinned_region") == "us-west" and e.get("batches") and cid and cid not in PREREG_GAP_CONTAINERS:
                arr, _, _ = run_trace(e)
                gaps = busy_gaps_ms(arr, e["batches"], clock_line(e, arr))
                hosts.setdefault(f"validation {gpu} {cid}", []).extend(gaps.tolist())
    out.update({k: float(np.median(v)) for k, v in hosts.items() if v})
    return out


# ---------------------------------------------------------------------------------------------- probes
def clumped(idc_10ms: float, share_sub_ms: float) -> bool:
    return bool(idc_10ms > 1.5 and share_sub_ms > 0.15)


def _idc(t_ms: np.ndarray, bin_ms: float) -> float:
    nb = int(t_ms[-1] // bin_ms)  # whole bins only
    c = np.bincount((t_ms[t_ms < nb * bin_ms] // bin_ms).astype(np.int64), minlength=nb)
    return float(c.var() / c.mean()) if nb and c.mean() > 0 else float("nan")


def inputplane_stats(times_s) -> dict:
    """In-container arrival statistics (B1.3 condition 2): IDC at 10 ms and 1 s, share of gaps under 1 ms, `clumped`.
    `not_contradicted` (R11) is the clumped flag, read by analysis/fit_subsecond.py --modal-probe."""
    t = np.sort(np.asarray(times_s, dtype=float))
    t_ms = (t - t[0]) * 1000
    i10, i1s = _idc(t_ms, 10.0), _idc(t_ms, 1000.0)
    sub = float(np.mean(np.diff(t_ms) < 1.0))
    c = clumped(i10, sub)
    return {"n": int(len(t)), "idc_10ms": i10, "idc_1s": i1s, "share_sub_ms": sub, "clumped": c, "not_contradicted": c}


def echo_container_stats(calls: list[dict]) -> dict:
    """Echo probe (Task 7), one container: the per-call overhead outside the handler, (t_recv - t_send) -
    (t_exit - t_entry), which needs no clock sync between client and container, and the handler time, in ms."""
    def summ(xs):
        xs = np.asarray(xs, dtype=float)
        return {"median": float(np.median(xs)), "p90": float(np.percentile(xs, 90)),
                "iqr": float(np.percentile(xs, 75) - np.percentile(xs, 25))}

    handler = [(c["t_exit"] - c["t_entry"]) * 1000 for c in calls]
    total = [(c["t_recv"] - c["t_send"]) * 1000 for c in calls]
    return {"n": len(calls), "outside_handler_ms": summ([t - h for t, h in zip(total, handler)]),
            "handler_ms": summ(handler), "round_trip_ms": summ(total),
            "container_ids": sorted({c.get("container_id") or "?" for c in calls})}


def wait_probe_summary(blocks: list[dict]) -> dict:
    """Per-level median of the per-block median gaps, their difference (10 minus 100), and whether the levels ran on
    different containers (then container and wait_ms are confounded)."""
    lv = {}
    for b in blocks:
        if b.get("median_gap_ms") is not None:
            lv.setdefault(b["wait_ms"], []).append(b["median_gap_ms"])
    med = {w: float(np.median(v)) for w, v in lv.items()}
    cids = {b["wait_ms"]: tuple(b.get("container_ids") or ()) for b in blocks}
    return {"median_gap_ms": {str(w): v for w, v in med.items()},
            "block_range_ms": {str(w): float(max(v) - min(v)) for w, v in lv.items()},
            "diff_10_minus_100_ms": med[10] - med[100] if 10 in med and 100 in med else None,
            "confounded_with_container": len(set(cids.values())) > 1}


def rearm_probe_summary(rounds: list[dict], queued: int = S.REARM_QUEUED, threshold_ms: float = S.REARM_THRESHOLD_MS,
                        min_rounds: int = S.REARM_MIN_ROUNDS) -> dict:
    """Per wait level, the median in-container gap (ms) from the end of a round's lone first batch to the start of its
    queued batch. A round counts only if it ran as exactly two batches on one container, sizes 1 then `queued` (the
    premise: the queued calls arrived while the first batch ran). rearm: the wait-100 median exceeds the wait-10 median
    by more than threshold_ms (the grader's rule); False: it does not (validate.simulate's); None: a level has fewer
    than min_rounds counted rounds."""
    gaps: dict = {}
    for r in rounds:
        bs = sorted({(x["container_id"], x["batch_id"]): x for x in r["replies"]}.values(), key=lambda b: b["start"])
        if [b["n"] for b in bs] == [1, queued] and bs[0]["container_id"] == bs[1]["container_id"]:
            gaps.setdefault(r["wait_ms"], []).append((bs[1]["start"] - bs[0]["end"]) * 1000)
    n = {w: sum(x["wait_ms"] == w for x in rounds) for w in sorted({x["wait_ms"] for x in rounds})}
    med = {w: float(np.median(v)) for w, v in gaps.items()}
    ok = all(len(gaps.get(w, [])) >= min_rounds for w in (10, 100))
    diff = med[100] - med[10] if 10 in med and 100 in med else None
    return {"median_gap_ms": {str(w): v for w, v in sorted(med.items())},
            "n_counted": {str(w): len(gaps.get(w, [])) for w in n}, "n_rounds": {str(w): k for w, k in n.items()},
            "diff_100_minus_10_ms": diff, "threshold_ms": threshold_ms,
            "rearm": bool(diff > threshold_ms) if ok and diff is not None else None}


def rearm3_summary(rounds: list[dict], margin_s: float = S.REARM3_ACCEPT_MARGIN_S,
                   min_rounds: int = S.REARM3_MIN_ROUNDS, min_containers: int = S.REARM3_MIN_CONTAINERS,
                   transport: tuple = S.REARM3_TRANSPORT_MS, t_field: str = "accepted",
                   full_transport: tuple | None = None) -> dict:
    """Design 3. A round counts if it ran as two batches on one container, sizes 1 then its queued count, and every
    queued call was accepted at least margin_s before the lead batch ended (wall clocks). Its gap is the in-container
    time (ms) from the lead batch's end to the queued batch's start. Per container: the median full and partial gap,
    and Delta = partial - full when each kind has at least min_rounds counted rounds. At max_batch_size REARM3_BATCH:
    per wait level the median Delta over containers, the OLS fit Delta = d0 + s * W over containers, the transport
    check (the wait-10 median inside `transport`), and grader_delta_ms, the per-level medians the grader is to use (None
    unless every level has at least min_containers Deltas). t_field: the per-call client times the premise check
    reads ("accepted" in design 3, "sent" in design 4). full_transport (design 4): the range the full-queued gap at
    REARM3_BATCH, pooled over waits, must lie in; outside it, grader_delta_ms is None (not representative)."""
    per: dict = {}
    n_rounds: dict = {}
    errors = [r for r in rounds if "error" in r]
    for r in (r for r in rounds if "error" not in r):
        key = f"{r['batch']}/{r['wait_ms']}"
        n_rounds[key] = n_rounds.get(key, 0) + 1
        bs = sorted({(x["container_id"], x["batch_id"]): x for x in r["replies"]}.values(), key=lambda b: b["start"])
        if not ([b["n"] for b in bs] == [1, r["queued"]] and bs[0]["container_id"] == bs[1]["container_id"]
                and max(r[t_field]) <= bs[0]["wend"] - margin_s):
            continue
        c = per.setdefault((r["batch"], r["wait_ms"], bs[0]["container_id"]), {"full": [], "partial": []})
        c[r["kind"]].append((bs[1]["start"] - bs[0]["end"]) * 1000)
    containers = []
    for (b, w, cid), c in sorted(per.items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][2]))):
        full = float(np.median(c["full"])) if c["full"] else None
        part = float(np.median(c["partial"])) if c["partial"] else None
        ok = len(c["full"]) >= min_rounds and len(c["partial"]) >= min_rounds
        containers.append({"batch": b, "wait_ms": w, "container_id": cid, "n_full": len(c["full"]),
                           "n_partial": len(c["partial"]), "full_ms": full, "partial_ms": part,
                           "delta_ms": part - full if ok else None})
    main_b = S.REARM3_BATCH
    d = [(x["wait_ms"], x["delta_ms"]) for x in containers if x["batch"] == main_b and x["delta_ms"] is not None]
    by_w = {}
    for w in S.REARM3_WAITS_MS:
        v = [y for ww, y in d if ww == w]
        by_w[str(w)] = ({"median": float(np.median(v)), "min": min(v), "max": max(v), "n": len(v)} if v
                        else {"median": None, "min": None, "max": None, "n": 0})
    fit = None
    if len({w for w, _ in d}) >= 2:
        X = np.column_stack([np.ones(len(d)), [w for w, _ in d]])
        y = np.array([v for _, v in d])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ beta
        dof = len(y) - 2
        s2 = float(res @ res / dof) if dof > 0 else float("nan")
        se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X))) if dof > 0 else [float("nan")] * 2
        fit = {"d0_ms": float(beta[0]), "slope": float(beta[1]), "se_d0_ms": float(se[0]), "se_slope": float(se[1]),
               "resid_sd_ms": float(np.sqrt(s2)), "n": len(y)}
    full_by_b = {}  # every size at the size control's wait (like for like), and the main size pooled over waits
    ctrl_w = {w for _, w in S.REARM3_SIZE_CTRL}
    groups = {str(b): (b, ctrl_w) for b in sorted({x["batch"] for x in containers})}
    groups[f"{main_b}_all_waits"] = (main_b, set(S.REARM3_WAITS_MS))
    for k, (b, ws) in groups.items():
        v = [x["full_ms"] for x in containers if x["batch"] == b and x["wait_ms"] in ws and x["n_full"] >= min_rounds]
        full_by_b[k] = {"median": float(np.median(v)) if v else None, "n": len(v)}
    m10 = by_w["10"]["median"] if by_w["10"]["n"] >= min_containers else None
    usable = all(by_w[str(w)]["n"] >= min_containers for w in S.REARM3_WAITS_MS)
    transport_ok = (transport[0] <= m10 <= transport[1]) if m10 is not None else None
    fm = full_by_b[f"{main_b}_all_waits"]["median"]
    full_ok = None if full_transport is None or fm is None else bool(full_transport[0] <= fm <= full_transport[1])
    grader = None
    if usable and full_ok is not False:  # registered: outside the transport range, shift every level by (in-run - probe) at wait 10
        shift = 0.0 if transport_ok else S.REARM3_INRUN_D10_MS - m10
        grader = {k: v["median"] + shift for k, v in by_w.items()}
    return {"n_rounds": n_rounds, "n_counted": {f"{b}/{w}": sum(len(c["full"]) + len(c["partial"])
                                                                for (bb, ww, _), c in per.items() if (bb, ww) == (b, w))
                                                for b, w in sorted({(bb, ww) for bb, ww, _ in per})},
            "containers": containers, "delta_by_wait": by_w, "fit": fit, "full_gap_by_batch": full_by_b,
            "transport_ms": list(transport), "transport_ok": transport_ok, "grader_delta_ms": grader,
            "full_transport_ms": list(full_transport) if full_transport else None, "full_transport_ok": full_ok,
            "errors": errors}


def main(argv=None) -> int:
    """Offline B1.8 report: python -m modal_profiling.validate --b18 data/measured/bge-reranker-v2-m3.json
    B1.8a, from the stored file alone: python -m modal_profiling.validate --b18a MEASURED_JSON --spent-usd X"""
    import argparse
    import json

    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--b18", metavar="MEASURED_JSON", help="measurement file to re-judge (read only)")
    mode.add_argument("--b18a", metavar="MEASURED_JSON", help="B1.8a analysis of a stored validation file (read only): "
                      "PITs, dispersion test, diagnostics, phase drift, end-to-end check, top-up (b18a_analysis)")
    ap.add_argument("--power", default=None, help="--b18a: power JSON with the planned k (default: the registered one)")
    ap.add_argument("--profiles", default=None, help=f"--b18a: graded profile JSON (default {PROFILES_JSON})")
    ap.add_argument("--budget-usd", type=float, default=None, help="--b18a: top-up cap (default specs.B18A_BUDGET_USD)")
    ap.add_argument("--spent-usd", type=float, default=None, help="--b18a: billed B1.8a spend so far, from the ledger")
    a = ap.parse_args(argv)
    if a.b18a:
        doc = json.load(open(a.b18a))
        print(json.dumps(b18a_analysis(doc, a.power, a.profiles, budget_usd=a.budget_usd, spent_usd=a.spent_usd),
                         indent=1))
        return 0
    doc = json.load(open(a.b18))
    print(json.dumps({"b18": b18_report(doc), "out_of_sample_gaps": gap_report(new_uswest_gaps(doc))}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
