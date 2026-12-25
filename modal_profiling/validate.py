"""Tier-1 validation helpers: simulate one fixed container behind a batching queue and compare p95.

This is a self-contained check of the measured table plus the overhead split, not the grader's simulator.
Pure Python + numpy; no Modal import.
"""
from __future__ import annotations

import bisect
import math
from typing import Literal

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
             nonblocking_ms: float = 0.0, jitter_ms=None) -> list[float]:
    """One container, FIFO batches: start when max_batch are queued or wait_ms after the oldest arrival.

    table_ms already holds the blocking overhead; the non-blocking part is added to every request's latency.
    jitter_ms (optional): one extra service time per batch, in batch order (B1.8 PIT draws).
    Returns per-request latency in ms.
    """
    lat, i, free_at, n, k = [], 0, 0.0, len(arrivals_s), 0
    while i < n:
        t_full = arrivals_s[i + max_batch - 1] if i + max_batch - 1 < n else float("inf")
        start = max(free_at, min(t_full, arrivals_s[i] + wait_ms / 1000))
        j = max(i + 1, min(bisect.bisect_right(arrivals_s, start, lo=i), i + max_batch))
        end = start + (interp(table_ms, j - i) + (jitter_ms[k] if jitter_ms is not None else 0.0)) / 1000
        k += 1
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


def _fifo(arrivals_s, batches):
    """Assign the scheduled arrivals to the container's batches in FIFO order; returns (batches, sizes, first index, clock offset).

    The offset maps client schedule time to container clock: the tightest bound min_k(start_k - last member's arrival).
    """
    b = np.asarray(batches, dtype=float)
    sizes = b[:, 2].astype(int)
    if sizes.sum() != len(arrivals_s):
        raise ValueError(f"batch sizes cover {sizes.sum()} requests, the run sent {len(arrivals_s)}")
    arr = np.asarray(arrivals_s, dtype=float)
    first = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    off = float(np.min(b[:, 0] - arr[first + sizes - 1]))
    return b, sizes, first, off


def _busy(arrivals_s, batches):
    """Pairs (k, k+1) where batch k+1's first request was already queued when batch k's handler ended."""
    b, sizes, first, off = _fifo(arrivals_s, batches)
    arr = np.asarray(arrivals_s, dtype=float)
    busy = arr[first[1:]] + off < b[:-1, 1]
    return b, sizes, busy


def busy_gaps_ms(arrivals_s, batches) -> np.ndarray:
    """The host's in-run blocking gaps: idle time between back-to-back batches (no wait for arrivals), in ms."""
    b, _, busy = _busy(arrivals_s, batches)
    return ((b[1:, 0] - b[:-1, 1]) * 1000)[busy]


def jitter_residuals_ms(arrivals_s, batches) -> np.ndarray:
    """Measured within-run jitter per back-to-back batch: gap minus the median gap, plus handler time minus the median
    handler time at that batch size."""
    b, sizes, busy = _busy(arrivals_s, batches)
    h = (b[:, 1] - b[:, 0]) * 1000
    med_h = {s: float(np.median(h[sizes == s])) for s in np.unique(sizes)}
    gaps = (b[1:, 0] - b[:-1, 1]) * 1000
    k = np.flatnonzero(busy)
    return (gaps[k] - np.median(gaps[k])) + (h[k] - np.array([med_h[s] for s in sizes[k]]))


def measured_requests(entry: dict, arrivals_s) -> tuple[np.ndarray, np.ndarray, str]:
    """(scheduled arrival s, client latency ms, source) for every request of one validation run.

    Runs from this commit on store `requests` [[t_sched_s, latency_ms], ...]. Older runs kept only the batch records:
    their per-request latency is rebuilt by FIFO assignment (container side: handler end - arrival), shifted by one
    constant so its nearest-rank p95 equals the recorded client p95 (the return path is not in the batch records).
    """
    if entry.get("requests"):
        r = np.asarray(entry["requests"], dtype=float)
        return r[:, 0], r[:, 1], "requests"
    b, sizes, first, off = _fifo(arrivals_s, entry["batches"])
    arr = np.asarray(arrivals_s, dtype=float)
    lat = (np.repeat(b[:, 1], sizes) - arr - off) * 1000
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


def _inrun_handlers(entry: dict, warmup_s: float):
    """(sizes, handler ms) of the back-to-back batches (queued behind their predecessor) that start after warm-up."""
    arr = poisson_arrivals(entry["rate_rps"], S.VALIDATION_S, entry["seed"])
    b, sizes, _, off = _fifo(arr, entry["batches"])
    _, _, busy = _busy(arr, entry["batches"])
    keep = np.concatenate([[False], busy]) & (b[:, 0] - off >= warmup_s)  # start on the client's schedule clock
    return sizes[keep], ((b[:, 1] - b[:, 0]) * 1000)[keep]


def inrun_handler_table(entry: dict, warmup_s: float = WARMUP_S) -> dict[int, float]:
    """Median handler ms per batch size from back-to-back batches after warm-up; sizes with < 5 batches are omitted."""
    sizes, h = _inrun_handlers(entry, warmup_s)
    return {int(s): float(np.median(h[sizes == s])) for s in np.unique(sizes) if np.sum(sizes == s) >= INRUN_MIN_BATCHES}


def profile_check(entry: dict, profile_table: dict[int, float], warmup_s: float = WARMUP_S) -> dict:
    """Ratio of a profile table (handler only: the blocking overhead removed) to the in-run handler median, per batch
    size in the in-run table (the profile linearly interpolated there), and the mean log ratio weighted two ways: by
    the batches at each size (batch_weighted_*: the decision rule) and by the requests each size served
    (weighted_*: n_batches x size). n_sizes == 0 means the in-run table is empty (the means are then NaN)."""
    sizes, _ = _inrun_handlers(entry, warmup_s)
    inrun = inrun_handler_table(entry, warmup_s)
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


def _conditional(entry: dict, calibration: str = "startup", warmup_s: float = WARMUP_S):
    """The run's arrivals, the host's in-run gap, its table with that gap, and the non-blocking remainder.

    calibration "startup": the host's start-up timings (cal_ms). "inrun": its in-run handler medians after warm-up,
    with the start-up timings for the sizes the in-run table omits.
    """
    if calibration not in ("inrun", "startup"):
        raise ValueError(f"calibration must be 'inrun' or 'startup', got {calibration!r}")
    arr = poisson_arrivals(entry["rate_rps"], S.VALIDATION_S, entry["seed"])
    gaps = busy_gaps_ms(arr, entry["batches"])
    if not len(gaps):
        raise ValueError("no back-to-back batches: the host's in-run gap cannot be measured")
    gap = float(np.median(gaps))
    nonblock = max(0.0, entry["overheads"]["o1_driver_ms"] - gap)  # same split as the driver (blocking part in the table)
    cal = {int(b): float(v) for b, v in entry["host"]["cal_ms"].items()}
    if calibration == "inrun":
        cal.update(inrun_handler_table(entry, warmup_s))
    return arr, gaps, gap, host_table(cal, gap), nonblock


def mechanism_check(entry: dict, block_s: float = BOOT_BLOCK_S, n_boot: int = BOOT_N, seed: int = BOOT_SEED,
                    calibration: Literal["inrun", "startup"] = "inrun", warmup_s: float = WARMUP_S) -> dict:
    """B1.8 mechanism check for one host and load: simulated p95 with the host's own table and measured in-run gap,
    against a block-bootstrap interval of the measured p95, decided by TOST (+-10%, alpha 0.05 each side).
    calibration "inrun" (default) times the table from the run's own back-to-back batches after warm-up; "startup"
    uses the host's start-up calibration (the registered B1.8 behaviour, kept for the record)."""
    arr, gaps, gap, table, nonblock = _conditional(entry, calibration, warmup_s)
    sim = p95(simulate(arr, table, S.VALIDATION_BATCH, S.VALIDATION_WAIT_MS, nonblock))
    t, lat, src = measured_requests(entry, arr)
    boot = block_bootstrap_p95(t, lat, block_s, n_boot, seed)
    meas = float(entry["measured_p95_ms"])
    return {"calibration": calibration, "warmup_s": warmup_s, "host_gap_ms": gap, "n_busy_gaps": int(len(gaps)),
            "nonblocking_ms": nonblock, "sim_p95_ms": sim, "measured_p95_ms": meas, "rel_error": sim / meas - 1,
            "latency_source": src, "block_s": block_s,
            "n_boot": n_boot, "boot_interval_90": [float(np.percentile(boot, 5)), float(np.percentile(boot, 95))],
            **tost(sim, boot)}


def pit_value(entry: dict, n_draws: int = PIT_MIN_DRAWS) -> dict:
    """Share of simulated p95 draws below the measured p95. Draw i: arrivals from derive_seed("validate", "stability",
    i), the host's table and in-run gap, and per-batch jitter resampled from the run's own residuals."""
    from capacitybench.schema import derive_seed  # local import: this module also runs inside the Modal image

    if n_draws < PIT_MIN_DRAWS:
        raise ValueError(f"B1.8 needs at least {PIT_MIN_DRAWS} draws, got {n_draws}")
    arr, _, gap, table, nonblock = _conditional(entry)
    resid = jitter_residuals_ms(arr, entry["batches"])
    draws = []
    for i in range(n_draws):
        s = derive_seed("validate", "stability", i)
        a = poisson_arrivals(entry["rate_rps"], S.VALIDATION_S, s)
        jit = np.random.default_rng(np.random.SeedSequence(s, spawn_key=(1,))).choice(resid, size=len(a))
        draws.append(p95(simulate(a, table, S.VALIDATION_BATCH, S.VALIDATION_WAIT_MS, nonblock, jitter_ms=jit)))
    d = np.array(draws)
    return {"pit": float(np.mean(d < entry["measured_p95_ms"])), "n_draws": n_draws, "jitter_n": int(len(resid)),
            "jitter_sd_ms": float(np.std(resid)), "draw_p95_ms": [float(np.percentile(d, 5)), float(np.percentile(d, 95))]}


def apply_b18(entry: dict) -> dict:
    """R13: `ok` becomes the TOST verdict; the old point check is kept as `ok_point`. Mutates and returns entry."""
    entry["ok_point"] = entry["ok"]
    entry["mechanism"] = mechanism_check(entry)
    entry["pit"] = pit_value(entry)
    entry["ok"] = entry["mechanism"]["ok_tost"]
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


def pooled_pit(pits, alpha: float = PIT_ALPHA) -> dict:
    """B1.8 family-wise rule: one KS test against uniform over every condition's PIT value."""
    r = ks_uniform(pits)
    return {**r, "alpha": alpha, "ok": bool(r["p"] >= alpha)}


def b18_report(doc: dict, region: str = "us-west") -> dict:
    """Offline B1.8 verdicts for every pinned `region` validation entry that kept its batch records."""
    conds = []
    for gpu, g in doc.get("gpus", {}).items():
        for idx, e in enumerate(g.get("validation", [])):
            if e.get("pinned_region") != region or not e.get("batches"):
                continue
            conds.append({"gpu": gpu, "index": idx, "load": e["load"], "rate_rps": e["rate_rps"], "ok_point": e["ok"],
                          "rel_error_point": e.get("rel_error"), **mechanism_check(e), **pit_value(e)})
    fam = pooled_pit([c["pit"] for c in conds])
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
            if e.get("pinned_region") == "us-west" and e.get("batches") and cid and cid not in PREREG_GAP_CONTAINERS:
                arr = poisson_arrivals(e["rate_rps"], S.VALIDATION_S, e["seed"])
                hosts.setdefault(f"validation {gpu} {cid}", []).extend(busy_gaps_ms(arr, e["batches"]).tolist())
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


def main(argv=None) -> int:
    """Offline B1.8 report: python -m modal_profiling.validate --b18 data/measured/bge-reranker-v2-m3.json"""
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--b18", required=True, metavar="MEASURED_JSON", help="measurement file to re-judge (read only)")
    a = ap.parse_args(argv)
    doc = json.load(open(a.b18))
    print(json.dumps({"b18": b18_report(doc), "out_of_sample_gaps": gap_report(new_uswest_gaps(doc))}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
