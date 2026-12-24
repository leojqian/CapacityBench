"""Sub-second artifact tests and the rate-matched real-window bootstrap reference (preregistration B1.2, B1.3).

Reads the Azure LLM inference trace 2024 (code and conversation CSVs; never committed) and writes derived numbers only.

Usage:
  python -m analysis.subsecond_real --code CODE.csv --conv CONV.csv [--chutes FILE] [--cache-dir DIR] --out data/v2/subsecond_artifact.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

DAY_MS = 86_400_000
WINDOW_S = 600
HEAD_GAP_MS = 1.0  # a release-group head is an arrival more than this after its predecessor
TICK_TOL = 0.15  # B1.3: every per-day and per-band value within this of the pooled median
SHARED_PHASE_RATIO = 2.0
RATE_BANDS = ((10.0, 20.0), (20.0, 40.0), (40.0, 100.0))
IDC_BINS_MS = {"idc_10ms": 10, "idc_100ms": 100, "idc_1s": 1000, "idc_10s": 10_000, "idc_60s": 60_000}
BLOCK_MEAN_S = 120.0
RATE_MATCH_TOL = 0.10


# ---------------------------------------------------------------- loading


def _digits(buf: np.ndarray, starts: np.ndarray, off: int, n: int) -> np.ndarray:
    v = np.zeros(len(starts), dtype=np.int64)
    for k in range(n):
        v = v * 10 + (buf[starts + off + k].astype(np.int64) - 48)
    return v


def _parse_bytes(buf: np.ndarray, with_tokens: bool) -> tuple[np.ndarray, np.ndarray | None]:
    ends = np.flatnonzero(buf == 10)
    if len(buf) and buf[-1] != 10:
        ends = np.append(ends, len(buf))
    starts = (ends[:-1] + 1).astype(np.int64)  # line 0 is the header
    if len(starts) == 0:
        return np.empty(0), (np.empty(0, dtype=np.int64) if with_tokens else None)
    # "YYYY-MM-DD HH:MM:SS.ffffff+00:00," or, for whole seconds, "YYYY-MM-DD HH:MM:SS+00:00,"
    for off, ch in ((4, "-"), (7, "-"), (10, " "), (13, ":"), (16, ":")):
        if not np.all(buf[starts + off] == ord(ch)):
            raise ValueError(f"unexpected timestamp layout at column {off}")
    frac = buf[starts + 19] == ord(".")
    tz = np.where(frac, 26, 19)
    if not (np.all(buf[starts + tz] == ord("+")) and np.all(buf[starts + tz + 6] == ord(","))):
        raise ValueError("unexpected timestamp layout: not a 6-digit fraction or whole seconds, with a +00:00 zone")
    y, mo, d = _digits(buf, starts, 0, 4), _digits(buf, starts, 5, 2), _digits(buf, starts, 8, 2)
    h, mi, s = _digits(buf, starts, 11, 2), _digits(buf, starts, 14, 2), _digits(buf, starts, 17, 2)
    us = np.where(frac, _digits(buf, starts, 20, 6), 0)  # whole-second rows have no fraction (digits read are discarded)
    key = y * 10000 + mo * 100 + d
    uniq, inv = np.unique(key, return_inverse=True)
    days = np.array(
        [np.datetime64(f"{k // 10000:04d}-{k // 100 % 100:02d}-{k % 100:02d}").astype("datetime64[D]").astype(np.int64) for k in uniq],
        dtype=np.int64,
    )
    ms = days[inv] * DAY_MS + (h * 3600 + mi * 60 + s) * 1000 + us / 1000.0
    ctx = None
    if with_tokens:
        ctx = np.zeros(len(starts), dtype=np.int64)
        active = np.ones(len(starts), dtype=bool)
        for k in range(9):
            c = buf[np.minimum(starts + tz + 7 + k, len(buf) - 1)]
            active &= (c != 44) & (c >= 48) & (c <= 57)
            ctx = np.where(active, ctx * 10 + (c.astype(np.int64) - 48), ctx)
    order = np.argsort(ms, kind="stable")
    if not np.all(order[:-1] <= order[1:]):
        ms = ms[order]
        ctx = ctx[order] if ctx is not None else None
    return ms, ctx


def load_azure_llm(csv_path, with_tokens: bool = False, cache_dir=None):
    """Arrival times in ms since the Unix epoch (UTC), sorted. With `with_tokens`, returns (times, ContextTokens)."""
    path = Path(csv_path)
    cache = None
    if cache_dir is not None:
        cache = Path(cache_dir) / f"{path.name}.{path.stat().st_size}"
        tp, cp = cache.with_suffix(cache.suffix + ".times.npy"), cache.with_suffix(cache.suffix + ".ctx.npy")
        if tp.exists() and (not with_tokens or cp.exists()):
            t = np.load(tp)
            return (t, np.load(cp)) if with_tokens else t
    buf = np.fromfile(path, dtype=np.uint8)
    t, ctx = _parse_bytes(buf, with_tokens=with_tokens or cache is not None)
    del buf
    if cache is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        np.save(tp, t)
        np.save(cp, ctx)
    return (t, ctx) if with_tokens else t


# ---------------------------------------------------------------- statistics


def _lag1(x: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) == 0:
        return float("nan")
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def _idc(times_ms: np.ndarray, bin_ms: float, window_ms: float) -> float:
    nb = int(window_ms // bin_ms)
    c = np.bincount((times_ms // bin_ms).astype(np.int64).clip(0, nb - 1), minlength=nb)[:nb]
    m = c.mean()
    return float(c.var() / m) if m > 0 else float("nan")


def tick_estimate_ms(times_ms: np.ndarray, window_s: float) -> float:
    """B1.3: 1000 * (1/h - 1/lambda), h = release-group head rate and lambda = arrival rate, both per second."""
    n = len(times_ms)
    if n < 2:
        return float("nan")
    heads = 1 + int(np.count_nonzero(np.diff(times_ms) > HEAD_GAP_MS))
    return 1000.0 * (window_s / heads - window_s / n)


def window_stats_subsecond(times_ms: np.ndarray, window_s: float) -> dict:
    """Statistics of one window; `times_ms` are arrival times in ms relative to the window start, in [0, window_s*1000)."""
    t = np.asarray(times_ms, dtype=np.float64)
    gaps = np.diff(t)
    wms = window_s * 1000.0
    out = {
        "cv": float(gaps.std() / gaps.mean()) if len(gaps) > 1 and gaps.mean() > 0 else float("nan"),
    }
    for name, b in IDC_BINS_MS.items():
        out[name] = _idc(t, b, wms)
    out["gap_lag1"] = _lag1(gaps)
    c1 = np.bincount((t // 1000.0).astype(np.int64).clip(0, int(window_s) - 1), minlength=int(window_s))[: int(window_s)]
    out["count_lag1"] = _lag1(c1.astype(np.float64))
    out["share_sub_ms"] = float(np.mean(gaps < 1.0)) if len(gaps) else float("nan")
    return out


def real_windows(times, window_s=WINDOW_S, rate_lo=10, rate_hi=100) -> list[dict]:
    """Non-overlapping windows aligned to UTC day starts, fully inside the data, with rate in [rate_lo, rate_hi] req/s."""
    times = np.asarray(times, dtype=np.float64)
    wms = window_s * 1000.0
    first = int(times[0] // wms)
    last = int((times[-1] - wms) // wms)  # the last window must end inside the data
    edges = np.arange(first, last + 2) * wms
    idx = np.searchsorted(times, edges)
    rows = []
    for k, w in enumerate(range(first, last + 1)):
        seg = times[idx[k]: idx[k + 1]]
        rate = len(seg) / window_s
        if not (rate_lo <= rate <= rate_hi):
            continue
        start = w * wms
        rel = seg - start
        row = {
            "day": str(np.datetime64(int(start // DAY_MS), "D")),
            "start_ms": float(start),
            "window_s": float(window_s),
            "rate": float(rate),
        }
        row.update(window_stats_subsecond(rel, window_s))
        row["tick_ms"] = tick_estimate_ms(rel, window_s)
        rows.append(row)
    return rows


def split_by_day(rows) -> tuple[list[dict], list[dict]]:
    """Alternating whole days: sorted distinct days at even positions are the fit half, odd positions the check half."""
    days = sorted({r["day"] for r in rows})
    fit_days = set(days[0::2])
    return [r for r in rows if r["day"] in fit_days], [r for r in rows if r["day"] not in fit_days]


# ---------------------------------------------------------------- artifact tests


def _pair_count(a: np.ndarray, b: np.ndarray, shift: float, width: float = 1.0) -> int:
    lo = np.searchsorted(b, a + shift - width, side="right")
    hi = np.searchsorted(b, a + shift + width, side="left")
    return int(np.sum(hi - lo))


def cross_phase(a, b, n_controls: int = 24) -> dict:
    """0-1 ms cross pair-correlation of two streams, relative to Poisson.

    Observed |a - b| < 1 ms pair count over the mean of the same count with b shifted by 2 to 5 s (non-round lags),
    which keeps the local rate and destroys any shared phase."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    obs = _pair_count(a, b, 0.0)
    lags = np.linspace(2003.7, 4999.3, n_controls // 2)
    ctrl = [_pair_count(a, b, s) for s in np.concatenate([lags, -lags])]
    base = float(np.mean(ctrl))
    ratio = obs / base if base > 0 else float("inf")
    return {"cross_phase_ratio": float(ratio), "shared_phase": bool(ratio > SHARED_PHASE_RATIO), "pairs_observed": obs, "pairs_control_mean": base}


def _band_label(lo, hi):
    return f"{lo:g}-{hi:g}"


def _stream_ticks(rows: list[dict]) -> dict:
    by_day: dict[str, list[float]] = {}
    for r in rows:
        if np.isfinite(r["tick_ms"]):
            by_day.setdefault(r["day"], []).append(r["tick_ms"])
    by_band = {}
    for lo, hi in RATE_BANDS:
        v = [r["tick_ms"] for r in rows if lo <= r["rate"] < hi or (hi == RATE_BANDS[-1][1] and r["rate"] == hi)]
        v = [x for x in v if np.isfinite(x)]
        if v:
            by_band[_band_label(lo, hi)] = float(np.median(v))
    return {"by_day": {d: float(np.median(v)) for d, v in sorted(by_day.items())}, "by_band": by_band, "n_windows": len(rows)}


def token_similarity(times, ctx, seed: int = 0) -> dict:
    """Median |ContextTokens difference| between consecutive requests of one release group (gap <= 1 ms) versus random pairs."""
    times, ctx = np.asarray(times), np.asarray(ctx)
    m = np.diff(times) <= HEAD_GAP_MS
    within = np.abs(np.diff(ctx))[m]
    rng = np.random.default_rng(seed)
    n = min(len(ctx), 1_000_000)
    i, j = rng.integers(0, len(ctx), n), rng.integers(0, len(ctx), n)
    between = np.abs(ctx[i] - ctx[j])
    return {
        "median_within_clump": float(np.median(within)) if len(within) else None,
        "median_random_pairs": float(np.median(between)),
        "n_within_pairs": int(len(within)),
    }


def _artifact(code_times, conv_times, code_ctx=None, conv_ctx=None):
    streams = {"code": np.asarray(code_times), "conv": np.asarray(conv_times)}
    rows = {k: real_windows(v) for k, v in streams.items()}
    ticks = {k: _stream_ticks(r) for k, r in rows.items()}
    all_vals = [r["tick_ms"] for r in rows["code"] + rows["conv"] if np.isfinite(r["tick_ms"])]
    pooled = float(np.median(all_vals)) if all_vals else float("nan")
    checked = [v for k in ticks.values() for g in ("by_day", "by_band") for v in k[g].values()]
    stable = bool(checked) and all(abs(v - pooled) <= TICK_TOL * pooled for v in checked)
    out = {
        "tick_ms": {**ticks, "pooled_median": pooled},
        "tick_stable": stable,
        "tick_tolerance": TICK_TOL,
    }
    out.update(cross_phase(streams["code"], streams["conv"]))
    if code_ctx is not None and conv_ctx is not None:
        out["token_similarity"] = {"code": token_similarity(streams["code"], code_ctx), "conv": token_similarity(streams["conv"], conv_ctx)}
    return out, rows


def artifact_tests(code_times, conv_times, code_ctx=None, conv_ctx=None) -> dict:
    return _artifact(code_times, conv_times, code_ctx, conv_ctx)[0]


# ---------------------------------------------------------------- bootstrap reference


def bootstrap_window(rows_pool, times, target_rate, seed, horizon_s, warmup_s) -> np.ndarray:
    """A real-window reference trace at `target_rate` req/s, in ms over [-warmup_s*1000, horizon_s*1000).

    Picks a pool window whose native rate is within +-10% of the target, time-scales it to the target rate, tiles
    circular blocks of it with exponential lengths of mean 120 s (stationary bootstrap), then fixes the overall
    rate exactly with a final time rescale."""
    cands = [r for r in rows_pool if abs(r["rate"] - target_rate) <= RATE_MATCH_TOL * target_rate]
    if not cands:
        raise ValueError(f"no real window within {RATE_MATCH_TOL:.0%} of {target_rate} req/s")
    rng = np.random.default_rng(seed)
    r = cands[int(rng.integers(len(cands)))]
    times = np.asarray(times, dtype=np.float64)
    lo = np.searchsorted(times, r["start_ms"], side="left")
    hi = np.searchsorted(times, r["start_ms"] + r["window_s"] * 1000.0, side="left")
    f = r["rate"] / target_rate  # slow the window by f so its rate becomes the target
    w = (times[lo:hi] - r["start_ms"]) * f
    length = r["window_s"] * 1000.0 * f
    span = (horizon_s + warmup_s) * 1000.0
    k = int(round(target_rate * (horizon_s + warmup_s)))
    parts: list[np.ndarray] = []
    cursor, total = 0.0, 0
    while total <= k:
        ell = min(rng.exponential(BLOCK_MEAN_S * 1000.0), length)
        u = rng.uniform(0.0, length)
        seg = w[(w >= u) & (w < u + ell)] - u
        if u + ell > length:
            seg = np.concatenate([seg, w[w < u + ell - length] + (length - u)])
        parts.append(seg + cursor)
        total += len(seg)
        cursor += ell
    t = np.concatenate(parts)
    t.sort()
    t = t * (span / t[k])  # k-th arrival lands at the span edge: exactly the target rate over the span
    t = t[t < span]
    return t - warmup_s * 1000.0


# ---------------------------------------------------------------- chutes (optional, argument parsing only)


def chutes_check(path) -> dict:
    """Per model: lag-1 of gaps and IDC at 10 ms, 1 s, 10 s. Assumes a CSV with header `model,timestamp_ms`."""
    import csv

    per: dict[str, list[float]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            per.setdefault(row["model"], []).append(float(row["timestamp_ms"]))
    out = {}
    for m, v in sorted(per.items()):
        t = np.sort(np.asarray(v))
        t = t - t[0]
        win = max(t[-1] / 1000.0, 1.0)
        out[m] = {
            "n": len(t),
            "gap_lag1": _lag1(np.diff(t)),
            **{k: _idc(t, IDC_BINS_MS[k], win * 1000.0) for k in ("idc_10ms", "idc_1s", "idc_10s")},
        }
    return out


# ---------------------------------------------------------------- CLI


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _round(x):
    if isinstance(x, float):
        return float(f"{x:.4g}") if np.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v) for v in x]
    return x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--code", required=True)
    ap.add_argument("--conv", required=True)
    ap.add_argument("--chutes", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    ct, cc = load_azure_llm(a.code, with_tokens=True, cache_dir=a.cache_dir)
    vt, vc = load_azure_llm(a.conv, with_tokens=True, cache_dir=a.cache_dir)
    res, rows = _artifact(ct, vt, cc, vc)
    all_rows = []
    fit_days = {r["day"] for r in split_by_day([r for rs in rows.values() for r in rs])[0]}  # one split over both streams
    for stream, rs in rows.items():
        for r in rs:
            row = {k: v for k, v in r.items() if k not in ("start_ms", "window_s")}
            row["stream"] = stream
            row["start_s_of_day"] = (r["start_ms"] % DAY_MS) / 1000.0
            row["half"] = "fit" if r["day"] in fit_days else "check"
            all_rows.append(row)
    cols = list(all_rows[0]) if all_rows else []
    days = {s: sorted({r["day"] for r in rs}) for s, rs in rows.items()}
    all_days = sorted({d for v in days.values() for d in v})
    out = {
        "source": {
            Path(a.code).name: {"sha256": _sha256(a.code), "n_requests": int(len(ct))},
            Path(a.conv).name: {"sha256": _sha256(a.conv), "n_requests": int(len(vt))},
        },
        "window_s": WINDOW_S,
        "rate_range_req_s": [10, 100],
        "days_with_windows": days,
        "fit_days": sorted(fit_days),
        "check_days": [d for d in all_days if d not in fit_days],
        "artifact_tests": res,
        "chutes": chutes_check(a.chutes) if a.chutes else "not run",
        "windows": {"columns": cols, "rows": [[r[c] for c in cols] for r in all_rows]},  # columnar, to keep the file small
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(_round(out), separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps(_round({k: res[k] for k in res if k != "token_similarity"}), indent=1))
    print(json.dumps(_round(res.get("token_similarity")), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
