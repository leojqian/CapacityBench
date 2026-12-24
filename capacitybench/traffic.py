"""Deterministic traffic generation and GPU profile loading (thesis A5)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from capacitybench.schema import GpuOption, TrafficSpec

_GPU_FIELDS = set(GpuOption.model_fields)


def _rate(spec: TrafficSpec, t_s: np.ndarray) -> np.ndarray:
    """Instantaneous rate (rps) at times t_s (seconds, may be negative during warm-up)."""
    if spec.kind == "diurnal":
        # base + (peak-base)(1-cos(2*pi*t/H))/2; periodic, so warm-up follows the end of the cycle.
        h = float(spec.horizon_s)
        return spec.base_rps + (spec.peak_rps - spec.base_rps) * (1 - np.cos(2 * np.pi * t_s / h)) / 2
    rate = np.full_like(t_s, spec.base_rps, dtype=np.float64)
    for start, dur in spec.bursts:
        rate[(t_s >= start) & (t_s < start + dur)] = spec.peak_rps
    return rate


_OU_STEP_S = 0.05


def _stream(seed: int, k: int) -> np.random.Generator:
    """Independent stream k of a trace seed (preregistration B1.1 keying)."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(k,)))


def _ou_multiplier(spec: TrafficSpec, seed: int, t0: float, t1: float) -> tuple[np.ndarray, np.ndarray]:
    """Slow layer: lognormal OU rate multiplier m(t) on a 50 ms grid (seconds), stream k = 2.

    X is stationary AR(1) with unit variance and time constant tau; m = exp(sigma X - sigma^2/2),
    sigma = sqrt(s / lambda-bar), so E[m] = 1. The grid ends at or after t1.
    """
    sub = spec.subsecond
    n = int(np.ceil((t1 - t0) / _OU_STEP_S))
    grid = t0 + _OU_STEP_S * np.arange(n + 1)
    a = np.exp(-_OU_STEP_S / sub.ou_tau_s)
    eps = _stream(seed, 2).standard_normal(n + 1)
    x = np.empty(n + 1)
    x[0] = eps[0]  # stationary start
    inc = np.sqrt(1.0 - a * a) * eps[1:]
    for i in range(n):  # AR(1) recursion
        x[i + 1] = a * x[i] + inc[i]
    sigma = np.sqrt(sub.ou_s / spec.base_rps)
    return grid, np.exp(sigma * x - sigma * sigma / 2.0)


def _subsecond_arrivals(spec: TrafficSpec, seed: int, t0: float, t1: float) -> np.ndarray:
    sub = spec.subsecond
    lam = spec.base_rps
    grid, m = _ou_multiplier(spec, seed, t0, t1)
    # Lambda(t): cumulative expected count (trapezoid), the operational clock of the time change.
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (m[1:] + m[:-1]) * lam * np.diff(grid))])
    rng0 = _stream(seed, 0)
    n = int(cum[-1] * 1.2 + 100)
    parts: list[np.ndarray] = []
    u = 0.0
    while u <= cum[-1]:  # unit-mean gaps in operational time, extended until Lambda's end is passed
        if sub.mode == "gamma":
            g = rng0.gamma(sub.gamma_shape, 1.0 / sub.gamma_shape, size=n)
        else:
            g = rng0.exponential(1.0, size=n)
        ts = u + np.cumsum(g)
        parts.append(ts)
        u = ts[-1]
    ops = np.concatenate(parts)
    ops = ops[ops <= cum[-1]]
    t = np.interp(ops, cum, grid)  # time change, not thinning
    if sub.mode == "tick":
        rng1 = _stream(seed, 1)
        c2 = sub.tick_cv ** 2
        period_s = sub.tick_mean_ms / 1000.0
        nt = int((t1 - t0) / period_s * 1.5 + 100)
        ticks = np.empty(0)
        last = t0
        while last <= t1:
            ts = last + np.cumsum(rng1.gamma(1.0 / c2, period_s * c2, size=nt))
            ticks = np.concatenate([ticks, ts])
            last = ts[-1]
        idx = np.minimum(np.searchsorted(ticks, t, side="left"), len(ticks) - 1)
        t = ticks[idx] + rng1.exponential(sub.spread_ms / 1000.0, size=len(t))
        t = np.sort(t)
    t = t[(t >= t0) & (t < t1)]
    return (t * 1000.0).astype(np.float64)


def arrivals(spec: TrafficSpec, seed: int, warmup_s: int = 60) -> np.ndarray:
    """Sorted float64 arrival times in ms, in [-warmup_s*1000, horizon_s*1000)."""
    t0 = -float(warmup_s)
    t1 = float(spec.horizon_s)
    if spec.subsecond is not None:
        return _subsecond_arrivals(spec, seed, t0, t1)
    rng = np.random.default_rng(seed)
    if spec.kind == "steady":
        lam = spec.base_rps
        if lam <= 0:
            return np.empty(0, dtype=np.float64)
        n = int((t1 - t0) * lam * 1.5 + 100)
        out = np.empty(0, dtype=np.float64)
        t = t0
        while True:  # cumulative exponential gaps, extended until the horizon is passed
            ts = t + np.cumsum(rng.exponential(1.0 / lam, size=n))
            out = np.concatenate([out, ts])
            t = ts[-1]
            if t >= t1:
                break
        out = out[out < t1]
        return np.sort(out * 1000.0).astype(np.float64)
    lam_max = max(spec.peak_rps, spec.base_rps)
    if lam_max <= 0:
        return np.empty(0, dtype=np.float64)
    # thinning: candidates at lam_max, kept with probability rate(t)/lam_max
    n = rng.poisson(lam_max * (t1 - t0))
    cand = np.sort(rng.uniform(t0, t1, size=n))
    keep = rng.uniform(size=n) < _rate(spec, cand) / lam_max
    return (cand[keep] * 1000.0).astype(np.float64)


def load_profiles(path: str | Path = "data/profiles.json") -> dict[str, dict[str, GpuOption]]:
    """profile name -> gpu name -> GpuOption. Provenance and other extra fields are stripped."""
    raw = json.loads(Path(path).read_text())
    out: dict[str, dict[str, GpuOption]] = {}
    for pname, prof in raw.items():
        if pname.startswith("_"):
            continue
        gpus: dict[str, GpuOption] = {}
        for gname, g in prof["gpus"].items():
            fields = {k: v for k, v in g.items() if k in _GPU_FIELDS}
            fields["latency_ms"] = {int(k): float(v) for k, v in fields["latency_ms"].items()}
            gpus[gname] = GpuOption(**fields)
        out[pname] = gpus
    return out
