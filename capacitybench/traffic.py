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


def arrivals(spec: TrafficSpec, seed: int, warmup_s: int = 60) -> np.ndarray:
    """Sorted float64 arrival times in ms, in [-warmup_s*1000, horizon_s*1000)."""
    rng = np.random.default_rng(seed)
    t0 = -float(warmup_s)
    t1 = float(spec.horizon_s)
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
