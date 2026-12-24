"""Sub-second artifact tests and the real-window bootstrap reference (analysis/subsecond_real.py). Synthetic inputs only."""
import numpy as np
import pytest

from analysis import subsecond_real as sr
from capacitybench.schema import SubsecondSpec, TrafficSpec
from capacitybench.traffic import arrivals

DAY_MS = 86_400_000


def _tick_times(rate, p_ms, seed, horizon_s=1200):
    spec = TrafficSpec(
        kind="steady", horizon_s=horizon_s, base_rps=rate,
        subsecond=SubsecondSpec(mode="tick", tick_mean_ms=p_ms),
    )
    return arrivals(spec, seed, warmup_s=0)


def test_split_by_day_disjoint():
    rows = [{"day": f"2024-05-{d:02d}", "i": i} for d in (10, 11, 12, 13, 14) for i in range(2)]
    fit, check = sr.split_by_day(rows)
    fit_days = {r["day"] for r in fit}
    check_days = {r["day"] for r in check}
    assert fit_days == {"2024-05-10", "2024-05-12", "2024-05-14"}
    assert check_days == {"2024-05-11", "2024-05-13"}
    assert not fit_days & check_days
    assert len(fit) + len(check) == len(rows)


def test_tick_estimate_recovers_P():
    t = _tick_times(30, 25.0, seed=3) + 5 * DAY_MS
    rows = sr.real_windows(t, window_s=600, rate_lo=10, rate_hi=100)
    assert len(rows) >= 1
    est = float(np.median([r["tick_ms"] for r in rows]))
    assert abs(est - 25.0) / 25.0 < 0.15
    for key in ("cv", "idc_10ms", "idc_100ms", "idc_1s", "idc_10s", "idc_60s", "gap_lag1", "count_lag1", "share_sub_ms"):
        assert key in rows[0]


def _shared_streams(seed):
    rng = np.random.default_rng(seed)
    ticks = np.cumsum(rng.exponential(25.0, size=60_000))
    out = []
    for k in range(2):
        r = np.random.default_rng(seed + 10 + k)
        arr = np.sort(r.uniform(0, ticks[-1] - 100, size=int(ticks[-1] / 1000 * 15)))
        idx = np.searchsorted(ticks, arr)
        out.append(np.sort(ticks[idx] + r.exponential(0.3, size=len(arr))))
    return out


def test_cross_phase_detects_shared_ticks():
    a, b = _shared_streams(1)
    shared = sr.cross_phase(a, b)
    assert shared["shared_phase"] is True and shared["cross_phase_ratio"] > 2
    a2 = _tick_times(15, 25.0, seed=5)
    b2 = _tick_times(15, 25.0, seed=6)
    indep = sr.cross_phase(a2, b2)
    assert indep["shared_phase"] is False and indep["cross_phase_ratio"] < 2


def _pool(seed=3, rate=30, p=25.0, horizon_s=2400):
    t = _tick_times(rate, p, seed, horizon_s=horizon_s) + 7 * DAY_MS
    return sr.real_windows(t, window_s=600), t


def test_bootstrap_rate_and_determinism():
    rows, t = _pool()
    out = sr.bootstrap_window(rows, t, target_rate=30.0, seed=1, horizon_s=300, warmup_s=60)
    assert abs(len(out) / 360.0 - 30.0) / 30.0 < 0.02
    assert out.min() >= -60_000 and out.max() < 300_000
    assert np.all(np.diff(out) >= 0)
    again = sr.bootstrap_window(rows, t, target_rate=30.0, seed=1, horizon_s=300, warmup_s=60)
    assert np.array_equal(out, again)
    other = sr.bootstrap_window(rows, t, target_rate=30.0, seed=2, horizon_s=300, warmup_s=60)
    assert not np.array_equal(out, other)


def test_bootstrap_raises_without_match():
    rows, t = _pool()
    with pytest.raises(ValueError):
        sr.bootstrap_window(rows, t, target_rate=80.0, seed=1, horizon_s=300, warmup_s=60)


def test_load_azure_llm_roundtrip(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text(
        "TIMESTAMP,ContextTokens,GeneratedTokens\n"
        "2024-05-10 00:00:00.009930+00:00,2162,5\n"
        "2024-05-10 00:00:01.500000+00:00,76,15\n"
        "2024-05-11 01:02:03.250001+00:00,123456,1\n"
        "2024-05-11 01:02:04+00:00,77,2\n"
    )
    t, ctx = sr.load_azure_llm(p, with_tokens=True)
    d0 = np.datetime64("2024-05-10").astype("datetime64[D]").astype(int) * DAY_MS
    assert t[0] == pytest.approx(d0 + 9.93)
    assert t[1] == pytest.approx(d0 + 1500.0)
    assert t[2] == pytest.approx(d0 + DAY_MS + 3723250.001)
    assert t[3] == pytest.approx(d0 + DAY_MS + 3724000.0)
    assert list(ctx) == [2162, 76, 123456, 77]
    assert np.array_equal(sr.load_azure_llm(p), t)
