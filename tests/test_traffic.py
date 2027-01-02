import hashlib
from pathlib import Path

import numpy as np

from capacitybench.schema import Config, ConfigSpace, TrafficSpec, interp_latency
from capacitybench.traffic import arrivals, load_profiles

PROFILES = Path(__file__).resolve().parent.parent / "data" / "profiles.json"


def steady(rps=20.0):
    return TrafficSpec(kind="steady", base_rps=rps)


def test_steady_rate():
    n = len(arrivals(steady(20), seed=1, warmup_s=0))
    assert abs(n - 6000) <= 300


def test_warmup_range():
    a = arrivals(steady(20), seed=1)
    assert a.min() >= -60_000
    assert abs(int((a >= 0).sum()) - 6000) <= 300


def test_seed_determinism():
    s = steady(10)
    assert np.array_equal(arrivals(s, 5), arrivals(s, 5))
    assert not np.array_equal(arrivals(s, 5), arrivals(s, 6))


def test_burst_silent_outside():
    spec = TrafficSpec(kind="burst", base_rps=0.0, peak_rps=30.0, bursts=[(50, 40), (200, 30)])
    a = arrivals(spec, seed=3)
    assert len(a) > 0
    inside = np.zeros(len(a), dtype=bool)
    for s, d in spec.bursts:
        inside |= (a >= s * 1000) & (a < (s + d) * 1000)
    assert inside.all()


def test_diurnal_peak_mid_horizon():
    spec = TrafficSpec(kind="diurnal", base_rps=4.0, peak_rps=16.0)
    a = arrivals(spec, seed=2)
    mid = int(((a >= 120_000) & (a <= 180_000)).sum())
    start = int(((a >= 0) & (a <= 60_000)).sum())
    assert mid > 2 * start


def test_sorted_in_range():
    for spec in (
        steady(15),
        TrafficSpec(kind="diurnal", base_rps=3.0, peak_rps=12.0),
        TrafficSpec(kind="burst", base_rps=0.1, peak_rps=25.0, bursts=[(40, 35), (180, 40)]),
    ):
        a = arrivals(spec, seed=9)
        assert a.dtype == np.float64
        assert np.all(np.diff(a) >= 0)
        assert a.min() >= -60_000 and a.max() < spec.horizon_s * 1000


def test_config_space_validate(hand_gpu):
    gpus = {"HAND": hand_gpu}
    space = ConfigSpace(gpus=["HAND"])
    ok = dict(gpu="HAND", max_batch_size=16, wait_ms=20, min_containers=1,
              buffer_containers=0, max_containers=4, scaledown_window_s=60)
    assert space.validate_config(Config(**ok), gpus) is None
    # max < min cannot be built from the default grid, so use a custom space
    sp2 = ConfigSpace(gpus=["HAND"], min_containers=[0, 8], max_containers=[4, 8])
    reason = sp2.validate_config(Config(**{**ok, "min_containers": 8, "max_containers": 4}), gpus)
    assert isinstance(reason, str) and "max_containers" in reason
    small = hand_gpu.model_copy(update={"max_batch": 16})
    reason = space.validate_config(Config(**{**ok, "max_batch_size": 32}), {"HAND": small})
    assert isinstance(reason, str) and "max batch" in reason


def test_per_item_latency_nonincreasing():
    profiles = load_profiles(PROFILES)
    assert set(profiles) == {"embed-small", "rerank-large"}
    for name, gpus in profiles.items():
        assert set(gpus) == {"T4", "L4", "A100-40GB"}
        for g in gpus.values():
            assert max(g.latency_ms) >= g.max_batch
            per = [interp_latency(g, b) / b for b in range(1, g.max_batch + 1)]
            assert all(x >= y - 1e-12 for x, y in zip(per, per[1:])), (name, g.name)


def test_trace_hash_stable():
    spec = TrafficSpec(kind="diurnal", base_rps=3.0, peak_rps=10.0)
    h = [hashlib.sha256(arrivals(spec, 123).tobytes()).hexdigest() for _ in range(2)]
    assert h[0] == h[1]


# ---- sub-second arrival modes (preregistration B1.1) ----
import pytest
from pydantic import ValidationError

from capacitybench.schema import SubsecondSpec, TaskSpec
from capacitybench.traffic import _ou_multiplier

_MODES = ["poisson", "tick", "gamma"]


def _sub(mode="poisson", rps=50.0, horizon=3600, **kw):
    return TrafficSpec(kind="steady", horizon_s=horizon, base_rps=rps,
                       subsecond=SubsecondSpec(mode=mode, **kw))


def _cv(a):
    gaps = np.diff(a[a >= 0])
    return gaps.std() / gaps.mean()


def _idc(a, w_ms, horizon_s=3600):
    edges = np.arange(0, horizon_s * 1000 + w_ms, w_ms)
    c = np.histogram(a[a >= 0], bins=edges)[0].astype(float)
    return c.var() / c.mean()


def test_subsecond_none_is_byte_identical():
    for path in ("data/tasks.jsonl", "data/v2/superseded/tasks.jsonl"):
        for line in Path(path).read_text().splitlines():
            t = TaskSpec.model_validate_json(line)
            # v2 records carry a trailing canary key that the loader ignores; strip it to compare.
            canary = line.find(',"canary":')
            body = line if canary < 0 else line[:canary] + "}"
            assert t.model_dump_json() == body
            assert '"subsecond"' not in line
            for seed, h in t.trace_sha256.items():
                assert hashlib.sha256(arrivals(t.traffic, seed).tobytes()).hexdigest() == h


def test_subsecond_validation():
    sub = SubsecondSpec(mode="tick")
    with pytest.raises(ValidationError):
        TrafficSpec(kind="burst", base_rps=50, peak_rps=100, bursts=[(10, 5)], subsecond=sub)
    for rps in (5, 150):
        with pytest.raises(ValidationError):
            TrafficSpec(kind="steady", base_rps=rps, subsecond=sub)
    assert TrafficSpec(kind="steady", base_rps=10, subsecond=sub).subsecond == sub
    assert TrafficSpec(kind="steady", base_rps=100, subsecond=sub).subsecond == sub


def test_subsecond_field_bounds():
    for field in ("tick_mean_ms", "tick_cv", "ou_tau_s", "gamma_shape"):
        with pytest.raises(ValidationError):
            SubsecondSpec(mode="tick", **{field: 0})
    for field in ("ou_s", "spread_ms"):
        with pytest.raises(ValidationError):
            SubsecondSpec(mode="tick", **{field: -0.1})
        assert SubsecondSpec(mode="tick", **{field: 0}).model_dump()[field] == 0


def test_subsecond_round_trip():
    spec = _sub("tick", horizon=60)
    assert TrafficSpec.model_validate_json(spec.model_dump_json()) == spec


@pytest.mark.parametrize("mode", _MODES)
def test_modes_deterministic(mode):
    spec = _sub(mode, horizon=120)
    a = arrivals(spec, 7)
    assert np.array_equal(a, arrivals(spec, 7))
    b = arrivals(spec, 8)
    assert len(a) != len(b) or not np.array_equal(a, b)


@pytest.mark.parametrize("mode", _MODES)
def test_mode_rate_and_order(mode):
    a = arrivals(_sub(mode), 11)
    assert a.dtype == np.float64
    assert np.all(np.diff(a) >= 0)
    assert a[0] >= -60_000 and a[-1] < 3_600_000
    assert abs((a >= 0).sum() - 180_000) <= 0.05 * 180_000


def test_tick_statistics():
    a = arrivals(_sub("tick"), 21)
    assert _cv(a) >= 1.2
    assert _idc(a, 1000) <= 2.0
    assert 2 <= _idc(a, 10_000) <= 9
    assert 4 <= _idc(a, 60_000) <= 20


def test_poisson_ou_statistics():
    a = arrivals(_sub("poisson"), 22)
    assert 0.95 <= _cv(a) <= 1.15
    assert 2 <= _idc(a, 10_000) <= 9
    assert 4 <= _idc(a, 60_000) <= 20


def test_time_change_not_thinning():
    horizon = 600
    pois = arrivals(_sub("poisson", horizon=horizon, ou_s=0.0), 5)
    rng = np.random.default_rng(np.random.SeedSequence(5, spawn_key=(0,)))
    expect = -60.0 + np.cumsum(rng.exponential(1.0, size=len(pois) + 50)) / 50.0
    expect = expect[expect < horizon] * 1000.0
    assert np.allclose(pois, expect[: len(pois)], atol=1e-6) and len(pois) == len(expect)
    tick = arrivals(_sub("tick", horizon=horizon, ou_s=0.0, spread_ms=0.0), 5)
    k = int((pois < (horizon - 2) * 1000).sum())
    assert np.all(np.diff(tick) >= 0)
    assert np.all(tick[:k] >= pois[:k])  # released at or after arrival; order preserved
    assert np.all(tick[:k] - pois[:k] < 400.0)
    assert abs(len(tick) - len(pois)) <= 5  # same count, up to the horizon clip


def test_gamma_mode_cv():
    assert 1.5 <= _cv(arrivals(_sub("gamma"), 31)) <= 1.9


def test_ou_layer_shared_across_modes():
    paths = [_ou_multiplier(_sub(m, horizon=300), 9, -60.0, 300.0) for m in _MODES]
    for grid, m in paths[1:]:
        assert np.array_equal(grid, paths[0][0]) and np.array_equal(m, paths[0][1])
    grid, m = paths[0]
    assert grid[0] == -60.0 and grid[-1] >= 300.0 and np.all(m > 0)
    assert not np.array_equal(m, _ou_multiplier(_sub("poisson", horizon=300), 10, -60.0, 300.0)[1])
