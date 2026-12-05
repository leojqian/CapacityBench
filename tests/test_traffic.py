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
