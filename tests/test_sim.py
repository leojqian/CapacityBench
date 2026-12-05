"""Validity tests for the discrete-event simulator (plan Task 2; thesis A5, A6).

Unit tests pass warmup_s=0 so hand-traced timings stay simple (AGENTS.md rule 12), except where
the warm-up itself is under test.
"""
import math
import time

import numpy as np
import pytest

from capacitybench.schema import Config, ConfigSpace, GpuOption, Targets, TrafficSpec
from capacitybench.sim import _simulate_run, meets, p95, simulate, simulate_detailed

INF = float("inf")


# --- module-only helpers -------------------------------------------------------------------------


def poisson_trace(rate_rps: float, horizon_s: float, seed: int, start_s: float = 0.0) -> np.ndarray:
    """Homogeneous Poisson arrivals (ms) in [start_s, horizon_s), sorted. Test-local stand-in for traffic.py."""
    rng = np.random.default_rng(seed)
    n = rng.poisson(rate_rps * (horizon_s - start_s))
    return np.sort(rng.uniform(start_s * 1000.0, horizon_s * 1000.0, n))


def burst_trace(
    seed: int,
    *,
    horizon_s: float = 300,
    start_s: float = 0.0,
    base_rps: float = 0.1,
    peak_rps: float = 30.0,
    bursts: tuple[tuple[float, float], ...] = ((60, 40), (200, 40)),
) -> np.ndarray:
    """NHPP by thinning: base_rps outside the bursts, peak_rps inside (start_s, dur_s)."""
    rng = np.random.default_rng(seed)
    n = rng.poisson(peak_rps * (horizon_s - start_s))
    cand = np.sort(rng.uniform(start_s * 1000.0, horizon_s * 1000.0, n))
    sec = cand / 1000.0
    in_burst = np.zeros(n, dtype=bool)
    for a, d in bursts:
        in_burst |= (sec >= a) & (sec < a + d)
    keep = rng.uniform(size=n) < np.where(in_burst, 1.0, base_rps / peak_rps)
    return cand[keep]


def cfg(gpu="HAND", B=1, W=0, mn=1, buf=0, mx=1, sd=60) -> Config:
    return Config(
        gpu=gpu,
        max_batch_size=B,
        wait_ms=W,
        min_containers=mn,
        buffer_containers=buf,
        max_containers=mx,
        scaledown_window_s=sd,
    )


def task_with(task, *, gpus=None, horizon_s=None, kind=None, p95_ms=None, idle_budget_usd=None):
    """A copy of `task` with some fields replaced (model_copy skips validation; inputs are well-formed)."""
    update = {}
    if gpus is not None:
        update["gpus"] = {g.name: g for g in gpus}
        update["space"] = ConfigSpace(gpus=[g.name for g in gpus])
    if horizon_s is not None or kind is not None:
        tr = task.traffic
        update["traffic"] = TrafficSpec(
            kind=kind or tr.kind, horizon_s=horizon_s or tr.horizon_s, base_rps=tr.base_rps
        )
    if p95_ms is not None or idle_budget_usd is not None:
        tg = task.targets
        update["targets"] = Targets(
            p95_ms=tg.p95_ms if p95_ms is None else p95_ms,
            served_frac=tg.served_frac,
            idle_budget_usd=tg.idle_budget_usd if idle_budget_usd is None else idle_budget_usd,
        )
    return task.model_copy(update=update)


# --- queueing-theory checks (thesis A6) ----------------------------------------------------------


def test_md1_matches_pollaczek_khinchine(tiny_task):
    # rho = 0.8, s = 100 ms: s + rho*s / (2(1-rho)) = 300 ms
    task = task_with(tiny_task, horizon_s=20_000)
    arr = poisson_trace(8.0, 20_000, seed=1)
    r = simulate(task, cfg(B=1, W=0, mn=1, mx=1), arr, warmup_s=0)
    assert r.n_dropped == 0
    assert abs(r.mean_latency_ms - 300.0) / 300.0 < 0.05


def test_erlang_c_multi_container(tiny_task, hand_gpu):
    # M/M/4, mu = 1/s, lambda = 3.2/s: C(4, 3.2) ~= 0.596; p95 wait = ln(C/0.05)/(c*mu - lambda) s.
    gpu = hand_gpu.model_copy(update={"name": "EXP", "latency_ms": {1: 1000.0}, "max_batch": 1})
    task = task_with(tiny_task, gpus=[gpu], horizon_s=60_000)
    arr = poisson_trace(3.2, 60_000, seed=2)
    r, waits = simulate_detailed(
        task, cfg(gpu="EXP", B=1, W=0, mn=4, mx=4), arr, service="exp", seed=3, warmup_s=0
    )
    assert r.n_dropped == 0
    assert len(waits) == r.n_requests
    assert abs(np.mean(waits > 0) - 0.596) <= 0.02
    assert abs(p95(waits) - 3099.0) / 3099.0 <= 0.10


# --- nearest-rank p95 and exact fail-fast (thesis A6) ---------------------------------------------


def test_p95_nearest_rank():
    assert p95(np.array([50.0] * 104 + [101.0] * 6)) == 101.0
    assert p95(np.array([50.0] * 105 + [101.0] * 5)) == 50.0
    shuffled = np.random.default_rng(0).permutation(np.array([50.0] * 104 + [101.0] * 6))
    assert p95(shuffled) == 101.0
    with_drops = p95(np.array([10.0] * 19 + [INF] * 2))
    assert not math.isnan(with_drops) and with_drops == INF
    assert p95(np.array([])) == 0.0


def _three_gpus(hand_gpu):
    slow = hand_gpu.model_copy(
        update={
            "name": "SLOW",
            "price_per_s": 0.00012,
            "cold_start_ms": 6000,
            "latency_ms": {1: 160, 2: 175, 4: 205, 8: 260, 16: 380, 32: 620},
        }
    )
    fast = hand_gpu.model_copy(
        update={
            "name": "FAST",
            "price_per_s": 0.0006,
            "cold_start_ms": 12000,
            "latency_ms": {1: 40, 2: 43, 4: 50, 8: 62, 16: 85, 32: 130},
        }
    )
    return [slow, hand_gpu, fast]


def _check_fail_fast(task, c, arr, warmup_s):
    """Run both ways; an abort implies the full run fails that target, no abort implies equality."""
    reason_key = {"drops": "served", "p95": "p95", "idle": "idle"}
    full = simulate(task, c, arr, warmup_s=warmup_s)
    ff = simulate(task, c, arr, fail_fast=True, warmup_s=warmup_s)
    assert not full.aborted and full.abort_reason is None
    if ff.aborted:
        m = meets(task, full)
        assert not all(m.values()), c
        assert m[reason_key[ff.abort_reason]] is False, (c, ff.abort_reason, full)
        assert meets(task, ff)[reason_key[ff.abort_reason]] is False
    else:
        assert ff.abort_reason is None
        assert ff == full, c
    return ff.abort_reason


@pytest.mark.parametrize("warmup_s", [0, 60])
def test_fail_fast_exact(tiny_task, hand_gpu, warmup_s):
    gpus = _three_gpus(hand_gpu)
    task = task_with(tiny_task, gpus=gpus, kind="burst", p95_ms=1000.0, idle_budget_usd=0.12)
    arr = burst_trace(seed=5, start_s=-warmup_s, peak_rps=40.0)
    configs = list(task.space.enumerate(task.gpus))
    picks = np.random.default_rng(11).choice(len(configs), size=30, replace=False)
    reasons = [_check_fail_fast(task, configs[int(i)], arr, warmup_s) for i in picks]

    # Drops abort first only when slow-but-served requests cannot trip the p95 rule: a 60 s target.
    crawl = hand_gpu.model_copy(update={"name": "CRAWL", "latency_ms": {1: 300, 2: 320, 4: 360}, "max_batch": 4})
    drop_task = task_with(task, gpus=[crawl], p95_ms=60_000.0, idle_budget_usd=1.0)
    reasons.append(_check_fail_fast(drop_task, cfg(gpu="CRAWL", B=1, W=0, mn=0, mx=4, sd=10), arr, warmup_s))

    assert None in reasons  # the no-abort branch is exercised
    assert {"drops", "p95", "idle"} <= set(reasons)  # every abort rule is exercised


def test_fail_fast_exact_boundary(tiny_task, hand_gpu):
    # 110 requests on one warm container with 50.5 ms service. Six pairs arrive together, so the
    # second of each pair waits 50.5 ms: latency 101 ms, just over a 100 ms target.
    gpu = hand_gpu.model_copy(update={"latency_ms": {1: 50.5, 2: 60.0}, "max_batch": 2})
    task = task_with(tiny_task, gpus=[gpu], p95_ms=100.0, idle_budget_usd=1.0)
    singles = [k * 1000.0 for k in range(98)]
    pairs = [t for k in range(98, 104) for t in (k * 1000.0, k * 1000.0)]
    arr = np.array(singles + pairs)
    assert len(arr) == 110
    c = cfg(B=1, W=0, mn=1, mx=1)

    full, waits = simulate_detailed(task, c, arr, warmup_s=0)
    lat = waits + 50.5
    assert int(np.sum(lat > 100.0)) == 6
    assert full.p95_ms == 101.0 and meets(task, full)["p95"] is False
    assert np.percentile(lat, 95) < 100.0  # the interpolated p95 (~78 ms) would wrongly pass

    ff = simulate(task, c, arr, fail_fast=True, warmup_s=0)
    assert ff.aborted and ff.abort_reason == "p95"


# --- autoscaler, batching, cold start, warm-up (thesis A5) ----------------------------------------


def test_buffer_only_while_active(tiny_task, hand_gpu):
    # Zero arrivals, min 0, buffer 2: no container ever starts.
    r = simulate(tiny_task, cfg(B=1, mn=0, buf=2, mx=4), np.array([]), warmup_s=0)
    assert r.cost_usd == 0.0 and r.billed_s == 0.0
    assert (r.n_requests, r.p95_ms, r.mean_latency_ms, r.served_frac) == (0, 0.0, 0.0, 1.0)

    # One burst, then silence: once nothing is outstanding, buffer containers count for nothing,
    # so every container shuts down a full window after it last became idle.
    arr = np.arange(200) * 20.0  # 50 rps for 4 s
    run = _simulate_run(tiny_task, cfg(B=4, W=0, mn=0, buf=2, mx=8, sd=10), arr, warmup_s=0)
    assert run.result.n_dropped == 0
    assert len(run.containers) > 1  # the buffer did start extra containers
    last_completion = float(np.max(arr + run.latencies))
    last_ready = max(ready for _, ready, _ in run.containers if ready is not None)
    deadline = max(last_completion, last_ready) + 10_000.0
    for start, ready, stop in run.containers:
        assert stop is not None and stop <= deadline, (start, ready, stop, deadline)
    assert run.result.billed_s <= len(run.containers) * deadline / 1000.0

    # Zero arrivals with min 1: min containers stay warm (and billed) while idle; buffer does not.
    r = simulate(tiny_task, cfg(B=1, mn=1, buf=2, mx=4), np.array([]), warmup_s=0)
    assert r.billed_s == pytest.approx(300.0, abs=1e-9)
    assert r.cost_usd == pytest.approx(300.0 * hand_gpu.price_per_s, abs=1e-12)
    assert r.idle_usd == pytest.approx(300.0 * hand_gpu.price_per_s, abs=1e-12)


def test_batch_closes_at_max_batch(tiny_task):
    arr = np.array([0.0, 1.0, 2.0, 3.0])
    run = _simulate_run(tiny_task, cfg(B=4, W=100, mn=1, mx=1), arr, warmup_s=0)
    np.testing.assert_array_equal(arr + run.latencies, [133.0] * 4)  # 3 + latency(4) = 133


def test_batch_closes_at_wait(tiny_task):
    arr = np.array([0.0, 10.0])
    run = _simulate_run(tiny_task, cfg(B=8, W=50, mn=1, mx=1), arr, warmup_s=0)
    np.testing.assert_array_equal(arr + run.latencies, [160.0, 160.0])  # 50 + latency(2) = 160


def test_cold_start_from_zero(tiny_task):
    r = simulate(tiny_task, cfg(B=1, W=0, mn=0, mx=4), np.array([1000.0]), warmup_s=0)
    assert r.p95_ms >= 8100.0
    assert r.cold_start_s == pytest.approx(8.0)


def test_warmup_excluded(tiny_task, hand_gpu):
    gpu = hand_gpu.model_copy(update={"cold_start_ms": 20_000})
    task = task_with(tiny_task, gpus=[gpu])
    c = cfg(B=16, W=20, mn=0, buf=0, mx=8, sd=60)

    # With the warm-up, the fleet is up by t = 0: no measured request waits for the cold start.
    arr = poisson_trace(20.0, 300, seed=4, start_s=-60)
    warm, waits = simulate_detailed(task, c, arr, warmup_s=60)
    assert warm.n_requests == int(np.sum(arr >= 0)) == len(waits)
    assert warm.p95_ms < 1000.0
    assert np.max(waits) < gpu.cold_start_ms
    assert warm.n_dropped == 0

    # Without it, ~6.7% of requests arrive during the first 20 s cold start: more than p95 allows.
    arr0 = poisson_trace(20.0, 300, seed=4)
    cold = simulate(task, c, arr0, warmup_s=0)
    assert cold.p95_ms > 1000.0

    # Billing and idle spend count from t = 0: a container warm since t = -60 s bills 300 s, not 360 s.
    for w in (0, 60):
        idle = simulate(task, cfg(B=1, mn=1, mx=4), np.array([]), warmup_s=w)
        assert idle.billed_s == pytest.approx(300.0, abs=1e-9)
    # Warm-up busy and cold-start time is not billed either, so billed >= busy + cold still holds.
    assert warm.billed_s >= warm.busy_s + warm.cold_start_s - 1e-6
    end_s = _simulate_run(task, c, arr, warmup_s=60).end_ms / 1000.0
    assert warm.billed_s <= c.max_containers * end_s + 1e-6  # nothing before t = 0 is billed


def test_arrivals_before_warmup_rejected(tiny_task):
    with pytest.raises(ValueError):
        simulate(tiny_task, cfg(), np.array([-1.0, 5.0]), warmup_s=0)


# --- conservation, overload, boundaries, determinism, speed --------------------------------------


@pytest.mark.parametrize("warmup_s", [0, 60])
def test_conservation(tiny_task, hand_gpu, warmup_s):
    slow = hand_gpu.model_copy(update={"name": "SLOW", "latency_ms": {1: 300, 2: 320, 4: 360}, "max_batch": 4})
    task = task_with(tiny_task, gpus=[hand_gpu, slow], kind="burst")
    arr = burst_trace(seed=7, start_s=-warmup_s, peak_rps=35.0)
    configs = [
        cfg(B=16, W=20, mn=1, buf=1, mx=8, sd=60),
        cfg(B=1, W=0, mn=0, buf=0, mx=4, sd=10),
        cfg(gpu="SLOW", B=1, W=0, mn=0, buf=2, mx=4, sd=180),  # overloaded: drops
        cfg(B=32, W=100, mn=4, buf=2, mx=16, sd=180),
    ]
    saw_drops = False
    for c in configs:
        run = _simulate_run(task, c, arr, warmup_s=warmup_s)
        r = run.result
        completed = int(np.sum(np.isfinite(run.latencies)))
        assert r.n_requests == int(np.sum(arr >= 0))
        assert completed + r.n_dropped == r.n_requests
        assert r.served_frac == pytest.approx((r.n_requests - r.n_dropped) / r.n_requests)
        assert r.billed_s >= r.busy_s + r.cold_start_s - 1e-6
        assert r.cost_usd == pytest.approx(r.billed_s * task.gpus[c.gpu].price_per_s, abs=1e-9)
        assert r.idle_usd >= 0.0
        saw_drops |= r.n_dropped > 0
    assert saw_drops


def test_timeout_drops_and_fast(tiny_task, hand_gpu):
    # Slowest GPU: latency(1) = 300 ms, so 4 containers serve ~13 rps against a 40 rps burst.
    slow = hand_gpu.model_copy(update={"name": "SLOW", "latency_ms": {1: 300, 2: 320, 4: 360}, "max_batch": 4})
    task = task_with(tiny_task, gpus=[slow], kind="burst")
    arr = burst_trace(seed=8, peak_rps=40.0)
    t0 = time.perf_counter()
    r = simulate(task, cfg(gpu="SLOW", B=1, W=0, mn=0, buf=0, mx=4, sd=60), arr, warmup_s=0)
    assert time.perf_counter() - t0 < 2.0
    assert r.n_dropped > 0
    assert r.p95_ms == INF


def test_scaledown_boundary_inclusive(tiny_task, hand_gpu):
    # Arrival at 0; cold start 8000 ms; done at 8100 ms; idle exactly 10 s at 18100 ms -> shut down then.
    run = _simulate_run(tiny_task, cfg(B=1, W=0, mn=0, mx=4, sd=10), np.array([0.0]), warmup_s=0)
    assert run.containers == [(0.0, 8000.0, 18_100.0)]
    assert run.result.billed_s == pytest.approx(18.1, abs=1e-9)
    assert run.result.cost_usd == pytest.approx(18.1 * hand_gpu.price_per_s, abs=1e-12)


def test_deterministic(tiny_task, hand_gpu):
    gpus = _three_gpus(hand_gpu)
    task = task_with(tiny_task, gpus=gpus, kind="burst")
    arr = burst_trace(seed=9, start_s=-60)
    for c in (cfg(B=16, W=20, mn=0, buf=1, mx=8, sd=60), cfg(gpu="SLOW", B=4, W=50, mn=1, buf=2, mx=16, sd=10)):
        a = simulate(task, c, arr)
        b = simulate(task, c, arr.copy())
        assert a == b and a.model_dump_json() == b.model_dump_json()
    e1 = simulate(task, cfg(B=1, mn=2, mx=4), arr, service="exp", seed=5)
    e2 = simulate(task, cfg(B=1, mn=2, mx=4), arr, service="exp", seed=5)
    assert e1 == e2


def test_runtime_budget(tiny_task):
    arr = poisson_trace(25.0, 300, seed=6)
    assert 7_000 <= len(arr) <= 8_000
    for c in (cfg(B=1, W=0, mn=0, buf=1, mx=16, sd=60), cfg(B=16, W=20, mn=1, buf=1, mx=8, sd=60)):
        best = INF
        for _ in range(3):
            t0 = time.perf_counter()
            simulate(tiny_task, c, arr, warmup_s=0)
            best = min(best, time.perf_counter() - t0)
        assert best < 0.25, (c, best)
