"""Unit I (docs/tasks/09-planner-queue-model.md, step 5): busy time and the on-demand slot triggers from the chain.
A separate module (N-3): reverting unit I deletes this file with the code."""
import math

import pytest

from capacitybench import analytic
from capacitybench.schema import Config, TrafficSpec, interp_latency


def _cfg(**kw):
    base = dict(gpu="HAND", max_batch_size=16, wait_ms=0, min_containers=1, buffer_containers=0,
                max_containers=8, scaledown_window_s=60)
    return Config(**{**base, **kw})


def _steady(t, rps):
    return t.model_copy(update={"traffic": TrafficSpec(kind="steady", base_rps=rps, horizon_s=300)})


def test_busy_is_serving_times_utilisation(tiny_task):
    t = _steady(tiny_task, 60.0)
    c = _cfg()
    g = analytic._gpu(t, c)
    fam = analytic._family(g, 16, analytic._window(t, c))
    (dur, lam), = analytic._segments(t.traffic)
    m, = analytic._serving(t, c)
    U = analytic._chain(fam, analytic._round3(lam / m)).util
    assert analytic._busy_chain(t, c) == pytest.approx(dur * m * U, rel=1e-12)


def test_busy_at_low_load_is_work_conserving(tiny_task):
    # 2 rps on HAND, wait 0: batches of ~1, so busy ~ requests x s(1)
    t = _steady(tiny_task, 2.0)
    busy = analytic._busy_chain(t, _cfg())
    assert busy == pytest.approx(2.0 * 300 * interp_latency(tiny_task.gpus["HAND"], 1) / 1000, rel=0.03)


def test_busy_drops_zero_rate_segments(tiny_task):
    t = tiny_task.model_copy(update={"traffic": TrafficSpec(kind="burst", base_rps=0.0, peak_rps=30.0, horizon_s=300,
                                                            bursts=[(50, 40), (200, 30)])})
    c = _cfg(min_containers=0)
    g = analytic._gpu(t, c)
    fam = analytic._family(g, 16, 0.0)
    want = sum(d * m * analytic._chain(fam, analytic._round3(lam / m)).util
               for (d, lam), m in zip(analytic._segments(t.traffic), analytic._serving(t, c)) if lam > 0)
    assert analytic._busy_chain(t, c) == pytest.approx(want, rel=1e-12)


def test_slot_triggers_follow_step3(tiny_task):
    t = _steady(tiny_task, 150.0)
    c = _cfg(buffer_containers=1, scaledown_window_s=60)
    g = analytic._gpu(t, c)
    fam = analytic._family(g, 16, 0.0)
    (dur, lam, ps, pu, T), = analytic._slot_triggers(t, c)
    assert T == 60.0
    assert ps[0] == ps[1] == 1.0                         # j <= buf + 1
    for j in range(3, c.max_containers + 1):
        k = j - 2
        m = analytic._s_k(fam, lam, T, k, 1)
        assert ps[j - 1] == analytic._trigger(fam, analytic._round3(lam / m), m, k * 16)
    assert pu[0] == 1.0
    for j in range(2, c.max_containers + 1):
        assert pu[j - 1] == (1.0 - analytic._idle_share(fam, lam, j - 1)) ** (j - 1)


def test_slot_triggers_use_the_trigger_window_for_bursts(tiny_task):
    t = tiny_task.model_copy(update={"traffic": TrafficSpec(kind="burst", base_rps=1.0, peak_rps=60.0, horizon_s=300,
                                                            bursts=[(50, 40)])})
    trig = analytic._slot_triggers(t, _cfg(scaledown_window_s=60))
    assert [x[4] for x in trig] == [min(d, 60.0) for d, _ in analytic._segments(t.traffic)]


def test_zero_rate_segment_triggers(tiny_task):
    t = tiny_task.model_copy(update={"traffic": TrafficSpec(kind="burst", base_rps=0.0, peak_rps=30.0, horizon_s=300,
                                                            bursts=[(50, 40)])})
    c = _cfg(min_containers=0, buffer_containers=1)
    for dur, lam, ps, pu, T in analytic._slot_triggers(t, c):
        if lam == 0:
            assert ps == [1.0, 1.0] + [0.0] * 6 and pu == [1.0] + [0.0] * 7


def test_idle_and_cost_finite_and_consistent(tiny_task):
    for rps in (0.05, 2.0, 60.0):
        t = _steady(tiny_task, rps)
        for kw in ({}, {"min_containers": 0}, {"buffer_containers": 1}, {"wait_ms": 20}):
            p = analytic.predict_v2(t, _cfg(**kw))
            price = tiny_task.gpus["HAND"].price_per_s
            assert math.isfinite(p.cost_usd) and 0.0 <= p.idle_usd <= p.cost_usd + 1e-12
            assert p.cost_usd >= price * analytic._busy_chain(t, _cfg(**kw)) - 1e-12


def test_p95_unchanged_by_unit_i(tiny_task):
    t = _steady(tiny_task, 60.0)                          # steady: no cold term, so p95 is the queue term alone
    for c in list(tiny_task.space.enumerate(tiny_task.gpus))[::7]:
        assert analytic.predict_v2(t, c).p95_ms == analytic._queue_p95(t, c)
