import math

from capacitybench import analytic
from capacitybench.schema import Config, TrafficSpec


def _cfg(**kw):
    base = dict(gpu="HAND", max_batch_size=16, wait_ms=20, min_containers=1, buffer_containers=0,
                max_containers=8, scaledown_window_s=60)
    return Config(**{**base, **kw})


def test_predict_hand_values(tiny_task):
    # HAND: latency(16) = 220 ms -> mu = 1000*16/220 = 72.727 rps per container; steady 5 rps.
    p = analytic.predict(tiny_task, _cfg())
    assert math.isclose(p.p95_ms, min(20, 1000 * 15 * 8 / 5) + 220.0, rel_tol=1e-9)  # C(8, 0.06875) << 0.05
    busy = 5 * 300 * 220 / (1000 * 16)
    assert math.isclose(p.cost_usd, 0.0002 * max(300, busy), rel_tol=1e-9)
    assert math.isclose(p.idle_usd, 0.0002 * (max(300, busy) - busy), rel_tol=1e-9)


def test_predict_overloaded_is_infinite(tiny_task):
    t = tiny_task.model_copy(update={"traffic": TrafficSpec(kind="steady", base_rps=10_000.0)})
    assert analytic.predict(t, _cfg(max_containers=4)).p95_ms == math.inf


def test_predict_zero_traffic(tiny_task):
    t = tiny_task.model_copy(update={"traffic": TrafficSpec(kind="steady", base_rps=0.0)})
    p = analytic.predict(t, _cfg())
    assert p.p95_ms == 220.0 and math.isfinite(p.cost_usd)


def test_queueing_planner_valid_deterministic_and_feasible_when_possible(tiny_task):
    c = analytic.queueing_planner(tiny_task)
    assert tiny_task.space.validate_config(c, tiny_task.gpus) is None
    assert analytic.queueing_planner(tiny_task) == c
    p = analytic.predict(tiny_task, c)
    assert p.p95_ms <= tiny_task.targets.p95_ms and p.idle_usd <= tiny_task.targets.idle_budget_usd


def test_constant_guess_is_leave_one_out_mode(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    o = t.oracle
    mk = lambda tid, **kw: t.model_copy(update={"task_id": tid, "oracle": o.model_copy(update={"config": o.config.model_copy(update=kw)})})
    others = [mk("a", max_batch_size=4), mk("b", max_batch_size=4), mk("c", max_batch_size=1), t]
    g = analytic.constant_guess(t, others)
    assert g.max_batch_size == 4                      # mode over a, b, c; t itself excluded
    assert t.space.validate_config(g, t.gpus) is None
