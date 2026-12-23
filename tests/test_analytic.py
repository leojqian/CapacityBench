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


def _oracle_variant(t, tid, **kw):
    o = t.oracle
    return t.model_copy(update={"task_id": tid, "oracle": o.model_copy(update={"config": o.config.model_copy(update=kw)})})


def test_constant_guess_leave_slot_out(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    a = _oracle_variant(t, "a", max_batch_size=4)
    b = _oracle_variant(t, "b", max_batch_size=4)
    c = _oracle_variant(t, "c", max_batch_size=1)
    sibs = [_oracle_variant(t, f"s{i}", max_batch_size=1) for i in range(5)]  # would flip the mode to 1
    slots = {t.task_id: 7, **{s.task_id: 7 for s in sibs}}
    others = [a, b, c, t, *sibs]
    assert analytic.constant_guess(t, others, slots).max_batch_size == 4      # siblings ignored
    assert analytic.constant_guess(t, others).max_batch_size == 1             # slots=None: leave-one-out only


def test_sibling_guess_nearest_mean_rate_tie_lowest_id(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    mk = lambda tid, rps, **kw: _oracle_variant(t, tid, **kw).model_copy(update={"traffic": TrafficSpec(kind="steady", base_rps=rps, horizon_s=300)})
    far = mk("far", 50.0, max_batch_size=1)
    near_b = mk("nb", 6.0, max_batch_size=4)
    near_a = mk("na", 4.0, max_batch_size=16, wait_ms=0)   # |4-5| == |6-5|: tie -> lowest id "na"
    other_cluster = mk("oc", 5.0, max_batch_size=1)
    slots = {t.task_id: 1, "far": 1, "nb": 1, "na": 1, "oc": 2}
    g = analytic.sibling_guess(t, [t, far, near_b, near_a, other_cluster], slots)
    assert g.max_batch_size == 16 and g.wait_ms == 0
    assert t.space.validate_config(g, t.gpus) is None


def test_sibling_guess_none_without_sibling(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    assert analytic.sibling_guess(t, [t], {t.task_id: 1}) is None
    assert analytic.sibling_guess(t, [t, _oracle_variant(t, "x")], {t.task_id: 1, "x": 2}) is None
    assert analytic.sibling_guess(t, [t, _oracle_variant(t, "x")], {}) is None   # v1: own cluster
