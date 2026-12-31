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


# ---- Amendment A (Task 11): planner v2 and plan-then-probe ----
import importlib.util  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from capacitybench import search  # noqa: E402
from capacitybench.schema import interp_latency  # noqa: E402


def _steady(t, rps, **kw):
    return t.model_copy(update={"traffic": TrafficSpec(kind="steady", base_rps=rps, horizon_s=300), **kw})


def test_predict_v2_wait0_low_load_batch_near_one(tiny_task):
    # HAND, 5 rps, wait 0: a container is almost always free, so batches hold ~1 request (100 ms),
    # not the full batch of 16 (220 ms) that v1 assumes.
    g = tiny_task.gpus["HAND"]
    c = _cfg(wait_ms=0)
    assert analytic.effective_batch(tiny_task, c) == 1.0
    p = analytic.predict_v2(tiny_task, c)
    # one container serving, busy about half the time: a request waits less than one batch-1 service (spec 09:
    # the bulk-service chain replaced pass 2's residual formula s(1) * (2 - 0.05 / 0.5))
    assert interp_latency(g, 1) < p.p95_ms < 2 * interp_latency(g, 1)
    assert p.p95_ms < analytic.predict(tiny_task, c).p95_ms


def test_effective_batch_monotone_in_wait_up_to_max(tiny_task):
    t = _steady(tiny_task, 60.0)
    bs = [analytic.effective_batch(t, _cfg(wait_ms=w)) for w in (0, 20, 50, 100, 200, 1000)]
    assert all(1.0 <= x <= 16 for x in bs)
    assert bs == sorted(bs) and bs[0] < bs[-1]
    assert bs[-1] == 16


def test_effective_batch_bounded_and_deterministic_at_extreme_load(tiny_task):
    t = _steady(tiny_task, 1e6)
    c = _cfg(wait_ms=100, max_containers=4)
    assert analytic.effective_batch(t, c) == analytic.effective_batch(t, c) == 16
    assert analytic.predict_v2(t, c).p95_ms == math.inf


def test_predict_v2_bills_buffer_containers(tiny_task):
    p0 = analytic.predict_v2(tiny_task, _cfg(buffer_containers=0))
    p1 = analytic.predict_v2(tiny_task, _cfg(buffer_containers=1))
    extra = tiny_task.gpus["HAND"].price_per_s * tiny_task.traffic.horizon_s  # one buffer container, whole horizon
    assert math.isclose(p1.cost_usd - p0.cost_usd, extra, rel_tol=1e-9)
    # the buffer's time is idle except what the busy model puts on it (spec 09 unit I: busy rests on the serving
    # count, which includes the buffer while in use; the base and unit Q's busy ignore the buffer: exactly extra)
    assert 0.0 < p1.idle_usd - p0.idle_usd <= extra * (1 + 1e-9)
    # v1 never billed it
    assert analytic.predict(tiny_task, _cfg(buffer_containers=1)).cost_usd == analytic.predict(tiny_task, _cfg()).cost_usd
    # a buffer inside the min pool costs nothing extra
    q0 = analytic.predict_v2(tiny_task, _cfg(min_containers=4, buffer_containers=0))
    q1 = analytic.predict_v2(tiny_task, _cfg(min_containers=4, buffer_containers=1))
    assert q0.cost_usd == q1.cost_usd


@pytest.mark.parametrize("traffic", [
    TrafficSpec(kind="diurnal", base_rps=2.0, peak_rps=150.0, horizon_s=120),
    TrafficSpec(kind="burst", base_rps=0.5, peak_rps=150.0, horizon_s=120, bursts=[(30, 40)]),
])
def test_predict_v2_cold_start_for_diurnal_and_burst(tiny_task, traffic):
    t = tiny_task.model_copy(update={"traffic": traffic})
    cold = t.gpus["HAND"].cold_start_ms
    c = _cfg(min_containers=0, buffer_containers=0, wait_ms=0)   # need = 3 > min + buffer = 0
    assert analytic.predict_v2(t, c).p95_ms >= cold
    warm = _cfg(min_containers=4, buffer_containers=0, wait_ms=0)  # min + buffer >= need: no cold term
    assert analytic.predict_v2(t, warm).p95_ms < cold
    if traffic.kind == "diurnal":
        assert analytic.predict(t, c).p95_ms < cold   # v1 gave the term only to burst traffic


def test_queueing_planner_v2_deterministic_no_oracle_no_simulator(tiny_task, monkeypatch):
    assert tiny_task.oracle is None
    boom = lambda *a, **k: (_ for _ in ()).throw(AssertionError("planner v2 called the simulator"))
    monkeypatch.setattr(search, "simulate", boom)
    monkeypatch.setattr("capacitybench.sim.simulate", boom)
    for margin in (1.0, 1.5, 2.0):
        c = analytic.queueing_planner_v2(tiny_task, margin)
        assert tiny_task.space.validate_config(c, tiny_task.gpus) is None
        assert analytic.queueing_planner_v2(tiny_task, margin) == c
        p = analytic.predict_v2(tiny_task, c)
        assert margin * p.p95_ms <= tiny_task.targets.p95_ms and p.idle_usd <= tiny_task.targets.idle_budget_usd


def test_queueing_planner_v2_margin_never_cheaper(tiny_task):
    costs = [analytic.predict_v2(tiny_task, analytic.queueing_planner_v2(tiny_task, m)).cost_usd for m in (1.0, 2.0, 5.0)]
    assert costs == sorted(costs)


def test_plan_probe_budget_distinct_first_is_planner(tiny_task_with_oracle, monkeypatch):
    t = tiny_task_with_oracle
    seen = []
    real = search.arrivals
    monkeypatch.setattr(search, "arrivals", lambda spec, seed, **kw: seen.append(seed) or real(spec, seed, **kw))
    calls = []
    probe = search.dev_probe(t)
    h = search.plan_probe_search(t, lambda c: calls.append(c) or probe(c), 8, 1.25)
    assert len(h) == 8 and len({c for c, _ in h}) == 8 and calls == [c for c, _ in h]
    assert h[0][0] == analytic.queueing_planner_v2(t, 1.25)
    assert all(t.space.validate_config(c, t.gpus) is None for c, _ in h)
    assert set(seen) == {t.dev_seed}
    assert search.plan_probe_search(t, probe, 8, 1.25) == h


def test_plan_probe_ranks_feasible_by_cost_then_rest_by_p95(tiny_task):
    order = analytic.rank_v2(tiny_task, 1.25)
    assert len(order) == len(set(order)) == len(list(tiny_task.space.enumerate(tiny_task.gpus)))
    tg = tiny_task.targets
    ps = [analytic.predict_v2(tiny_task, c) for c in order]
    feas = [1.25 * p.p95_ms <= tg.p95_ms and p.idle_usd <= tg.idle_budget_usd for p in ps]
    nf = sum(feas)
    assert feas == [True] * nf + [False] * (len(order) - nf)
    assert [p.cost_usd for p in ps[:nf]] == sorted(p.cost_usd for p in ps[:nf])
    assert [p.p95_ms for p in ps[nf:]] == sorted(p.p95_ms for p in ps[nf:])


def test_tuned_constants_exist():
    assert analytic.PLANNER_MARGIN in (1.0, 1.1, 1.25, 1.5, 2.0)
    assert search.DELTA_STAR in search.DELTAS


def _calibrate_module():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("calibrate_v1", root / "analysis" / "calibrate_v1.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["calibrate_v1"] = m
    spec.loader.exec_module(m)
    return m


def test_calibrate_refuses_v2_tasks(tmp_path):
    cal = _calibrate_module()
    with pytest.raises(SystemExit):
        cal.main(["--tasks", "data/v2/tasks.jsonl", "--out-dir", str(tmp_path)])


def test_calibrate_choice_rule_ties_to_smaller():
    cal = _calibrate_module()
    assert cal.pick({1.0: 0.2, 1.1: 0.3, 1.25: 0.3, 2.0: 0.1}) == 1.1
    assert cal.pick({0.0: 0.5, 0.05: 0.5}) == 0.0


# ---- Task 11 pass 2 (Step 5b): distinct-prediction probing, on-demand billing, residual service ----

def test_plan_probe_probes_distinct_predictions(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    h = search.plan_probe_search(t, search.dev_probe(t), 8, 1.25)
    keys = [analytic.prediction_key(analytic.predict_v2(t, c)) for c, _ in h]
    assert len(h) == 8 and len(set(keys)) == 8
    assert h[0][0] == analytic.queueing_planner_v2(t, 1.25)
    ranked = analytic.rank_v2(t, 1.25)
    idx = [ranked.index(c) for c, _ in h]
    assert idx == sorted(idx)            # walked in ranking order


def test_plan_probe_fills_budget_when_predictions_run_out(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    n_keys = len({analytic.prediction_key(p) for _, p in analytic.ranked_v2(t, 1.25)})
    h = search.plan_probe_search(t, search.dev_probe(t), n_keys + 5, 1.25)
    assert len(h) == n_keys + 5 and len({c for c, _ in h}) == n_keys + 5


def _cost(t, **kw):
    return analytic.predict_v2(t, _cfg(**kw)).cost_usd


def test_on_demand_keep_alive_grows_with_scaledown_window(tiny_task):
    # 0.05 rps (gaps ~20 s), scale from zero: a longer window keeps the container billed between requests
    t = _steady(tiny_task, 0.05)
    costs = [_cost(t, min_containers=0, max_batch_size=1, wait_ms=0, scaledown_window_s=w) for w in (10, 60, 180)]
    assert costs[0] < costs[1] < costs[2]
    assert costs[2] <= tiny_task.gpus["HAND"].price_per_s * 300 * 1.0001   # never more than one container


def test_on_demand_starts_billed_and_grow_with_load(tiny_task):
    # batch 1, scale from zero: more load -> more concurrent requests -> more on-demand containers
    costs = [_cost(_steady(tiny_task, r), min_containers=0, max_batch_size=1, wait_ms=0, scaledown_window_s=10)
             for r in (1.0, 4.0, 8.0)]
    assert costs == sorted(costs) and costs[0] < costs[-1]
    p = analytic.predict_v2(_steady(tiny_task, 4.0), _cfg(min_containers=0, max_batch_size=1, wait_ms=0))
    assert p.cost_usd > analytic.predict(_steady(tiny_task, 4.0), _cfg(min_containers=0, max_batch_size=1, wait_ms=0)).cost_usd


def test_on_demand_burst_cost_grows_with_scaledown_window(tiny_task):
    t = tiny_task.model_copy(update={"traffic": TrafficSpec(kind="burst", base_rps=0.1, peak_rps=60.0, horizon_s=300,
                                                             bursts=[(50, 40), (200, 30)])})
    costs = [_cost(t, min_containers=0, max_batch_size=4, wait_ms=0, scaledown_window_s=w) for w in (10, 60, 180)]
    assert costs == sorted(costs) and costs[0] < costs[-1]


def test_residual_service_grows_with_load_and_fades_with_wait(tiny_task):
    g = tiny_task.gpus["HAND"]
    p95s = [analytic.predict_v2(_steady(tiny_task, r), _cfg(wait_ms=0)).p95_ms for r in (1.0, 2.0, 4.0)]  # batch ~1
    assert all(x > interp_latency(g, 1) for x in p95s) and p95s == sorted(p95s) and p95s[0] < p95s[-1]
    c = _cfg(wait_ms=200)    # a batch that cannot fill waits its whole window (spec 09: the chain replaced wait + s(b_eff))
    assert analytic.predict_v2(tiny_task, c).p95_ms >= c.wait_ms + interp_latency(g, 1)


def test_analytic_uses_wait_plus_rearm(tiny_task):
    # R = 61.3, W = 20 must predict exactly what W' = 81.3 predicts with no R (81.3 is off-grid: model_construct).
    r = tiny_task.model_copy(update={"rearm_ms": 61.3})
    c = _cfg(wait_ms=20)
    c_eq = Config.model_construct(**{**c.model_dump(), "wait_ms": 81.3})
    assert analytic.predict_v2(r, c) == analytic.predict_v2(tiny_task, c_eq)
    assert analytic.predict_v2(r, c) != analytic.predict_v2(tiny_task, c)
    # W = 0 executes at once: R adds nothing
    c0 = _cfg(wait_ms=0)
    assert analytic.predict_v2(r, c0) == analytic.predict_v2(tiny_task, c0)
    assert analytic._eff_wait(r, c) == 81.3 and analytic._eff_wait(r, c0) == 0 and analytic._eff_wait(tiny_task, c) == 20


def test_eff_wait_no_rearm_at_batch_one(tiny_task):
    """Review finding 7 (docs/tasks/03-deferred-review-fixes.md): at max_batch_size 1 every batch is full when it
    opens, so the simulator executes it at once and never adds R (sim.open_batch); _eff_wait must not add it."""
    r = tiny_task.model_copy(update={"rearm_ms": 61.3})
    c1 = _cfg(max_batch_size=1, wait_ms=20)
    assert analytic._eff_wait(r, c1) == 20
    assert analytic.predict_v2(r, c1) == analytic.predict_v2(tiny_task, c1)
    assert analytic._eff_wait(r, _cfg(max_batch_size=4, wait_ms=20)) == 81.3  # B > 1 still adds R


def _shifted(task, ms):
    """The task with every latency-table entry raised by ms (interp_latency is linear, so every batch size is)."""
    gpus = {n: g.model_copy(update={"latency_ms": {b: v + ms for b, v in g.latency_ms.items()}})
            for n, g in task.gpus.items()}
    return task.model_copy(update={"gpus": gpus})


def test_predict_v2_uses_the_gap_model_median(tiny_task):
    """Review finding 3 (docs/tasks/03-deferred-review-fixes.md): planner v2 adds the gap model's median to every
    batch's service time (the simulator runs a batch for h(b) x m + gap); the handler model, whose median multiplier
    is exactly 1, changes nothing."""
    from capacitybench.schema import GapModel, HandlerModel

    gm = GapModel()
    g = tiny_task.model_copy(update={"gap_model": gm, "rearm_ms": 61.3})
    sh = _shifted(tiny_task.model_copy(update={"rearm_ms": 61.3}), gm.median_ms)
    for kw in ({}, {"wait_ms": 0}, {"max_batch_size": 1}, {"min_containers": 0, "buffer_containers": 1}):
        c = _cfg(**kw)
        assert analytic.predict_v2(g, c) == analytic.predict_v2(sh, c), kw
        assert analytic.effective_batch(g, c) == analytic.effective_batch(sh, c), kw
    no_gap = tiny_task.model_copy(update={"rearm_ms": 61.3})
    assert analytic.predict_v2(g, _cfg()) != analytic.predict_v2(no_gap, _cfg())
    h = tiny_task.model_copy(update={"handler_model": HandlerModel()})
    assert analytic.predict_v2(h, _cfg()) == analytic.predict_v2(tiny_task, _cfg())


def test_predict_v2_cold_start_when_only_buffer_covers_need(tiny_task):
    """Spec 08 F2 (docs/tasks/08-planner-fixes.md): a buffer container counts only while a request is outstanding
    (AGENTS.md rule 4, sim.autoscale), so between bursts the pool falls to min_containers and each burst waits
    through a cold start. min 0 + buffer 1 >= n = 1 must still get the cold term; min >= n must not."""
    t = tiny_task.model_copy(update={"traffic": TrafficSpec(kind="burst", base_rps=0.5, peak_rps=30.0, horizon_s=120,
                                                            bursts=[(30, 40)])})
    cold = t.gpus["HAND"].cold_start_ms
    c = _cfg(min_containers=0, buffer_containers=1, wait_ms=0)
    assert analytic._containers_needed(t, c) == 1
    mean, peak = analytic.traffic_rates(t.traffic)
    assert min(cold / 1000.0, 40) * peak / (mean * t.traffic.horizon_s) > 0.05  # the cold start is over the 5% share
    assert analytic.predict_v2(t, c).p95_ms >= cold
    for mn in (1, 2):  # min_containers >= n: no cold term, with or without a buffer
        for buf in (0, 1):
            assert analytic.predict_v2(t, _cfg(min_containers=mn, buffer_containers=buf, wait_ms=0)).p95_ms < cold
