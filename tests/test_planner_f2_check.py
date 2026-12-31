"""Spec 08: the planner F2 fidelity check (analysis/planner_f2_check.py)."""
import json
import math

import pytest

from analysis import planner_f2_check as f2
from capacitybench import analytic


def _rec(sim_p95, pred_base, pred_fix, target=100.0):
    return {"sim_p95": list(sim_p95), "target": target, "pred_base": pred_base, "pred_fix": pred_fix}


def _fail(n=1):
    """A changed config that fails p95 on 5 of 5 traces, sim median 200, base 100 (|log| 0.69), fix 200 (0)."""
    return [_rec([200.0] * 5, 100.0, 200.0) for _ in range(n)]


def _pass(n=1):
    """A changed config that meets p95 on every trace, sim median 50, base 50 (0), fix 150 (|log| 1.10)."""
    return [_rec([50.0] * 5, 50.0, 150.0) for _ in range(n)]


# ---- the rule


def test_adopt_when_both_criteria_hold():
    d = f2.decide(_fail(15) + _pass(5) + [_rec([90.0] * 5, 80.0, 80.0)] * 7)  # 7 unchanged
    assert d["n_sampled"] == 27 and d["n_changed"] == 20
    assert d["fail_share"] == 0.75 and d["criterion_1"] and d["criterion_2"]
    assert d["median_abs_log_fix"] == 0.0 and d["median_abs_log_base"] == pytest.approx(math.log(2))
    assert d["decision"] == "adopt"


def test_small_changed_set_rejects_even_if_both_criteria_hold():
    d = f2.decide(_fail(19) + [_rec([90.0] * 5, 80.0, 80.0)] * 30)
    assert d["n_changed"] == 19 and d["criterion_1"] and d["criterion_2"]
    assert d["decision"] == "reject" and "19 < 20" in d["reason"]


def test_empty_changed_set_rejects_without_nan():
    d = f2.decide([_rec([90.0] * 5, 80.0, 80.0)] * 3)
    assert d["n_changed"] == 0 and d["decision"] == "reject"
    assert d["fail_share"] is None and d["median_abs_log_base"] is None and d["median_abs_log_fix"] is None
    assert f2.decide([])["decision"] == "reject"


def test_criterion_1_at_exactly_half_holds_below_half_rejects():
    d = f2.decide(_fail(10) + _pass(10))
    assert d["fail_share"] == 0.5 and d["criterion_1"]
    d = f2.decide(_fail(9) + _pass(11))
    assert not d["criterion_1"] and d["decision"] == "reject" and d["reason"] == "criterion 1 fails"


def test_fails_p95_needs_4_of_5_traces_and_inf_fails():
    assert f2.fails_p95([101, 101, 101, 101, 99], 100.0)
    assert not f2.fails_p95([101, 101, 101, 100, 99], 100.0)  # p95 equal to the target meets it (sim.meets)
    assert f2.fails_p95([math.inf] * 4 + [1.0], 100.0)


def test_a_tie_in_criterion_2_is_not_lower():
    # base under by log 2, fix over by log 2: equal medians
    recs = [_rec([200.0] * 5, 100.0, 400.0) for _ in range(20)]
    d = f2.decide(recs)
    assert d["median_abs_log_base"] == d["median_abs_log_fix"]
    assert d["criterion_1"] and not d["criterion_2"] and d["decision"] == "reject"
    assert d["reason"] == "criterion 2 fails"


def test_infinite_simulated_p95_counts_as_plus_inf_in_both_criteria():
    assert f2.abs_log(math.inf, 100.0) == math.inf
    # 11 of 20 changed configs drop requests (median p95 inf): both medians are inf, a tie, not lower
    recs = [_rec([math.inf] * 5, 100.0, 8100.0) for _ in range(11)] + _fail(9)
    d = f2.decide(recs)
    assert d["fail_share"] == 1.0
    assert d["median_abs_log_base"] == math.inf and d["median_abs_log_fix"] == math.inf
    assert not d["criterion_2"] and d["decision"] == "reject"
    # with fewer inf configs the median is finite and np.median keeps inf in the ordering
    recs = [_rec([math.inf] * 5, 100.0, 8100.0) for _ in range(3)] + _fail(17)
    d = f2.decide(recs)
    assert math.isfinite(d["median_abs_log_base"]) and d["decision"] == "adopt"


def test_sim_median_over_the_five_traces_keeps_inf():
    # 3 of 5 traces inf: the median is inf
    d = f2.decide([_rec([1.0, 2.0, math.inf, math.inf, math.inf], 100.0, 200.0)])
    assert d["median_abs_log_base"] == math.inf


def test_abs_log_refuses_a_non_finite_prediction():
    with pytest.raises(ValueError):
        f2.abs_log(100.0, math.inf)
    assert f2.abs_log(50.0, 100.0) == pytest.approx(math.log(2)) == f2.abs_log(200.0, 100.0)


def test_changed_set_is_by_predicted_p95():
    recs = [_rec([1.0] * 5, 10.0, 10.0), _rec([1.0] * 5, 10.0, 18010.0)]
    assert f2.changed_set(recs) == [recs[1]]


def test_score_is_pass_times_capped_cost_ratio():
    assert f2.score({"passed": False, "cost": 1.0}, {"cost": 2.0}) == 0.0
    assert f2.score({"passed": True, "cost": 4.0}, {"cost": 2.0}) == 0.5
    assert f2.score({"passed": True, "cost": 1.0}, {"cost": 2.0}) == 1.0
    assert f2.score({"passed": True, "cost": 0.0}, {"cost": 2.0}) == 1.0


# ---- the sample


def test_feasible_head_is_the_first_20_predicted_feasible(tiny_task):
    ranked = analytic.ranked_v2(tiny_task, f2.MARGIN)
    head = f2.feasible_head(tiny_task, ranked)
    tg = tiny_task.targets
    ok = [c for c, p in ranked if f2.MARGIN * p.p95_ms <= tg.p95_ms and p.idle_usd <= tg.idle_budget_usd]
    assert 5 < len(ok) < 20 and [c for c, _ in head] == ok  # fewer than 20 feasible: all of them
    assert [c for c, _ in f2.feasible_head(tiny_task, ranked, k=5)] == ok[:5]
    loose = tiny_task.model_copy(update={"targets": tg.model_copy(update={"idle_budget_usd": 10.0})})
    rl = analytic.ranked_v2(loose, f2.MARGIN)
    okl = [c for c, p in rl if f2.MARGIN * p.p95_ms <= 600.0]
    assert len(okl) > 20 and [c for c, _ in f2.feasible_head(loose, rl)] == okl[:20]
    assert all(math.isfinite(p.p95_ms) for _, p in head)
    tight = tiny_task.model_copy(update={"targets": tg.model_copy(update={"p95_ms": 1.0})})
    assert f2.feasible_head(tight, analytic.ranked_v2(tight, f2.MARGIN)) == []


def test_constants_match_the_spec():
    assert (f2.MARGIN, f2.N_SAMPLE, f2.ROLE, f2.N_SEEDS, f2.FAIL_MIN, f2.MIN_CHANGED) == (1.1, 20, "f2check", 5, 4, 20)
    assert f2.BASE_COMMIT == "6c39f4b"
    assert f2.ANALYTIC_AFTER == "0038c79482fb5443f59bbf130a9bb5ad2d962b9108e104f4a2199e1049c17811"
    assert f2.ANALYTIC_BEFORE.startswith("c3e69cc2") and f2.ANALYTIC_BEFORE.endswith("e3b4")
    assert f2.N_DEV8 == {"rerank-std": 23, "rerank-deep": 22} and f2.N_GAP == 41


def test_fidelity_task_counts_are_asserted():
    tasks = f2.fidelity_tasks(f2.REPO)
    assert len(tasks) == 86
    assert not any("devg3" in t.task_id for t in tasks)


def test_the_seeds_are_fresh_f2check_seeds(tiny_task):
    from capacitybench.schema import derive_seed
    s = f2._seeds("x")
    assert s == [derive_seed("x", "f2check", i) for i in range(5)]
    assert 3003 not in s and not set(s) & set(tiny_task.heldout_seeds)


# ---- the committed result follows the rule (AC-4)


def test_committed_decision_is_the_rules_output():
    p = f2.OUT / "f2_check.json"
    if not p.exists():
        pytest.skip("no full-run result committed yet")
    d = json.loads(p.read_text())
    again = f2.decide(d["records"])
    for k in ("decision", "n_changed", "fail_share", "median_abs_log_base", "median_abs_log_fix"):
        assert again[k] == d[k], k
    ok = d["n_changed"] >= 20 and d["fail_share"] >= 0.5 and d["median_abs_log_fix"] < d["median_abs_log_base"]
    assert (d["decision"] == "adopt") == ok
    h = d["hashes"]
    assert all(h["before"][f] == h["after"][f] for f in ("sim.py", "grade.py", "search.py"))
    assert h["before"]["analytic.py"] == f2.ANALYTIC_BEFORE and h["after"]["analytic.py"] == f2.ANALYTIC_AFTER
    assert d["limit"] is None and d["n_fidelity_tasks"] == 86
