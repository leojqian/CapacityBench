"""Tier (c) plan: items, run order, pricing, replacements."""
import pytest
from pytest import approx

from modal_profiling import plan as P
from modal_profiling import specs as S

# b18a_plan() on the commit before tier (c) touched plan.py: (gpu, container_index, protocol, seconds, cost_usd)
B18A_BASELINE = [
    ('T4', 0, 'B1.8a', 1700.0, 0.759339), ('L4', 0, 'B1.8a', 1700.0, 0.9259389999999998),
    ('L40S', 0, 'B1.8a', 1700.0, 1.958264), ('A100-40GB', 0, 'B1.8a', 1700.0, 2.1218890000000004),
    ('A10', 0, 'B1.8a', 1700.0, 1.131214),
    ('T4', 1, 'B1.8a', 1700.0, 0.759339), ('L4', 1, 'B1.8a', 1700.0, 0.9259389999999998),
    ('L40S', 1, 'B1.8a', 1700.0, 1.958264), ('A100-40GB', 1, 'B1.8a', 1700.0, 2.1218890000000004),
    ('A10', 1, 'B1.8a', 1700.0, 1.131214),
    ('T4', 2, 'B1.8a', 1700.0, 0.759339), ('L4', 2, 'B1.8a', 1700.0, 0.9259389999999998),
    ('L40S', 2, 'B1.8a', 1700.0, 1.958264), ('A100-40GB', 2, 'B1.8a', 1700.0, 2.1218890000000004),
    ('A10', 2, 'B1.8a', 1700.0, 1.131214),
    ('T4', 3, 'B1.8a', 1700.0, 0.759339), ('L4', 3, 'B1.8a', 1700.0, 0.9259389999999998),
    ('L40S', 3, 'B1.8a', 1700.0, 1.958264), ('A100-40GB', 3, 'B1.8a', 1700.0, 2.1218890000000004),
    ('A10', 3, 'B1.8a', 1700.0, 1.131214),
    ('T4', 4, 'B1.8a', 1700.0, 0.759339), ('L4', 4, 'B1.8a', 1700.0, 0.9259389999999998),
    ('A10', 4, 'B1.8a', 1700.0, 1.131214),
    ('T4', 5, 'B1.8a', 1700.0, 0.759339), ('L4', 5, 'B1.8a', 1700.0, 0.9259389999999998),
    ('T4', 6, 'B1.8a', 1700.0, 0.759339), ('T4', 7, 'B1.8a', 1700.0, 0.759339),
    ('T4', 8, 'B1.8a', 1700.0, 0.759339), ('T4', 9, 'B1.8a', 1700.0, 0.759339),
    ('T4', 10, 'B1.8a', 1700.0, 0.759339), ('T4', 11, 'B1.8a', 1700.0, 0.759339),
    ('T4', 12, 'B1.8a', 1700.0, 0.759339)]


def _b4(items):
    return [i for i in items if i.protocol == S.TIERC_B4_PROTOCOL]


def _pair(items):
    return [i for i in items if i.protocol == S.TIERC_PROTOCOL]


def test_tierc_plan_counts_and_order():
    plan = P.tierc_plan()
    assert plan.name == "tierc" and plan.planned_k == S.TIERC_K
    assert len(_pair(plan.items)) == 48 and len(_b4(plan.items)) == 8
    assert [(i.gpu, i.container_index) for i in plan.items[:5]] == [(g, 0) for g in P.B18A_GPU_ORDER]
    assert all(i.protocol == S.TIERC_PROTOCOL for i in plan.items[:48])
    assert all(i.protocol == S.TIERC_B4_PROTOCOL for i in plan.items[48:])
    assert {(i.gpu, i.container_index) for i in _b4(plan.items)} == \
        {(g, j) for g in S.TIERC_B4_GPUS for j in range(S.TIERC_B4_K)}


def test_tierc_plan_cost_is_pinned():
    plan = P.tierc_plan()
    assert plan.cost_usd() == approx(66.54, abs=0.005)
    assert sum(i.cost_usd() for i in _pair(plan.items)) == approx(58.28, abs=0.005)
    assert sum(i.cost_usd() for i in _b4(plan.items)) == approx(8.26, abs=0.005)
    assert {i.seconds() for i in _pair(plan.items)} == {1700.0}
    assert {i.seconds() for i in _b4(plan.items)} == {860.0} == {P.tierc_b4_billed_s()}
    assert {i.driver_seconds() for i in _b4(plan.items)} == {860.0}


def test_tierc_cap_covers_replacements_and_fits_the_total():
    assert S.TIERC_BUDGET_USD >= 1.15 * P.tierc_plan().cost_usd()
    assert 96.2567 + S.TIERC_BUDGET_USD <= S.TOTAL_CAP_USD


def test_first_load_is_counterbalanced():
    for g in S.TIERC_K:
        loads = [i.first_load for i in _pair(P.tierc_plan().items) if i.gpu == g]
        assert loads.count(0.5) == len(loads) // 2 == loads.count(0.8)
    assert {i.first_load for i in _b4(P.tierc_plan().items)} == {S.TIERC_B4_LOAD}


def _rec(ci, excluded=False, load=0.5):
    e = {"protocol": S.TIERC_PROTOCOL, "container_index": ci, "duration_s": S.B18A_PHASE_S, "load": load,
         "attribution": "exact",
         "regions": {"gpu_region": S.B18A_REGION}}
    return {**e, "excluded": True, "reason": "did_not_start", "detail": "x"} if excluded else e


def test_replacements_inherit_the_load_order():
    doc = {"gpus": {"T4": {"validation": [
        _rec(1, True), _rec(2, True), _rec(3),  # 3 is pending analysis
        _rec(12, True),  # an excluded replacement is not replaced
        {**_rec(0, True), "protocol": S.TIERC_B4_PROTOCOL}]}}}  # nor is a B = 4 record
    reps = P.tierc_replacements(doc, S.TIERC_K)
    assert [(i.gpu, i.container_index, i.first_load, i.protocol) for i in reps] == \
        [("T4", 12, 0.8, S.TIERC_PROTOCOL), ("T4", 13, 0.5, S.TIERC_PROTOCOL)]


def test_tierc_ids_are_distinct():
    items = P.tierc_plan().items
    assert len({P.tierc_id(i) for i in items}) == len(items) == 56
    assert len({(i.gpu, i.container_index) for i in items}) < len(items)
    assert P.tierc_id(P.tierc_item("L40S", 0)) != P.tierc_id(P.tierc_b4_item("L40S", 0))


def test_b4_item_is_restricted():
    for gpu, ci in (("T4", 0), ("L40S", 4), ("L40S", -1)):
        with pytest.raises(ValueError):
            P.tierc_b4_item(gpu, ci)


def test_registered_family():
    assert P.registered_family(P.tierc_plan()) == S.TIERC_PROTOCOL
    assert P.registered_family(P.b18a_plan()) == "B1.8a"
    assert P.registered_family(P.Plan("empty")) is None
    assert P.registered_family(P.Plan("legacy", [P.Item("sweep", "T4", S.PRIMARY_MODEL)])) is None
    assert P.tierc_item("T4", 0).registered and P.b18a_item("T4", 0).registered
    assert not P.tierc_item("T4", 0).b18a
    with pytest.raises(ValueError):
        P.registered_family(P.Plan("mix", [P.tierc_item("T4", 0), P.b18a_item("T4", 0)]))


def test_b18a_plan_unchanged():
    got = [(i.gpu, i.container_index, i.protocol, i.seconds(), i.cost_usd()) for i in P.b18a_plan().items]
    assert [g[:4] for g in got] == [b[:4] for b in B18A_BASELINE]
    assert [g[4] for g in got] == approx([b[4] for b in B18A_BASELINE], abs=1e-9)
