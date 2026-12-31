"""Spec 09: the planner queue model check (analysis/planner_queue_check.py). AC-10: the gate's rules for edge cases
(inf medians, cell worsening with inf, zero denominators, the random draw, the run guard), plus the sampling order,
the decisions and --verify's recomputation."""
import json
import math

import numpy as np
import pytest

from analysis import planner_queue_check as q
from capacitybench import analytic
from capacitybench.schema import Config, derive_seed

INF = math.inf


# ---- medians and errors with inf

def test_median_inf():
    assert q.median_inf([]) is None
    assert q.median_inf([3.0, 1.0, 2.0]) == 2.0
    assert q.median_inf([1.0, 2.0, 3.0, 4.0]) == 2.5
    assert q.median_inf([1.0, INF, INF]) == INF
    assert q.median_inf([1.0, 2.0, INF]) == 2.0
    assert q.median_inf([1.0, 2.0, 3.0, INF]) == 2.5
    assert q.median_inf([1.0, 2.0, INF, INF]) == INF          # a middle value is inf: inf, never nan
    assert q.median_inf([INF, INF]) == INF


def test_err_p95_edge_cases():
    assert q.err_p95([100.0] * 5, 100.0) == 0.0
    assert q.err_p95([200.0, 200.0, 200.0, 1.0, 1.0], 100.0) == pytest.approx(math.log(2))
    assert q.err_p95([INF, INF, INF, 1.0, 1.0], INF) == 0.0     # both infinite
    assert q.err_p95([INF, INF, INF, 1.0, 1.0], 100.0) == INF   # only the simulation
    assert q.err_p95([1.0] * 5, INF) == INF                      # only the prediction
    assert q.err_p95([INF, INF, 1.0, 1.0, 1.0], 1.0) == 0.0      # median of 5 is finite


def test_err_idle():
    assert q.err_idle([0.1, 0.2, 0.3, 0.4, 0.5], 0.2, 0.5) == pytest.approx(0.2)
    assert q.err_idle([0.1] * 5, INF, 0.5) == INF


def test_cell_worsening_with_inf():
    assert q.worsening(INF, INF) == 0.0
    assert q.worsening(INF, 0.3) == INF
    assert q.worsening(0.3, INF) == -INF
    assert q.worsening(0.5, 0.2) == pytest.approx(0.3)
    assert q.worsening(None, 0.2) is None


def _row(cell="std/steady/B>1", sim=(100.0,) * 5, pq=100.0, pb=100.0, target=120.0, idle=(0.0,) * 5, iq=0.0,
         ib=0.0, budget=1.0, sq=True, si=False, set_="confirmatory", pi=None):
    return {"set": set_, "task_id": "t", "config": {}, "cell": cell, "target_p95": target, "idle_budget": budget,
            "in_sample_Q": sq, "in_sample_I": si, "sim_p95": list(sim), "sim_idle": list(idle),
            "pred_base": {"p95": pb, "idle": ib}, "pred_Q": {"p95": pq, "idle": iq},
            "pred_I": None if pi is None else {"p95": pq, "idle": pi}}


def test_cell_with_inf_medians_and_judging():
    # 20 configs where the candidate predicts inf but the simulation is finite: the cell worsens by +inf
    rows = [_row(pq=INF, pb=100.0) for _ in range(20)]
    s = q.summarize_unit(rows, "Q")
    c = s["cells"]["std/steady/B>1"]
    assert c["judged"] and c["median_e_cand"] == INF and c["median_e_base"] == 0.0 and c["worsening"] == INF
    assert s["max_cell_worsening"] == INF and not s["criteria"]["2_no_cell_worse"]
    # 19 configs: reported, not judged, so criterion 2 holds vacuously
    s = q.summarize_unit(rows[:19], "Q")
    assert not s["cells"]["std/steady/B>1"]["judged"] and s["max_cell_worsening"] is None
    assert s["criteria"]["2_no_cell_worse"]


def test_median_tie_is_not_lower():
    s = q.summarize_unit([_row(pq=100.0, pb=100.0)] * 5, "Q")
    assert not s["criteria"]["1_median_lower"]
    s = q.summarize_unit([_row(sim=(INF,) * 5, pq=100.0, pb=100.0)] * 5, "Q")   # inf vs inf: a tie
    assert s["median_e_cand"] == INF and not s["criteria"]["1_median_lower"]


# ---- false passes and zero denominators

def test_false_pass_rates_and_band():
    rows = [_row(sim=(130.0,) * 5, pq=100.0, pb=200.0, target=120.0),     # cand feasible (110 <= 120), fails
            _row(sim=(100.0,) * 5, pq=50.0, pb=50.0, target=120.0)]       # both feasible, passes; out of band
    s = q.summarize_unit(rows, "Q")
    assert s["fp_cand"]["k"] == 1 and s["fp_cand"]["n"] == 2 and s["fp_cand"]["rate"] == 0.5
    assert s["fp_base"]["n"] == 1 and s["fp_base"]["rate"] == 0.0
    assert s["fp_band_cand"]["n"] == 1 and s["fp_band_cand"]["rate"] == 1.0     # 110 within 120 +- 24
    assert s["fp_band_base"]["n"] == 0 and s["fp_band_base"]["rate"] is None
    assert s["ff_base"]["n"] == 1 and s["ff_base"]["k"] == 0                    # base 220 > 120, fails in sim


def test_zero_denominators_n4():
    defined = {"rate": 0.1, "k": 1, "n": 10}
    undefined = {"rate": None, "k": 0, "n": 0}
    assert not q.crit3(undefined, defined)      # candidate undefined, base defined: fails
    assert q.crit3(defined, undefined)          # base undefined: passes
    assert q.crit3(undefined, undefined)
    assert q.crit3({"rate": 0.1}, {"rate": 0.1}) and not q.crit3({"rate": 0.2}, {"rate": 0.1})


def test_p95_pass_needs_4_of_5_and_meets_at_equality():
    assert q.p95_passes([120.0, 120.0, 120.0, 120.0, 500.0], 120.0)
    assert not q.p95_passes([120.0, 120.0, 120.0, 121.0, INF], 120.0)


def test_idle_false_pass_needs_two_traces_over():
    rows = [_row(idle=(0.0, 0.0, 0.0, 2.0, 2.0), iq=0.5, pi=0.5, si=True),
            _row(idle=(0.0, 0.0, 0.0, 0.0, 2.0), iq=0.5, pi=0.5, si=True)]
    assert q.fp_idle(rows, "pred_I") == {"k": 1, "n": 2, "rate": 0.5, "wilson90": q.wilson(1, 2)}


def test_wilson():
    assert q.wilson(0, 0) is None
    lo, hi = q.wilson(5, 10)
    assert lo < 0.5 < hi and lo == pytest.approx(1 - hi)
    lo, hi = q.wilson(0, 20)
    assert lo == 0.0 and 0 < hi < 0.2


# ---- decisions

def _summary(c1=True, c2=True, c3=True, ci=(True, True, True)):
    mk = lambda a, b, c: {"criteria": {"1_median_lower": a, "2_no_cell_worse": b, "3_false_pass_no_higher": c}}
    return {"confirmatory": {"Q": mk(c1, c2, c3), "I": mk(*ci)}, "secondary": {"Q": None, "I": None}}


def test_decide():
    assert q.decide(_summary(), True, "frozen") == {"Q": "adopt", "I": "adopt"}
    assert q.decide(_summary(), False, "frozen") == {"Q": "reject", "I": "not_tested"}      # criterion 4
    assert q.decide(_summary(c2=False), True, "frozen") == {"Q": "reject", "I": "not_tested"}
    assert q.decide(_summary(ci=(True, False, True)), True, "frozen") == {"Q": "adopt", "I": "reject"}
    assert q.decide(_summary(), True, "dropped_timing") == {"Q": "adopt", "I": "not_tested"}
    assert q.decide(_summary(), True, "absent") == {"Q": "adopt", "I": "not_tested"}


def test_timing_met():
    assert q.timing_met({"median_s": 120.0, "max_s": 900.0})
    assert not q.timing_met({"median_s": 120.1, "max_s": 10.0})
    assert not q.timing_met(None)


# ---- sampling

def test_ranked_from_equals_ranked_v2(tiny_task):
    cfgs = list(tiny_task.space.enumerate(tiny_task.gpus))
    preds = np.array([[p.p95_ms, p.idle_usd, p.cost_usd] for p in (analytic.predict_v2(tiny_task, c) for c in cfgs)])
    for m in (1.0, 1.1, 2.0):
        assert [cfgs[i] for i in q.ranked_from(tiny_task, cfgs, preds, m)] == analytic.rank_v2(tiny_task, m)
    head = q.feasible_head(tiny_task, cfgs, preds)
    assert len(head) <= 20 and all(1.1 * preds[i, 0] <= tiny_task.targets.p95_ms for i in head)


def test_random_draw(tiny_task):
    cfgs = list(tiny_task.space.enumerate(tiny_task.gpus))
    got = q.random_draw(tiny_task, cfgs, "q09sample")
    rng = np.random.default_rng(derive_seed(tiny_task.task_id, "q09sample", 0))
    want = []
    for B in (1, 4, 16, 32):
        L = [i for i, c in enumerate(cfgs) if c.max_batch_size == B]
        want += [L[j] for j in rng.choice(len(L), size=min(10, len(L)), replace=False)]
    assert got == want
    assert len(got) == 30                                       # tiny_space has no B = 32: the empty draw takes none
    assert sum(cfgs[i].max_batch_size == 1 for i in got) == 10
    assert q.random_draw(tiny_task, cfgs, "q09sample") == got   # deterministic


def test_union_keeps_first_order():
    assert q.union([3, 1], [1, 2], [2, 5, 3]) == [3, 1, 2, 5]


def test_cell_of(tiny_task):
    c = Config(gpu="HAND", max_batch_size=1, wait_ms=0, min_containers=0, buffer_containers=0, max_containers=4,
               scaledown_window_s=10)
    assert q.cell_of("dev8-rerank-std", tiny_task, c) == "dev8-rerank-std/steady/B1"
    assert q.cell_of("rerank-deep", tiny_task, c.model_copy(update={"max_batch_size": 4})) == "rerank-deep/steady/B>1"


# ---- the run guard (N-2, I-3)

def _freeze(**kw):
    f = {"sha_base": q.SHA_BASE, "last_sha": "a" * 64, "sha_gate_script": {"x.py": "1", "t.py": "2"}}
    f.update(kw)
    return f


def test_guard_passes_when_all_five_hold():
    assert q.guard_checks(True, "a" * 64, _freeze(), False, {"x.py": "1", "t.py": "2"}) == []


@pytest.mark.parametrize("args, msg", [
    ((False, "a" * 64, _freeze(), False, {"x.py": "1", "t.py": "2"}), "not clean"),
    ((True, "b" * 64, _freeze(), False, {"x.py": "1", "t.py": "2"}), "last_sha"),
    ((True, "a" * 64, _freeze(sha_base="0" * 64), False, {"x.py": "1", "t.py": "2"}), "pinned base"),
    ((True, "a" * 64, _freeze(), True, {"x.py": "1", "t.py": "2"}), "already exists"),
    ((True, "a" * 64, _freeze(), False, {"x.py": "1", "t.py": "3"}), "sha_gate_script"),
    ((True, "a" * 64, _freeze(sha_gate_script=None), False, {"x.py": "1", "t.py": "2"}), "sha_gate_script"),
])
def test_guard_refuses(args, msg):
    fails = q.guard_checks(*args)
    assert len(fails) == 1 and msg in fails[0]


def test_guard_without_freeze():
    assert q.guard_checks(True, "a" * 64, None, False, {}) == ["freeze.json does not exist"]


def test_gate_main_refuses_without_freeze(monkeypatch, tmp_path):
    monkeypatch.setattr(q, "_guard_state", lambda root: (True, "a" * 64, None, False, {}))
    with pytest.raises(SystemExit, match="refuses"):
        q.gate_main(None)


# ---- the hash rule and --verify

def _hashes(analytic_sha):
    h = {f"capacitybench/{m}.py": f"h{m}" for m in q.HASHED}
    h["capacitybench/analytic.py"] = analytic_sha
    return h


def test_hash_rule():
    fz = {"sha_base": q.SHA_BASE, "sha_Q": "Q" * 64, "sha_I": "I" * 64, "unit_I": "frozen"}
    hs = {"base": _hashes(q.SHA_BASE), "Q": _hashes("Q" * 64), "I": _hashes("I" * 64)}
    assert q.hash_rule(hs, fz)
    bad = {**hs, "Q": {**hs["Q"], "capacitybench/sim.py": "other"}}
    assert not q.hash_rule(bad, fz)
    assert not q.hash_rule({"base": hs["base"], "Q": hs["Q"]}, fz)            # I missing while frozen
    fz2 = {**fz, "sha_I": None, "unit_I": "dropped_timing"}
    assert q.hash_rule({"base": hs["base"], "Q": hs["Q"]}, fz2)
    assert not q.hash_rule(hs, fz2)                                            # I present while not frozen


def test_verify_roundtrip(tmp_path, monkeypatch, capsys):
    rows = [_row(pq=100.0 + i, pb=90.0, sim=(95.0 + i,) * 5, iq=0.1, pi=0.12, si=True, idle=(0.11,) * 5)
            for i in range(25)] + [_row(set_="secondary", pq=INF, pb=100.0, sim=(INF,) * 5)]
    fz = {"sha_base": q.SHA_BASE, "sha_Q": "Q" * 64, "sha_I": "I" * 64, "unit_I": "frozen"}
    summ = q.summarize(rows)
    d = {"rows": rows, "summary": summ, "decisions": q.decide(summ, True, "frozen"), "timing_ok": True,
         "unit_I": "frozen", "freeze": fz,
         "hashes": {"base": _hashes(q.SHA_BASE), "Q": _hashes("Q" * 64), "I": _hashes("I" * 64)}}
    p = tmp_path / "gate.json"
    p.write_text(json.dumps(q.jsonable(d)))
    assert '"inf"' in p.read_text()
    monkeypatch.setattr(q, "REPO", tmp_path)                   # no freeze.json there: verify uses the stored copy
    assert q.verify_main(str(p)) == 0
    assert capsys.readouterr().out.splitlines()[0] == "verify: True True True"
    d["decisions"] = {"Q": "reject", "I": "not_tested"} if d["decisions"]["Q"] == "adopt" else {"Q": "adopt", "I": "adopt"}
    p.write_text(json.dumps(q.jsonable(d)))
    assert q.verify_main(str(p)) == 1
    assert capsys.readouterr().out.splitlines()[0] == "verify: True False True"


def test_jsonable_refuses_nan():
    with pytest.raises(ValueError):
        q.jsonable({"x": float("nan")})
    assert q.unjson(q.jsonable({"a": [INF, 1.0]})) == {"a": [INF, 1.0]}


# ---- preconditions: the case list is the spec's

def test_precondition_case_ids():
    ids = [c["case"] for c in q.precondition_cases()]
    assert ids[:12] == [f"p1-B{B}-rho{r}" for B in (1, 4, 16, 32) for r in (0.3, 0.6, 0.9)]
    assert ids[12:] == ["p2-w20", "p2-w50", "p2-w100", "p2-rearm", "p2-fill",
                        "p4-hand60", "p4-hand150", "p4-hand60-buf", "p4-t4w50"]
    bands = {c["case"]: c["band"] for c in q.precondition_cases()}
    assert bands["p1-B4-rho0.6"] == [-0.10, 0.10] and bands["p1-B4-rho0.9"] == [-0.20, 0.20]
    assert bands["p2-fill"] == [-0.15, 0.15] and bands["p4-t4w50"] == [-0.15, 0.40]
