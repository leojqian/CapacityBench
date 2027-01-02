"""Spec 09: the planner queue model check (analysis/planner_queue_check.py). AC-10: the gate's rules for edge cases
(inf medians, cell worsening with inf, zero denominators, the random draw, the run guard), plus the sampling order,
the decisions and --verify's recomputation."""
import argparse
import json
import math
from collections import Counter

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
    fz = {"sha_base": q.SHA_BASE, "sha_Q": "Q" * 64, "sha_I": "I" * 64, "unit_I": "frozen",
          "timing_candidate": _timing("Q" * 64), "timing_I": _timing("I" * 64)}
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


def _timing(sha, med=10.0, mx=100.0):
    return {"median_s": med, "max_s": mx, "base_median_s": 4.0, "base_max_s": 30.0, "analytic_sha": sha,
            "machine": "m", "python": "3.11.12", "numpy": "2.4.6"}


def _gate_doc(fz, timing_ok, unit_i):
    rows = [_row(pq=100.0 + i, pb=90.0, sim=(95.0 + i,) * 5) for i in range(25)]
    summ = q.summarize(rows)
    return {"rows": rows, "summary": summ, "decisions": q.decide(summ, timing_ok, unit_i), "timing_ok": timing_ok,
            "unit_I": unit_i, "freeze": fz,
            "hashes": {"base": _hashes(q.SHA_BASE), "Q": _hashes("Q" * 64), "I": _hashes("I" * 64)}}


def test_freeze_checks_timing_shas():
    fz = {"sha_Q": "Q" * 64, "sha_I": "I" * 64, "unit_I": "frozen",
          "timing_candidate": _timing("Q" * 64), "timing_I": _timing("I" * 64)}
    assert q.freeze_checks(fz) == []
    assert q.timing_ok_from(fz) is True
    bad = {**fz, "timing_candidate": _timing("c" * 64)}           # e.g. revision 5's superseded timing_chain
    assert len(q.freeze_checks(bad)) == 1 and "timing_candidate" in q.freeze_checks(bad)[0]
    assert q.timing_ok_from(bad) is False
    assert "timing_I" in q.freeze_checks({**fz, "timing_I": _timing("Q" * 64)})[0]
    assert "timing_I" in q.freeze_checks({**fz, "timing_I": None})[0]
    assert q.freeze_checks({**fz, "unit_I": "dropped_timing", "sha_I": None, "timing_I": _timing("I" * 64)}) == []
    assert q.freeze_checks({**fz, "timing_candidate": None}) != []
    assert q.timing_ok_from({**fz, "timing_candidate": _timing("Q" * 64, med=130.0)}) is False


def test_gate_main_refuses_on_timing_sha(monkeypatch, tmp_path):
    fz = {"sha_base": q.SHA_BASE, "sha_Q": "Q" * 64, "sha_I": None, "unit_I": "dropped_timing",
          "timing_candidate": _timing("c" * 64)}
    (tmp_path / q.OUT_REL).mkdir(parents=True)
    (tmp_path / q.OUT_REL / "freeze.json").write_text(json.dumps(fz))
    monkeypatch.setattr(q, "_guard_state", lambda root: (True, "a" * 64, fz, False, {}))
    monkeypatch.setattr(q, "guard_checks", lambda *a: [])
    monkeypatch.setattr(q, "OUT", tmp_path / q.OUT_REL)
    with pytest.raises(SystemExit, match="timing_candidate"):
        q.gate_main(None)


def test_verify_recomputes_timing_ok_and_unit_i(tmp_path, monkeypatch, capsys):
    fz = {"sha_base": q.SHA_BASE, "sha_Q": "Q" * 64, "sha_I": "I" * 64, "unit_I": "frozen",
          "timing_candidate": _timing("Q" * 64), "timing_I": _timing("I" * 64)}
    monkeypatch.setattr(q, "REPO", tmp_path)
    p = tmp_path / "gate.json"
    p.write_text(json.dumps(q.jsonable(_gate_doc(fz, True, "frozen"))))
    assert q.verify_main(str(p)) == 0
    assert capsys.readouterr().out.splitlines()[0] == "verify: True True True"
    # timing_ok edited in gate.json alone (its decisions made consistent with it): caught
    p.write_text(json.dumps(q.jsonable(_gate_doc(fz, False, "frozen"))))
    assert q.verify_main(str(p)) == 1
    assert capsys.readouterr().out.splitlines()[0] == "verify: True False True"
    # unit_I edited in gate.json alone: caught
    p.write_text(json.dumps(q.jsonable(_gate_doc(fz, True, "absent"))))
    assert q.verify_main(str(p)) == 1
    assert capsys.readouterr().out.splitlines()[0] == "verify: True False True"
    # the timing record's sha does not match sha_Q: timing_ok is False whatever gate.json says
    fz2 = {**fz, "timing_candidate": _timing("c" * 64)}
    p.write_text(json.dumps(q.jsonable(_gate_doc(fz2, True, "frozen"))))
    assert q.verify_main(str(p)) == 1
    assert capsys.readouterr().out.splitlines()[0] == "verify: True False True"


def test_wait0_label_follows_the_chain_window():
    mk = lambda B, w: Config(gpu="HAND", max_batch_size=B, wait_ms=w, min_containers=0, buffer_containers=0,
                             max_containers=4, scaledown_window_s=10)
    assert q.is_wait0(mk(1, 50)) and q.is_wait0(mk(16, 0)) and q.is_wait0(mk(1, 0))
    assert not q.is_wait0(mk(16, 20))


def test_counted_runs_count_started_lines():
    # a run counts when it starts (N6: a killed run still counts); its completion line is not a second run;
    # a revision-7 line without status (written before start lines existed) is one completed run
    lines = [{"kind": "preconditions", "run": 1},                                       # revision 5
             {"kind": "preconditions", "revision": 7, "run": 1, "ok": True},              # legacy counted line
             {"kind": "preconditions", "revision": 7, "run": 2, "status": "started"},     # killed midway
             {"kind": "preconditions", "revision": 7, "run": 3, "status": "started"},
             {"kind": "preconditions", "revision": 7, "run": 3, "status": "completed", "ok": True}]
    assert [r["run"] for r in q.counted_runs(lines)] == [1, 2, 3]


def test_preconditions_main_logs_start_before_computing(monkeypatch, tmp_path):
    log = tmp_path / "dev_log.jsonl"
    monkeypatch.setattr(q, "DEV_LOG", log)
    monkeypatch.setattr(q, "OUT", tmp_path)
    monkeypatch.setattr(q, "_require_clean_analytic", lambda root: None)

    def boom(root, workers):
        assert [json.loads(x)["status"] for x in log.read_text().splitlines()] == ["started"]
        raise KeyboardInterrupt
    monkeypatch.setattr(q, "run_preconditions", boom)
    with pytest.raises(KeyboardInterrupt):
        q.preconditions_main(argparse.Namespace(workers=1))
    assert len(q.counted_runs(q._log_lines("preconditions"))) == 1
    res = {g: [] for g in q.PRECOND_GROUPS} | {"ok": True}
    monkeypatch.setattr(q, "run_preconditions", lambda root, workers: res)
    q.preconditions_main(argparse.Namespace(workers=1))
    st = [(json.loads(x)["run"], json.loads(x)["status"]) for x in log.read_text().splitlines()]
    assert st == [(1, "started"), (2, "started"), (2, "completed")]
    assert len(q.counted_runs(q._log_lines("preconditions"))) == 2
    for _ in range(1):
        q.preconditions_main(argparse.Namespace(workers=1))
    with pytest.raises(SystemExit, match="3 precondition runs"):
        q.preconditions_main(argparse.Namespace(workers=1))


def test_freeze_record_helpers():
    pre = {"P1": [{"case": "a", "pred": 1.0, "sim": 1.1, "band": [-0.1, 0.1], "rel": -0.09, "in_band": True}],
           "P2": [], "P4": [], "P5": [], "ok": True, "run": 1}
    assert q.freeze_preconditions(pre) == {"P1": [{"case": "a", "pred": 1.0, "sim": 1.1, "band": [-0.1, 0.1]}],
                                           "P2": [], "P4": [], "P5": []}
    rec = {**_timing("Q" * 64), "per_task": [], "label": "chain", "commit": "x", "workers": 6}
    assert q.freeze_timing(rec) == _timing("Q" * 64) and q.freeze_timing(None) is None


def test_jsonable_refuses_nan():
    with pytest.raises(ValueError):
        q.jsonable({"x": float("nan")})
    assert q.unjson(q.jsonable({"a": [INF, 1.0]})) == {"a": [INF, 1.0]}


# ---- preconditions: the case list is the spec's

def test_precondition_case_ids():
    ids = [c["case"] for c in q.precondition_cases()]
    assert ids[:12] == [f"p1-B{B}-rho{r}" for B in (1, 4, 16, 32) for r in (0.3, 0.6, 0.9)]
    assert ids[12:21] == ["p2-w20", "p2-w50", "p2-w100", "p2-rearm", "p2-fill",
                          "p4-hand60", "p4-hand150", "p4-hand60-buf", "p4-t4w50"]
    assert ids[21:] == [f"p5-k{k}-B{B}-{v}" for k in (3, 6, 12) for B in (2, 24) for v in ("w0", "w20g")]
    assert len(ids) == 33 and len(set(ids)) == 33
    groups = Counter(c["group"] for c in q.precondition_cases())
    assert [groups[g] for g in q.PRECOND_GROUPS] == [12, 5, 4, 12]
    bands = {c["case"]: c["band"] for c in q.precondition_cases()}
    assert bands["p1-B4-rho0.6"] == [-0.10, 0.10] and bands["p1-B4-rho0.9"] == [-0.20, 0.20]
    assert bands["p2-fill"] == [-0.15, 0.15]
    assert all(bands[i] == [-0.25, 0.60] for i in ids[17:21])               # P4, revision 6 band
    assert all(bands[i] == [-0.25, 1.50] for i in ids[21:])                 # P5 (V-4)


@pytest.mark.parametrize("k, B, v", [(3, 2, "w0"), (12, 24, "w20g"), (6, 24, "w0"), (6, 2, "w20g")])
def test_p5_build_case(k, B, v):
    from capacitybench.schema import interp_latency
    case = next(c for c in q.precondition_cases() if c["case"] == f"p5-k{k}-B{B}-{v}")
    task, c = q.build_case(q.REPO, case)
    base = next(t for t in q._read(q.REPO, q.DEV8) if t.profile == "rerank-std")
    gap = q._read(q.REPO, q.GAP)[0]
    assert c.gpu == "T4" == min(base.gpus, key=lambda n: (base.gpus[n].price_per_s, n))
    assert (c.min_containers, c.max_containers, c.buffer_containers, c.max_batch_size) == (k, k, 0, B)
    assert c.wait_ms == (20 if v == "w20g" else 0) and c.scaledown_window_s == 60
    lam = 0.5 * 1000 * B * k / interp_latency(base.gpus["T4"], B)          # raw table, unrounded (V-5)
    assert task.traffic.kind == "steady" and task.traffic.base_rps == lam
    assert task.gap_model == (gap.gap_model if v == "w20g" else None)
    assert task.rearm_ms is None and task.gap_sha256 == {} and task.trace_sha256 == {}


def test_counted_runs_need_revision_7():
    lines = [{"kind": "preconditions", "run": 1}, {"kind": "preconditions", "run": 2},
             {"kind": "preconditions", "revision": 7, "run": 1}, {"kind": "timing", "revision": 7},
             {"kind": "preconditions", "revision": 8, "run": 2}]
    assert [r["run"] for r in q.counted_runs(lines)] == [1, 2] and len(q.counted_runs(lines[:2])) == 0


def test_serving_band():
    assert q.serving_band([None, 1, 1]) == "1"
    assert q.serving_band([2, 4]) == "2-4" and q.serving_band([1, 5]) == "5-8" and q.serving_band([8]) == "5-8"
    assert q.serving_band([3, 9]) == "9+" and q.serving_band(None) == "none" and q.serving_band([None]) == "none"


def test_ready_relation():
    assert q.ready_relation([4, 4], [4.0, 3.8], [10, 10]) == "equal"
    assert q.ready_relation([4, None], [3.0, 9.0], [10, 50]) == "above"       # zero-rate segment ignored
    assert q.ready_relation([2, 2], [2.0, 4.0], [10, 30]) == "below"           # weighted: 2 - 3.5
    assert q.ready_relation(None, [1.0], [1.0]) is None


def test_diag_e_groups():
    r1 = _row(pq=100.0, pb=200.0)
    r1.update(pred_Q_detail={"serving": [1, 3]}, wait0=True, sim_ready_by_segment=[1.0, 3.0], segment_s=[1, 1])
    r2 = _row(pq=INF, pb=100.0)
    r2.update(pred_Q_detail={"serving": None}, wait0=False, sim_ready_by_segment=[1.0], segment_s=[1])
    d = q.diag_e_by_serving([r1, r2])["confirmatory"]
    assert d["wait0/2-4"] == {"n": 1, "median_e_cand": 0.0, "median_e_base": pytest.approx(math.log(2))}
    assert d["windowed/none"]["median_e_cand"] == INF
    assert q.diag_e_by_ready([r1, r2])["confirmatory"] == {"equal": d["wait0/2-4"]}
