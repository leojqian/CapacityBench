"""Modal profile-measurement harness: plan, cost, budget guard, converter, static checks. No network, no Modal."""
import ast
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from modal_profiling import abort as A
from modal_profiling import build_profiles as bp
from modal_profiling import plan as P
from modal_profiling import runner
from modal_profiling import validate as V
from modal_profiling import specs as S

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ prices and cost estimator
def test_price_formula_exact():
    assert P.price_per_s("T4") == pytest.approx(0.00015 + 2 * 0.0000131 + 8 * 0.00000222)
    assert P.price_per_s("T4") == pytest.approx(0.00019396)
    assert P.price_per_s("A100-40GB") == pytest.approx(0.00065196)


def test_cost_estimator_small_plan_exact():
    plan = P.Plan("tiny", [P.Item("cold", "T4", S.PRIMARY_MODEL, 4), P.Item("o3", "L4", S.PRIMARY_MODEL)])
    t4 = 4 * P.COLD_SAMPLE_BILLED_S * 0.00019396  # 100 s
    l4 = P.O3_BILLED_S * (0.000206 + 0.00004396) + P.DRIVER_S["o3"] * P.driver_price_per_s()  # + CPU load generator
    assert t4 == pytest.approx(0.019396)
    assert plan.cost_usd() == pytest.approx(t4 + l4)
    assert plan.breakdown() == {"cold": pytest.approx(t4), "o3": pytest.approx(l4)}
    assert plan.per_gpu()["L4"] == pytest.approx(l4)


def test_point_seconds_and_latency_estimate():
    # spec: warm-up 20 iterations AND 2 s; timed 300 reps AND 10 s (whichever is longer); GPU-only on 1 rep in 10; cap 60 s
    assert P.point_seconds(0.001) == pytest.approx(2.0 + 10.0 * 1.1)  # fast point: the seconds dominate
    assert P.point_seconds(0.05) == pytest.approx(2.0 + 300 * 0.05 * 1.1)  # 15 s of reps beat the 10 s floor
    assert P.point_seconds(10.0) == pytest.approx(60.0)  # capped
    assert P.est_latency_s("T4", S.PRIMARY_MODEL, 1, 256) > 0
    assert P.sweep_budget_s(10_000) == S.SWEEP_TIMEOUT_S - S.SWEEP_SAFETY_S  # under the Modal timeout
    assert P.sweep_budget_s(500) == 500 - P.BOOT_S


def test_default_plan_cost_and_sessions():
    plan = P.build_plan()
    assert 30.0 <= plan.cost_usd() <= 40.0  # spec timing (300 reps AND 10 s per point) makes it dearer than the first draft
    assert {i.gpu for i in plan.items} == set(S.DEFAULT_GPUS)
    sweeps = {(i.gpu, i.model): i.count for i in plan.items if i.kind == "sweep"}
    assert len(sweeps) == 15
    assert all(n == (5 if g in ("A100-40GB", "L40S") else 3) for (g, _), n in sweeps.items())
    assert all(i.count == 10 for i in plan.items if i.kind == "cold")
    assert sum(1 for i in plan.items if i.kind == "o3") == 5 and sum(1 for i in plan.items if i.kind == "validate") == 5
    assert not {"A100-80GB", "H100"} & {i.gpu for i in plan.items}
    assert not any(i.region for i in plan.items)
    sessions = plan.split(S.SESSION_CAP_USD)
    assert all(s.cost_usd() <= S.SESSION_CAP_USD for s in sessions) and len(sessions) == 3
    assert sum(len(s.items) for s in sessions) == len(plan.items)
    with pytest.raises(P.BudgetExceeded):
        plan.split(1.0)  # a single sweep item exceeds a $1 session


def test_h100_and_pinned_control_are_optional_extras():
    base = P.build_plan().cost_usd()
    h100 = P.build_plan(gpus=S.DEFAULT_GPUS + ("H100",)).cost_usd() - base
    assert 10.0 <= h100 <= 18.0  # +$9.5 in the design report at its looser timing
    pinned = P.build_plan(pinned_control=True)
    ctrl = [i for i in pinned.items if i.region]
    assert [i.kind for i in ctrl] == ["o3", "sweep"] and all(i.gpu == "T4" for i in ctrl)
    assert ctrl[1].cost_usd() == pytest.approx(ctrl[1].seconds() * P.price_per_s("T4") * 1.75)
    assert P.price_per_s("T4", 1.75) == pytest.approx(0.00019396 * 1.75)


def test_pilot_plan_t4_and_a100():
    plan = P.pilot_plan()
    assert {i.gpu for i in plan.items} == {"T4", "A100-40GB"}
    assert {i.model for i in plan.items} == {S.PRIMARY_MODEL}
    assert [i.kind for i in plan.items if i.gpu == "T4"] == ["o3", "sweep", "cold", "validate"]  # O3 first
    assert all(i.count == 2 and i.dense for i in plan.items if i.kind == "sweep")  # 2 containers: spread rule can fire
    assert 3.5 <= plan.cost_usd() <= 6.0


def test_embedder_sweep_is_one_512_token_passage_per_call():
    g = P.sweep_grids("bge-m3", dense=False)
    assert list(g) == [512] and max(g[512]) <= 64  # the default grid; the P <= 256 grid is spec 12's --embed-ext only
    assert list(P.sweep_grids(S.PRIMARY_MODEL, dense=False)) == [256, 512]
    assert len(P.sweep_grids(S.PRIMARY_MODEL, dense=False, keys_only=True)[256]) < len(P.p_grid())


def test_grid_contains_task_points():
    g = P.p_grid()
    assert all(b * k in g for b in S.BATCH_KEYS for k in S.K_VALUES)
    d = P.p_grid(dense=True)
    assert all(b * S.DENSE_K in d for b in range(1, 33))


# ------------------------------------------------------------------ budget guard
def test_guard_aborts_when_estimate_exceeds_budget():
    with pytest.raises(P.BudgetExceeded):
        P.BudgetGuard(0.01).check_estimate(P.pilot_plan())
    P.BudgetGuard(6.0).check_estimate(P.pilot_plan())


def test_guard_session_and_total_caps():
    with pytest.raises(ValueError):
        P.BudgetGuard(15.01)  # session cap $15
    g = P.BudgetGuard(15.0, prior_total_usd=S.TOTAL_CAP_USD - 2.0)
    with pytest.raises(P.BudgetExceeded, match=f"\\${S.TOTAL_CAP_USD:.0f} total cap"):
        g.charge("A100-40GB", 4000)
    with pytest.raises(P.BudgetExceeded):
        P.BudgetGuard(15.0, prior_total_usd=S.TOTAL_CAP_USD - 5.0).check_estimate(P.build_plan().split(15)[0])
    assert P.BudgetGuard(15.0, prior_total_usd=S.TOTAL_CAP_USD - 2.0).remaining_usd() == pytest.approx(2.0)


def test_caps_owner_decision_2026_12_25():
    assert S.SESSION_CAP_USD == 15.0 and S.TOTAL_CAP_USD == 210.0 and S.B18A_BUDGET_USD == 60.0


def test_guard_aborts_on_running_spend():
    g = P.BudgetGuard(0.10)
    g.charge("T4", 400)  # 400 s x 0.00019396 = 0.0776
    assert g.remaining_usd() == pytest.approx(0.10 - 400 * 0.00019396)
    assert g.remaining_seconds("T4") == pytest.approx(g.remaining_usd() / 0.00019396)
    with pytest.raises(P.BudgetExceeded):
        g.charge("T4", 200)
    with pytest.raises(ValueError):
        P.BudgetGuard(0)


class _Done:
    def __init__(self, out="", rc=0, err=""):
        self.stdout, self.stderr, self.returncode = out, err, rc


def _fake(cost="0.10", modal_rc=0, modal_err="", apps="[]", td_rc=0, calls=None):
    def run(argv, **kw):
        if calls is not None:
            calls.append(argv)
        if argv[0] == "modal" and argv[1] == "run":
            return _Done(f"CB_COST_USD={cost}\n" if cost else "", modal_rc, modal_err)
        if argv[0] == "modal":  # app list --json
            return _Done(apps)
        return _Done("td", td_rc)  # teardown script
    return run


def _run_plan(plan, budget, fake_run, tmp_path, **kw):
    return runner.run_plan(plan, budget, run=fake_run, log=lambda *_: None, out_dir=tmp_path, **kw)


@pytest.fixture
def b18a_ready(monkeypatch):
    """Stubbed runs only: lift the B1.8a readiness guard (specs.B18A_READY) so validate items reach the fake runner."""
    monkeypatch.setattr(S, "B18A_READY", True)


def _without_validate(plan):
    """The plan without its legacy validate items, which run_plan never runs (blocked while B18A_READY is False,
    refused once it is True): the runner mechanics tests below run on the rest."""
    return P.Plan(plan.name, [i for i in plan.items if i.kind != "validate"], plan.planned_k)


def test_b18a_guard_blocks_validate_items_before_any_spend(tmp_path, monkeypatch):
    assert S.B18A_READY is True  # the committed value: set by the owner on 2026-12-26 (preregistration item 7)
    monkeypatch.setattr(S, "B18A_READY", False)  # the guard itself, as it stood before the owner's flip
    calls = []
    plan = P.Plan("v", [P.Item("o3", "T4", S.PRIMARY_MODEL), P.Item("validate", "T4", S.PRIMARY_MODEL)])
    with pytest.raises(RuntimeError, match="implemented, but specs.B18A_READY has not been set by the owner"):  # M7
        _run_plan(plan, 6.0, _fake(calls=calls), tmp_path)
    assert calls == []  # refused before any child, teardown or ledger write
    assert not (tmp_path / "spend_ledger.json").exists()


def test_b18a_guard_does_not_block_non_validate_items(tmp_path):
    calls = []
    _run_plan(P.Plan("o", [P.Item("o3", "T4", S.PRIMARY_MODEL)]), 3.0, _fake(calls=calls), tmp_path)
    assert any(a[:2] == ["modal", "run"] for a in calls)


def test_b18a_guard_in_the_manual_validate_entrypoint():
    src = (Path(runner.ROOT) / "modal_profiling" / "profile_modal.py").read_text()
    val = src[src.index("def validate("):src.index("def gap(")]
    assert val.index("if not specs.B18A_READY") < val.index("_plan()")  # refused before the budget guard or any container


def test_run_plan_charges_reported_cost_aborts_and_tears_down(tmp_path):
    calls = []
    with pytest.raises(P.BudgetExceeded):  # items report 2.90 each against a 6.0 budget: the third pushes it over
        _run_plan(_without_validate(P.pilot_plan()), 6.0, _fake("2.90", calls=calls), tmp_path)
    assert any(c[0] == "bash" and c[1].endswith("scripts/modal_teardown.sh") for c in calls)
    assert calls[-1][:3] == ["modal", "app", "list"]
    assert runner.ledger_total(tmp_path / "spend_ledger.json") > 5.8  # recorded even on abort


def test_item_budgets_shrink_with_what_the_session_has_spent(tmp_path):
    it = P.pilot_plan().items[0]
    assert runner.item_budget(it, 6.0, remaining=0.2) == 0.2
    assert runner.item_budget(it, 6.0) == pytest.approx(min(6.0, 1.5 * it.cost_usd() + 0.05))
    seen = []

    def run(argv, **kw):
        if argv[:2] == ["modal", "run"]:
            seen.append(float(argv[argv.index("--budget-usd") + 1]))
        return _fake("1.50")(argv, **kw)

    plan = P.Plan("c", [P.Item("cold", "T4", S.PRIMARY_MODEL, 100), P.Item("cold", "T4", S.PRIMARY_MODEL, 100),
                        P.Item("cold", "T4", S.PRIMARY_MODEL, 100)])
    with pytest.raises(P.BudgetExceeded):
        _run_plan(plan, 4.0, run, tmp_path)
    assert all(b <= 4.0 for b in seen) and seen[1] <= 4.0 - 1.5 + 1e-9  # second item sees only what is left


def test_run_plan_refuses_over_estimate_before_running_anything(tmp_path):
    calls = []
    with pytest.raises(P.BudgetExceeded):
        _run_plan(_without_validate(P.pilot_plan()), 0.5, lambda *a, **k: calls.append(a), tmp_path)
    assert calls == []


def test_run_plan_stops_on_total_cap_from_ledger(tmp_path):
    runner.ledger_add("earlier", S.TOTAL_CAP_USD - 1.0, tmp_path / "spend_ledger.json")
    with pytest.raises(P.BudgetExceeded):
        _run_plan(_without_validate(P.pilot_plan()), 6.0, lambda *a, **k: _Done(), tmp_path)


def test_manual_runs_write_the_ledger(tmp_path, monkeypatch):
    monkeypatch.delenv("CB_DRIVER", raising=False)
    runner.record_spend("sweep", "T4", S.PRIMARY_MODEL, 1.25, tmp_path)
    runner.record_spend("cold", "T4", S.PRIMARY_MODEL, 0.25, tmp_path)
    assert runner.ledger_total(tmp_path / "spend_ledger.json") == pytest.approx(1.5)
    monkeypatch.setenv("CB_DRIVER", "1")  # the driver records its own total: no double count
    runner.record_spend("cold", "T4", S.PRIMARY_MODEL, 9.0, tmp_path)
    assert runner.ledger_total(tmp_path / "spend_ledger.json") == pytest.approx(1.5)


def test_teardown_script_failure_aborts(tmp_path):
    plan = P.Plan("one", [P.Item("cold", "T4", S.PRIMARY_MODEL, 3)])
    with pytest.raises(A.AbortRule, match="teardown"):
        _run_plan(plan, 1.0, _fake(td_rc=1), tmp_path)


def test_teardown_checks_apps_not_the_scripts_exit_code(tmp_path):
    plan = P.Plan("one", [P.Item("cold", "T4", S.PRIMARY_MODEL, 3)])
    live = json.dumps([{"Description": "capacitybench-profile-t4-x", "State": "deployed"},
                       {"Description": "other", "State": "deployed"}])
    with pytest.raises(A.AbortRule, match="still running"):  # script rc is 0 but an app is still up
        _run_plan(plan, 1.0, _fake(apps=live), tmp_path)
    done = json.dumps([{"Description": "capacitybench-profile-t4-x", "State": "stopped"}])
    _run_plan(plan, 1.0, _fake(apps=done), tmp_path)
    with pytest.raises(A.AbortRule):
        A.check_apps_stopped("not json")


def test_a100_schedule_timeout_is_told_apart_from_other_failures(tmp_path):
    plan = P.Plan("a100", [P.Item("cold", "A100-40GB", S.PRIMARY_MODEL, 3)])
    with pytest.raises(A.AbortRule, match="scheduled"):
        _run_plan(plan, 3.0, _fake(modal_rc=1, modal_err=runner.SCHEDULE_MARKER), tmp_path)
    with pytest.raises(RuntimeError, match="NameError: boom") as e:  # a code error keeps its real reason
        _run_plan(plan, 3.0, _fake(modal_rc=1, modal_err="NameError: boom"), tmp_path)
    assert not isinstance(e.value, A.AbortRule)
    with pytest.raises(P.BudgetExceeded):  # a budget stop is a budget stop
        _run_plan(plan, 0.2, _fake(cost="5.0"), tmp_path)


@pytest.mark.usefixtures("b18a_ready")
def test_validate_builds_profiles_in_process_before_running(tmp_path):
    oh = {"o1_median_ms": 90.0, "o1_iqr_ms": 5.0, "o3": {"verdict": "blocks", "blocking_ms": 90.0}}
    (tmp_path / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps(_meas(oh)))
    prof = tmp_path / "profiles_measured.json"
    assert not prof.exists()
    seen = {}

    def run(argv, **kw):
        if argv[:2] == ["modal", "run"] and "::validate" in argv[2]:
            seen["existed"] = prof.exists()
            seen["profiles_arg"] = argv[argv.index("--profiles") + 1]
        return _fake()(argv, **kw)

    _run_plan(P.Plan("v", [P.b18a_item("T4", 0)]), 3.0, run, tmp_path)  # legacy items never run (final review)
    assert seen["existed"] and seen["profiles_arg"] == str(prof)
    out = json.loads(prof.read_text())
    assert out["rerank-std"]["gpus"]["T4"]["latency_ms"]["1"] > 0
    # no measured data for the GPU: not fatal; the reason is recorded and nothing is spent on that step
    calls = []
    _run_plan(P.Plan("v", [P.b18a_item("L4", 0)]), 3.0, _fake(calls=calls), tmp_path)
    assert not any(c[:2] == ["modal", "run"] for c in calls)
    skipped = json.loads((tmp_path / "skipped_steps.json").read_text())
    assert skipped[-1]["gpu"] == "L4" and "cannot validate" in skipped[-1]["reason"]


def test_combo_commands_set_env_budget_region():
    cmds = runner.combo_commands(P.pilot_plan(), 3.0)
    assert all(c["env"]["CB_MODEL"] == S.PRIMARY_MODEL and c["env"]["CB_DRIVER"] == "1" for c in cmds)
    assert {c["env"]["CB_GPU"] for c in cmds} == {"T4", "A100-40GB"}
    assert "--budget-usd" in cmds[0]["argv"]
    assert [c["argv"][2].split("::")[1] for c in cmds[:3]] == ["o3", "sweep", "cold"]
    assert "--profiles" in cmds[-1]["argv"] and "--dense" in cmds[1]["argv"]
    pinned = runner.combo_commands(P.build_plan(gpus=("T4",), pinned_control=True), 15.0)[-1]
    assert pinned["env"]["CB_REGION"] == "us-east" and pinned["argv"][pinned["argv"].index("--out-dir") + 1].endswith("pinned")


def test_run_plan_cli_dry_run_runs_nothing(capsys, monkeypatch, tmp_path):
    from modal_profiling import run_plan

    monkeypatch.setattr(runner, "LEDGER_PATH", tmp_path / "spend_ledger.json")  # never the live ledger
    assert run_plan.main(["--pilot", "--budget-usd", "6", "--dry-run"]) == 0
    assert "::sweep" in capsys.readouterr().out
    assert run_plan.main(["--budget-usd", "15", "--session", "1", "--dry-run"]) == 0
    assert run_plan.main(["--budget-usd", "15", "--dry-run", "--h100", "--pinned-control", "--session", "1"]) == 0
    assert run_plan.main(["--budget-usd", "15"]) == 2  # no session chosen: lists sessions, runs nothing
    with pytest.raises(P.BudgetExceeded):
        run_plan.main(["--budget-usd", "1", "--session", "1", "--dry-run"])
    with pytest.raises(ValueError):
        run_plan.main(["--budget-usd", "25", "--session", "1", "--dry-run"])  # over the $15 session cap


# ------------------------------------------------------------------ abort rules
def test_overhead_abort_rule():
    A.check_overhead(90, 10)
    with pytest.raises(A.AbortRule):
        A.check_overhead(40, 10)
    with pytest.raises(A.AbortRule):
        A.check_overhead(160, 10)
    with pytest.raises(A.AbortRule):
        A.check_overhead(90, 31)


def test_spread_abort_rule():
    ok = [_container(f"c{i}", s) for i, s in enumerate((1.0, 1.1, 1.2))]
    A.check_spread(ok, "T4")
    bad = [_container(f"c{i}", s) for i, s in enumerate((1.0, 1.1, 1.6))]
    with pytest.raises(A.AbortRule):
        A.check_spread(bad, "T4")


def test_validation_abort_rule_needs_two_gpus():
    A.check_validation(["T4"])
    with pytest.raises(A.AbortRule):
        A.check_validation(["T4", "L4"])


def test_post_checks_read_files(tmp_path):
    m = _meas({"o1_median_ms": 90.0, "o1_iqr_ms": 5.0, "o3": {"verdict": "blocks"}}, scales=(1.0, 1.5, 1.0))
    (tmp_path / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps(m))
    runner.post_checks(P.Item("o3", "T4", S.PRIMARY_MODEL), tmp_path)
    with pytest.raises(A.AbortRule):
        runner.post_checks(P.Item("sweep", "T4", S.PRIMARY_MODEL, 3), tmp_path)
    m["gpus"]["T4"]["overhead"]["o1_median_ms"] = 20.0
    (tmp_path / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps(m))
    with pytest.raises(A.AbortRule):
        runner.post_checks(P.Item("o3", "T4", S.PRIMARY_MODEL), tmp_path)
    bad = [{"protocol": "B1.8a", "load": 0.5, "ok": None, "duration_s": S.B18A_PHASE_S,
            "where": {"fixed": {"container_ids": [f"c{i}"], "regions": ["us-west"]}},
            "paired": {"log_ratio": 0.3 + 0.01 * i, "excluded": False}} for i in range(3)]
    m["gpus"]["T4"]["validation"] = bad  # B1.8a: over k = 3 runs two GPUs are NONEQUIV
    m["gpus"]["L4"] = {"validation": bad}
    (tmp_path / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps(m))
    with pytest.raises(A.AbortRule):
        runner.post_checks(P.Item("validate", "T4", S.PRIMARY_MODEL), tmp_path)


# ------------------------------------------------------------------ tier-1 validation helpers
def test_validation_simulator_hand_case():
    table = {1: 100.0, 16: 100.0}
    # two requests 0 s and 0.5 s: each waits wait_ms=10 then runs alone for 100 ms; non-blocking 20 ms added
    lat = V.simulate([0.0, 0.5], table, 16, 10.0, nonblocking_ms=20.0)
    assert lat == pytest.approx([10 + 100 + 20, 10 + 100 + 20])
    # a full batch of 2 starts immediately
    assert V.simulate([0.0, 0.001], {1: 50.0, 2: 80.0}, 2, 10.0) == pytest.approx([81.0, 80.0])
    # busy server: second request queues behind the first batch
    lat = V.simulate([0.0, 0.05], {1: 100.0}, 1, 0.0)
    assert lat == pytest.approx([100.0, 150.0])


def test_validation_compare_and_arrivals():
    assert V.compare(105, 100)["ok"] and not V.compare(125, 100)["ok"]
    a = V.poisson_arrivals(50, 20, 3)
    assert a == V.poisson_arrivals(50, 20, 3) and a == sorted(a) and 800 < len(a) < 1200
    assert V.capacity_rps({16: 160.0}, 16) == pytest.approx(100.0)
    assert V.p95([float(i) for i in range(1, 101)]) == 95.0


# ------------------------------------------------------------------ O3 verdict
def test_o3_verdict():
    # handler 100 ms at batch 32 -> 320 rps if overlapped; with 100 ms overhead blocking -> 160 rps
    o = P.o3_verdict(318, 100, 100)
    assert o["verdict"] == "overlaps" and o["blocking_ms"] < 2 and o["nonblocking_ms"] > 98
    b = P.o3_verdict(165, 100, 100)
    assert b["verdict"] == "blocks" and b["blocking_ms"] > 90 and b["blocking_ms"] + b["nonblocking_ms"] == pytest.approx(100)
    assert P.o3_verdict(300, 100, 2)["verdict"] == "inconclusive"
    half = P.o3_verdict(213.3, 100, 100)  # cycle 150 ms: half the overhead blocks
    assert half["blocking_ms"] == pytest.approx(50, abs=1)


# ------------------------------------------------------------------ converter
def _stats(m):
    return {"median": m, "p90": m * 1.1, "p99": m * 1.3, "iqr": m * 0.05, "n": 300}


def _container(cid, scale, k=20, tokens=256, dense=False, bump=None):
    """Latency = 10 + 0.5 ms per pair x scale, with an optional dip to test monotonicity."""
    ps = sorted(set(P.p_grid()) | ({b * k for b in range(1, 33)} if dense else set()))
    ps = [p for p in ps if p <= 640]
    pts = {}
    for p in ps:
        m = (10 + 0.5 * p) * scale
        if bump and p == bump[0]:
            m = bump[1]
        pts[str(p)] = {"handler": _stats(m), "gpu_only": _stats(m * 0.9)}
    return {"container_id": cid, "gpu_name": "NVIDIA T4", "region": "us-east-1", "dense": dense,
            "shapes": {str(tokens): {"points": pts, "p_max": max(ps)}}}


def _meas(overhead=None, scales=(1.0, 1.1, 1.3), dense=True, bump=None):
    conts = [_container(f"c{i}", s, dense=(dense and i == 0), bump=bump) for i, s in enumerate(scales)]
    g = {"gpu": "T4", "containers": conts, "cold_starts": [{"cold_ms": 14000}, {"cold_ms": 16000}, {"cold_ms": 15000}]}
    if overhead:
        g["overhead"] = overhead
    return {"model": S.PRIMARY_MODEL, "hf_id": "BAAI/bge-reranker-v2-m3", "revision": "abc", "date": "2026-12-23",
            "dtype": "float16", "software": S.SOFTWARE, "resources": {"cpu": 2, "memory_mib": 8192},
            "gpus": {"T4": g}}


OH_BLOCKS = {"o1_median_ms": 90.0, "o3": {"verdict": "blocks"}}
OH_OVERLAP = {"o1_median_ms": 90.0, "o3": {"verdict": "overlaps"}}


def test_pav_is_nondecreasing_and_preserves_monotone_input():
    assert bp.pav([1, 2, 3]) == [1, 2, 3]
    out = bp.pav([1, 5, 3, 4, 9])
    assert out == [1, 4, 4, 4, 9] and all(a <= b for a, b in zip(out, out[1:]))


def test_median_across_containers_and_tables_monotone():
    prof = bp.build_profile(_meas(OH_OVERLAP), 256, 20, "never")
    g = prof["gpus"]["T4"]
    # median of scales (1.0, 1.1, 1.3) = 1.1; B*k = 20 -> (10 + 10) * 1.1 = 22
    assert g["latency_ms"]["1"] == pytest.approx(22.0)
    assert g["latency_ms"]["16"] == pytest.approx((10 + 0.5 * 320) * 1.1)
    vals = [g["latency_ms"][str(b)] for b in (1, 2, 4, 8, 16, 32)]
    assert vals == sorted(vals)
    assert g["max_batch"] == 32 and g["cold_start_ms"] == 15000
    # slowest-container and p90 tables are kept for sensitivity
    assert prof["sensitivity"]["T4"]["slowest"]["1"] == pytest.approx(20 * 1.3)
    assert prof["sensitivity"]["T4"]["p90"]["1"] == pytest.approx(22 * 1.1)


def test_noisy_dip_is_fixed_by_pav():
    prof = bp.build_profile(_meas(OH_OVERLAP, bump=(320, 50.0)), 256, 20, "never")
    v = [prof["gpus"]["T4"]["latency_ms"][str(b)] for b in (1, 2, 4, 8, 16, 32)]
    assert v == sorted(v)


def test_overhead_flag_follows_o3():
    blocks = bp.build_profile(_meas(OH_BLOCKS), 256, 20, "auto")["gpus"]["T4"]
    overlap = bp.build_profile(_meas(OH_OVERLAP), 256, 20, "auto")["gpus"]["T4"]
    assert blocks["provenance"]["overhead_folded"] is True and overlap["provenance"]["overhead_folded"] is False
    assert blocks["latency_ms"]["1"] == pytest.approx(overlap["latency_ms"]["1"] + 90.0)
    assert blocks["provenance"]["overhead_ms"] == 90.0
    never = bp.build_profile(_meas(OH_BLOCKS), 256, 20, "never")["gpus"]["T4"]
    always = bp.build_profile(_meas(OH_OVERLAP), 256, 20, "always")["gpus"]["T4"]
    assert never["latency_ms"] == overlap["latency_ms"] and always["latency_ms"] == blocks["latency_ms"]
    assert bp.build_profile(_meas({"o1_median_ms": 90.0, "o3": {"verdict": "inconclusive"}}), 256, 20)["gpus"]["T4"][
        "provenance"]["overhead_folded"] is True
    with pytest.raises(ValueError):
        bp.build_profile(_meas(), 256, 20, "auto")  # no overhead measured


def test_blocking_and_nonblocking_split_exposed():
    oh = {"o1_median_ms": 90.0, "o3": {"verdict": "inconclusive", "blocking_ms": 30.0}}
    prof = bp.build_profile(_meas(oh), 256, 20, "auto")["gpus"]["T4"]
    base = bp.build_profile(_meas(oh), 256, 20, "never")["gpus"]["T4"]
    assert prof["overhead_blocking_ms"] == 30.0 and prof["overhead_nonblocking_ms"] == 60.0
    assert prof["latency_ms"]["1"] == pytest.approx(base["latency_ms"]["1"] + 30.0)
    assert base["overhead_blocking_ms"] == 0.0 and base["overhead_nonblocking_ms"] == 90.0
    pv = prof["provenance"]
    assert (pv["overhead_blocking_ms"], pv["overhead_nonblocking_ms"], pv["overhead_ms"]) == (30.0, 60.0, 90.0)
    always = bp.build_profile(_meas(oh), 256, 20, "always")["gpus"]["T4"]
    assert always["overhead_blocking_ms"] == 90.0 and always["overhead_nonblocking_ms"] == 0.0


def test_default_profile_names_and_shapes():
    assert bp.DEFAULT_PROFILES["rerank-std"] == (S.PRIMARY_MODEL, 256, 20)
    assert bp.DEFAULT_PROFILES["rerank-deep"] == (S.PRIMARY_MODEL, 512, 50)
    assert bp.DEFAULT_PROFILES["embed-bge-m3"] == ("bge-m3", 512, 1)
    assert S.SHAPES["rerank-std"] == (256, 20)


def test_sensitivity_tables_include_folded_overhead():
    prof = bp.build_profile(_meas(OH_BLOCKS), 256, 20, "auto")
    assert prof["sensitivity"]["T4"]["slowest"]["1"] == pytest.approx(20 * 1.3 + 90)


def test_price_and_provenance():
    g = bp.build_profile(_meas(OH_OVERLAP), 256, 20, "auto")["gpus"]["T4"]
    assert g["price_per_s"] == pytest.approx(0.00015 + 2 * 0.0000131 + 8 * 0.00000222)
    pv = g["provenance"]
    assert pv["n_containers"] == 3 and pv["container_ids"] == ["c0", "c1", "c2"] and pv["regions"] == ["us-east-1"]
    assert pv["interp_error"]["max_rel_error"] == pytest.approx(0.0, abs=1e-9)  # latency is linear in P
    assert pv["outlier_containers"] == []


def test_outlier_container_flagged_not_dropped():
    prof = bp.build_profile(_meas(OH_OVERLAP, scales=(1.0, 1.0, 1.6)), 256, 20, "never")
    pv = prof["gpus"]["T4"]["provenance"]
    assert [f["container_id"] for f in pv["outlier_containers"]] == ["c2"]
    assert pv["n_containers"] == 3


def test_max_batch_limited_by_measured_pairs():
    # measured up to 640 pairs; k=50 -> B*k <= 640 keeps B in 1..8 (16*50 = 800 > 640)
    g = bp.build_profile(_meas(OH_OVERLAP), 256, 50, "never")["gpus"]["T4"]
    assert g["max_batch"] == 8 and sorted(map(int, g["latency_ms"])) == [1, 2, 4, 8]


def test_build_all_writes_loadable_profile_file(tmp_path):
    (tmp_path / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps(_meas(OH_BLOCKS)))
    out = bp.build_all(tmp_path, {"rerank-test": (S.PRIMARY_MODEL, 256, 20)})
    assert set(out) == {"_meta", "rerank-test"}
    from capacitybench.schema import GpuOption

    raw = out["rerank-test"]["gpus"]["T4"]
    gpu = GpuOption(name=raw["name"], price_per_s=raw["price_per_s"], cold_start_ms=raw["cold_start_ms"],
                    max_batch=raw["max_batch"], latency_ms={int(k): v for k, v in raw["latency_ms"].items()})
    assert gpu.latency_ms[1] > 0
    assert (ROOT / "data" / "profiles.json").exists()


def test_merge_measurement_accumulates(tmp_path):
    path = tmp_path / "m.json"
    runner.merge_measurement(path, S.PRIMARY_MODEL, "T4", "containers", [{"container_id": "a"}])
    runner.merge_measurement(path, S.PRIMARY_MODEL, "T4", "containers", [{"container_id": "b"}])
    runner.merge_measurement(path, S.PRIMARY_MODEL, "L4", "overhead", {"o1_median_ms": 80})
    d = json.loads(path.read_text())
    assert [c["container_id"] for c in d["gpus"]["T4"]["containers"]] == ["a", "b"]
    assert d["gpus"]["L4"]["overhead"]["o1_median_ms"] == 80
    assert d["revision"] == S.MODELS[S.PRIMARY_MODEL]["revision"] and d["dtype"] == "float16"


def test_model_pins_and_gpu_choices():
    assert all(len(m["revision"]) == 40 for m in S.MODELS.values())
    assert set(S.MODELS) == {"bge-reranker-v2-m3", "qwen3-reranker-0.6b", "bge-m3"}
    assert "A100-40GB" in S.DEFAULT_GPUS and "A100" not in S.DEFAULT_GPUS


# ------------------------------------------------------------------ static checks on the Modal code
def _modal_decorator_calls(src):
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            for d in node.decorator_list:
                if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr in ("cls", "function"):
                    yield node.name, d


def test_every_modal_function_sets_timeout():
    for f in ("profile_modal.py", "measure_gpus.py"):
        src = (ROOT / "modal_profiling" / f).read_text()
        found = list(_modal_decorator_calls(src))
        assert found, f
        for name, d in found:
            assert "timeout" in {k.arg for k in d.keywords}, f"{f}:{name} has no timeout="
    src = (ROOT / "modal_profiling" / "profile_modal.py").read_text()
    for node in ast.walk(ast.parse(src)):  # image build steps too
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "run_function":
            assert "timeout" in {k.arg for k in node.keywords}


def test_modal_code_follows_protocol_settings():
    src = (ROOT / "modal_profiling" / "profile_modal.py").read_text()
    assert "enable_memory_snapshot=False" in src
    assert "scaledown_window=specs.COLD_SCALEDOWN_S" in src and S.COLD_SCALEDOWN_S == 2 and S.COLD_WAIT_S >= 30
    assert "max_containers=1" in src and S.O3_THREADS == 128 and S.O3_BATCH == 32 and S.O3_DURATION_S == 60
    assert "cpu=CPU, memory=MEMORY" in src and (S.CPU_CORES, S.MEMORY_MIB) == (2, 8192)
    # sweep/cold/O-classes take the region only via **REGION_KW / **OH_REGION_KW; the probes hard-code their own
    assert "region" not in {k.arg for n, d in _modal_decorator_calls(src)
                            if not n.lower().startswith(("gap", "inputplane", "wait", "rearm", "echo"))
                            and not n.endswith(("_east", "_west")) and n != "tierc_b4_driver"  # pinned to us-west
                            for k in d.keywords}
    assert 'os.environ.get("CB_REGION")' in src and src.count("**REGION_KW") >= 2 and src.count("**OH_REGION_KW") >= 2
    assert 'attn_implementation="sdpa"' in src and "torch.compile" not in src.replace("no torch.compile", "")
    assert "def micro_batch" in src and "POINT_CAP_S" in src and "torch.float16" in src
    assert "A100-40GB" in S.DEFAULT_GPUS
    assert (S.WARMUP_ITERS, S.WARMUP_S, S.MAX_REPS, S.MAX_TIME_S) == (20, 2.0, 300, 10.0)


def test_profile_modal_imports_and_entrypoints_under_fake_modal(monkeypatch):
    """Import the Modal module against a stub `modal`; nothing is sent anywhere."""
    class Stub:
        def __getattr__(self, name):
            return lambda *a, **k: (lambda f: f) if name in ("cls", "function", "local_entrypoint", "method", "enter", "batched") else Stub()

    stubmod = types.ModuleType("modal")
    stubmod.App = lambda name: Stub()
    stubmod.Image = Stub()
    stubmod.Secret = types.SimpleNamespace(from_dict=lambda d: ("secret", dict(d)))
    stubmod.method = stubmod.enter = lambda *a, **k: (lambda f: f)
    stubmod.batched = stubmod.concurrent = lambda **k: (lambda f: f)
    monkeypatch.setitem(sys.modules, "modal", stubmod)
    monkeypatch.setenv("CB_GPU", "L4")
    monkeypatch.delitem(sys.modules, "profile_modal", raising=False)
    monkeypatch.syspath_prepend(str(ROOT / "modal_profiling"))
    import importlib

    pm = importlib.import_module("profile_modal")
    assert pm.GPU == "L4" and pm.MODEL_KEY == S.PRIMARY_MODEL
    assert pm.stats([1, 2, 3, 4, 5])["median"] == 3
    sys.modules.pop("profile_modal", None)


# ------------------------------------------------------------------ review fixes (static and unit checks)
SRC = (ROOT / "modal_profiling" / "profile_modal.py").read_text()


def _is_deco(d, name):
    f = d.func if isinstance(d, ast.Call) else d
    return isinstance(f, ast.Attribute) and f.attr == name


def test_c1_batched_classes_have_one_batched_method_and_no_other_methods():
    """Modal docs: a class with a batched method cannot have other batched methods or methods (enter hooks are fine)."""
    tree = ast.parse(SRC)
    checked = 0
    for cls in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
        fns = [n for n in cls.body if isinstance(n, ast.FunctionDef)]
        batched = [f for f in fns if any(_is_deco(d, "batched") for d in f.decorator_list)]
        if not batched:
            continue
        checked += 1
        others = [f.name for f in fns if f not in batched and not any(_is_deco(d, "enter") for d in f.decorator_list)]
        assert len(batched) == 1 and not others, f"{cls.name}: batched={len(batched)} others={others}"
    assert checked == 22  # O1Noop, O2Noop, O3Score, Fixed + 4 CPU-only gap probe classes + 2 wait_ms probe classes
    #                       + EchoNoop (Task 7) + 2 re-arm probe classes + 7 re-arm design-3 classes
    #                       + tier (c) FixedB16W20 and FixedB4W20


def test_c2_text_is_about_tokens_plus_16_not_4096_words():
    assert "4096" not in SRC
    fake = lambda text: len(text.split())  # noqa: E731  one token per word
    for tokens in S.TOKENS:
        txt = S.fit_text(fake, tokens)
        assert tokens <= fake(txt) <= tokens + 32 and fake(txt) == tokens + 16
    twice = lambda text: 2 * len(text.split())  # noqa: E731  two tokens per word: still lands in range
    assert 256 <= twice(S.fit_text(twice, 256)) <= 288
    with pytest.raises(AssertionError):
        S.fit_text(lambda text: 10_000, 256)  # a counter that never converges is rejected
    assert "specs.fit_text" in SRC  # Scorer asserts the tokenised length through it


def test_c3_validate_steps_come_last_so_they_cannot_block_a_gpu():
    for plan in (P.pilot_plan(), P.build_plan()):
        kinds = [i.kind for i in plan.items]
        first_v = kinds.index("validate")
        assert all(k == "validate" for k in kinds[first_v:]) and "validate" not in kinds[:first_v]


def test_i1_save_before_charge_and_failure_cost_is_booked():
    sweep_src = SRC[SRC.index("def sweep("):SRC.index("def cold(")]
    assert sweep_src.index('"containers", [rec]') < sweep_src.index("guard.charge(GPU, rec")
    assert "enforce=False" in sweep_src and "finally:" in sweep_src and "CB_COST_USD" in SRC
    g = P.BudgetGuard(1.0)
    g.charge("T4", 10_000, enforce=False)  # over budget but booked, not raised
    assert g.spent_usd == pytest.approx(10_000 * 0.00019396)
    with pytest.raises(P.BudgetExceeded):
        g.charge("T4", 1)


def test_i1_aborted_container_data_is_kept_and_flagged():
    m = _meas(OH_OVERLAP, scales=(1.0,))
    m["gpus"]["T4"]["containers"][0]["aborted"] = True
    prof = bp.build_profile(m, 256, 20, "never")["gpus"]["T4"]
    assert prof["latency_ms"]["1"] > 0 and prof["provenance"]["aborted_containers"] == ["c0"]


def test_i1_in_container_deadline_is_absolute_and_under_modal_timeout():
    assert "deadline_epoch" in SRC and "SWEEP_TIMEOUT_S - specs.SWEEP_SAFETY_S" in SRC
    assert "timeout=specs.SWEEP_TIMEOUT_S" in SRC and S.SWEEP_SAFETY_S >= 60


def test_i4_settings_reach_containers_and_model_must_match():
    assert 'secrets=SECRETS' in SRC and "modal.Secret.from_dict(CONTAINER_ENV)" in SRC
    assert '"CB_MODEL": MODEL_KEY' in SRC and '"CB_O3_K"' in SRC and '"model_key": MODEL_KEY' in SRC  # spec arg too
    good = {"model_key": "qwen3-reranker-0.6b", **{k: S.MODELS["qwen3-reranker-0.6b"][k] for k in ("hf_id", "revision")}}
    runner.check_model_record(good, "qwen3-reranker-0.6b")
    with pytest.raises(ValueError, match="requested"):  # a container that silently loaded the default model
        runner.check_model_record(good, S.PRIMARY_MODEL)
    with pytest.raises(ValueError):
        runner.check_model_record({**good, "revision": "0" * 40}, "qwen3-reranker-0.6b")


def test_i4_container_env_follows_requested_model(monkeypatch):
    """Import the Modal module for a non-default model under the stub: its container env names that model."""
    stubmod = types.ModuleType("modal")
    ident = lambda *a, **k: (lambda f: f)  # noqa: E731
    stubmod.App = lambda name: types.SimpleNamespace(cls=ident, function=ident, local_entrypoint=ident)
    stubmod.Image = types.SimpleNamespace(debian_slim=lambda **k: types.SimpleNamespace(
        pip_install=lambda *a: types.SimpleNamespace(add_local_python_source=lambda *a, **k: types.SimpleNamespace(
            run_function=lambda *a, **k: "image"))))
    stubmod.Secret = types.SimpleNamespace(from_dict=lambda d: d)
    stubmod.method = stubmod.enter = ident
    stubmod.batched = stubmod.concurrent = lambda **k: (lambda f: f)
    monkeypatch.setitem(sys.modules, "modal", stubmod)
    monkeypatch.setenv("CB_GPU", "A10")
    monkeypatch.setenv("CB_MODEL", "bge-m3")
    monkeypatch.syspath_prepend(str(ROOT / "modal_profiling"))
    sys.modules.pop("profile_modal", None)
    import importlib

    pm = importlib.import_module("profile_modal")
    assert pm.MODEL_KEY == "bge-m3" and pm.CONTAINER_ENV["CB_MODEL"] == "bge-m3" and pm.CONTAINER_ENV["CB_GPU"] == "A10"
    assert pm.SECRETS == [pm.CONTAINER_ENV] and (pm.CONTAINER_ENV["CB_O3_K"], pm.CONTAINER_ENV["CB_O3_TOKENS"]) == ("1", "256")
    sys.modules.pop("profile_modal", None)


def test_i5_blocking_from_container_gaps_and_saturation():
    def run(gap_s, n_batches=20, full=32):
        t, out = 0.0, []
        for _ in range(n_batches):
            out.append({"start": t, "end": t + 0.1, "n": full})
            t += 0.1 + gap_s
        return out

    g = P.blocking_from_gaps(run(0.04), 90.0)
    assert g["blocking_ms"] == pytest.approx(40.0) and g["full_frac"] == 1.0
    assert P.blocking_from_gaps(run(0.5), 90.0)["blocking_ms"] == 500.0  # unclipped: the in-container gap does not depend on the client
    v = P.o3_verdict(280.0, 100.0, 90.0, gaps=g)
    assert v["blocking_ms"] == pytest.approx(40.0) and v["nonblocking_ms"] == pytest.approx(50.0)
    unsat = P.blocking_from_gaps(run(0.04, full=20), 90.0)  # batches only 20 of 32 full: not saturated
    assert P.o3_verdict(280.0, 100.0, 90.0, gaps=unsat)["verdict"] == "unsaturated"
    oh = {"o1_median_ms": 90.0, "o3": P.o3_verdict(280.0, 100.0, 90.0, gaps=unsat)}
    with pytest.raises(ValueError, match="not saturated"):
        bp.build_profile(_meas(oh), 256, 20, "auto")
    assert S.O3_K == 1 and S.O3_SKIP_S > 0 and "t_win0 <= tt <= stop" in SRC  # drain tail excluded
    assert 'body = "x" * specs.PAYLOAD_BYTES["std"]' in SRC


def test_i6_i7_warmup_and_reps_follow_spec():
    loop = SRC[SRC.index("# warm-up: at least 20"):SRC.index("rec[\"shapes\"][str(tokens)][\"points\"]")]
    assert "n < specs.WARMUP_ITERS or" in loop and "len(hs) < specs.MAX_REPS or" in loop  # AND semantics: either keeps going
    assert "POINT_CAP_S" in loop and "% specs.GPU_ONLY_EVERY" in loop
    assert (S.WARMUP_ITERS, S.WARMUP_S, S.MAX_REPS, S.MAX_TIME_S, S.POINT_CAP_S) == (20, 2.0, 300, 10.0, 60.0)
    assert "MIN_REPS" not in SRC and not hasattr(S, "MIN_REPS")


def test_i8_pilot_spread_rule_can_fire():
    assert all(i.count >= 2 for i in P.pilot_plan().items if i.kind == "sweep")
    bad = [_container(f"c{i}", s) for i, s in enumerate((1.0, 1.5))]
    with pytest.raises(A.AbortRule):
        A.check_spread(bad, "T4")


def test_i9_dense_pass_matches_rerank_std_and_interp_error_runs():
    assert S.DENSE_TOKENS == S.SHAPES["rerank-std"][0] == 256 and S.DENSE_K == S.SHAPES["rerank-std"][1]
    meas = _meas(OH_OVERLAP)
    err = bp.build_profile(meas, S.DENSE_TOKENS, S.DENSE_K, "never")["gpus"]["T4"]["provenance"]["interp_error"]
    assert err is not None and err["max_rel_error"] == pytest.approx(0.0, abs=1e-9)


def test_i11_specs_source_is_copied_into_the_image_before_the_weight_download():
    assert 'add_local_python_source("specs", "validate", copy=True)' in SRC
    assert SRC.index("add_local_python_source") < SRC.index(".run_function(_download")


def test_pinned_control_and_validation_use_the_same_budget_rules():
    assert "BudgetGuard(budget_usd, runner.ledger_total" in SRC  # entrypoints see the ledger total too


# ------------------------------------------------------------------ round 2
@pytest.mark.usefixtures("b18a_ready")
def test_failed_validate_build_does_not_stop_the_next_gpu(tmp_path):
    """T4's O3 was unsaturated (no blocking estimate): validate T4 is skipped with the reason, the A100 still runs."""
    oh = {"o1_median_ms": 90.0, "o1_iqr_ms": 5.0, "o3": {"verdict": "unsaturated", "blocking_ms": None}}
    (tmp_path / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps(_meas(oh)))
    calls = []
    plan = P.Plan("p", [P.b18a_item("T4", 0), P.Item("cold", "A100-40GB", S.PRIMARY_MODEL, 3)])
    _run_plan(plan, 3.0, _fake(calls=calls), tmp_path)
    runs = [c[2].split("::")[1] for c in calls if c[:2] == ["modal", "run"]]
    assert runs == ["cold"]
    assert "not saturated" in json.loads((tmp_path / "skipped_steps.json").read_text())[0]["reason"]


def test_o3_runs_before_the_sweep_for_every_gpu():
    for plan in (P.pilot_plan(), P.build_plan(), P.build_plan(pinned_control=True)):
        for gpu in {i.gpu for i in plan.items}:
            kinds = [i.kind for i in plan.items if i.gpu == gpu and not i.region]
            assert kinds.index("o3") < kinds.index("sweep")


def test_stopping_apps_count_as_stopped():
    A.check_apps_stopped(json.dumps([{"Description": "capacitybench-x", "State": "stopping"},
                                     {"Description": "capacitybench-y", "State": "stopped"}]))
    with pytest.raises(A.AbortRule):
        A.check_apps_stopped(json.dumps([{"Description": "capacitybench-x", "State": "ephemeral"}]))


def test_ctrl_c_books_the_items_budget(tmp_path):
    def run(argv, **kw):
        if argv[:2] == ["modal", "run"]:
            raise KeyboardInterrupt
        return _fake()(argv, **kw)

    plan = P.Plan("c", [P.Item("cold", "T4", S.PRIMARY_MODEL, 3)])
    with pytest.raises(KeyboardInterrupt):
        _run_plan(plan, 3.0, run, tmp_path)
    assert runner.ledger_total(tmp_path / "spend_ledger.json") > 0.0


def test_n1_load_generators_run_in_a_modal_cpu_function():
    tree = ast.parse(SRC)
    funcs = {}
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            for d in n.decorator_list:
                if isinstance(d, ast.Call) and _is_deco(d, "function"):
                    funcs[n.name] = {k.arg for k in d.keywords}
    assert set(funcs) == {"o2_o3_driver", "validation_driver", "validation_driver_east", "validation_driver_west", "gap_driver",
                          "inputplane_driver", "inputplane_sink", "wait_driver", "rearm_driver", "rearm3_driver", "rearm4_driver", "echo_driver",
                          "tierc_b4_driver"}
    for kws in funcs.values():
        assert {"timeout", "min_containers", "cpu", "memory"} <= kws and "gpu" not in kws
    assert "O3Score()" in SRC[SRC.index("def o2_o3_driver"):SRC.index("def _validation_body")]  # same-app Cls reference
    assert "FIXED_CLASSES[" in SRC[SRC.index("def _validation_body"):SRC.index("def _plan()")]
    # the local entrypoints no longer generate O2/O3/validation load themselves
    ent = SRC[SRC.index("def o3("):]
    assert "o2_o3_driver.remote" in ent and "driver.remote(spec)" in ent
    assert "threading.Thread" not in ent and "ThreadPoolExecutor" not in ent
    assert "upload_mbit_s" in SRC  # printed so an unsaturated run can be explained


def test_n1_cpu_function_cost_is_booked_and_in_the_estimate():
    g = P.BudgetGuard(15.0)
    g.charge_usd(0.25)
    assert g.spent_usd == 0.25
    assert "guard.charge_usd(d[\"driver_s\"]" in SRC
    plain = P.Item("o3", "T4", S.PRIMARY_MODEL).seconds() * P.price_per_s("T4")
    assert P.Item("o3", "T4", S.PRIMARY_MODEL).cost_usd() == pytest.approx(plain + P.DRIVER_S["o3"] * P.driver_price_per_s())
    assert P.driver_price_per_s() == pytest.approx(4 * 0.0000131 + 4 * 0.00000222)


def test_n1_client_location_is_recorded():
    assert "client_o1" in SRC and "local machine" in SRC and '"client_o2_o3"' in SRC
    assert "**where" in SRC[SRC.index("def o2_o3_driver"):SRC.index("def _validation_body")]


def test_noop_classes_scale_down_in_2_s_and_o3_booking_counts_three_boots():
    tree = ast.parse(SRC)
    sd = {n.name: {k.arg: ast.unparse(k.value) for k in d.keywords}
          for n in tree.body if isinstance(n, ast.ClassDef) for d in n.decorator_list if isinstance(d, ast.Call)}
    assert sd["O1Noop"]["scaledown_window"] == "2" and sd["O2Noop"]["scaledown_window"] == "2"
    assert P.O3_BILLED_S >= 3 * P.BOOT_S + S.O3_DURATION_S


def test_o3_and_validation_records_are_model_checked():
    o3_src = SRC[SRC.index("def o3("):SRC.index("def validate(")]
    val_src = SRC[SRC.index("def validate("):]
    assert "check_model_record" in o3_src and "check_model_record" in val_src
    assert "**self.sc.meta()" in SRC[SRC.index("class Fixed"):SRC.index("def o2_o3_driver")]  # Fixed responses carry it
    wrong = {"model_key": S.PRIMARY_MODEL, "hf_id": "x", "revision": "y"}
    with pytest.raises(ValueError):
        runner.check_model_record(wrong, S.PRIMARY_MODEL)


# ------------------------------------------------------------------ round 3
def test_n2_o3_and_o2_are_warmed_before_the_window_and_checked():
    drv = SRC[SRC.index("def o2_o3_driver"):SRC.index("def _validation_body")]
    assert drv.index("first_call(o3c.score.remote, body)  # warm") < drv.index("t_start = time.time()")
    assert drv.index("o2_rs = [first_call(o2c.noop.remote, body)]  # warm") < drv.index("for b in specs.O2_BATCHES")
    assert "warm_meta" in drv and "check_model_record(d[\"warm_meta\"]" in SRC


def test_n3_validation_simulates_with_the_drivers_own_overhead():
    drv = SRC[SRC.index("def _validation_body"):SRC.index("def _plan()")]
    assert "O1Noop()" in drv and "o1_driver" in drv
    assert 'nonblock = max(0.0, o1_driver - spec["blocking_ms"])' in drv
    assert '"o1_home_ms"' in drv and '"o1_driver_ms"' in drv and '"nonblocking_used_ms"' in drv  # both recorded
    assert '"overheads": d["overheads"]' in SRC


def test_s1_driver_failure_books_the_steps_estimate():
    o3_src = SRC[SRC.index("def o3("):SRC.index("def validate(")]
    assert "except Exception as e:" in o3_src and "plan.O3_BILLED_S" in o3_src and "plan.DRIVER_S[\"o3\"]" in o3_src
    val_src = SRC[SRC.index("def validate("):]
    assert "plan.VALIDATE_BILLED_S" in val_src and "plan.DRIVER_S[\"validate\"]" in val_src


def test_s2_legacy_validate_items_never_run(tmp_path, monkeypatch):
    """The legacy runtime-failure skip (S2) is unreachable from run_plan since the final review: a legacy validate item
    is blocked while B18A_READY is False and refused once it is True, before any child runs. A B1.8a runtime failure
    is classified by its evidence instead (test_b18a_failure_is_classified_by_its_evidence)."""
    plan = P.Plan("p", [P.Item("validate", "T4", S.PRIMARY_MODEL), P.Item("cold", "A100-40GB", S.PRIMARY_MODEL, 3)])
    for ready in (False, True):
        monkeypatch.setattr(S, "B18A_READY", ready)
        calls = []
        with pytest.raises(RuntimeError, match="B1.8a"):
            _run_plan(plan, 3.0, _fake(calls=calls), tmp_path)
        assert calls == []


# ------------------------------------------------------------------ round 4: in-Modal O1 and resume
def _write_measured(tmp_path, gpu="T4", overhead=None, n_containers=0, n_cold=0, validation=0):
    g = {"gpu": gpu, "containers": [{"container_id": f"c{i}", "aborted": i == 0, "shapes": {}} for i in range(n_containers)],
         "cold_starts": [{"cold_ms": 1.0}] * n_cold, "validation": [{"ok": True}] * validation}
    if overhead:
        g["overhead"] = overhead
    path = tmp_path / f"{S.PRIMARY_MODEL}.json"
    doc = json.loads(path.read_text()) if path.exists() else {"model": S.PRIMARY_MODEL, "gpus": {}}
    doc["gpus"][gpu] = g
    path.write_text(json.dumps(doc))


def test_o1_for_converter_and_abort_rule_is_the_in_modal_one():
    drv = SRC[SRC.index("def o2_o3_driver"):SRC.index("def _validation_body")]
    assert "o1_modal" in drv and "O1Noop()" in drv and "specs.NOOP_CALLS" in drv
    ent = SRC[SRC.index("def o3("):SRC.index("def validate(")]
    assert 'std = d["o1_modal"]' in ent and '"o1_source": "modal cpu function"' in ent
    assert '"o1_local": o1' in ent and "client_o1_local" in ent and "client_o1_modal" in ent  # both recorded
    # the early save holds only the local (information-only) O1: no o1_median_ms that could be mistaken for the real one
    early = ent[ent.index("save local O1"):ent.index("d = ")] if "d = " in ent else ent
    assert '"o1_median_ms"' not in ent[ent.index("save local O1"):ent.index("try:\n            d = o2_o3_driver")]


def test_abort_rule_reads_the_in_modal_o1(tmp_path):
    oh = {"o1_median_ms": 85.0, "o1_iqr_ms": 12.0, "o1_modal": {"median_ms": 85.0}, "o1_local": {"std": {"iqr_ms": 81.0}},
          "o3": {"verdict": "blocks"}}
    _write_measured(tmp_path, overhead=oh)
    runner.post_checks(P.Item("o3", "T4", S.PRIMARY_MODEL), tmp_path)  # home jitter (81 ms local IQR) no longer aborts
    oh["o1_iqr_ms"] = 81.0
    _write_measured(tmp_path, overhead=oh)
    with pytest.raises(A.AbortRule, match="IQR"):
        runner.post_checks(P.Item("o3", "T4", S.PRIMARY_MODEL), tmp_path)


def test_item_done_rules(tmp_path):
    t4 = P.Item("sweep", "T4", S.PRIMARY_MODEL, 2)
    assert not runner.item_done(t4, tmp_path)
    _write_measured(tmp_path, n_containers=2, n_cold=5, overhead={"o1_median_ms": 100.0, "o3": {"verdict": "blocks"}},
                    validation=2)
    assert runner.item_done(t4, tmp_path)  # an aborted container is kept and counts
    assert not runner.item_done(P.Item("sweep", "T4", S.PRIMARY_MODEL, 3), tmp_path)
    assert runner.item_done(P.Item("cold", "T4", S.PRIMARY_MODEL, 5), tmp_path)
    assert not runner.item_done(P.Item("cold", "T4", S.PRIMARY_MODEL, 6), tmp_path)
    assert not runner.item_done(P.Item("o3", "T4", S.PRIMARY_MODEL), tmp_path)  # local-only O1: rerun for the in-Modal one
    assert runner.item_done(P.Item("validate", "T4", S.PRIMARY_MODEL), tmp_path)
    _write_measured(tmp_path, n_containers=2, overhead={"o1_median_ms": 90.0, "o1_modal": {}, "o3": {"verdict": "blocks"}})
    assert runner.item_done(P.Item("o3", "T4", S.PRIMARY_MODEL), tmp_path)
    assert not runner.item_done(P.Item("sweep", "L4", S.PRIMARY_MODEL, 1), tmp_path)


def test_resume_skips_done_items_and_shares_the_session_cap(tmp_path):
    ledger = tmp_path / "spend_ledger.json"
    runner.ledger_add("pilot", 1.6244, ledger)
    _write_measured(tmp_path, gpu="T4", n_containers=2, n_cold=5,
                    overhead={"o1_median_ms": 100.0, "o1_modal": {}, "o3": {"verdict": "blocks"}})
    plan = P.pilot_plan()
    left, prior = runner.resume_plan(plan, tmp_path, ledger)
    assert prior == pytest.approx(1.6244)
    assert [(i.gpu, i.kind) for i in left.items] == [("A100-40GB", "o3"), ("A100-40GB", "sweep"), ("A100-40GB", "cold"),
                                                     ("T4", "validate"), ("A100-40GB", "validate")]
    budgets = []

    def run(argv, **kw):
        if argv[:2] == ["modal", "run"]:
            budgets.append(float(argv[argv.index("--budget-usd") + 1]))
        return _fake("0.50")(argv, **kw)

    spent = _run_plan(_without_validate(plan), 6.0, run, tmp_path, resume=True)
    assert len(budgets) <= 3 and all(b <= 6.0 - 1.6244 + 1e-9 for b in budgets)
    assert spent == pytest.approx(1.6244 + 0.50 * len(budgets), abs=0.05)
    # the ledger gained only the new spend, under the same session name; the session total stays under the cap
    assert runner.ledger_session_total("pilot", ledger) == pytest.approx(spent, abs=0.05)
    assert runner.ledger_total(ledger) == pytest.approx(spent, abs=0.05)


def test_resume_over_session_cap_aborts(tmp_path):
    ledger = tmp_path / "spend_ledger.json"
    runner.ledger_add("pilot", 5.9, ledger)
    with pytest.raises(P.BudgetExceeded):  # only $0.10 left of the $6 session
        _run_plan(_without_validate(P.pilot_plan()), 6.0, lambda *a, **k: _Done(), tmp_path, resume=True)


def test_resume_cli_dry_run_prints_remaining_estimate(capsys, monkeypatch, tmp_path):
    from modal_profiling import run_plan

    runner.ledger_add("pilot", 1.6244, tmp_path / "spend_ledger.json")
    _write_measured(tmp_path, gpu="T4", n_containers=2, n_cold=5,
                    overhead={"o1_median_ms": 100.0, "o1_modal": {}, "o3": {"verdict": "blocks"}})
    monkeypatch.setattr(runner, "MEASURED_DIR", tmp_path)
    monkeypatch.setattr(runner, "LEDGER_PATH", tmp_path / "spend_ledger.json")
    assert run_plan.main(["--pilot", "--budget-usd", "6", "--resume", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "already spent $1.6244" in out and "$4.38 of $6.00 left" in out


# ------------------------------------------------------------------ round 5
def test_p1_hard_cap_skips_fixed_cost_steps_and_reserves_sweep_overrun(tmp_path):
    plan = P.pilot_plan()
    o3 = next(i for i in plan.items if i.kind == "o3")
    sw = next(i for i in plan.items if i.kind == "sweep")
    # sweep budget never exceeds what is left minus 2 x 300 s of GPU time
    left = 1.0
    b = runner.item_budget(sw, 15.0, left)
    assert b == pytest.approx(left - S.SWEEP_OVERRUN_RESERVE_S * P.price_per_s(sw.gpu, sw.region_mult))
    assert runner.item_budget(sw, 15.0, 0.01) == 0.0
    # a fixed-cost step that does not fit is skipped and recorded, never launched
    fake = _fake([])
    guard = P.BudgetGuard(o3.cost_usd() * 0.5, 0.0, 0.0)
    assert o3.cost_usd() > guard.remaining_usd()
    runner.record_skip(tmp_path, o3, "insufficient budget")
    assert (tmp_path / "skipped_steps.json").exists()


def test_p2_blocking_unclipped_and_nonblocking_is_the_remainder():
    v = P.o3_verdict(280.0, 100.0, 90.0, gaps={"blocking_ms": 140.0, "full_frac": 1.0})
    assert v["blocking_ms"] == pytest.approx(140.0) and v["nonblocking_ms"] == 0.0
    v = P.o3_verdict(280.0, 100.0, 90.0, gaps={"blocking_ms": 40.0, "full_frac": 1.0})
    assert v["nonblocking_ms"] == pytest.approx(50.0)


def test_p2_regions_and_containers_recorded_and_mismatch_flagged():
    assert "def where_of" in SRC and '"region_mismatch"' in SRC
    drv = SRC[SRC.index("def o2_o3_driver"):SRC.index("def _validation_body")]
    for k in ("o1_modal", "o2_where", "warm_where", '"where"'):
        assert k in drv
    assert "container_meta()" in SRC[SRC.index("class Fixed"):SRC.index("def where_of") if SRC.index("def where_of") > SRC.index("class Fixed") else None]


def test_pin_overhead_region_prices_bands_and_scope():
    assert S.region_mult("") == 1.0 and S.region_mult("us") == 1.15 and S.region_mult("us-east") == 1.75
    base, pinned = P.pilot_plan(), P.pilot_plan("us")
    kinds = {i.kind: i for i in pinned.items}
    assert all((i.pin == "us") == (i.kind in ("o3", "validate")) for i in pinned.items)  # never sweep or cold
    assert pinned.cost_usd() > base.cost_usd()
    A.check_overhead(8.0, 20.0, pinned=True)  # inside 5-300 ms
    with pytest.raises(Exception):
        A.check_overhead(8.0, 31.0, pinned=True)
    with pytest.raises(Exception):
        A.check_overhead(400.0, 5.0, pinned=True)
    with pytest.raises(Exception):
        A.check_overhead(8.0, 5.0)  # unpinned keeps 50-150
    assert 'OH_REGION_KW' in SRC and "**REGION_KW" not in SRC[SRC.index("class O1Noop"):]


def test_p1_run_plan_skips_steps_that_do_not_fit_the_remaining_budget(tmp_path):
    calls = []
    plan = P.pilot_plan()
    plan.items = [it for it in plan.items if it.kind == "o3"]  # T4 o3, then A100 o3 (dearer)
    first, second = plan.items[0].cost_usd(), plan.items[1].cost_usd()
    # the plan-level check passes (budget covers the total) but the first step really costs more than its estimate
    _run_plan(plan, first + second + 0.01, _fake(f"{second:.4f}", calls=calls), tmp_path)
    skipped = json.loads((tmp_path / "skipped_steps.json").read_text())
    assert [s["gpu"] for s in skipped] == ["A100-40GB"] and "insufficient budget" in skipped[0]["reason"]
    assert len([c for c in calls if c[:2] == ["modal", "run"]]) == 1


# ------------------------------------------------------------------ round 6: region experiment, per-host validation, merge bug
def test_gap_stats_median_gap_between_full_batches():
    bs = [{"start": i * 0.2, "end": i * 0.2 + 0.001, "n": 32} for i in range(20)] + [{"start": 9.0, "end": 9.001, "n": 3}]
    st = V.gap_stats(bs, 32)
    assert st["median_gap_ms"] == pytest.approx(199.0, abs=0.01) and st["n_gaps"] == 19 and st["iqr_ms"] == pytest.approx(0.0, abs=1e-6)
    assert st["full_frac"] == pytest.approx(20 / 21)
    assert V.gap_stats([], 32)["median_gap_ms"] is None


def test_gap_probe_grid_cost_and_safety_settings():
    assert S.GAP_CELLS == 8 == len(S.GAP_CLASS_REGIONS) * len(S.GAP_WAITS_MS) * len(S.GAP_PAYLOADS)
    assert S.GAP_WAITS_MS == (10, 100) and S.GAP_CLASS_REGIONS == ("us-east", "us-west") and S.GAP_DRIVER_REGION == "us-east"
    assert S.GAP_PAYLOADS["small"] <= 100 and S.GAP_PAYLOADS["std"] == S.PAYLOAD_BYTES["std"]
    c = P.gap_cost_usd()
    assert 0.03 < c < 0.17  # CPU only, 1.75x narrow-region price booked
    assert c == pytest.approx(P.Item("gap", "CPU", "none").cost_usd())
    assert "_GAP = dict(" in SRC and "min_containers=0" in SRC[SRC.index("_GAP = dict("):SRC.index("def _gap_batch")]
    gap_src = SRC[SRC.index("_GAP = dict("):SRC.index("# ----", SRC.index("_GAP = dict("))]
    assert "gpu=" not in gap_src.replace("gpu=None", "") and gap_src.count("@modal.batched") == 4  # CPU only, one batched method each
    drv = SRC[SRC.index("def gap_driver"):SRC.index("def gap_driver") + 900]
    assert "def _plan" not in drv and "timeout=1500" in SRC[SRC.index("def gap_driver") - 250:SRC.index("def gap_driver")]


def test_region_exp_plan_and_cli_dry_run(capsys):
    from modal_profiling import run_plan

    plan = P.region_exp_plan()
    assert [i.kind for i in plan.items] == ["gap", "o3", "validate"] and plan.name == "region-exp"
    assert [i.pin for i in plan.items] == ["", "us-east", "us-east"] and all(i.gpu in ("CPU", "T4") for i in plan.items)
    assert all(i.region == "" for i in plan.items)  # sweep and cold-start classes are never part of it
    assert P.price_per_s("T4", 1.75) == pytest.approx(P.price_per_s("T4") * 1.75, rel=1e-6)
    assert 0.3 < plan.cost_usd() < 1.0
    assert run_plan.main(["--region-exp", "--budget-usd", "1", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "plan region-exp" in out and "profile_modal.py::gap" in out and "CB_OVERHEAD_REGION=us-east" in out
    gap_line = [ln for ln in out.splitlines() if "::gap" in ln][0]
    assert "CB_GPU" not in gap_line
    with pytest.raises(P.BudgetExceeded):
        run_plan.main(["--region-exp", "--budget-usd", "0.3", "--dry-run"])


def test_item_done_is_pin_aware_and_gap_needs_all_cells(tmp_path):
    oh = {"o1_modal": {}, "o3": {"verdict": "blocks", "pinned_region": None}}
    _write_measured(tmp_path, overhead=oh, validation=2)
    o3_pin, val_pin = P.Item("o3", "T4", S.PRIMARY_MODEL, pin="us-east"), P.Item("validate", "T4", S.PRIMARY_MODEL, pin="us-east")
    assert runner.item_done(P.Item("o3", "T4", S.PRIMARY_MODEL), tmp_path)  # unpinned pilot step: done
    assert not runner.item_done(o3_pin, tmp_path) and not runner.item_done(val_pin, tmp_path)  # the old us-west data does not count
    p = tmp_path / f"{S.PRIMARY_MODEL}.json"
    doc = json.loads(p.read_text())
    doc["gpus"]["T4"]["overhead"]["o3"]["pinned_region"] = "us-east"
    doc["gpus"]["T4"]["validation"] += [{"ok": True, "pinned_region": "us-east"}] * 2
    p.write_text(json.dumps(doc))
    assert runner.item_done(o3_pin, tmp_path) and runner.item_done(val_pin, tmp_path)
    gap = P.Item("gap", "CPU", "none")
    assert not runner.item_done(gap, tmp_path)
    (tmp_path / runner.GAP_FILE).write_text(json.dumps({"cells": [{}] * S.GAP_CELLS}))
    assert runner.item_done(gap, tmp_path)


def test_post_check_validation_reads_only_the_paired_runs(tmp_path):
    old_fail = [{"ok": False, "pinned_region": None}] * 2  # point-rule runs: evidence, never part of the family verdict
    new_ok = [{"protocol": "B1.8a", "load": 0.5, "ok": None, "pinned_region": "us-west", "duration_s": S.B18A_PHASE_S,
               "where": {"fixed": {"container_ids": [f"c{i}"], "regions": ["us-west"]}},
               "paired": {"log_ratio": x, "excluded": False}} for i, x in enumerate((0.0, 0.01, -0.01))]
    for gpu in ("T4", "A100-40GB"):
        _write_measured(tmp_path, gpu=gpu)
    doc = json.loads((tmp_path / f"{S.PRIMARY_MODEL}.json").read_text())
    for gpu in ("T4", "A100-40GB"):
        doc["gpus"][gpu]["validation"] = json.loads(json.dumps(old_fail + new_ok))
    (tmp_path / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps(doc))
    runner.post_checks(P.Item("validate", "T4", S.PRIMARY_MODEL, pin="us-west"), tmp_path)  # does not raise
    for gpu in ("T4", "A100-40GB"):
        for e, x in zip(doc["gpus"][gpu]["validation"][-3:], (0.5, 0.51, 0.49)):
            e["paired"]["log_ratio"] = x  # every run far off: the 90% interval lies wholly outside the margin
    (tmp_path / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps(doc))
    with pytest.raises(A.AbortRule, match="NONEQUIV"):
        runner.post_checks(P.Item("validate", "T4", S.PRIMARY_MODEL), tmp_path)


def test_validation_profile_file_keeps_every_measured_gpu(tmp_path):
    """The pilot bug: validating A100 rebuilt profiles_measured.json with only the A100."""
    oh = {"o1_median_ms": 90.0, "o1_iqr_ms": 5.0, "o3": {"verdict": "blocks", "blocking_ms": 30.0}}
    meas = _meas(oh)
    a100 = json.loads(json.dumps(meas["gpus"]["T4"]))
    a100["gpu"] = "A100-40GB"
    meas["gpus"]["A100-40GB"] = a100
    bad = json.loads(json.dumps(a100))  # a third GPU with an unsaturated O3 must not drop the other two
    bad["gpu"], bad["overhead"] = "L4", {"o1_median_ms": 90.0, "o3": {"verdict": "unsaturated", "blocking_ms": None}}
    meas["gpus"]["L4"] = bad
    (tmp_path / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps(meas))
    out = tmp_path / "profiles_measured.json"
    runner.build_validation_profiles("A100-40GB", tmp_path, out)
    gpus = json.loads(out.read_text())["rerank-std"]["gpus"]
    assert set(gpus) == {"T4", "A100-40GB"}
    assert "not saturated" in json.loads(out.read_text())["rerank-std"]["skipped_gpus"]["L4"]
    assert bp.build_profile(meas, 256, 20, only_gpus={"T4"})["gpus"].keys() == {"T4"}  # the explicit filter still works
    with pytest.raises(ValueError):
        bp.build_profile(meas, 256, 20)  # direct callers still fail loudly on an unusable GPU


def test_per_host_validation_uses_the_validation_containers_own_timings():
    table = V.host_table({"1": 100.0, "2": 150.0, "16": 600.0}, 130.0)
    assert table == {1: 230.0, 2: 280.0, 16: 730.0}
    fx = SRC[SRC.index("class Fixed"):SRC.index("def o2_o3_driver") if SRC.index("def o2_o3_driver") > SRC.index("class Fixed") else None]
    assert "calibrate(self.sc" in fx and "@modal.enter" in fx  # timed on the serving GPU at container start
    assert '"start": t0, "end": t1' in fx and '"batch_id": bid' in fx and '"cal_ms": self.cal' in fx  # per-batch timestamps
    drv = SRC[SRC.index("def _validation_body"):SRC.index("def _plan()")]
    assert 'V.host_table(first["cal_ms"]' in drv and "V.capacity_rps(table" in drv
    assert "median_table" in drv and '"median_table": V.compare(sim_median' in drv and '"batches"' in drv
    # a slow host judged against the median table misses; against its own table it matches
    import numpy as np  # noqa: F401
    arr = V.poisson_arrivals(0.5 * V.capacity_rps(table, 16), 60, 7)
    slow, fast = {b: v * 1.35 for b, v in table.items()}, table
    assert V.p95(V.simulate(arr, slow, 16, 10)) > 1.2 * V.p95(V.simulate(arr, fast, 16, 10))
    cal_s = SRC[SRC.index("def calibrate"):SRC.index("class Fixed")]
    assert "specs.CAL_KEYS" in cal_s and S.CAL_KEYS == (1, 2, 4, 8, 16) and S.CAL_REPS <= 10


def test_validate_entrypoint_books_the_region_multiplier():
    ent = SRC[SRC.index("def validate("):SRC.index("def gap(")]
    assert "mult = specs.region_mult(OH_REGION)" in ent
    assert ent.count("mult") >= 5 and "drv_mult" in ent and ", mult, enforce=False)" in ent
    assert P.VALIDATE_BILLED_S > 2 * P.BOOT_S + S.CAL_BILLED_S


# ------------------------------------------------------------------ round 7: probe handler, own out dir, cpu=2
def test_g1_probe_handler_sleeps_and_cells_report_client_limit():
    assert S.GAP_HANDLER_MS == 150
    body = SRC[SRC.index("def _gap_batch"):SRC.index("@app.cls(region=\"us-east\", timeout=300")]
    assert "time.sleep(specs.GAP_HANDLER_MS / 1000)" in body and body.index("t0 = ") < body.index("time.sleep") < body.index("t1 = ")
    drv = SRC[SRC.index("def gap_driver"):SRC.index("# ------", SRC.index("def gap_driver"))]
    for k in ('"capacity_rps"', '"achieved_over_capacity"', '"client_limited"', "specs.GAP_CLIENT_LIMIT_RATIO", "(handler_ms + st[\"median_gap_ms\"])"):
        assert k in drv
    assert 0.5 < S.GAP_CLIENT_LIMIT_RATIO < 1.0


def test_g5_gap_classes_use_two_cpus_like_the_gpu_classes():
    assert S.GAP_CPU == S.CPU_CORES == 2 and "cpu=specs.GAP_CPU" in SRC
    assert 0.03 < P.gap_cost_usd() < 0.17


def test_g2_region_exp_has_its_own_out_dir_and_profiles_and_shares_the_ledger(tmp_path, capsys, monkeypatch):
    from modal_profiling import run_plan

    base = tmp_path / "measured"
    base.mkdir()
    (base / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps({"model": S.PRIMARY_MODEL, "gpus": {"T4": {}}}))
    (base / "embed_small.json").write_text("{}")
    (base / "spend_ledger.json").write_text(json.dumps({"total_usd": 5.0, "sessions": [{"session": "pilot", "usd": 5.0, "date": "x"}]}))
    prof = tmp_path / "profiles_measured.json"
    prof.write_text("BASELINE")
    before = {p.name: p.read_bytes() for p in (*base.glob("*.json"), prof)}
    exp = base / S.REGION_EXP_DIR
    runner.seed_out_dir(exp, base)
    assert sorted(p.name for p in exp.glob("*.json")) == ["bge-reranker-v2-m3.json", "embed_small.json"]  # no ledger copy
    # a run there writes only under exp and books into the shared ledger
    run = _fake("0.05")
    spent = runner.run_plan(_without_validate(P.region_exp_plan()), 1.0, run=run, log=lambda *_: None, out_dir=exp, ledger=base / "spend_ledger.json",
                            profiles_path=exp / "profiles_measured.json", seed_from=base)
    assert spent > 0
    assert {p.name: p.read_bytes() for p in (*base.glob("*.json"), prof) if p.name != "spend_ledger.json"} == \
        {k: v for k, v in before.items() if k != "spend_ledger.json"}
    led = json.loads((base / "spend_ledger.json").read_text())
    assert led["sessions"][-1]["session"] == "region-exp" and led["total_usd"] > 5.0
    assert not (exp / "spend_ledger.json").exists()
    # the commands point at the experiment's dir and the shared ledger
    cmds = runner.combo_commands(P.region_exp_plan(), 1.0, exp / "profiles_measured.json", exp, base / "spend_ledger.json")
    for c in cmds:
        assert str(exp) == c["argv"][c["argv"].index("--out-dir") + 1] and c["env"]["CB_LEDGER"] == str(base / "spend_ledger.json")
    assert str(exp / "profiles_measured.json") in cmds[-1]["argv"]
    # CLI dry run
    assert run_plan.main(["--region-exp", "--budget-usd", "1", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "region_exp" in out and "CB_LEDGER=" in out and "data/v2/profiles_measured.json" not in out


def test_entrypoints_read_the_ledger_from_cb_ledger():
    assert SRC.count('os.environ.get("CB_LEDGER")') == SRC.count("BudgetGuard(budget_usd")


# ------------------------------------------------------------------ round H: schedule limits, billing clocks, wall limits, logs, validate-only
def test_h1_first_call_gives_up_after_the_schedule_limit(monkeypatch):
    stubmod = types.ModuleType("modal")
    ident = lambda *a, **k: (lambda f: f)  # noqa: E731
    stubmod.App = lambda name: types.SimpleNamespace(cls=ident, function=ident, local_entrypoint=ident)
    stubmod.Image = types.SimpleNamespace(debian_slim=lambda **k: types.SimpleNamespace(
        pip_install=lambda *a: types.SimpleNamespace(add_local_python_source=lambda *a, **k: types.SimpleNamespace(
            run_function=lambda *a, **k: "image"))))
    stubmod.Secret = types.SimpleNamespace(from_dict=lambda d: d)
    stubmod.method = stubmod.enter = ident
    stubmod.batched = stubmod.concurrent = lambda **k: (lambda f: f)
    monkeypatch.setitem(sys.modules, "modal", stubmod)
    monkeypatch.syspath_prepend(str(ROOT / "modal_profiling"))
    sys.modules.pop("profile_modal", None)
    import importlib
    import time as _t

    pm = importlib.import_module("profile_modal")
    assert pm.first_call(lambda a: a + 1, 1) == 2
    with pytest.raises(pm.ScheduleTimeout, match=S.SCHEDULE_MSG):
        pm.first_call(lambda: _t.sleep(5), limit=0.05)  # queued for ever: gives up, the daemon thread does not block exit
    with pytest.raises(KeyError):
        pm.first_call(lambda: {}["x"])  # other errors pass through unchanged
    assert S.SCHEDULE_TIMEOUT_S == 600
    sys.modules.pop("profile_modal", None)


def test_h1_every_first_gpu_call_has_the_schedule_limit_and_timeouts_book_no_gpu_time():
    drv = SRC[SRC.index("def o2_o3_driver"):SRC.index("def _validation_body")]
    assert drv.count("first_call(") >= 3 and "o1c.noop.remote(body)  # warm" not in drv
    body = SRC[SRC.index("def _validation_body"):SRC.index("def _plan()")]
    assert body.count("first_call(") >= 2  # Fixed and the driver's own O1Noop
    cold_src = SRC[SRC.index("def cold("):SRC.index("def _iqr")]
    assert "first_call(Cold().first.remote)" in cold_src
    o3_src = SRC[SRC.index("def o3("):SRC.index("def validate(")]
    assert o3_src.index("first_call(o1c.noop.remote") < o3_src.index("t_o1 = time.time()")  # H2: clock after the first call
    sched = o3_src[o3_src.index("if _schedule_failed(e)"):o3_src.index("raise", o3_src.index("if _schedule_failed(e)"))]
    assert "charge_usd" in sched and "guard.charge(GPU" not in sched  # driver time only
    val = SRC[SRC.index("def validate("):SRC.index("def gap(")]
    assert "_schedule_failed(e)" in val and 'd["fixed_up_s"]' in val
    assert "def _schedule_failed" in SRC and "runner.SCHEDULE_MARKER" in SRC


def test_h2_billing_clocks_start_after_the_first_successful_call():
    drv = SRC[SRC.index("def o2_o3_driver"):SRC.index("def _validation_body")]
    assert drv.index("first_call(o1c.noop.remote, body)") < drv.index("t_o1 = time.time()") < drv.index('out["o1_modal_wall_s"] = time.time() - t_o1')
    assert "self.t_enter = time.time()" in SRC[SRC.index("class Fixed"):SRC.index("def o2_o3_driver")]
    assert '"fixed_up_s": time.time() - first["t_enter"]' in SRC


def test_h3_wall_limit_is_queue_allowance_plus_budget_at_worst_case_rate():
    it = P.Item("validate", "T4", S.PRIMARY_MODEL, pin="us", driver_mult=1.75)
    rate = P.price_per_s("T4", 1.15) + P.driver_price_per_s() * 1.75
    assert runner.item_wall_limit_s(it, 0.3) == pytest.approx(S.SCHEDULE_TIMEOUT_S + 0.3 / rate)
    sw = P.Item("sweep", "T4", S.PRIMARY_MODEL, 1)
    assert runner.item_wall_limit_s(sw, 1.0) == pytest.approx(2 * S.A100_SCHEDULE_TIMEOUT_S + 1.0 / P.price_per_s("T4"))
    assert runner.item_wall_limit_s(P.Item("gap", "CPU", "none"), 0.2) > S.SCHEDULE_TIMEOUT_S


@pytest.mark.usefixtures("b18a_ready")
def test_h3_run_plan_passes_the_wall_limit_and_books_the_budget_when_it_fires(tmp_path):
    seen = {}

    def run(argv, **kw):
        if argv[0] == "modal" and argv[1] == "run":
            seen["timeout"] = kw.get("timeout")
            raise subprocess.TimeoutExpired(argv, kw["timeout"], output=b"queued...", stderr=b"waiting to be scheduled")
        return _Done("td") if argv[0] == "bash" else _Done("[]")

    plan = P.Plan("b18a", [P.b18a_item("T4", 0)], {"T4": 1})  # legacy validate items never run (final review)
    (tmp_path / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps(_meas({"o1_median_ms": 90.0, "o1_iqr_ms": 5.0, "o3": {
        "verdict": "blocks", "blocking_ms": 90.0}})))
    with pytest.raises(subprocess.TimeoutExpired):
        runner.run_plan(plan, 3.0, run=run, log=lambda *_: None, out_dir=tmp_path, ledger=tmp_path / "led.json")
    budget = runner.item_budget(plan.items[0], 3.0, 3.0)
    assert seen["timeout"] == pytest.approx(runner.item_wall_limit_s(plan.items[0], budget), rel=1e-3)
    assert runner.ledger_session_total(plan.name, tmp_path / "led.json") == pytest.approx(budget, abs=1e-3)  # worst case booked
    logs = list((tmp_path / "logs").glob("b18a-validate-T4-*.log"))
    assert len(logs) == 1 and "waiting to be scheduled" in logs[0].read_text() and "TimeoutExpired" in logs[0].read_text()


def test_h4_logs_are_saved_on_success_and_failure_and_never_overwritten(tmp_path):
    plan = P.Plan("p", [P.Item("cold", "T4", S.PRIMARY_MODEL, 1)])
    runner.run_plan(plan, 1.0, run=_fake("0.01"), log=lambda *_: None, out_dir=tmp_path)
    with pytest.raises(RuntimeError):
        runner.run_plan(plan, 1.0, run=_fake("0.01", modal_rc=1, modal_err="boom"), log=lambda *_: None, out_dir=tmp_path)
    logs = sorted((tmp_path / "logs").glob("p-cold-T4-*.log"))
    assert [p.name for p in logs] == ["p-cold-T4-1.log", "p-cold-T4-2.log"]
    assert "CB_COST_USD=0.01" in logs[0].read_text() and "boom" in logs[1].read_text() and "rc=1" in logs[1].read_text()


def test_h5_validate_only_plan_dry_run_and_region_bound_drivers(capsys):
    from modal_profiling import run_plan

    plan = P.validate_only_plan("T4")
    it = plan.items[0]
    assert plan.name == "validate-only-T4" and [i.kind for i in plan.items] == ["validate"] and (it.gpu, it.pin) == ("T4", "us")
    assert it.region_mult == 1.15 and it.driver_mult == 1.75 and 0.1 < plan.cost_usd() < 0.5
    assert run_plan.main(["--validate-only", "T4", "--budget-usd", "0.5", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "plan validate-only-T4" in out and "::validate" in out and "CB_OVERHEAD_REGION=us " in out
    assert "region_exp" in out and "CB_LEDGER=" in out and "data/v2/profiles_measured.json" not in out
    # the driver follows the GPU container's region; the GPU classes stay in the broad region
    assert 'region="us-east")\ndef validation_driver_east' in SRC and 'region="us-west")\ndef validation_driver_west' in SRC
    val = SRC[SRC.index("def validate("):SRC.index("def gap(")]
    assert 'probe.get("region")' in val and "validation_driver_east" in val and "validation_driver_west" in val
    for k in ('"gpu_region"', '"driver_region"', '"gpu_driver_mismatch"', '"regions": d["region"]'):
        assert k in val
    assert "first_call(fx.score.remote, -1)" in val.replace("probe = ", "")  # probe id -1 (addendum 3)


def test_gap_driver_region_override_writes_own_file(monkeypatch, capsys):
    monkeypatch.setattr(S, "GAP_DRIVER_REGION", "us-east")
    assert runner.gap_file() == "gap_probe.json"
    monkeypatch.setattr(S, "GAP_DRIVER_REGION", "us-west")
    assert runner.gap_file() == "gap_probe_us-west.json"


def test_run_plan_gap_driver_region_dry_run(monkeypatch, capsys):
    import os
    from modal_profiling import run_plan
    monkeypatch.setattr(S, "GAP_DRIVER_REGION", "us-east")
    monkeypatch.delenv("CB_GAP_DRIVER_REGION", raising=False)
    assert run_plan.main(["--gap-driver-region", "us-west", "--budget-usd", "0.25", "--dry-run"]) in (0, None)
    out = capsys.readouterr().out
    assert "plan gap-us-west:" in out and "profile_modal.py::gap" in out and "region_exp" in out
    assert os.environ["CB_GAP_DRIVER_REGION"] == "us-west" and S.GAP_DRIVER_REGION == "us-west"
    monkeypatch.delenv("CB_GAP_DRIVER_REGION", raising=False)


def test_run_plan_validate_region_pins_gpu(capsys):
    from modal_profiling import run_plan
    assert run_plan.main(["--validate-only", "T4", "--validate-region", "us-east", "--budget-usd", "0.5", "--dry-run"]) in (0, None)
    assert "CB_OVERHEAD_REGION=us-east" in capsys.readouterr().out


def test_run_plan_declared_blocking_sets_env(monkeypatch, capsys):
    import os
    from modal_profiling import run_plan
    monkeypatch.delenv("CB_DECLARED_BLOCKING_MS", raising=False)
    assert run_plan.main(["--validate-only", "T4", "--validate-region", "us-west", "--declared-blocking-ms", "130",
                          "--budget-usd", "0.5", "--dry-run"]) in (0, None)
    assert os.environ["CB_DECLARED_BLOCKING_MS"] == "130.0"
    assert "CB_OVERHEAD_REGION=us-west" in capsys.readouterr().out
    monkeypatch.delenv("CB_DECLARED_BLOCKING_MS", raising=False)


# ------------------------------------------------------------------ B1.8a plan, resume, replacement (prerequisites Task 3)
SMALL_K = {"T4": 5, "L4": 2, "A10": 2, "L40S": 1, "A100-40GB": 1}
B18A_ROUND = ("T4", "L4", "L40S", "A100-40GB", "A10")  # owner decision (3): A10 last in each round


def _power_json(tmp_path, k):
    p = tmp_path / "power.json"
    p.write_text(json.dumps({"variants": {V.POWER_VARIANT: {"summary": {"m10": {"k": k}}}}}))
    return p


def _b18a_rec(gpu, ci, region="us-west"):
    """Both load phases of one B1.8a container, as the entrypoint writes them, already analysed (paired r = 0)."""
    return [{"protocol": "B1.8a", "load": ld, "ok": None, "container_index": ci, "run_index": ci,
             "duration_s": S.B18A_PHASE_S, "pinned_region": "us-west", "attribution": "exact",
             "container_ids": [f"{gpu}-{ci}"],
             "where": {"fixed": {"container_ids": [f"{gpu}-{ci}"], "regions": [region]}},
             "paired": {"log_ratio": 0.0, "se": 0.02, "excluded": False}} for ld in S.VALIDATION_LOADS]


def _b18a_fake(tmp_path, ran, schedule=(), regions=None):
    """A fake `modal run`: each B1.8a validate child records both load phases of its container, or prints the
    schedule-timeout marker for (gpu, container_index) in `schedule`."""
    def run(argv, env=None, **kw):
        if argv[:2] == ["modal", "run"]:
            gpu, ci = env["CB_GPU"], int(argv[argv.index("--container-index") + 1])
            assert env["CB_OVERHEAD_REGION"] == "us-west"
            ran.append((gpu, ci))
            if (gpu, ci) in schedule:
                return _Done("CB_COST_USD=0.0000\n", 1, runner.SCHEDULE_MARKER)
            runner.merge_measurement(runner.measurement_path(S.PRIMARY_MODEL, tmp_path), S.PRIMARY_MODEL, gpu,
                                     "validation", _b18a_rec(gpu, ci, (regions or {}).get((gpu, ci), "us-west")))
            return _Done("CB_COST_USD=0.10\n")
        return _Done("[]") if argv[0] == "modal" else _Done("td")
    return run


def test_b18a_plan_k_from_json(tmp_path):
    from analysis import validation_power as vp

    k = V.planned_containers()
    assert k == {"T4": 13, "L4": 6, "A10": 5, "L40S": 4, "A100-40GB": 4}
    plan = P.b18a_plan()
    assert plan.planned_k == k and {g: sum(i.gpu == g for i in plan.items) for g in k} == k
    for g in k:
        assert sorted(i.container_index for i in plan.items if i.gpu == g) == list(range(k[g]))
    assert all((i.kind, i.model, i.pin, i.region, i.protocol) == ("validate", S.PRIMARY_MODEL, "us-west", "", "B1.8a")
               for i in plan.items)
    pj = json.loads((ROOT / "data" / "v2" / "validation_power.json").read_text())["variants"]["L10_potvinB"]
    assert plan.cost_usd() == pytest.approx(pj["summary"]["m10"]["total_usd"])  # the plan costs what the power model says
    assert plan.cost_usd() == pytest.approx(sum(n * vp.container_seconds(10) * vp.usd_per_container_s(g) for g, n in k.items()))
    small = P.b18a_plan(str(_power_json(tmp_path, SMALL_K)))
    assert small.planned_k == SMALL_K and len(small.items) == sum(SMALL_K.values())


def test_b18a_plan_order_a10_last():
    plan, k = P.b18a_plan(), V.planned_containers()
    order = [(i.container_index, i.gpu) for i in plan.items]
    assert order == [(j, g) for j in range(max(k.values())) for g in B18A_ROUND if j < k[g]]
    for j in range(max(k.values())):
        rnd = [g for ci, g in order if ci == j]
        assert "A10" not in rnd or rnd[-1] == "A10"
    # controller ruling 2: container_index increases in run order on every GPU, so Task 2's NONEQUIV prefixes (taken in
    # container_index order) are the containers in the order they ran
    for g in k:
        idx = [i.container_index for i in plan.items if i.gpu == g]
        assert idx == sorted(idx) == list(range(k[g]))
    assert sorted(plan.items, key=P.b18a_key) == plan.items
    assert runner.item_command(plan.items[1], 2.0)["argv"][-2:] == ["--container-index", "0"]


@pytest.mark.usefixtures("b18a_ready")
def test_resume_counts_containers(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    plan = P.b18a_plan(str(_power_json(tmp_path, SMALL_K)))
    path = runner.measurement_path(S.PRIMARY_MODEL, tmp_path)
    for ci in range(3):  # T4 containers 0-2 finished before the crash
        runner.merge_measurement(path, S.PRIMARY_MODEL, "T4", "validation", _b18a_rec("T4", ci))
    legacy = [{k: v for k, v in e.items() if k != "protocol"} for e in _b18a_rec("T4", 3)]  # unstamped: not a B1.8a run
    runner.merge_measurement(path, S.PRIMARY_MODEL, "T4", "validation", legacy)
    crashed = [{**_b18a_rec("L4", 0)[0], "where": {"fixed": {"container_ids": ["L4-0-crashed"], "regions": ["us-west"]}}}]
    runner.merge_measurement(path, S.PRIMARY_MODEL, "L4", "validation", crashed)  # one load phase only, its own host
    t4 = [i for i in plan.items if i.gpu == "T4"]
    assert [runner.item_done(i, tmp_path) for i in t4] == [True, True, True, False, False]
    assert not runner.item_done(next(i for i in plan.items if i.gpu == "L4"), tmp_path)  # both loads are needed
    ran = []
    _run_plan(plan, 15.0, _b18a_fake(tmp_path, ran), tmp_path, resume=True)
    assert [ci for g, ci in ran if g == "T4"] == [3, 4]  # resume starts at T4 container 3
    assert len(ran) == len(set(ran)) == len(plan.items) - 3  # nothing ran twice, nothing was skipped
    assert all(runner.item_done(i, tmp_path) for i in plan.items)
    again = []
    _run_plan(plan, 15.0, _b18a_fake(tmp_path, again), tmp_path, resume=True)
    assert again == []


@pytest.mark.usefixtures("b18a_ready")
def test_replace_once(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    plan = P.b18a_plan(str(_power_json(tmp_path, SMALL_K)))
    ran = []
    # T4 container 0 lands outside us-west; A100 container 0 and A10 container 0 never schedule, nor does A10's
    # replacement (index planned k + 0 = 2). A schedule timeout on an A100 no longer aborts a B1.8a plan.
    fake = _b18a_fake(tmp_path, ran, schedule={("A100-40GB", 0), ("A10", 0), ("A10", 2)},
                      regions={("T4", 0): "ap-southeast"})
    _run_plan(plan, 15.0, fake, tmp_path)
    assert ran == [("T4", 0), ("L4", 0), ("L40S", 0), ("A100-40GB", 0), ("A10", 0),
                   ("T4", 1), ("L4", 1), ("A100-40GB", 1), ("A10", 1),  # replacements run after the recording round
                   ("T4", 2), ("A10", 2),  # at the end of their GPU's plan, A10 still last
                   ("T4", 3), ("T4", 4), ("T4", 5)]  # T4's replacement: index 5, after its planned containers
    doc = json.loads(runner.measurement_path(S.PRIMARY_MODEL, tmp_path).read_text())
    a10 = doc["gpus"]["A10"]["validation"]
    assert [(e["container_index"], e["load"], e["reason"]) for e in a10 if e.get("excluded")] == \
        [(ci, ld, "schedule_timeout") for ci in (0, 2) for ld in S.VALIDATION_LOADS]
    # exactly one replacement per excluded planned container; the excluded replacement (A10 2) gets none
    assert [(i.gpu, i.container_index) for i in P.b18a_replacements(doc, SMALL_K)] == \
        [("T4", 5), ("A10", 2), ("A100-40GB", 1)]
    cv = V.condition_verdicts(doc, SMALL_K)
    assert all(cv[f"T4 load={ld}"]["k"] == 5 and cv[f"T4 load={ld}"]["excluded_reasons"] == ["region"]
               for ld in S.VALIDATION_LOADS)
    for ld in S.VALIDATION_LOADS:  # A10: one usable container once its replacement is spent: not testable
        c = cv[f"A10 load={ld}"]
        assert c["k"] == 1 and c["state"] == "NOT_TESTABLE" and c["verdict"] == "not_testable"
        assert c["excluded_reasons"] == ["schedule_timeout", "schedule_timeout"]
    assert V.gpu_verdicts(doc, cv)["A10"] is None
    # two exclusions on one GPU: indices planned k + 0, + 1, in the order the exclusions were recorded
    two = {"gpus": {"T4": {"validation": _b18a_rec("T4", 3, "eu-west") + _b18a_rec("T4", 1, "eu-west")}}}
    assert [i.container_index for i in P.b18a_replacements(two, SMALL_K)] == [5, 6]


@pytest.mark.usefixtures("b18a_ready")
def test_b18a_topup_items_follow_the_replacement_and_region_rules(tmp_path, monkeypatch):
    """plan.b18a_topup_plan: us-west items whose container_index continues from the GPU's last index (so the
    NONEQUIV prefixes stay in run order), seeded by (GPU, load, container_index); a top-up container outside us-west
    is excluded (reason "region") and replaced once, after the GPU's top-up items; an excluded replacement is not
    replaced again. The runner runs them as it runs the planned items."""
    import numpy as np

    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    pk = {"T4": 4, "L4": 4}
    z = np.array([-1.5, -0.5, 0.5, 1.5]) / np.std([-1.5, -0.5, 0.5, 1.5], ddof=1)

    def rec(gpu, ci, x, region="us-west"):
        return [{**r, "paired": {"log_ratio": float(x), "se": 0.02, "excluded": False}}
                for r in _b18a_rec(gpu, ci, region)]

    path = runner.measurement_path(S.PRIMARY_MODEL, tmp_path)
    for ci in range(4):
        runner.merge_measurement(path, S.PRIMARY_MODEL, "T4", "validation", rec("T4", ci, 0.075 * z[ci]))
    # L4: container 1 outside us-west, replaced (index 4) under the planned stage's rule
    for ci, x in enumerate((0.05 + 0.035 * z).tolist() + [0.05]):
        runner.merge_measurement(path, S.PRIMARY_MODEL, "L4", "validation",
                                 rec("L4", ci, x, "eu-west" if ci == 1 else "us-west"))
    doc = json.loads(path.read_text())
    top = V.topup_plan(doc, str(_power_json(tmp_path, pk)), None, 0.0)
    assert top["runs"] and top["extra_k"]["T4"] == 8 and top["gpus"]["L4"]["start_index"] == 5
    doc[V.TOPUP_KEY] = top
    path.write_text(json.dumps(doc))
    plan = P.b18a_topup_plan(top)
    assert plan.planned_k == pk and plan.name == "b18a-topup"
    l4 = [i.container_index for i in plan.items if i.gpu == "L4"]
    assert [i.container_index for i in plan.items if i.gpu == "T4"] == list(range(4, 12))
    assert l4 == list(range(5, 5 + top["extra_k"]["L4"]))
    assert all((i.kind, i.pin, i.protocol) == ("validate", "us-west", "B1.8a") for i in plan.items)
    assert sorted(plan.items, key=P.b18a_key) == plan.items
    it = plan.items[0]
    assert runner.item_command(it, 2.0)["argv"][-2:] == ["--container-index", str(it.container_index)]
    assert V.next_run([], gpu=it.gpu, container_index=it.container_index) == \
        (it.container_index, {ld: V.b18a_seeds(it.gpu, ld, it.container_index) for ld in S.VALIDATION_LOADS})
    ran = []
    fake = _b18a_fake(tmp_path, ran, regions={("T4", 4): "ap-southeast", ("T4", 12): "eu-west"})
    _run_plan(plan, 15.0, fake, tmp_path)
    t4 = [ci for g, ci in ran if g == "T4"]
    assert t4 == list(range(4, 13))  # the replacement, index 12, after T4's top-up items; 12 is not replaced again
    assert [ci for g, ci in ran if g == "L4"] == l4
    out = json.loads(path.read_text())
    assert [i.container_index for i in P.b18a_topup_replacements(out)] == [12]
    cont = V.b18a_containers(out, "T4")
    assert cont[4]["reason"] == cont[12]["reason"] == "region"
    cv = V.condition_verdicts(out, pk)
    assert cv["T4 load=0.5"]["k"] == 11 and cv["T4 load=0.5"]["excluded_reasons"] == ["region", "region"]
    assert cv["T4 load=0.5"]["state"] in ("PASS", "FAIL") and cv["T4 load=0.5"]["topped_up"]


def test_billed_seconds_match_power_model():
    from analysis import validation_power as vp

    assert S.B18A_PHASE_S == 660 == vp.WARMUP_S + 600 and S.VALIDATION_S == 120  # 120 s stays, for legacy records
    # the entrypoint's booking, fixed_up_s + BOOT_S + BOOT_S + 20, with fixed_up_s for two 660 s phases plus calibration
    # and Fixed's idle time through the driver's boot, O1Noop's boot and the O1 calls (fix round 1, I3)
    fixed_up = S.CAL_BILLED_S + P.BOOT_S / 2 + P.BOOT_S + 20 + 2 * (S.B18A_PHASE_S + S.B18A_DRAIN_S)
    assert P.b18a_fixed_up_s() == fixed_up and P.b18a_billed_s() == fixed_up + P.BOOT_S + P.BOOT_S + 20 == 1700
    assert P.b18a_billed_s() == vp.container_seconds(10)
    assert "d[\"fixed_up_s\"] + plan.BOOT_S + plan.BOOT_S + 20" in SRC  # the formula the entrypoint books
    it = P.b18a_plan().items[0]
    assert it.seconds() == it.driver_seconds() == P.b18a_billed_s()
    assert it.cost_usd() == pytest.approx(P.b18a_billed_s() * vp.usd_per_container_s(it.gpu))
    legacy = P.Item("validate", "T4", S.PRIMARY_MODEL, pin="us-west")
    assert legacy.seconds() == legacy.driver_seconds() == P.VALIDATE_BILLED_S


def test_b18a_timeouts_cover_body():
    # the driver body: the Fixed warm call (calibration and boot again if it had scaled down), O1Noop's first call
    # (queue and boot, under the schedule limit), 200 O1 calls, then two phases and their drains
    body = (S.CAL_BILLED_S + P.BOOT_S + S.SCHEDULE_TIMEOUT_S + S.B18A_O1_S
            + len(S.VALIDATION_LOADS) * (S.B18A_PHASE_S + S.B18A_DRAIN_S))
    assert S.B18A_BOOT_S == P.BOOT_S and S.B18A_DRIVER_TIMEOUT_S >= body >= 2 * S.B18A_PHASE_S + S.CAL_BILLED_S + P.BOOT_S
    drivers = {n: d for n, d in _modal_decorator_calls(SRC) if n.startswith("validation_driver")}
    assert sorted(drivers) == ["validation_driver", "validation_driver_east", "validation_driver_west"]
    for d in drivers.values():
        assert ast.unparse(next(k.value for k in d.keywords if k.arg == "timeout")) == "specs.B18A_DRIVER_TIMEOUT_S"
    # below the runner's wall limit: the child is the probe (schedule limit) + the driver's start + its timeout
    child = S.SCHEDULE_TIMEOUT_S + S.B18A_DRIVER_START_S + S.B18A_DRIVER_TIMEOUT_S
    for it in P.b18a_plan().items:
        assert child < runner.item_wall_limit_s(it, runner.item_budget(it, S.SESSION_CAP_USD))
        lo = runner.b18a_min_budget_usd(it)
        assert it.cost_usd() < lo and child <= runner.item_wall_limit_s(it, lo) + 1e-6


@pytest.mark.usefixtures("b18a_ready")
def test_b18a_item_ends_the_session_when_the_budget_cannot_cover_its_timeout(tmp_path, monkeypatch):
    """Launch plan Task 1: the item is not launched, and the session ends there with no skip record (run order)."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    it = P.b18a_plan(str(_power_json(tmp_path, {"T4": 1}))).items[0]
    ran = []
    _run_plan(P.Plan("b18a", [it], planned_k={"T4": 1}), (it.cost_usd() + runner.b18a_min_budget_usd(it)) / 2,
              _b18a_fake(tmp_path, ran), tmp_path)
    assert ran == [] and not (tmp_path / "skipped_steps.json").exists()


@pytest.mark.usefixtures("b18a_ready")
def test_b18a_analysis_runs_after_the_child_not_inside_the_app(tmp_path, monkeypatch):
    """The entrypoint stores a B1.8a run unanalysed (so the Fixed container is not kept idle and billed while the
    paired test runs locally); the runner analyses it after the child has exited, before the verdicts."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    calls = []
    monkeypatch.setattr(V, "apply_b18", lambda e, other=None: calls.append((e["container_index"], e["load"],
                                                                          other and other["load"])) or
                        e.update(paired={"log_ratio": 0.0, "se": 0.02, "excluded": False}) or e)

    def run(argv, env=None, **kw):
        if argv[:2] == ["modal", "run"]:
            recs = [{k: v for k, v in e.items() if k != "paired"} for e in _b18a_rec("T4", 0)]
            runner.merge_measurement(runner.measurement_path(S.PRIMARY_MODEL, tmp_path), S.PRIMARY_MODEL, "T4",
                                     "validation", recs)
            return _Done("CB_COST_USD=0.10\n")
        return _Done("[]") if argv[0] == "modal" else _Done("td")

    it = P.b18a_plan(str(_power_json(tmp_path, {"T4": 1}))).items[0]
    _run_plan(P.Plan("b18a", [it], planned_k={"T4": 1}), 15.0, run, tmp_path)
    doc = json.loads(runner.measurement_path(S.PRIMARY_MODEL, tmp_path).read_text())
    assert calls == [(0, 0.5, 0.8), (0, 0.8, 0.5)] and all(e["paired"]["log_ratio"] == 0.0 for e in doc["gpus"]["T4"]["validation"])
    pending = [{k: v for k, v in e.items() if k != "paired"} for e in _b18a_rec("T4", 0)]
    assert V.b18a_containers({"gpus": {"T4": {"validation": pending}}}, "T4")[0]["status"] == "pending"
    assert P.b18a_replacements({"gpus": {"T4": {"validation": pending}}}, {"T4": 1}) == []  # not replaced while pending
    val = SRC[SRC.index("def validate("):SRC.index("def gap(")]
    assert "if container_index < 0" in val  # apply_b18 in the entrypoint: legacy runs only


# ------------------------------------------------------------------ Task 3 fix round 1 (I1 split sessions, I2 evidence)
@pytest.mark.usefixtures("b18a_ready")
def test_split_sessions_keep_container_order(tmp_path, monkeypatch):
    """The registered plan run as its $15 sessions in sequence, with exclusions in the first session: every GPU's
    replacement waits until all its planned containers have run, so container_index increases in run order."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    plan = P.b18a_plan()
    sessions = plan.split(S.SESSION_CAP_USD)
    assert len(sessions) >= 3 and all(s.planned_k == plan.planned_k for s in sessions)
    first = {(i.gpu, i.container_index) for i in sessions[0].items}
    excl = {("T4", 0), ("A100-40GB", 0), ("A10", 1)}
    assert excl <= first  # excluded in session 1, while later planned containers of those GPUs sit in later sessions
    ran = []
    fake = _b18a_fake(tmp_path, ran, regions={g: "eu-west" for g in excl})
    for s in sessions:
        _run_plan(s, S.SESSION_CAP_USD, fake, tmp_path)
    k = plan.planned_k
    for g in k:
        idx = [ci for gg, ci in ran if gg == g]
        assert idx == sorted(idx) and len(idx) == len(set(idx)), (g, idx)
        assert idx == list(range(k[g] + sum(gg == g for gg, _ in excl)))  # planned, then its one replacement
    assert all(runner.item_done(P.b18a_item(g, k[g]), tmp_path) for g, _ in excl)


@pytest.mark.usefixtures("b18a_ready")
def test_b18a_failure_without_evidence_stops_and_records_nothing(tmp_path, monkeypatch):
    """Fix round 1, I2 (a): no probe, region or GPU evidence (a token, network, image or code failure): no record,
    the plan stops, and the item stays not done so a resume retries it."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    path = runner.measurement_path(S.PRIMARY_MODEL, tmp_path)
    runner.merge_measurement(path, S.PRIMARY_MODEL, "L4", "validation", _b18a_rec("L4", 0))
    before = path.read_bytes()
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 2})))
    calls = []

    def run(argv, env=None, **kw):
        calls.append(argv)
        if argv[:2] == ["modal", "run"]:
            return _Done("", 1, "Token missing. Could not authenticate client.")
        return _Done("[]") if argv[0] == "modal" else _Done("td")

    with pytest.raises(RuntimeError, match="no probe, region or GPU evidence"):
        _run_plan(plan, 15.0, run, tmp_path)
    assert path.read_bytes() == before and not runner.item_done(plan.items[0], tmp_path)
    assert sum(c[:2] == ["modal", "run"] for c in calls) == 1  # stopped at the first: the second container never ran
    assert any(c[0] == "bash" for c in calls)  # teardown still ran


@pytest.mark.usefixtures("b18a_ready")
@pytest.mark.parametrize("out, reason", [
    (S.B18A_PROBE_MARKER + '{"region": "us-west", "container_id": "ta-1"}\nRuntimeError: driver crashed\n', "did_not_start"),
    (S.B18A_PROBE_MARKER + '{"region": "us-west", "container_id": "ta-1"}\n' + S.B18A_PHASE_MARKER + "0.5\n"
     "RuntimeError: driver lost\n", "incomplete_trace"),
])
def test_b18a_failure_is_classified_by_its_evidence(tmp_path, monkeypatch, out, reason):
    """Fix round 1, I2 (b) and (c): region or GPU evidence without phase data is did_not_start; partial phase data is
    incomplete_trace. Either is an excluded container, replaced once."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 1})))
    ran, ok = [], _b18a_fake(tmp_path, [])

    def run(argv, env=None, **kw):
        if argv[:2] == ["modal", "run"]:
            ci = int(argv[argv.index("--container-index") + 1])
            ran.append(ci)
            if ci == 0:
                return _Done(out, 1)
        return ok(argv, env=env, **kw)

    _run_plan(plan, 15.0, run, tmp_path)
    doc = json.loads(runner.measurement_path(S.PRIMARY_MODEL, tmp_path).read_text())
    stub = [e for e in doc["gpus"]["T4"]["validation"] if e["container_index"] == 0]
    assert [(e["load"], e["excluded"], e["reason"]) for e in stub] == [(ld, True, reason) for ld in S.VALIDATION_LOADS]
    assert ran == [0, 1]  # replaced once
    val = SRC[SRC.index("def validate("):SRC.index("def gap(")]
    body = SRC[SRC.index("def _validation_body"):SRC.index("def _plan()")]
    assert "specs.B18A_PROBE_MARKER" in val and "specs.B18A_PHASE_MARKER" in val and "specs.B18A_PHASE_MARKER" in body


# ------------------------------------------------------------------ final review fix wave: runner spending safety
def _pending_rec(gpu, ci):
    """Both load phases of one B1.8a container as the entrypoint stores them: unanalysed (no paired result)."""
    return [{k: v for k, v in e.items() if k != "paired"} for e in _b18a_rec(gpu, ci)]


@pytest.mark.usefixtures("b18a_ready")
def test_b18a_rerun_without_resume_launches_nothing(tmp_path, monkeypatch):
    """Final review item 1: a B1.8a plan always skips its finished containers, whatever `resume` says, so a rerun never
    buys a finished container again (on a new host it would leave two complete records of one container_index)."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 3, "L4": 3})))
    ran = []
    _run_plan(plan, 15.0, _b18a_fake(tmp_path, ran), tmp_path)
    assert len(ran) == 6
    again = []
    _run_plan(plan, 15.0, _b18a_fake(tmp_path, again), tmp_path, resume=False)
    assert again == []
    V.condition_verdicts(json.loads(runner.measurement_path(S.PRIMARY_MODEL, tmp_path).read_text()))  # no raise


@pytest.mark.usefixtures("b18a_ready")
@pytest.mark.parametrize("resume", [True, False])
def test_b18a_stop_record_blocks_later_sessions(tmp_path, monkeypatch, resume):
    """Final review item 2 (ruling): run_plan refuses B1.8a items once the measured file holds a stop record."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 4, "L4": 4})))
    path = runner.measurement_path(S.PRIMARY_MODEL, tmp_path)
    for ci in range(2):
        runner.merge_measurement(path, S.PRIMARY_MODEL, "T4", "validation", _b18a_rec("T4", ci))
    runner.record_b18a_stop(path, {"reason": "analysis_errors", "containers": [["T4", 0], ["L4", 0]]})
    calls = []
    with pytest.raises(RuntimeError, match="stop"):
        _run_plan(plan, 15.0, _fake(calls=calls), tmp_path, resume=resume)
    assert not any(c[:2] == ["modal", "run"] for c in calls)


def test_b18a_stop_freezes_the_verdicts_at_the_stop(tmp_path):
    """Final review item 2 (ruling): the stop record stores each GPU's last container_index at the stop, and a stopped
    doc is judged only on the containers up to it: a container recorded later never counts."""
    import numpy as np

    pk = {"T4": 4, "L4": 4}
    z = np.array([-1.5, -0.5, 0.5, 1.5]) / np.std([-1.5, -0.5, 0.5, 1.5], ddof=1)
    path = runner.measurement_path(S.PRIMARY_MODEL, tmp_path)

    def rec(gpu, ci):
        return [{**r, "paired": {"log_ratio": float(0.01 * z[ci]), "se": 0.02, "excluded": False}}
                for r in _b18a_rec(gpu, ci)]

    for ci in range(3):
        runner.merge_measurement(path, S.PRIMARY_MODEL, "T4", "validation", rec("T4", ci))
    runner.merge_measurement(path, S.PRIMARY_MODEL, "L4", "validation", rec("L4", 0))
    runner.record_b18a_stop(path, {"reason": "nonequiv_abort", "gpus": ["A10", "L40S"]})
    stop = json.loads(path.read_text())[V.STOP_KEY]
    assert stop["last_index"] == {"T4": 2, "L4": 0} and stop["reason"] == "nonequiv_abort"
    runner.merge_measurement(path, S.PRIMARY_MODEL, "T4", "validation", rec("T4", 3))  # after the stop
    doc = json.loads(path.read_text())
    unstopped = {k: v for k, v in doc.items() if k != V.STOP_KEY}
    assert V.condition_verdicts(unstopped, pk)["T4 load=0.5"]["state"] == "PASS"  # k = 4 would pass
    cv = V.condition_verdicts(doc, pk)
    for ld in S.VALIDATION_LOADS:
        assert cv[f"T4 load={ld}"]["k"] == 3 and cv[f"T4 load={ld}"]["state"] == "FAIL"
        assert cv[f"T4 load={ld}"]["state_reason"] == "stopped_short"
    assert V.gpu_verdicts(doc, cv)["T4"] is False


@pytest.mark.usefixtures("b18a_ready")
def test_b18a_model_record_mismatch_is_a_plan_stop(tmp_path, monkeypatch):
    """Final review item 3 (ruling): a model-record mismatch is a plan stop, never an excluded container, even when
    phase markers were printed before it."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 2})))
    calls = []
    out = (S.B18A_PROBE_MARKER + '{"region": "us-west", "container_id": "ta-1"}\n' + S.B18A_PHASE_MARKER + "0.5\n"
           + S.B18A_PHASE_MARKER + "0.8\n" + S.B18A_MODEL_MARKER + "1\nValueError: container measured x\n")

    def run(argv, env=None, **kw):
        calls.append(argv)
        if argv[:2] == ["modal", "run"]:
            return _Done("CB_COST_USD=0.50\n" + out, 1)
        return _Done("[]") if argv[0] == "modal" else _Done("td")

    with pytest.raises(RuntimeError, match="model"):
        _run_plan(plan, 15.0, run, tmp_path)
    assert sum(c[:2] == ["modal", "run"] for c in calls) == 1
    assert not runner.measurement_path(S.PRIMARY_MODEL, tmp_path).exists()  # nothing recorded, nothing excluded


def test_b18a_entrypoint_checks_the_model_before_any_phase_marker():
    val = SRC[SRC.index("def validate("):SRC.index("def gap(")]
    first_check = val.index("model_ok(probe)")
    assert first_check < val.index("specs.B18A_PROBE_MARKER") and first_check < val.index("driver.remote(spec)")
    assert "specs.B18A_MODEL_MARKER" in val


@pytest.mark.usefixtures("b18a_ready")
def test_b18a_two_runtime_failures_stop_the_plan(tmp_path, monkeypatch):
    """Final review item 3 (ruling): the second runtime-failure exclusion (did_not_start / incomplete_trace) in one
    session stops the plan, recorded as a stop with the same freezing as the other stops."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 3, "L4": 3})))
    ran, ok = [], _b18a_fake(tmp_path, [])
    fail = {("T4", 0): S.B18A_PROBE_MARKER + '{"region": "us-west"}\n',
            ("A10", 0): "",  # not in the plan
            ("L4", 1): S.B18A_PROBE_MARKER + '{"region": "us-west"}\n' + S.B18A_PHASE_MARKER + "0.5\n"}

    def run(argv, env=None, **kw):
        if argv[:2] == ["modal", "run"]:
            key = (env["CB_GPU"], int(argv[argv.index("--container-index") + 1]))
            ran.append(key)
            if key in fail:
                return _Done("CB_COST_USD=0.20\n" + fail[key], 1)
        return ok(argv, env=env, **kw)

    with pytest.raises(runner.A.AbortRule, match="runtime"):
        _run_plan(plan, 15.0, run, tmp_path)
    assert ran == [("T4", 0), ("L4", 0), ("T4", 1), ("L4", 1)]
    doc = json.loads(runner.measurement_path(S.PRIMARY_MODEL, tmp_path).read_text())
    stop = doc[V.STOP_KEY]
    assert stop["reason"] == "runtime_failures" and stop["containers"] == [["T4", 0], ["L4", 1]]
    assert stop["last_index"] == {"T4": 1, "L4": 1}
    with pytest.raises(RuntimeError, match="stop"):  # and no later session runs
        _run_plan(plan, 15.0, run, tmp_path, resume=True)
    assert len(ran) == 4


@pytest.mark.usefixtures("b18a_ready")
def test_b18a_record_stored_before_a_failure_is_analysed_and_replaced(tmp_path, monkeypatch):
    """Final review minor: a child that stored its records and then exited non-zero still goes through post_checks:
    its records are analysed, and an excluded container is replaced even when it was the last item."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    monkeypatch.setattr(V, "apply_b18", lambda e, other=None: e.update(
        paired={"excluded": True, "reason": "fifo", "detail": "x"} if e["container_index"] == 0
        else {"log_ratio": 0.0, "se": 0.02, "excluded": False}) or e)
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 1})))
    ran = []

    def run(argv, env=None, **kw):
        if argv[:2] == ["modal", "run"]:
            ci = int(argv[argv.index("--container-index") + 1])
            ran.append(ci)
            runner.merge_measurement(runner.measurement_path(S.PRIMARY_MODEL, tmp_path), S.PRIMARY_MODEL, "T4",
                                     "validation", _pending_rec("T4", ci))
            return _Done("CB_COST_USD=0.10\n", 1 if ci == 0 else 0)
        return _Done("[]") if argv[0] == "modal" else _Done("td")

    _run_plan(plan, 15.0, run, tmp_path)
    assert ran == [0, 1]
    doc = json.loads(runner.measurement_path(S.PRIMARY_MODEL, tmp_path).read_text())
    assert all("paired" in e for e in doc["gpus"]["T4"]["validation"])


# ------------------------------------------------------------------ final review fix wave: legacy refusal, wall margin
@pytest.mark.usefixtures("b18a_ready")
def test_legacy_validate_items_are_refused_once_b18a_is_ready(tmp_path):
    """Final review (ruling): once B18A_READY is True, run_plan refuses legacy (non-B1.8a) validate items, before any
    spend; B1.8a items and other kinds still run."""
    calls = []
    plan = P.Plan("v", [P.Item("o3", "T4", S.PRIMARY_MODEL), P.Item("validate", "T4", S.PRIMARY_MODEL, pin="us-west")])
    with pytest.raises(RuntimeError, match="legacy"):
        _run_plan(plan, 6.0, _fake(calls=calls), tmp_path)
    assert calls == [] and not (tmp_path / "spend_ledger.json").exists()


def test_b18a_min_budget_keeps_a_wall_margin():
    """Final review (ruling): the smallest B1.8a item budget leaves a fixed 120 s margin past the probe, the driver's
    start and its timeout; billed-cost estimates do not change."""
    assert S.B18A_WALL_MARGIN_S == 120
    child = S.SCHEDULE_TIMEOUT_S + S.B18A_DRIVER_START_S + S.B18A_DRIVER_TIMEOUT_S
    for it in P.b18a_plan().items:
        lo = runner.b18a_min_budget_usd(it)
        assert lo == pytest.approx((S.B18A_DRIVER_START_S + S.B18A_DRIVER_TIMEOUT_S + 120) * runner._wall_rate(it))
        assert runner.item_wall_limit_s(it, lo) == pytest.approx(child + 120)
        assert runner.item_wall_limit_s(it, runner.item_budget(it, S.SESSION_CAP_USD)) > child + 120
        assert it.cost_usd() == pytest.approx(P.b18a_billed_s() * (P.price_per_s(it.gpu, it.region_mult)
                                                                     + P.driver_price_per_s() * it.region_mult))


# ------------------------------------------------------------------ B1.8a launch command (run_plan --b18a)
def _costing(inner, cost):
    """Wrap a fake run: every `modal run` child reports `cost` instead of the inner fake's cost line."""
    def run(argv, env=None, **kw):
        r = inner(argv, env=env, **kw)
        if argv[:2] == ["modal", "run"]:
            r.stdout = f"CB_COST_USD={cost}\n"
        return r
    return run


@pytest.mark.usefixtures("b18a_ready")
@pytest.mark.parametrize("budget", [15.0, 1.0])  # 1.0: the session could not afford it either; the cap check comes first
def test_b18a_budget_stop(tmp_path, monkeypatch, budget):
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    ledger = tmp_path / "spend_ledger.json"
    runner.ledger_add("b18a", 59.0, ledger)
    plan = P.b18a_plan(str(_power_json(tmp_path, {"A100-40GB": 2})))
    it = plan.items[0]
    assert it.cost_usd() > 1.0 and budget < runner.b18a_min_budget_usd(it) or budget == 15.0
    ran = []
    with pytest.raises(P.BudgetExceeded, match="cap"):
        _run_plan(plan, budget, _b18a_fake(tmp_path, ran), tmp_path)
    assert ran == []
    stop = json.loads(runner.measurement_path(S.PRIMARY_MODEL, tmp_path).read_text())[V.STOP_KEY]
    assert stop["reason"] == "budget" and (stop["gpu"], stop["container_index"]) == ("A100-40GB", 0)
    assert stop["spent_usd"] == pytest.approx(59.0) and stop["item_usd"] == pytest.approx(it.cost_usd())
    assert stop["cap_usd"] == S.B18A_BUDGET_USD
    assert not (tmp_path / "skipped_steps.json").exists()
    with pytest.raises(RuntimeError, match="stop"):  # the budget stop is final like the others
        _run_plan(plan, 15.0, _b18a_fake(tmp_path, ran), tmp_path)
    assert ran == []


@pytest.mark.usefixtures("b18a_ready")
def test_b18a_budget_counts_session_spend(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    ledger = tmp_path / "spend_ledger.json"
    runner.ledger_add("b18a", 50.0, ledger)
    runner.ledger_add("b18a-s1", 5.0, ledger)  # another session name: not B1.8a spend
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 1, "A100-40GB": 1})))
    assert [(i.gpu, i.container_index) for i in plan.items] == [("T4", 0), ("A100-40GB", 0)]
    assert runner.b18a_spent_usd(ledger) == pytest.approx(50.0)
    assert runner.b18a_spent_usd(ledger, 9.5) == pytest.approx(59.5)
    a100 = plan.items[1]
    assert runner.b18a_budget_ok(a100, 60.0 - a100.cost_usd()) and not runner.b18a_budget_ok(a100, 59.5)
    ran = []
    with pytest.raises(P.BudgetExceeded):
        _run_plan(plan, 15.0, _costing(_b18a_fake(tmp_path, ran), "9.50"), tmp_path)
    assert ran == [("T4", 0)]
    stop = json.loads(runner.measurement_path(S.PRIMARY_MODEL, tmp_path).read_text())[V.STOP_KEY]
    assert stop["reason"] == "budget" and stop["gpu"] == "A100-40GB"
    assert stop["spent_usd"] == pytest.approx(59.5) and stop["last_index"] == {"T4": 0}


@pytest.mark.usefixtures("b18a_ready")
def test_b18a_session_shortfall_ends_session_in_order(tmp_path, monkeypatch):
    """A session that cannot cover item n's minimum budget ends there: item n is not skipped (no skip record) and no
    later, cheaper item runs; the next session starts at item n."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 2, "L40S": 1})))
    assert [(i.gpu, i.container_index) for i in plan.items] == [("T4", 0), ("L40S", 0), ("T4", 1)]
    lo_t4, lo_l40s = runner.b18a_min_budget_usd(plan.items[2]), runner.b18a_min_budget_usd(plan.items[1])
    assert lo_t4 < 15.0 - 13.0 < lo_l40s  # after $13 the session still fits T4 1, but not L40S 0
    ran = []
    _run_plan(plan, 15.0, _costing(_b18a_fake(tmp_path, ran), "13.00"), tmp_path)
    assert ran == [("T4", 0)]
    assert not (tmp_path / "skipped_steps.json").exists()
    again = []
    _run_plan(plan, 15.0, _b18a_fake(tmp_path, again), tmp_path)
    assert again == [("L40S", 0), ("T4", 1)]


@pytest.mark.usefixtures("b18a_ready")
@pytest.mark.parametrize("case", ["analysis_errors", "nonequiv_abort"])
def test_b18a_start_runs_stop_checks(tmp_path, monkeypatch, case):
    """A crash between storing records and post_checks: the next session runs the stop checks before it buys anything."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    path = runner.measurement_path(S.PRIMARY_MODEL, tmp_path)
    if case == "analysis_errors":
        for ci in range(2):
            recs = [{**e, "b18_error": "ValueError('x')"} for e in _pending_rec("T4", ci)]
            runner.merge_measurement(path, S.PRIMARY_MODEL, "T4", "validation", recs)
    else:
        for gpu in ("L40S", "A10"):
            for ci, x in enumerate((0.30, 0.31, 0.32)):
                recs = [{**r, "paired": {"log_ratio": x, "se": 0.02, "excluded": False}} for r in _b18a_rec(gpu, ci)]
                runner.merge_measurement(path, S.PRIMARY_MODEL, gpu, "validation", recs)
    assert V.STOP_KEY not in json.loads(path.read_text())
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 4, "L40S": 4, "A10": 4})))
    calls = []
    with pytest.raises(A.AbortRule):
        _run_plan(plan, 15.0, _fake(calls=calls), tmp_path)
    assert not any(c[:2] == ["modal", "run"] for c in calls)
    assert json.loads(path.read_text())[V.STOP_KEY]["reason"] == case


def test_item_done_requires_660s(tmp_path):
    path = runner.measurement_path(S.PRIMARY_MODEL, tmp_path)
    short = [{**e, "duration_s": 120} for e in _b18a_rec("T4", 0)]
    runner.merge_measurement(path, S.PRIMARY_MODEL, "T4", "validation", short)
    assert not runner.item_done(P.b18a_item("T4", 0), tmp_path)
    runner.merge_measurement(path, S.PRIMARY_MODEL, "T4", "validation", _b18a_rec("T4", 1))
    assert runner.item_done(P.b18a_item("T4", 1), tmp_path)


@pytest.mark.usefixtures("b18a_ready")
def test_topup_decision_persisted_once(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    ledger = tmp_path / "spend_ledger.json"
    runner.ledger_add("b18a", 5.0, ledger)
    runner.ledger_add("b18a-topup", 0.5, ledger)
    plan = P.b18a_plan()  # the registered design: the top-up decision reads the registered planned k
    ran = []
    _run_plan(plan, 15.0, _b18a_fake(tmp_path, ran), tmp_path)
    assert len(ran) == len(plan.items)
    path = runner.measurement_path(S.PRIMARY_MODEL, tmp_path)
    top = json.loads(path.read_text())[V.TOPUP_KEY]
    assert top["decided"] and top["spent_usd"] == pytest.approx(5.5 + 0.10 * len(plan.items))
    runner.ledger_add("b18a", 1.0, ledger)  # a later session would see other spend: it must not re-decide
    again = []
    _run_plan(plan, 15.0, _b18a_fake(tmp_path, again), tmp_path)
    assert again == [] and json.loads(path.read_text())[V.TOPUP_KEY] == top
    runner.record_b18a_topup(path, {**top, "spent_usd": 99.0})  # the stored decision stands
    assert json.loads(path.read_text())[V.TOPUP_KEY] == top


def _cli_dirs(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "MEASURED_DIR", tmp_path)
    monkeypatch.setattr(runner, "LEDGER_PATH", tmp_path / "spend_ledger.json")


def test_topup_requires_stored_runs_decision(tmp_path, monkeypatch, capsys):
    from modal_profiling import run_plan

    _cli_dirs(monkeypatch, tmp_path)
    got = []
    monkeypatch.setattr(runner, "run_plan", lambda plan, *a, **kw: got.append((plan, kw)) or 0.0)
    argv = ["--b18a", "--topup", "--budget-usd", "15"]
    with pytest.raises(SystemExit, match="no stored top-up decision"):
        run_plan.main(argv)
    path = runner.measurement_path(S.PRIMARY_MODEL, tmp_path)
    runner.merge_measurement(path, S.PRIMARY_MODEL, "T4", "validation", _b18a_rec("T4", 0))
    with pytest.raises(SystemExit, match="no stored top-up decision"):
        run_plan.main(argv)
    stored = {"decided": True, "runs": False, "reason": None, "cost_usd": 0.0, "planned_k": {"T4": 13},
              "gpus": {"T4": {"status": "refused", "start_index": 13, "extra_k": 2}}}
    runner.record_b18a_topup(path, stored)
    with pytest.raises(SystemExit, match="does not run"):
        run_plan.main(argv)
    doc = json.loads(path.read_text())
    doc[V.TOPUP_KEY] = {**stored, "runs": True, "cost_usd": 1.52, "gpus": {"T4": {**stored["gpus"]["T4"], "status": "topup"}}}
    path.write_text(json.dumps(doc))
    assert got == []
    assert run_plan.main(argv) == 0
    plan, kw = got[0]
    assert plan.name == "b18a-topup" and plan.items == P.b18a_topup_plan(doc[V.TOPUP_KEY]).items
    assert [i.container_index for i in plan.items] == [13, 14]
    assert kw["out_dir"] == tmp_path and kw["ledger"] == tmp_path / "spend_ledger.json"
    assert "$1.52" in capsys.readouterr().out


def test_b18a_cli_dry_run(tmp_path, monkeypatch, capsys):
    from modal_profiling import run_plan

    _cli_dirs(monkeypatch, tmp_path)
    monkeypatch.setattr(runner, "run_plan", lambda *a, **kw: pytest.fail("the dry run must run nothing"))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("the dry run must call nothing"))
    runner.ledger_add("b18a", 4.0, runner.LEDGER_PATH)
    path = runner.measurement_path(S.PRIMARY_MODEL, tmp_path)
    runner.merge_measurement(path, S.PRIMARY_MODEL, "T4", "validation", _b18a_rec("T4", 0))
    assert run_plan.main(["--b18a", "--budget-usd", "15", "--dry-run"]) == 0
    out = capsys.readouterr().out
    plan = P.b18a_plan()
    left = plan.cost_usd() - plan.items[0].cost_usd()
    assert f"${left:.2f}" in out and f"{len(plan.items) - 1} items" in out
    assert "$4.00" in out and f"${S.B18A_BUDGET_USD - 4.0:.2f}" in out
    with pytest.raises(SystemExit):  # no other mode flag alongside --b18a
        run_plan.main(["--b18a", "--pilot", "--budget-usd", "15", "--dry-run"])
    with pytest.raises(SystemExit):
        run_plan.main(["--topup", "--budget-usd", "15", "--dry-run"])


# ------------------------------------------------------------------ Task 1 review minors + session lock (L-3)
def test_b18a_cli_dry_run_reports_a_stored_stop(tmp_path, monkeypatch, capsys):
    from modal_profiling import run_plan

    _cli_dirs(monkeypatch, tmp_path)
    monkeypatch.setattr(runner, "run_plan", lambda *a, **kw: pytest.fail("a stopped B1.8a must run nothing"))
    path = runner.measurement_path(S.PRIMARY_MODEL, tmp_path)
    runner.merge_measurement(path, S.PRIMARY_MODEL, "T4", "validation", _b18a_rec("T4", 0))
    runner.record_b18a_stop(path, {"reason": "budget", "gpu": "L4", "container_index": 0})
    assert run_plan.main(["--b18a", "--budget-usd", "15", "--dry-run"]) != 0
    out = capsys.readouterr().out
    assert "budget" in out and "'T4': 0" in out and "no B1.8a item can run" in out
    assert "items left" not in out


def test_b18a_cli_dry_run_counts_replacements_pending_analysis(tmp_path, monkeypatch, capsys):
    """The dry run analyses a copy first, as the live session does at its start, so a container whose stored records
    analysis excludes adds its replacement; the measured file is left untouched."""
    from modal_profiling import run_plan

    _cli_dirs(monkeypatch, tmp_path)
    path = runner.measurement_path(S.PRIMARY_MODEL, tmp_path)
    wrong = [{**e, "host": {"fp_before": {"name": "NVIDIA A100-SXM4-80GB"}}} for e in _pending_rec("T4", 0)]
    runner.merge_measurement(path, S.PRIMARY_MODEL, "T4", "validation", wrong)  # wrong_gpu once analysed
    for ci in range(1, 13):
        runner.merge_measurement(path, S.PRIMARY_MODEL, "T4", "validation", _b18a_rec("T4", ci))
    before = path.read_bytes()
    assert run_plan.main(["--b18a", "--budget-usd", "15", "--dry-run"]) == 0
    plan = P.b18a_plan()
    n = len(plan.items) - 13 + 1  # every other GPU's planned items, plus T4's replacement (index 13)
    est = sum(i.cost_usd() for i in plan.items if i.gpu != "T4") + P.b18a_item("T4", 13).cost_usd()
    out = capsys.readouterr().out
    assert f"{n} items left" in out and f"${est:.2f}" in out
    assert path.read_bytes() == before


@pytest.mark.usefixtures("b18a_ready")
@pytest.mark.parametrize("cap", ["session", "total"])
def test_b18a_shortfall_names_the_binding_cap_and_never_raises(tmp_path, monkeypatch, cap):
    """The in-order session end names the cap that binds; with nothing left at all (remaining 0) it is the same break,
    not BudgetExceeded."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    ledger = tmp_path / "spend_ledger.json"
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 2})))
    ran, logs = [], []
    if cap == "session":  # the first item spends the whole session: remaining 0 at the second
        fake = _costing(_b18a_fake(tmp_path, ran), "15.00")
    else:  # other spend has reached the $110 total cap: remaining 0 at the first
        runner.ledger_add("other", S.TOTAL_CAP_USD, ledger)
        fake = _b18a_fake(tmp_path, ran)
    runner.run_plan(plan, 15.0, run=fake, log=logs.append, out_dir=tmp_path)
    assert ran == ([("T4", 0)] if cap == "session" else [])
    end = [m for m in logs if m.startswith("END")]
    assert len(end) == 1
    if cap == "session":
        assert "run again for the next session" in end[0]
    else:
        assert "the project total cap binds; no further B1.8a session can run" in end[0]
    head = next(m for m in logs if m.startswith("plan 'b18a'"))
    assert "2 items left" in head and "B1.8a spend $0.00" in head and "headroom $60.00" in head
    assert "estimated" not in head


@pytest.mark.usefixtures("b18a_ready")
def test_b18a_replacement_hits_the_cap_stop_and_the_ledger_keeps_the_spend(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    ledger = tmp_path / "spend_ledger.json"
    runner.ledger_add("b18a", 59.0, ledger)
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 1})))
    ran = []
    fake = _costing(_b18a_fake(tmp_path, ran, schedule={("T4", 0)}), "0.50")  # T4 0 excluded: replacement T4 1
    assert 59.0 + P.b18a_item("T4", 0).cost_usd() <= 60.0 < 59.5 + P.b18a_item("T4", 1).cost_usd()
    with pytest.raises(P.BudgetExceeded, match="cap"):
        _run_plan(plan, 15.0, fake, tmp_path)
    assert ran == [("T4", 0)]
    stop = json.loads(runner.measurement_path(S.PRIMARY_MODEL, tmp_path).read_text())[V.STOP_KEY]
    assert (stop["reason"], stop["container_index"]) == ("budget", 1)
    assert runner.ledger_session_total("b18a", ledger) == pytest.approx(59.5)  # the session's spend is booked


@pytest.mark.usefixtures("b18a_ready")
def test_b18a_topup_item_hits_the_cap_stop(tmp_path, monkeypatch):
    import numpy as np

    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    pk = {"T4": 4, "L4": 4}
    z = np.array([-1.5, -0.5, 0.5, 1.5]) / np.std([-1.5, -0.5, 0.5, 1.5], ddof=1)
    path = runner.measurement_path(S.PRIMARY_MODEL, tmp_path)
    for gpu, xs in (("T4", 0.075 * z), ("L4", 0.05 + 0.035 * z)):
        for ci, x in enumerate(xs):
            runner.merge_measurement(path, S.PRIMARY_MODEL, gpu, "validation",
                                     [{**r, "paired": {"log_ratio": float(x), "se": 0.02, "excluded": False}}
                                      for r in _b18a_rec(gpu, ci)])
    top = V.topup_plan(json.loads(path.read_text()), str(_power_json(tmp_path, pk)), None, 0.0)
    assert top["runs"]
    runner.record_b18a_topup(path, top)
    plan = P.b18a_topup_plan(top)
    first = plan.items[0]
    ledger = tmp_path / "spend_ledger.json"
    runner.ledger_add("b18a", 60.0 - first.cost_usd() / 2, ledger)
    ran = []
    with pytest.raises(P.BudgetExceeded, match="cap"):
        _run_plan(plan, 15.0, _b18a_fake(tmp_path, ran), tmp_path)
    assert ran == []
    stop = json.loads(path.read_text())[V.STOP_KEY]
    assert (stop["reason"], stop["gpu"], stop["container_index"]) == ("budget", first.gpu, first.container_index)


@pytest.mark.usefixtures("b18a_ready")
def test_b18a_session_lock_refuses_a_concurrent_session(tmp_path, monkeypatch):
    """Ruling L-3: a B1.8a session holds an exclusive lock next to the measured file, through its teardown; a second
    concurrent session refuses before any spend or ledger write."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 1})))
    held = runner._b18a_session_lock(tmp_path)
    lock = runner.measurement_path(S.PRIMARY_MODEL, tmp_path).with_suffix(".session.lock")
    assert lock.exists() and lock.name != runner.measurement_path(S.PRIMARY_MODEL, tmp_path).with_suffix(".lock").name
    calls = []
    with pytest.raises(RuntimeError, match="another B1.8a session"):
        _run_plan(plan, 15.0, _fake(calls=calls), tmp_path)
    assert calls == [] and not (tmp_path / "spend_ledger.json").exists()
    held.close()
    seen = []

    def run(argv, env=None, **kw):  # the lock is still held during the teardown
        if argv[0] == "bash":
            with pytest.raises(RuntimeError, match="another B1.8a session"):
                runner._b18a_session_lock(tmp_path)
            seen.append("teardown")
        return _b18a_fake(tmp_path, [])(argv, env=env, **kw)

    _run_plan(plan, 15.0, run, tmp_path)
    assert seen == ["teardown"]
    runner._b18a_session_lock(tmp_path).close()  # released after the session


# ------------------------------------------------------------------ Task 7: pooled non-blocking overhead, echo probe
def _stored_gpus():
    return json.loads((ROOT / "data" / "measured" / f"{S.PRIMARY_MODEL}.json").read_text())["gpus"]


def test_pooled_overhead_unclipped_mean():
    """From the stored rerank-std O1/O3 values the per-GPU differences are kept unclipped (L4 and L40S negative) and
    the pooled value is their mean."""
    est = bp.nonblocking_estimate(_stored_gpus())
    per = est["per_gpu_unclipped_ms"]
    assert {g: round(v, 1) for g, v in per.items()} == {"T4": 12.3, "A100-40GB": 16.1, "A10": 9.5, "L4": -11.7,
                                                        "L40S": -5.6}
    assert est["pooled_ms"] == pytest.approx((12.3 + 16.1 + 9.5 - 11.7 - 5.6) / 5, abs=0.1)
    assert est["pooled_ms"] == pytest.approx(sum(per.values()) / 5)


def test_not_separable_on_current_data():
    """One O1 container and one O3 container per GPU: no per-GPU interval can be estimated, so separability is not
    established (Ruling P7-1)."""
    est = bp.nonblocking_estimate(_stored_gpus())
    assert est["separable"] is False and "not estimable" in est["separable_note"]
    assert set(est["per_gpu_ci95_ms"]) == set(S.DEFAULT_GPUS)
    assert all(v is None for v in est["per_gpu_ci95_ms"].values())
    assert est["n_o1_containers"] == {g: 1 for g in S.DEFAULT_GPUS} == est["n_o3_containers"]


def test_pooled_ci_is_a_t_interval_and_the_bootstrap_is_report_only():
    """ci95_ms: mean +- t(0.975, 4) sd / sqrt(5) over the 5 GPU values; the seeded percentile bootstrap over the same
    values is kept as ci95_bootstrap_ms (report only), reproducible."""
    import numpy as np

    est = bp.nonblocking_estimate(_stored_gpus())
    v = np.array(list(est["per_gpu_unclipped_ms"].values()))
    half = 2.776445 * v.std(ddof=1) / np.sqrt(5)
    assert est["ci95_ms"] == pytest.approx([v.mean() - half, v.mean() + half])
    lo, hi = est["ci95_bootstrap_ms"]
    assert est["ci95_ms"][0] < lo < est["pooled_ms"] < hi < est["ci95_ms"][1]  # the n=5 bootstrap is narrower
    assert est["bootstrap"]["B"] == 10000 and est["bootstrap"]["seed_key"] == ["overhead", "stability", 0]
    assert bp.nonblocking_estimate(_stored_gpus()) == est


def test_profile_level_overhead_is_the_pooled_value_clipped_at_zero(tmp_path):
    """build_all writes the pooled value as the profile-level nonblocking_overhead_ms (clipped at 0, 0.1 ms up) and
    keeps each GPU's unclipped difference; the per-GPU clipped field is unchanged."""
    def meas(blocks):
        m = _meas(OH_BLOCKS)
        m["gpus"] = {g: {**m["gpus"]["T4"], "overhead": {"o1_median_ms": 100.0, "o3": {"verdict": "blocks",
                                                                                        "blocking_ms": b}}}
                     for g, b in blocks.items()}
        return m

    (tmp_path / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps(meas({"T4": 90.0, "L4": 104.0})))
    out = bp.build_all(tmp_path, {"rerank-test": (S.PRIMARY_MODEL, 256, 20)})["rerank-test"]
    assert out["nonblocking_overhead_ms"] == 3.0  # mean(10, -4)
    assert out["gpus"]["L4"]["overhead_nonblocking_unclipped_ms"] == pytest.approx(-4.0)
    assert out["gpus"]["L4"]["overhead_nonblocking_ms"] == 0.0
    (tmp_path / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps(meas({"T4": 101.0, "L4": 104.0})))
    out = bp.build_all(tmp_path, {"rerank-test": (S.PRIMARY_MODEL, 256, 20)})["rerank-test"]
    assert out["nonblocking_overhead_ms"] == 0.0  # mean(-1, -4) < 0: clipped only here


def test_echo_probe_cost_estimate():
    """The echo probe (code only, never run here): a no-op handler on each of the 5 GPUs, >= 3 fresh containers each,
    pinned to the probe region; its cost is the plan's cost."""
    plan = P.probe_plan("echo")
    assert sorted(i.gpu for i in plan.items) == sorted(S.DEFAULT_GPUS)
    assert all(i.kind == "echo" and i.count == S.ECHO_CONTAINERS >= 3 and i.region == S.PROBE_REGION
               for i in plan.items)
    mult = S.region_mult(S.PROBE_REGION)
    want = sum(S.ECHO_CONTAINERS * P.ECHO_CONTAINER_S * P.price_per_s(g, mult)
               + P.ECHO_DRIVER_S * P.driver_price_per_s() * mult for g in S.DEFAULT_GPUS)
    assert P.probe_cost_usd("echo") == pytest.approx(want) == pytest.approx(plan.cost_usd())
    assert 0.5 < P.probe_cost_usd("echo") < 3.0
    assert P.probe_cost_usd("waitprobe") == pytest.approx(P.probe_plan("waitprobe").cost_usd())  # unchanged


def test_echo_probe_code_timestamps_and_fresh_containers():
    src = (ROOT / "modal_profiling" / "profile_modal.py").read_text()
    cls = src[src.index("class EchoNoop"):src.index("def echo_driver")]
    assert "t_entry" in cls and "t_exit" in cls
    drv = src[src.index("def echo_driver"):src.index("# ----", src.index("def echo_driver"))]
    assert "t_send" in drv and "t_recv" in drv and "with_options" in drv  # a new variant per container: fresh
    assert "def echo(" in src and "V.echo_container_stats" in src


def test_echo_container_stats():
    """Per container: the overhead outside the handler, (recv - send) - (exit - entry), which needs no clock sync."""
    calls = [{"t_send": 0.0, "t_entry": 5.050, "t_exit": 5.051, "t_recv": 0.130, "container_id": "a"},
             {"t_send": 1.0, "t_entry": 6.060, "t_exit": 6.062, "t_recv": 1.142, "container_id": "a"},
             {"t_send": 2.0, "t_entry": 7.060, "t_exit": 7.060, "t_recv": 2.120, "container_id": "a"}]
    st = V.echo_container_stats(calls)
    assert st["outside_handler_ms"]["median"] == pytest.approx(129.0)
    assert st["handler_ms"]["median"] == pytest.approx(1.0) and st["n"] == 3 and st["container_ids"] == ["a"]


def test_echo_driver_timeout_covers_its_schedule_waits_and_calls():
    """Review minor: each of the driver's containers may wait the full schedule limit, then makes its calls."""
    bound = S.ECHO_CONTAINERS * (S.SCHEDULE_TIMEOUT_S + (S.ECHO_WARMUP + S.ECHO_CALLS) * S.ECHO_CALL_S)
    assert S.ECHO_DRIVER_TIMEOUT_S >= bound
    src = (ROOT / "modal_profiling" / "profile_modal.py").read_text()
    deco = src[src.index("def echo_driver") - 300:src.index("def echo_driver")]
    assert "timeout=specs.ECHO_DRIVER_TIMEOUT_S" in deco
    drv = src[src.index("def echo_driver"):src.index("# ----", src.index("def echo_driver"))]
    assert "limit=specs.SCHEDULE_TIMEOUT_S" in drv  # the limit the bound assumes


# ------------------------------------------------------------------ B1.8a launch Task 2: entrypoint guards, wrong_gpu
class _Reached(Exception):
    """The stub driver was called: the entrypoint got past the probe."""


def _pm_validate(monkeypatch, tmp_path, gpu="A100-40GB", probe=None, driver=True):
    """Import profile_modal against a stub `modal` with READY lifted on its own `specs`, and stub the Modal objects
    `validate` touches: Fixed (the probe) and the CPU drivers. Returns (module, calls, profiles path)."""
    stubmod = types.ModuleType("modal")
    ident = lambda *a, **k: (lambda f: f)  # noqa: E731
    stubmod.App = lambda name: types.SimpleNamespace(cls=ident, function=ident, local_entrypoint=ident)
    stubmod.Image = types.SimpleNamespace(debian_slim=lambda **k: types.SimpleNamespace(
        pip_install=lambda *a: types.SimpleNamespace(add_local_python_source=lambda *a, **k: types.SimpleNamespace(
            run_function=lambda *a, **k: "image"))))
    stubmod.Secret = types.SimpleNamespace(from_dict=lambda d: d)
    stubmod.method = stubmod.enter = ident
    stubmod.batched = stubmod.concurrent = lambda **k: (lambda f: f)
    monkeypatch.setitem(sys.modules, "modal", stubmod)
    monkeypatch.setenv("CB_GPU", gpu)
    for k in ("CB_OVERHEAD_REGION", "CB_REGION", "CB_LEDGER", "CB_DRIVER", "CB_DECLARED_BLOCKING_MS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.syspath_prepend(str(ROOT / "modal_profiling"))
    monkeypatch.delitem(sys.modules, "profile_modal", raising=False)
    import importlib
    import time as _time

    pm = importlib.import_module("profile_modal")
    monkeypatch.setattr(pm.specs, "B18A_READY", True)
    monkeypatch.setattr(S, "B18A_READY", True)
    calls = []
    reply = probe if probe is not None else {"t_enter": _time.time(), "region": "us-west",
                                             "container_id": "ta-1", "fp_before": {"name": "NVIDIA A100-SXM4-40GB"},
                                             **{k: S.MODELS[S.PRIMARY_MODEL][k] for k in ("hf_id", "revision")},
                                             "model_key": S.PRIMARY_MODEL}

    def score(x):
        calls.append("probe")
        return reply

    def drive(spec):
        calls.append("driver")
        raise _Reached()

    monkeypatch.setattr(pm, "Fixed", lambda: (calls.append("Fixed()"), types.SimpleNamespace(
        score=types.SimpleNamespace(remote=score)))[1])
    for d in ("validation_driver", "validation_driver_east", "validation_driver_west"):
        monkeypatch.setattr(pm, d, types.SimpleNamespace(remote=drive))
    prof = tmp_path / "profiles.json"
    prof.write_text(json.dumps({"rerank-std": {"gpus": {gpu: {"latency_ms": {}}}}}))
    return pm, calls, prof


def test_validate_refuses_legacy_when_ready(tmp_path, monkeypatch):
    """Addendum 2 item 7: once READY, a run without --container-index (legacy) is refused before any Modal call."""
    pm, calls, prof = _pm_validate(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError, match="container-index"):
        pm.validate(1.0, out_dir=str(tmp_path), profiles=str(prof), container_index=-1)
    assert calls == [] and not (tmp_path / "spend_ledger.json").exists()
    sys.modules.pop("profile_modal", None)


def test_validate_refuses_after_stop(tmp_path, monkeypatch):
    """Addendum 2 item 7: a stored B1.8a stop refuses the manual entrypoint before any Modal call or spend."""
    pm, calls, prof = _pm_validate(monkeypatch, tmp_path)
    runner.measurement_path(S.PRIMARY_MODEL, tmp_path).write_text(json.dumps({V.STOP_KEY: {"reason": "budget"}}))
    with pytest.raises(RuntimeError, match="stopped"):
        pm.validate(1.0, out_dir=str(tmp_path), profiles=str(prof), container_index=0)
    assert calls == [] and not (tmp_path / "spend_ledger.json").exists()
    sys.modules.pop("profile_modal", None)


def test_validate_refuses_over_b18a_cap(tmp_path, monkeypatch):
    """The $60 B1.8a cap: ledger B1.8a spend + the item's booked cost over the cap refuses before any Modal call, with
    the ledger at CB_LEDGER when set."""
    pm, calls, prof = _pm_validate(monkeypatch, tmp_path)
    item_usd = P.b18a_item("A100-40GB", 0).cost_usd()
    led = tmp_path / "elsewhere" / "ledger.json"
    runner.ledger_add("b18a", S.B18A_BUDGET_USD - item_usd + 0.01, led)
    monkeypatch.setenv("CB_LEDGER", str(led))
    before = led.read_bytes()
    with pytest.raises(RuntimeError, match="cap"):
        pm.validate(1.0, out_dir=str(tmp_path), profiles=str(prof), container_index=0)
    assert calls == [] and led.read_bytes() == before and not (tmp_path / "spend_ledger.json").exists()
    monkeypatch.delenv("CB_LEDGER")
    runner.ledger_add("b18a-topup", S.B18A_BUDGET_USD - item_usd + 0.01, tmp_path / "spend_ledger.json")
    with pytest.raises(RuntimeError, match="cap"):  # the out dir's ledger; top-up spend counts too
        pm.validate(1.0, out_dir=str(tmp_path), profiles=str(prof), container_index=0)
    assert calls == []
    sys.modules.pop("profile_modal", None)


def test_probe_wrong_gpu_marker(tmp_path, monkeypatch, capsys):
    """Addendum 2 item 1 at probe time: an 80 GB host for A100-40GB prints the marker, books only the probe's GPU time
    (from t_enter, plus BOOT_S), raises, and never calls the driver. A manual run books it under "b18a" (Ruling L-4)."""
    import time as _t

    t_enter = _t.time() - 30.0
    probe = {"t_enter": t_enter, "region": "us-west", "container_id": "ta-9",
             "fp_before": {"name": "NVIDIA A100 80GB PCIe"}, "model_key": S.PRIMARY_MODEL,
             **{k: S.MODELS[S.PRIMARY_MODEL][k] for k in ("hf_id", "revision")}}
    pm, calls, prof = _pm_validate(monkeypatch, tmp_path, probe=probe)
    t0 = _t.time()
    with pytest.raises(RuntimeError, match="wrong_gpu"):
        pm.validate(1.0, out_dir=str(tmp_path), profiles=str(prof), container_index=2)
    t1 = _t.time()
    out = capsys.readouterr().out
    assert calls == ["Fixed()", "probe"]  # the driver never ran
    line = next(ln for ln in out.splitlines() if ln.startswith(S.B18A_WRONG_GPU_MARKER))
    assert json.loads(line[len(S.B18A_WRONG_GPU_MARKER):]) == {"name": "NVIDIA A100 80GB PCIe", "region": "us-west",
                                                               "container_id": "ta-9"}
    assert S.B18A_PROBE_MARKER not in out and S.B18A_PHASE_MARKER not in out
    rate = P.price_per_s("A100-40GB")
    lo, hi = (t0 - t_enter + P.BOOT_S) * rate, (t1 - t_enter + P.BOOT_S) * rate
    booked = runner.ledger_session_total("b18a", tmp_path / "spend_ledger.json")
    assert lo - 1e-4 <= booked <= hi + 1e-4
    assert runner.b18a_spent_usd(tmp_path / "spend_ledger.json") == pytest.approx(booked)
    sys.modules.pop("profile_modal", None)
    # a matching name, and a missing one (flagged later by the analysis), both proceed to the driver
    for fp in ({"name": "NVIDIA A100-SXM4-40GB"}, {}, None):
        pm, calls, prof = _pm_validate(monkeypatch, tmp_path, probe={**probe, "fp_before": fp})
        with pytest.raises(_Reached):
            pm.validate(1.0, out_dir=str(tmp_path), profiles=str(prof), container_index=2)
        assert calls == ["Fixed()", "probe", "driver"]
        assert S.B18A_WRONG_GPU_MARKER not in capsys.readouterr().out
        sys.modules.pop("profile_modal", None)


def test_validate_manual_run_takes_the_session_lock(tmp_path, monkeypatch):
    """Ruling L-4: a manual B1.8a run takes the run_plan session lock and refuses, before any Modal call or ledger
    write, while a session holds it; a runner-launched child (CB_DRIVER=1) does not take it (its parent holds it)."""
    pm, calls, prof = _pm_validate(monkeypatch, tmp_path)
    held = runner._b18a_session_lock(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="another B1.8a session"):
            pm.validate(1.0, out_dir=str(tmp_path), profiles=str(prof), container_index=0)
        assert calls == [] and not (tmp_path / "spend_ledger.json").exists()
        monkeypatch.setenv("CB_DRIVER", "1")
        with pytest.raises(_Reached):
            pm.validate(1.0, out_dir=str(tmp_path), profiles=str(prof), container_index=0)
        assert calls[-1] == "driver" and not (tmp_path / "spend_ledger.json").exists()  # the parent books a child
    finally:
        held.close()
    monkeypatch.delenv("CB_DRIVER")
    with pytest.raises(_Reached):  # manual, no session: runs, books under "b18a", and releases the lock
        pm.validate(1.0, out_dir=str(tmp_path), profiles=str(prof), container_index=0)
    sessions = json.loads((tmp_path / "spend_ledger.json").read_text())["sessions"]
    assert [s["session"] for s in sessions] == ["b18a"]
    runner._b18a_session_lock(tmp_path).close()
    sys.modules.pop("profile_modal", None)


@pytest.mark.usefixtures("b18a_ready")
def test_runner_classifies_wrong_gpu(tmp_path, monkeypatch):
    """Addendum 2 item 1: a child that printed the wrong-GPU marker is excluded as wrong_gpu and replaced once; it never
    counts toward B18A_RUNTIME_FAILURE_STOP, and the marker wins over the schedule, phase and probe markers."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 2, "L4": 2})))
    ran, ok = [], _b18a_fake(tmp_path, [])
    wrong = (S.B18A_WRONG_GPU_MARKER + '{"name": "NVIDIA L40S", "region": "us-west", "container_id": "ta-1"}\n'
             + S.B18A_PROBE_MARKER + '{"region": "us-west"}\n' + S.B18A_PHASE_MARKER + "0.5\n"
             + runner.SCHEDULE_MARKER + "\nRuntimeError: wrong_gpu\n")
    fail = {("T4", 0), ("L4", 1)}  # two in one session: a runtime-failure pair would stop the plan

    def run(argv, env=None, **kw):
        if argv[:2] == ["modal", "run"]:
            key = (env["CB_GPU"], int(argv[argv.index("--container-index") + 1]))
            ran.append(key)
            if key in fail:
                return _Done("CB_COST_USD=0.05\n" + wrong, 1)
        return ok(argv, env=env, **kw)

    _run_plan(plan, 15.0, run, tmp_path)
    doc = json.loads(runner.measurement_path(S.PRIMARY_MODEL, tmp_path).read_text())
    assert V.STOP_KEY not in doc
    for g, ci in fail:
        stub = [e for e in doc["gpus"][g]["validation"] if e["container_index"] == ci]
        assert [(e["load"], e["excluded"], e["reason"]) for e in stub] == [(ld, True, "wrong_gpu")
                                                                           for ld in S.VALIDATION_LOADS]
        assert '"NVIDIA L40S"' in stub[0]["detail"]
    assert sorted(ran) == sorted([("T4", 0), ("T4", 1), ("T4", 2), ("L4", 0), ("L4", 1), ("L4", 2)])  # one each


def test_validate_refuses_a_done_container(tmp_path, monkeypatch):
    """Ruling L-5: a container index whose item is already done refuses (manual run or runner child) before any Modal
    call or ledger row: a rerun would make a second complete host group for that index, which b18a_containers refuses."""
    pm, calls, prof = _pm_validate(monkeypatch, tmp_path)
    runner.merge_measurement(runner.measurement_path(S.PRIMARY_MODEL, tmp_path), S.PRIMARY_MODEL, "A100-40GB",
                             "validation", _b18a_rec("A100-40GB", 0))
    assert runner.item_done(P.b18a_item("A100-40GB", 0), tmp_path)
    for driver in (None, "1"):
        if driver:
            monkeypatch.setenv("CB_DRIVER", driver)
        with pytest.raises(RuntimeError, match="already done"):
            pm.validate(1.0, out_dir=str(tmp_path), profiles=str(prof), container_index=0)
        assert calls == [] and not (tmp_path / "spend_ledger.json").exists()
    monkeypatch.delenv("CB_DRIVER")
    runner._b18a_session_lock(tmp_path).close()  # the manual refusal released the lock
    with pytest.raises(_Reached):  # the next index is not done: it runs
        pm.validate(1.0, out_dir=str(tmp_path), profiles=str(prof), container_index=1)
    sys.modules.pop("profile_modal", None)


# ------------------------------------------------------------------ final-review fix wave: C1 (a killed session's spend)
@pytest.mark.usefixtures("b18a_ready")
@pytest.mark.parametrize("signame", ["SIGTERM", "SIGHUP"])
def test_b18a_signal_books_the_worst_case_and_tears_down(tmp_path, monkeypatch, signame):
    """C1 (b): SIGTERM or SIGHUP (a closed terminal) mid-item raises in the session, so the item's budget is booked at
    worst case, the ledger is written and the teardown runs; the previous handler is restored afterwards."""
    import os
    import signal
    import time

    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    sig = getattr(signal, signame)

    class Outer(Exception):
        pass

    def outer(signum, frame):  # safety net: without the session's handler the signal must not kill the test process
        raise Outer(signum)

    prev = signal.signal(sig, outer)
    try:
        plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 2})))
        seen, budgets = [], []

        def run(argv, env=None, **kw):
            seen.append(argv[0])
            if argv[:2] == ["modal", "run"]:
                budgets.append(float(argv[argv.index("--budget-usd") + 1]))
                assert signal.getsignal(sig) is not outer  # the session installed its own handler
                os.kill(os.getpid(), sig)
                time.sleep(5)  # the handler raises here
                pytest.fail("the signal was not delivered")
            return _Done("[]") if argv[0] == "modal" else _Done("td")

        with pytest.raises(runner.SessionInterrupted):
            _run_plan(plan, 15.0, run, tmp_path)
        assert signal.getsignal(sig) is outer  # restored on exit
    finally:
        signal.signal(sig, prev)
    assert len(budgets) == 1 and "bash" in seen  # one item started; the teardown ran
    assert runner.ledger_session_total("b18a", tmp_path / "spend_ledger.json") == pytest.approx(budgets[0], abs=1e-4)


@pytest.mark.usefixtures("b18a_ready")
def test_run_plan_books_each_item_as_it_is_charged(tmp_path, monkeypatch):
    """C1 (a): each item's charge reaches the ledger when it is charged, not only at the end of the session, and the
    final booking adds only the remainder (no double counting)."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    ledger = tmp_path / "spend_ledger.json"
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 2})))
    budgets = []

    def run(argv, env=None, **kw):
        if argv[:2] == ["modal", "run"]:
            ci = int(argv[argv.index("--container-index") + 1])
            budgets.append(float(argv[argv.index("--budget-usd") + 1]))
            if ci == 0:
                runner.merge_measurement(runner.measurement_path(S.PRIMARY_MODEL, tmp_path), S.PRIMARY_MODEL, "T4",
                                         "validation", _b18a_rec("T4", 0))
                return _Done("CB_COST_USD=0.30\n")
            assert runner.ledger_session_total("b18a", ledger) == pytest.approx(0.30)  # booked before item 2 started
            raise RuntimeError("network lost")
        return _Done("[]") if argv[0] == "modal" else _Done("td")

    with pytest.raises(RuntimeError, match="network lost"):
        _run_plan(plan, 15.0, run, tmp_path)
    assert runner.ledger_session_total("b18a", ledger) == pytest.approx(0.30 + budgets[1], abs=1e-4)
    assert runner.ledger_total(ledger) == pytest.approx(0.30 + budgets[1], abs=1e-4)


def test_b18a_spent_counts_stored_containers(tmp_path):
    """C1 (c): billed B1.8a spend is at least the booked cost of every container with stored phase records, so a
    session killed before its ledger write (SIGKILL, power loss) still counts; exclusion stubs count 0."""
    ledger = tmp_path / "spend_ledger.json"
    path = runner.measurement_path(S.PRIMARY_MODEL, tmp_path)
    runner.merge_measurement(path, S.PRIMARY_MODEL, "T4", "validation", _b18a_rec("T4", 0))
    runner.merge_measurement(path, S.PRIMARY_MODEL, "L4", "validation", _pending_rec("L4", 0))
    runner.merge_measurement(path, S.PRIMARY_MODEL, "L4", "validation", _b18a_rec("L4", 0))  # a rerun: counted once
    runner.record_b18a_exclusion(P.b18a_item("A10", 0), "schedule_timeout", "x", tmp_path)  # no phase data
    stored = P.b18a_item("T4", 0).cost_usd() + P.b18a_item("L4", 0).cost_usd()
    assert runner.b18a_spent_usd(ledger) == pytest.approx(stored)  # the ledger lacks the session
    assert runner.b18a_spent_usd(ledger, 1.5) == pytest.approx(stored + 1.5)
    assert runner.b18a_spent_usd(tmp_path / "elsewhere.json", measured=path) == pytest.approx(stored)
    runner.ledger_add("b18a", 1.0, ledger)
    runner.ledger_add("b18a-topup", stored, ledger)
    assert runner.b18a_spent_usd(ledger) == pytest.approx(stored + 1.0, abs=1e-4)  # the ledger (4-decimal rows)


@pytest.mark.usefixtures("b18a_ready")
def test_b18a_session_reads_stored_containers_when_the_ledger_lost_a_session(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    path = runner.measurement_path(S.PRIMARY_MODEL, tmp_path)
    plan = P.b18a_plan(str(_power_json(tmp_path, {"A100-40GB": 30})))
    for ci in range(28):  # a killed session stored 28 containers and never wrote the ledger
        runner.merge_measurement(path, S.PRIMARY_MODEL, "A100-40GB", "validation", _b18a_rec("A100-40GB", ci))
    stored = 28 * P.b18a_item("A100-40GB", 0).cost_usd()
    assert stored <= 60.0 < stored + P.b18a_item("A100-40GB", 28).cost_usd()
    ran, logs = [], []
    with pytest.raises(P.BudgetExceeded, match="cap"):
        runner.run_plan(plan, 15.0, run=_b18a_fake(tmp_path, ran), log=logs.append, out_dir=tmp_path)
    assert ran == [] and f"B1.8a spend ${stored:.2f}" in next(m for m in logs if m.startswith("plan 'b18a'"))


# ------------------------------------------------------------------ final-review fix wave: M4, M6
def test_validate_refuses_over_the_total_cap(tmp_path, monkeypatch):
    """M4: the manual / B1.8a entrypoint also checks the $110 project total cap at the item's booked cost, before any
    Modal object."""
    pm, calls, prof = _pm_validate(monkeypatch, tmp_path)
    item_usd = P.b18a_item("A100-40GB", 0).cost_usd()
    runner.ledger_add("other", S.TOTAL_CAP_USD - item_usd + 0.01, tmp_path / "spend_ledger.json")
    before = (tmp_path / "spend_ledger.json").read_bytes()
    with pytest.raises(RuntimeError, match="total cap"):
        pm.validate(1.0, out_dir=str(tmp_path), profiles=str(prof), container_index=0)
    assert calls == [] and (tmp_path / "spend_ledger.json").read_bytes() == before
    sys.modules.pop("profile_modal", None)


def test_validate_refuses_a_gpu_outside_b18a(tmp_path, monkeypatch):
    """M4: CB_GPU must be one of the B1.8a GPUs (plan.B18A_GPU_ORDER), checked before any Modal object."""
    pm, calls, prof = _pm_validate(monkeypatch, tmp_path, gpu="H100")
    with pytest.raises(RuntimeError, match="not a B1.8a GPU"):
        pm.validate(1.0, out_dir=str(tmp_path), profiles=str(prof), container_index=0)
    assert calls == [] and not (tmp_path / "spend_ledger.json").exists()
    sys.modules.pop("profile_modal", None)


@pytest.mark.parametrize("flag, why", [("--no-teardown", "always tears down"), ("--resume", "always resumes")])
def test_b18a_cli_refuses_no_teardown_and_resume(tmp_path, monkeypatch, capsys, flag, why):
    """M6: --b18a refuses --no-teardown and --resume with a clear message."""
    from modal_profiling import run_plan

    _cli_dirs(monkeypatch, tmp_path)
    monkeypatch.setattr(runner, "run_plan", lambda *a, **kw: pytest.fail("refused flags must run nothing"))
    with pytest.raises(SystemExit):
        run_plan.main(["--b18a", flag, "--budget-usd", "15", "--dry-run"])
    err = capsys.readouterr().err
    assert flag in err and why in err


# ------------------------------------------------------------------ final-review residuals
def test_ledger_add_is_atomic(tmp_path, monkeypatch):
    """Residual 1: an interruption while the ledger is being written (after the file was opened and truncated) leaves
    the previous ledger intact: ledger_add writes a temp file in the same directory, then os.replace."""
    import pathlib

    ledger = tmp_path / "spend_ledger.json"
    runner.ledger_add("pilot", 1.25, ledger)
    before = ledger.read_bytes()

    def torn(self, *a, **kw):  # open (truncating) the target, then die before anything is written
        open(self, "w").close()
        raise runner.SessionInterrupted("SIGTERM during the ledger write")

    monkeypatch.setattr(pathlib.Path, "write_text", torn)
    with pytest.raises(runner.SessionInterrupted):
        runner.ledger_add("b18a", 2.0, ledger)
    monkeypatch.undo()
    assert ledger.read_bytes() == before and runner.ledger_total(ledger) == pytest.approx(1.25)
    assert runner.ledger_add("b18a", 2.0, ledger) == pytest.approx(3.25)


@pytest.mark.usefixtures("b18a_ready")
def test_teardown_ignores_sigterm_and_sighup(tmp_path, monkeypatch):
    """Residual 2: during the teardown SIGTERM and SIGHUP are ignored, so a signal cannot kill modal_teardown.sh or skip
    check_apps_stopped; the session's handlers come back afterwards and run_plan then restores the originals."""
    import os
    import signal

    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)

    class Outer(Exception):
        pass

    def outer(signum, frame):
        raise Outer(signum)

    prev = {s: signal.signal(s, outer) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 1})))
        seen, inner = [], _b18a_fake(tmp_path, [])

        def run(argv, env=None, **kw):
            seen.append(argv[0] if argv[0] == "bash" else " ".join(argv[:3]))
            if argv[0] == "bash":
                assert signal.getsignal(signal.SIGTERM) == signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
                os.kill(os.getpid(), signal.SIGTERM)  # ignored: the teardown goes on
                os.kill(os.getpid(), signal.SIGHUP)
            return inner(argv, env=env, **kw)

        _run_plan(plan, 15.0, run, tmp_path)
        assert seen[-2:] == ["bash", "modal app list"]  # check_apps_stopped still ran
        assert signal.getsignal(signal.SIGTERM) is outer and signal.getsignal(signal.SIGHUP) is outer
    finally:
        for s, h in prev.items():
            signal.signal(s, h)


# ------------------------------------------------------------------ spec 04: teardown -y and early preemption handling
_FAKE_MODAL = r"""#!/usr/bin/env bash
# A fake `modal` with one busy capacitybench app. Like the current Modal CLI with no terminal attached, `app stop`
# without -y/--yes asks for confirmation, gets none and gives up (rc 1), leaving the app running.
state="$FAKE_MODAL_DIR/state"
echo "$*" >> "$FAKE_MODAL_DIR/calls"
[ -f "$state" ] || echo running > "$state"
case "$1 $2" in
  "app list")
    if [ "${3:-}" = "--json" ]; then
      echo "[{\"Description\": \"capacitybench-profile-t4-x\", \"App ID\": \"ap-1\", \"State\": \"$(cat "$state")\"}]"
    else
      echo "ap-1  capacitybench-profile-t4-x  $(cat "$state")"
    fi ;;
  "app stop")
    shift 2
    for a in "$@"; do
      if [ "$a" = "-y" ] || [ "$a" = "--yes" ]; then echo stopped > "$state"; exit 0; fi
    done
    echo "App has running containers. Stop it? [y/N]: Aborted." >&2
    exit 1 ;;
  *) exit 2 ;;
esac
"""


def test_teardown_stops_a_busy_app_with_yes(tmp_path):
    """Spec 04 AC-2: modal_teardown.sh passes -y to `modal app stop`, so a fake `modal` that refuses without it (as the
    CLI does when the app still has running containers and no terminal is attached) is stopped. Temporary HOME."""
    import os

    bin_dir, home = tmp_path / "bin", tmp_path / "home"
    bin_dir.mkdir()
    home.mkdir()
    (bin_dir / "modal").write_text(_FAKE_MODAL)
    (bin_dir / "modal").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k != "MODAL"}
    env.update(HOME=str(home), PATH=f"{bin_dir}{os.pathsep}{env['PATH']}", FAKE_MODAL_DIR=str(tmp_path))

    def modal(*args):
        return subprocess.run(["modal", *args], env=env, capture_output=True, text=True)

    assert modal("app", "stop", "ap-1").returncode == 1  # the fake refuses without -y
    with pytest.raises(A.AbortRule, match="still running"):
        A.check_apps_stopped(modal("app", "list", "--json").stdout)
    td = subprocess.run(["bash", str(ROOT / "scripts" / "modal_teardown.sh")], env=env, capture_output=True,
                        text=True, cwd=tmp_path)
    assert td.returncode == 0, td.stderr
    assert "app stop -y ap-1" in (tmp_path / "calls").read_text().splitlines()
    A.check_apps_stopped(modal("app", "list", "--json").stdout)  # the runner's own check now passes


_T4_APP = f"capacitybench-profile-t4-{S.PRIMARY_MODEL}"
# Modal's line, verbatim from a tier (c) child log: the marker starts a longer line
_MODAL_PREEMPTED = ("Container terminated due to preemption. Your Function will be restarted with the same input. "
                    "For more details, see https://modal.com/docs/guide/preemption")
_CHILD_PREEMPTED = ("import sys, time\nprint('loading model', flush=True)\n"
                    f"print({_MODAL_PREEMPTED!r}, file=sys.stderr, flush=True)\ntime.sleep(60)\n")
_PIDFILE = "import os\nopen(os.environ['CB_TEST_PIDFILE'], 'w').write(str(os.getpid()))\nprint('started', flush=True)\n"
_CHILD_HANGS = _PIDFILE + "import time\ntime.sleep(60)\n"
_CHILD_CTRL_C = _PIDFILE + "import signal, time\nos.kill(os.getppid(), signal.SIGINT)\ntime.sleep(60)\n"


def _preempt_fake(tmp_path, ran, calls, child=None, timeout=None, advance=None, mode=None, store=False):
    """_b18a_fake, except T4 container 0: a real child process (`child`, a Python script run by runner.run_child with
    the runner's own arguments; `timeout` replaces its wall limit) or, without `child`, run_child's result when it
    stopped the child at Modal's preemption line (`advance` moves the test clock first; `store`: the container's
    records were stored before the line). The listing holds the item's app (ap-1), live until `modal app stop -y ap-1`
    or the teardown script, plus other live capacitybench apps that must never be stopped: another GPU's (ap-l4) and
    one whose name only starts with the item's (ap-t4x). `mode`: "stop_rc" (`app stop` returns 1), "still_live" (it
    returns 0 but the app stays up), "list_timeout" / "not_list" (the second listing times out / is not a list)."""
    ok, app, lists = _b18a_fake(tmp_path, ran), {"state": "ephemeral", "others": "ephemeral"}, []

    def run(argv, env=None, **kw):
        calls.append((list(argv), kw))
        if argv[0] == "bash":  # the teardown script stops everything
            app["state"] = app["others"] = "stopped"
        if argv[:4] == ["modal", "app", "list", "--json"]:
            lists.append(1)
            if len(lists) == 2 and mode == "list_timeout":
                raise subprocess.TimeoutExpired(argv, kw["timeout"])
            if len(lists) == 2 and mode == "not_list":
                return _Done("null")
            return _Done(json.dumps([{"Description": _T4_APP, "App ID": "ap-old", "State": "stopped"},
                                     {"Description": _T4_APP, "App ID": "ap-1", "State": app["state"]},
                                     {"Description": f"capacitybench-profile-l4-{S.PRIMARY_MODEL}", "App ID": "ap-l4",
                                      "State": app["others"]},
                                     {"Description": f"{_T4_APP}-x", "App ID": "ap-t4x", "State": app["others"]},
                                     {"Description": "someone-else", "App ID": "ap-2", "State": "deployed"}]))
        if argv[:3] == ["modal", "app", "stop"]:
            if mode == "stop_rc":
                return _Done("", 1, "Aborted.")
            if argv[3:] == ["-y", "ap-1"] and mode != "still_live":
                app["state"] = "stopped"
            return _Done("")
        if argv[:2] == ["modal", "run"] and env["CB_GPU"] == "T4" and \
                argv[argv.index("--container-index") + 1] == "0":
            ran.append(("T4", 0))
            if child is not None:
                return runner.run_child([sys.executable, "-c", child], env=env,
                                        **{**kw, **({"timeout": timeout} if timeout else {})})
            if advance:
                advance()
            if store:
                runner.merge_measurement(runner.measurement_path(S.PRIMARY_MODEL, tmp_path), S.PRIMARY_MODEL, "T4",
                                         "validation", _b18a_rec("T4", 0))
            res = _Done("loading model\n", -9, _MODAL_PREEMPTED + "\n")
            res.stopped = True
            return res
        return ok(argv, env=env, **kw)
    return run


@pytest.mark.usefixtures("b18a_ready")
def test_preemption_stops_the_child_early_and_the_session_continues(tmp_path, monkeypatch):
    """Spec 04 AC-3: a registered item's child that prints `Container terminated due to preemption` is stopped at that
    line (not at the wall limit), its app is stopped with `modal app stop -y`, the item is excluded as
    container_change, and the session goes on to the next item and the replacement (replace once)."""
    import time

    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 2})))
    ran, calls = [], []
    t0 = time.monotonic()
    _run_plan(plan, 15.0, _preempt_fake(tmp_path, ran, calls, child=_CHILD_PREEMPTED), tmp_path)
    assert time.monotonic() - t0 < 30  # the child sleeps 60 s after the line; the wall limit is far longer
    assert ran == [("T4", 0), ("T4", 1), ("T4", 2)]  # container 0's replacement: index planned k + 0
    doc = json.loads(runner.measurement_path(S.PRIMARY_MODEL, tmp_path).read_text())
    stub = [e for e in doc["gpus"]["T4"]["validation"] if e["container_index"] == 0]
    assert [(e["load"], e["excluded"], e["reason"]) for e in stub] == \
        [(ld, True, "container_change") for ld in S.VALIDATION_LOADS]
    assert [a for a, _ in calls if a[:3] == ["modal", "app", "stop"]] == [["modal", "app", "stop", "-y", "ap-1"]]
    assert all(kw.get("stop_on") == runner.PREEMPTION_MARKER for a, kw in calls if a[:2] == ["modal", "run"])
    # the stop's list, stop and confirming list each have a timeout; the teardown's own app check is as before
    assert [kw.get("timeout") for a, kw in calls if a[:3] in (["modal", "app", "list"], ["modal", "app", "stop"])] == \
        [runner.PREFLIGHT_TIMEOUT_S] * 3 + [None]
    logs = [p.read_text() for p in (tmp_path / "logs").glob("*-validate-T4-*.log")]
    hit = [t for t in logs if runner.PREEMPTION_MARKER in t]
    assert len(logs) == 3 and len(hit) == 1
    assert "stopped on preemption" in hit[0] and "loading model" in hit[0] and "--- stderr" in hit[0]
    # an item that is not registered is not watched for the line: its child runs as before
    seen = []
    _run_plan(P.Plan("one", [P.Item("cold", "T4", S.PRIMARY_MODEL, 3)]), 1.0,
              lambda argv, **kw: seen.append(kw) or _fake()(argv, **kw), tmp_path)
    assert seen and not any("stop_on" in kw for kw in seen)


@pytest.mark.usefixtures("b18a_ready")
@pytest.mark.parametrize("elapsed_s", [100.0, 1e7])
def test_preemption_booking_is_elapsed_times_rate_never_above_the_budget(tmp_path, monkeypatch, elapsed_s):
    """Spec 04 AC-4: the early stop books min(budget_i, elapsed_s x _wall_rate(it)), not the child's reported cost and
    never more than the item's budget; the other items book what they report (0.10 each)."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    now = [1000.0]
    monkeypatch.setattr(runner.time, "monotonic", lambda: now[0])
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 2})))
    ran, calls = [], []

    def advance():
        now[0] += elapsed_s

    _run_plan(plan, 15.0, _preempt_fake(tmp_path, ran, calls, advance=advance), tmp_path)
    assert ran == [("T4", 0), ("T4", 1), ("T4", 2)]
    argv = next(a for a, _ in calls if a[:2] == ["modal", "run"])
    budget_i = float(argv[argv.index("--budget-usd") + 1])
    rate = runner._wall_rate(plan.items[0])
    want = min(budget_i, elapsed_s * rate)
    assert want == (elapsed_s * rate if elapsed_s < 1000 else budget_i) and (elapsed_s * rate < budget_i) == \
        (elapsed_s < 1000)  # both branches of the min are exercised
    led = json.loads((tmp_path / "spend_ledger.json").read_text())["sessions"]
    rows = [x["usd"] for x in led if x["session"] == plan.name]
    assert rows[0] == pytest.approx(want, abs=1e-4) and rows[0] <= budget_i  # the ledger stores 4 decimals
    assert runner.ledger_session_total(plan.name, tmp_path / "spend_ledger.json") == pytest.approx(want + 0.20, abs=1e-4)


@pytest.mark.usefixtures("b18a_ready")
@pytest.mark.parametrize("child, exc", [(_CHILD_HANGS, subprocess.TimeoutExpired), (_CHILD_CTRL_C, KeyboardInterrupt)],
                         ids=["timeout", "ctrl_c"])
def test_wall_limit_and_interrupt_of_a_watched_child_book_the_full_budget_and_end_the_session(tmp_path, monkeypatch,
                                                                                               child, exc):
    """Spec 04 AC-5: a registered item's child, now read as it runs, still behaves as before on the wall limit and on
    Ctrl-C: the child is killed, the item's full budget is booked, the log is written as today (the timeout keeps the
    output so far), and the exception ends the session (no next item)."""
    import os

    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    monkeypatch.setenv("CB_TEST_PIDFILE", str(tmp_path / "child.pid"))
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 2})))
    ran, calls = [], []
    with pytest.raises(exc):
        _run_plan(plan, 15.0, _preempt_fake(tmp_path, ran, calls, child=child, timeout=1.0), tmp_path)
    assert ran == [("T4", 0)]
    argv = next(a for a, _ in calls if a[:2] == ["modal", "run"])
    budget_i = float(argv[argv.index("--budget-usd") + 1])
    assert runner.ledger_session_total(plan.name, tmp_path / "spend_ledger.json") == pytest.approx(budget_i)
    (log,) = [p.read_text() for p in (tmp_path / "logs").glob("*-validate-T4-*.log")]
    assert log.startswith(f"[{exc.__name__}]") and ("started" in log) == (exc is subprocess.TimeoutExpired)
    pid = int((tmp_path / "child.pid").read_text())
    with pytest.raises(ProcessLookupError):  # killed and reaped
        os.kill(pid, 0)
    assert not [a for a, _ in calls if a[:3] == ["modal", "app", "stop"]]  # only the teardown, as today
    assert calls[-2][0][0] == "bash" and calls[-1][0][:4] == ["modal", "app", "list", "--json"]


def test_run_child_returns_like_subprocess_run_without_the_stop_line():
    """runner.run_child with stop_on: a child that never prints a line starting with the marker runs to its end and
    returns its rc, stdout and stderr as subprocess.run does; a line that only contains the marker does not stop it."""
    code = ("import sys\nprint('out')\nprint('note: " + runner.PREEMPTION_MARKER + " elsewhere')\n"
            "print('err', file=sys.stderr)\nsys.exit(3)\n")
    res = runner.run_child([sys.executable, "-c", code], capture_output=True, text=True, timeout=30,
                           stop_on=runner.PREEMPTION_MARKER)
    assert (res.returncode, res.stderr, res.stopped) == (3, "err\n", False)
    assert res.stdout == f"out\nnote: {runner.PREEMPTION_MARKER} elsewhere\n"


def test_run_child_is_not_stopped_by_the_phrase_mid_line():
    """Spec 04 fix round 1: only a line that starts with the marker (Modal's real line) stops the child; a line that
    merely contains the phrase after other text runs on to the child's own end."""
    code = ("import time\nprint('note: " + runner.PREEMPTION_MARKER + "', flush=True)\ntime.sleep(1)\n"
            "print('done', flush=True)\n")
    res = runner.run_child([sys.executable, "-c", code], capture_output=True, text=True, timeout=30,
                           stop_on=runner.PREEMPTION_MARKER)
    assert (res.returncode, res.stopped) == (0, False)
    assert res.stdout == f"note: {runner.PREEMPTION_MARKER}\ndone\n"


@pytest.mark.usefixtures("b18a_ready")
@pytest.mark.parametrize("mode", ["stop_rc", "still_live", "list_timeout", "not_list"])
def test_preemption_app_stop_that_fails_or_is_unconfirmed_ends_the_session(tmp_path, monkeypatch, mode):
    """Spec 04 fix round 2 (I1): when the item's app cannot be stopped (`app stop -y` fails) or its stop cannot be
    confirmed (it is still listed live, or the re-listing times out or is not a list of apps), the session ends with
    AbortRule before the next item; the item's booking and its container_change exclusion are already recorded."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    now = [1000.0]
    monkeypatch.setattr(runner.time, "monotonic", lambda: now[0])
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 2})))
    ran, calls, msgs = [], [], []

    def advance():
        now[0] += 100.0

    with pytest.raises(A.AbortRule, match="preemption stop"):
        runner.run_plan(plan, 15.0, run=_preempt_fake(tmp_path, ran, calls, advance=advance, mode=mode),
                        log=msgs.append, out_dir=tmp_path)
    assert ran == [("T4", 0)]  # no next item
    doc = json.loads(runner.measurement_path(S.PRIMARY_MODEL, tmp_path).read_text())
    assert [(e["load"], e["reason"]) for e in doc["gpus"]["T4"]["validation"]] == \
        [(ld, "container_change") for ld in S.VALIDATION_LOADS]
    rate = runner._wall_rate(plan.items[0])
    assert runner.ledger_session_total(plan.name, tmp_path / "spend_ledger.json") == pytest.approx(100 * rate, abs=1e-4)
    assert not any(m.startswith("PREEMPTED") for m in msgs)  # never logged as stopped
    assert calls[-2][0][0] == "bash"  # the teardown and its app check still ran


def test_preemption_stops_only_the_items_own_app():
    """Spec 04 fix round 2 (M4): stop_item_app matches the item's app by its exact name: another GPU's live
    capacitybench app, and one whose name only starts with the item's, are never stopped."""
    calls = []
    run = _preempt_fake(Path("."), [], calls)
    assert runner.stop_item_app(P.b18a_item("T4", 0), run) == ["ap-1"]
    assert [a for a, _ in calls if a[:3] == ["modal", "app", "stop"]] == [["modal", "app", "stop", "-y", "ap-1"]]


@pytest.mark.usefixtures("b18a_ready")
def test_preemption_after_the_records_were_stored_keeps_them(tmp_path, monkeypatch):
    """Spec 04 fix round 2 (M5): the preemption line arrives after the container stored every load: no exclusion stub,
    its records stand (no replacement), its app is stopped, it is booked at elapsed x rate, and the session goes on."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    now = [1000.0]
    monkeypatch.setattr(runner.time, "monotonic", lambda: now[0])
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 2})))
    ran, calls, msgs = [], [], []

    def advance():
        now[0] += 100.0

    runner.run_plan(plan, 15.0, run=_preempt_fake(tmp_path, ran, calls, advance=advance, store=True),
                    log=msgs.append, out_dir=tmp_path)
    assert ran == [("T4", 0), ("T4", 1)]  # not excluded: no replacement
    doc = json.loads(runner.measurement_path(S.PRIMARY_MODEL, tmp_path).read_text())
    assert not any(e.get("excluded") for e in doc["gpus"]["T4"]["validation"])
    assert [a for a, _ in calls if a[:3] == ["modal", "app", "stop"]] == [["modal", "app", "stop", "-y", "ap-1"]]
    rate = runner._wall_rate(plan.items[0])
    assert runner.ledger_session_total(plan.name, tmp_path / "spend_ledger.json") == \
        pytest.approx(100 * rate + 0.10, abs=1e-4)
    assert any(m.startswith("PREEMPTED") and "records were stored before" in m for m in msgs)


@pytest.mark.usefixtures("b18a_ready")
def test_preemption_books_the_app_stop_interval_within_the_budget(tmp_path, monkeypatch):
    """Spec 04 fix round 2 (M1, ruling): the time from the kill to the confirmed app stop is booked too, at the same
    rate, as a second ledger row, and the item's total never passes its budget."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    now = [1000.0]
    monkeypatch.setattr(runner.time, "monotonic", lambda: now[0])
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 2})))
    ran, calls = [], []
    inner = _preempt_fake(tmp_path, ran, calls, advance=lambda: now.__setitem__(0, now[0] + 100.0))

    def run(argv, **kw):
        if argv[:3] == ["modal", "app", "stop"]:
            now[0] += 30.0  # the stop takes 30 s
        return inner(argv, **kw)

    _run_plan(plan, 15.0, run, tmp_path)
    rate = runner._wall_rate(plan.items[0])
    rows = [x["usd"] for x in json.loads((tmp_path / "spend_ledger.json").read_text())["sessions"]]
    assert rows[:2] == [pytest.approx(100 * rate, abs=1e-4), pytest.approx(30 * rate, abs=1e-4)]


def test_run_child_kills_the_childs_process_group_on_the_line(tmp_path):
    """Spec 04 fix round 2 (M6): the child runs in its own process group, and a preemption stop kills the group, so a
    process the child started does not outlive it."""
    import os
    import time

    pidfile = tmp_path / "grandchild.pid"
    code = ("import subprocess, sys, time\n"
            "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"open({str(pidfile)!r}, 'w').write(str(g.pid))\n"
            f"print({_MODAL_PREEMPTED!r}, flush=True)\ntime.sleep(60)\n")
    t0 = time.monotonic()
    res = runner.run_child([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                           stop_on=runner.PREEMPTION_MARKER)
    assert res.stopped and time.monotonic() - t0 < 30
    gpid = int(pidfile.read_text())
    for _ in range(50):  # reaped by init once its parent is gone
        try:
            os.kill(gpid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the grandchild outlived the preemption stop")


def test_run_child_reader_never_dies_silently(monkeypatch):
    """Spec 04 fix round 2 (M3): undecodable bytes are replaced, not fatal; a reader that fails leaves a note in that
    stream's text (which reaches the saved log) instead of dying silently."""
    code = "import sys\nsys.stdout.buffer.write(b'bad \\xff byte\\n')\nsys.stdout.flush()\nprint('after')\n"
    res = runner.run_child([sys.executable, "-c", code], capture_output=True, text=True, timeout=30,
                           stop_on=runner.PREEMPTION_MARKER)
    assert res.returncode == 0 and res.stdout == "bad \ufffd byte\nafter\n"
    real = subprocess.Popen

    class Boom:  # a stdout whose reading fails after one line
        def __init__(self, f):
            self.buffer = f.buffer

        def __iter__(self):
            yield "first\n"
            raise OSError("boom")

    def popen(*a, **k):
        proc = real(*a, **k)
        proc.stdout = Boom(proc.stdout)
        return proc

    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    res = runner.run_child([sys.executable, "-c", "print('x')"], capture_output=True, text=True, timeout=30,
                           stop_on=runner.PREEMPTION_MARKER)
    assert res.stdout.startswith("first\n") and "reading the child's stdout failed: OSError('boom')" in res.stdout


@pytest.mark.usefixtures("b18a_ready")
def test_registered_children_run_unbuffered(tmp_path, monkeypatch):
    """Spec 04 fix round 2 (M2): a registered item's child gets PYTHONUNBUFFERED=1, so `modal run` writes the
    preemption line when it prints it; other items' children get the environment as before."""
    import os

    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    seen, ok = [], _b18a_fake(tmp_path, [])

    def run(argv, env=None, **kw):
        if argv[:2] == ["modal", "run"]:
            seen.append((argv[2].split("::")[1], env.get("PYTHONUNBUFFERED")))
        return ok(argv, env=env, **kw)

    _run_plan(P.b18a_plan(str(_power_json(tmp_path, {"T4": 1}))), 15.0, run, tmp_path)
    _run_plan(P.Plan("one", [P.Item("cold", "T4", S.PRIMARY_MODEL, 3)]), 1.0,
              lambda argv, env=None, **kw: (seen.append(("cold", env.get("PYTHONUNBUFFERED")))
                                            if argv[:2] == ["modal", "run"] else None) or _fake()(argv, **kw),
              tmp_path / "cold")
    assert seen == [("validate", "1"), ("cold", None)] and "PYTHONUNBUFFERED" not in os.environ


def _budget_of_first_run(calls):
    argv = next(a for a in calls if a[:2] == ["modal", "run"])
    return float(argv[argv.index("--budget-usd") + 1])


@pytest.mark.parametrize("rc", [1, 0])
def test_unknown_cost_books_the_items_worst_case_budget(tmp_path, rc):
    """Spec 04 item 3: a child that printed no CB_COST_USD line (it died before its final print, or exited 0 without
    it) is charged and booked its item's worst case budget_i, as the wall-limit branch does, not the plan's estimate."""
    calls = []
    plan = P.Plan("one", [P.Item("cold", "T4", S.PRIMARY_MODEL, 3)])
    if rc:
        with pytest.raises(RuntimeError, match="failed"):
            _run_plan(plan, 1.0, _fake(cost="", modal_rc=rc, modal_err="boom", calls=calls), tmp_path)
    else:
        _run_plan(plan, 1.0, _fake(cost="", calls=calls), tmp_path)
    budget_i = _budget_of_first_run(calls)
    assert budget_i > plan.items[0].cost_usd()  # the worst case, above the estimate booked before
    assert runner.ledger_session_total(plan.name, tmp_path / "spend_ledger.json") == pytest.approx(budget_i, abs=1e-4)


@pytest.mark.usefixtures("b18a_ready")
def test_unknown_cost_of_a_failed_registered_child_books_its_budget(tmp_path, monkeypatch):
    """Spec 04 item 3: a registered child that reached a GPU and then failed without a CB_COST_USD line is excluded as
    before (did_not_start, replaced once) and books its budget_i; a child that printed its cost books that cost."""
    monkeypatch.setattr(runner, "build_validation_profiles", lambda *a: None)
    plan = P.b18a_plan(str(_power_json(tmp_path, {"T4": 2})))
    ran, calls = [], []
    ok = _b18a_fake(tmp_path, ran)

    def run(argv, env=None, **kw):
        calls.append(list(argv))
        if argv[:2] == ["modal", "run"] and argv[argv.index("--container-index") + 1] == "0":
            ran.append(("T4", 0))
            return _Done("", 1, S.B18A_PROBE_MARKER + " us-west\nboom\n")  # died before its final print
        return ok(argv, env=env, **kw)

    _run_plan(plan, 15.0, run, tmp_path)
    assert ran == [("T4", 0), ("T4", 1), ("T4", 2)]
    doc = json.loads(runner.measurement_path(S.PRIMARY_MODEL, tmp_path).read_text())
    assert {e["reason"] for e in doc["gpus"]["T4"]["validation"] if e["container_index"] == 0} == {"did_not_start"}
    rows = [x["usd"] for x in json.loads((tmp_path / "spend_ledger.json").read_text())["sessions"]
            if x["session"] == plan.name]
    assert rows[0] == pytest.approx(_budget_of_first_run(calls), abs=1e-4)
    assert runner.ledger_session_total(plan.name, tmp_path / "spend_ledger.json") == \
        pytest.approx(_budget_of_first_run(calls) + 0.20, abs=1e-4)
