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
    l4 = P.O3_BILLED_S * (0.000206 + 0.00004396)  # 150 s
    assert t4 == pytest.approx(0.019396)
    assert plan.cost_usd() == pytest.approx(t4 + l4)
    assert plan.breakdown() == {"cold": pytest.approx(t4), "o3": pytest.approx(l4)}
    assert plan.per_gpu()["L4"] == pytest.approx(l4)


def test_point_seconds_and_latency_estimate():
    # 1 ms forward: warm = 20 iterations = 20 ms, timed = 2 layers x max(5 ms, min(300 ms, 10 s))
    assert P.point_seconds(0.001) == pytest.approx(0.02 + 2 * 0.3)
    # 100 ms forward: warm = min(2 s, 2 s) = 2 s, timed = 2 x min(30 s, 10 s)
    assert P.point_seconds(0.1) == pytest.approx(2.0 + 20.0)
    # 10 s forward: 20 s warm-up + 100 s timed would be 120 s, but each point is capped at 60 s
    assert P.point_seconds(10.0) == pytest.approx(60.0)
    assert P.est_latency_s("T4", S.PRIMARY_MODEL, 1, 256) > 0


def test_default_plan_about_20_dollars_and_split_into_sessions():
    plan = P.build_plan()
    assert 18.0 <= plan.cost_usd() <= 25.0
    assert {i.gpu for i in plan.items} == set(S.DEFAULT_GPUS)
    sweeps = {(i.gpu, i.model): i.count for i in plan.items if i.kind == "sweep"}
    assert len(sweeps) == 15
    assert all(n == (5 if g in ("A100-40GB", "L40S") else 3) for (g, _), n in sweeps.items())
    assert all(i.count == 10 for i in plan.items if i.kind == "cold")
    assert sum(1 for i in plan.items if i.kind == "o3") == 5 and sum(1 for i in plan.items if i.kind == "validate") == 5
    assert not {"A100-80GB", "H100"} & {i.gpu for i in plan.items}
    assert not any(i.region for i in plan.items)
    sessions = plan.split(S.SESSION_CAP_USD)
    assert all(s.cost_usd() <= S.SESSION_CAP_USD for s in sessions) and len(sessions) >= 2
    assert sum(len(s.items) for s in sessions) == len(plan.items)
    with pytest.raises(P.BudgetExceeded):
        plan.split(1.0)  # a single sweep item exceeds a $1 session


def test_h100_and_pinned_control_are_optional_extras():
    base = P.build_plan().cost_usd()
    h100 = P.build_plan(gpus=S.DEFAULT_GPUS + ("H100",)).cost_usd() - base
    assert 6.0 <= h100 <= 11.0  # about +$9.5 in the design report
    pinned = P.build_plan(pinned_control=True)
    ctrl = [i for i in pinned.items if i.region]
    assert [i.kind for i in ctrl] == ["sweep", "o3"] and all(i.gpu == "T4" for i in ctrl)
    assert ctrl[0].cost_usd() == pytest.approx(ctrl[0].seconds() * P.price_per_s("T4") * 1.75)
    assert P.price_per_s("T4", 1.75) == pytest.approx(0.00019396 * 1.75)


def test_pilot_plan_t4_and_a100():
    plan = P.pilot_plan()
    assert {i.gpu for i in plan.items} == {"T4", "A100-40GB"}
    assert {i.model for i in plan.items} == {S.PRIMARY_MODEL}
    assert [i.kind for i in plan.items if i.gpu == "T4"] == ["sweep", "cold", "o3", "validate"]
    assert all(i.count == 1 and i.dense for i in plan.items if i.kind == "sweep")
    assert 1.5 <= plan.cost_usd() <= 3.5


def test_embedder_sweep_is_one_512_token_passage_per_call():
    g = P.sweep_grids("bge-m3", dense=False)
    assert list(g) == [512] and max(g[512]) <= 64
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
    P.BudgetGuard(5.0).check_estimate(P.pilot_plan())


def test_guard_session_and_total_caps():
    with pytest.raises(ValueError):
        P.BudgetGuard(15.01)  # session cap $15
    g = P.BudgetGuard(15.0, prior_total_usd=48.0)
    with pytest.raises(P.BudgetExceeded):  # $50 total
        g.charge("A100-40GB", 4000)
    with pytest.raises(P.BudgetExceeded):
        P.BudgetGuard(15.0, prior_total_usd=45.0).check_estimate(P.build_plan().split(15)[0])
    assert P.BudgetGuard(15.0, prior_total_usd=48.0).remaining_usd() == pytest.approx(2.0)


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
    def __init__(self, out="", rc=0):
        self.stdout, self.stderr, self.returncode = out, "", rc


def _run_plan(plan, budget, fake_run, tmp_path, **kw):
    return runner.run_plan(plan, budget, run=fake_run, log=lambda *_: None, out_dir=tmp_path, **kw)


def test_run_plan_charges_reported_cost_aborts_and_tears_down(tmp_path):
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        return _Done("CB_COST_USD=2.90\n") if argv[0] == "modal" else _Done()

    with pytest.raises(P.BudgetExceeded):  # first item reports 2.90 of a 3.0 budget; the second pushes it over
        _run_plan(P.pilot_plan(), 3.0, fake_run, tmp_path)
    assert calls[-1][0] == "bash" and calls[-1][1].endswith("scripts/modal_teardown.sh")
    assert sum(1 for c in calls if c[0] == "modal") == 2
    assert runner.ledger_total(tmp_path / "spend_ledger.json") > 2.9  # recorded even on abort


def test_run_plan_refuses_over_estimate_before_running_anything(tmp_path):
    calls = []
    with pytest.raises(P.BudgetExceeded):
        _run_plan(P.pilot_plan(), 0.5, lambda *a, **k: calls.append(a), tmp_path)
    assert calls == []


def test_run_plan_stops_on_total_cap_from_ledger(tmp_path):
    runner.ledger_add("earlier", 49.0, tmp_path / "spend_ledger.json")
    with pytest.raises(P.BudgetExceeded):
        _run_plan(P.pilot_plan(), 3.0, lambda *a, **k: _Done(), tmp_path)


def test_teardown_failure_aborts(tmp_path):
    def fake_run(argv, **kw):
        return _Done("boom", rc=1) if argv[0] == "bash" else _Done("CB_COST_USD=0.1\n")

    plan = P.Plan("one", [P.Item("cold", "T4", S.PRIMARY_MODEL, 3)])
    with pytest.raises(A.AbortRule, match="teardown"):
        _run_plan(plan, 1.0, fake_run, tmp_path)


def test_a100_schedule_failure_aborts(tmp_path):
    plan = P.Plan("a100", [P.Item("cold", "A100-40GB", S.PRIMARY_MODEL, 3)])
    with pytest.raises(A.AbortRule, match="scheduled"):
        _run_plan(plan, 3.0, lambda argv, **k: _Done("", rc=1) if argv[0] == "modal" else _Done(), tmp_path)

    def timeout_run(argv, **kw):
        if argv[0] == "modal":
            raise subprocess.TimeoutExpired(argv, 1)
        return _Done()

    with pytest.raises(A.AbortRule, match="scheduled"):
        _run_plan(plan, 3.0, timeout_run, tmp_path)


def test_combo_commands_set_env_budget_region():
    cmds = runner.combo_commands(P.pilot_plan(), 3.0)
    assert all(c["env"]["CB_MODEL"] == S.PRIMARY_MODEL for c in cmds)
    assert {c["env"]["CB_GPU"] for c in cmds} == {"T4", "A100-40GB"}
    assert "--dense" in cmds[0]["argv"] and "--budget-usd" in cmds[0]["argv"]
    assert [c["argv"][2].split("::")[1] for c in cmds[:4]] == ["sweep", "cold", "o3", "validate"]
    pinned = runner.combo_commands(P.build_plan(gpus=("T4",), pinned_control=True), 15.0)[-1]
    assert pinned["env"]["CB_REGION"] == "us-east" and pinned["argv"][-1].endswith("pinned")


def test_run_plan_cli_dry_run_runs_nothing(capsys):
    from modal_profiling import run_plan

    assert run_plan.main(["--pilot", "--budget-usd", "3", "--dry-run"]) == 0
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
    m["gpus"]["T4"]["validation"] = [{"ok": False}]
    m["gpus"]["L4"] = {"validation": [{"ok": False}]}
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
    assert "region" not in {k.arg for _, d in _modal_decorator_calls(src) for k in d.keywords}  # only via **REGION_KW
    assert 'os.environ.get("CB_REGION")' in src and src.count("**REGION_KW") >= 4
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
    stubmod.method = stubmod.enter = lambda *a, **k: (lambda f: f)
    stubmod.batched = lambda **k: (lambda f: f)
    monkeypatch.setitem(sys.modules, "modal", stubmod)
    monkeypatch.setenv("CB_GPU", "L4")
    monkeypatch.delitem(sys.modules, "profile_modal", raising=False)
    monkeypatch.syspath_prepend(str(ROOT / "modal_profiling"))
    import importlib

    pm = importlib.import_module("profile_modal")
    assert pm.GPU == "L4" and pm.MODEL_KEY == S.PRIMARY_MODEL
    assert pm.stats([1, 2, 3, 4, 5])["median"] == 3
    sys.modules.pop("profile_modal", None)
