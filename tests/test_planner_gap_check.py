"""Spec 07: the planner gap check (analysis/planner_gap_check.py)."""
import pytest

from analysis import planner_gap_check as pg
from capacitybench import analytic, generate_v2, grade
from capacitybench.schema import GapModel, Targets


@pytest.fixture
def rerank_gap() -> GapModel:
    return generate_v2.profile_models("rerank-std", generate_v2.REPO / "data/v2/profiles_rebuilt.json")["gap_model"]


@pytest.fixture
def small_gap_task(tiny_task):
    return tiny_task.model_copy(update={"gap_model": GapModel(median_ms=20.0, scale=0.2, df=8.0, lo_ms=10.0,
                                                              cap_ms=40.0)})


# ---- AC-1: the variant terms


def test_quantile_v2_from_the_tasks_own_gap_model(tiny_task, rerank_gap):
    t = tiny_task.model_copy(update={"gap_model": rerank_gap})
    med = rerank_gap.median_ms
    for n, want in ((1, 75.0), (2, 78.9), (4, 82.7), (8, 86.4), (16, 90.3)):
        assert med + pg.term(t, "V2", n) == pytest.approx(want, abs=0.1)
    assert pg.term(t, "V2", 19) == pg.term(t, "V2", 30)
    assert pg.term(t, "V2", 19) > pg.term(t, "V2", 18)


def test_quantile_v1_is_the_gaps_p90(tiny_task, rerank_gap):
    t = tiny_task.model_copy(update={"gap_model": rerank_gap})
    assert pg.gap_quantile(rerank_gap, 0.9) == pytest.approx(82.04, abs=0.05)
    assert pg.term(t, "V1", 1) == pg.term(t, "V1", 16) == pytest.approx(82.04 - rerank_gap.median_ms, abs=0.05)
    assert pg.term(t, "V0", 8) == 0.0


def test_quantile_is_clipped_to_the_gap_range():
    gm = GapModel(median_ms=50.0, scale=1.0, df=8.0, lo_ms=10.0, cap_ms=60.0)
    assert pg.gap_quantile(gm, 0.99) == 60.0
    assert pg.gap_quantile(gm, 0.5) == pytest.approx(50.0)


def test_no_gap_model_gives_a_zero_term(tiny_task):
    for v in pg.VARIANTS:
        for n in (1, 4, 30):
            assert pg.term(tiny_task, v, n) == 0.0


# ---- AC-2: the adoption rule


def test_rule_tie_within_001_goes_to_v0():
    cells = ["a", "b"]
    out = pg.adopt({"V0": [0.80, 0.80], "V1": [0.805, 0.805], "V2": [0.81, 0.81]}, cells)
    assert out["v_star"] == "V0" and out["decision"] == "V0" and out["bound"] is None


def test_rule_tie_between_v1_and_v2_goes_to_v1():
    cells = ["a", "b", "c"]
    out = pg.adopt({"V0": [0.5, 0.5, 0.5], "V1": [0.8, 0.8, 0.8], "V2": [0.805, 0.805, 0.805]}, cells)
    assert out["v_star"] == "V1"
    assert out["bound"] == pytest.approx(0.3)
    assert out["decision"] == "V1"


def test_rule_better_variant_with_bound_not_above_zero_is_not_adopted():
    # S_V1 - S_V0 = 0.5, but half the resamples draw cell b twice: the 10th percentile is 0
    out = pg.adopt({"V0": [0.0, 0.0], "V1": [1.0, 0.0], "V2": [0.0, 0.0]}, ["a", "b"])
    assert out["v_star"] == "V1"
    assert out["bound"] == 0.0
    assert out["decision"] == "V0"


def test_rule_hand_built_bootstrap_bound():
    # constant paired difference: every resample's mean is that constant
    assert pg.bootstrap_lower([0.25, 0.25, 0.25, 0.25], ["x", "x", "y", "z"]) == pytest.approx(0.25)
    # cell clusters, not tasks: cell a has three tasks at 1, cell b one at 0. A resample is {a,a}: 1, {a,b}: 0.75,
    # {b,b}: 0, with probabilities 1/4, 1/2, 1/4, so the 10th percentile of 10,000 resamples is 0.
    assert pg.bootstrap_lower([1.0, 1.0, 1.0, 0.0], ["a", "a", "a", "b"]) == 0.0
    # deterministic: default_rng(0), cells in sorted order, so input order does not matter
    d, c = [0.3, -0.1, 0.2, 0.05, 0.0], ["c", "a", "b", "a", "c"]
    b1 = pg.bootstrap_lower(d, c)
    assert b1 == pg.bootstrap_lower(d[::-1], c[::-1])
    assert -0.1 <= b1 <= 0.3


# ---- AC-3: agreement with the registered planner


def _tasks(tiny_task, small_gap_task):
    tight = tiny_task.model_copy(update={"targets": Targets(p95_ms=1.0, idle_budget_usd=0.05)})
    gap_rearm = small_gap_task.model_copy(update={"rearm_ms": 30.0})
    return [tiny_task, small_gap_task, tight, gap_rearm]


def test_v0_matches_the_registered_planner(tiny_task, small_gap_task):
    for t in _tasks(tiny_task, small_gap_task):
        rows = pg.planner_rows(t)
        assert pg.choose(t, rows, "V0")[0] == analytic.queueing_planner_v2(t, analytic.PLANNER_MARGIN)


def test_zero_term_variants_reproduce_v0_registered(tiny_task, small_gap_task, monkeypatch):
    for t in _tasks(tiny_task, small_gap_task):
        rows = pg.planner_rows(t)
        v0 = pg.choose(t, rows, "V0")[0]
        if t.gap_model is None:
            assert pg.choose(t, rows, "V1")[0] == v0 and pg.choose(t, rows, "V2")[0] == v0
    monkeypatch.setattr(pg, "term", lambda task, variant, n: 0.0)
    for t in _tasks(tiny_task, small_gap_task):
        rows = pg.planner_rows(t)
        want = analytic.queueing_planner_v2(t, analytic.PLANNER_MARGIN)
        assert all(pg.choose(t, rows, v)[0] == want for v in pg.VARIANTS)


def test_tail_terms_never_add_registered_feasible_configs(small_gap_task):
    rows = pg.planner_rows(small_gap_task)
    v0 = {r.config for r in rows if pg.feasible(small_gap_task, r, "V0")}
    for v in ("V1", "V2"):
        assert {r.config for r in rows if pg.feasible(small_gap_task, r, v)} <= v0


# ---- AC-4: no held-out seed in the measure phase


def test_measure_never_simulates_heldout_seeds(tiny_task_with_oracle, monkeypatch):
    t = tiny_task_with_oracle.model_copy(update={"gap_model": GapModel(median_ms=20.0, scale=0.2, df=8.0,
                                                                     lo_ms=10.0, cap_ms=40.0)})
    real = grade.evaluate
    seen = []

    def guarded(task, config, seeds, **kw):
        bad = set(seeds) & set(task.heldout_seeds)
        assert not bad, f"held-out seeds simulated: {bad}"
        seen.extend(seeds)
        return real(task, config, seeds, **kw)

    monkeypatch.setattr(grade, "evaluate", guarded)
    row = pg.measure(t)
    assert set(seen) == set(pg.scoring_seeds(t)) | set(t.validation_seeds)
    assert set(row["choices"]) == set(pg.VARIANTS)
    assert "heldout" not in str(row)


def test_measure_refuses_out_of_scope_tasks(tiny_task_with_oracle):
    from capacitybench.schema import HandlerModel
    with pytest.raises(SystemExit):
        pg.measure(tiny_task_with_oracle.model_copy(update={"handler_model": HandlerModel()}))
    strag = GapModel(median_ms=20.0, scale=0.2, df=8.0, lo_ms=10.0, cap_ms=40.0, straggler_p=0.1)
    with pytest.raises(SystemExit):
        pg.measure(tiny_task_with_oracle.model_copy(update={"gap_model": strag}))


def test_scoring_seeds_are_fresh(tiny_task):
    s = pg.scoring_seeds(tiny_task)
    assert len(s) == 5 and len(set(s)) == 5
    used = {tiny_task.dev_seed, *tiny_task.oracle_seeds, *tiny_task.heldout_seeds, *tiny_task.validation_seeds}
    assert not set(s) & used


# ---- re-run options: --namespace, --seed, --out

def _stub_main(monkeypatch, calls):
    class _St:
        def __init__(self, s):
            self.slot, self.task, self.attempts = s, None, 1

    class _Slot:
        index, name, scenario, profile, tightness = 0, "s0", "sc", "rerank-std", 1

    def fake_slots(replicates, namespace, profiles):
        calls["namespace"] = namespace
        return [_Slot()]

    def fake_generate(main, reserve, seed, out, log_path, workers, sampler):
        calls["seed"] = seed
        calls["out"] = out
        log_path.write_text("")
        return {"states": [_St(main[0])]}

    monkeypatch.setattr(pg.generate_v2, "main_slots_v2b", fake_slots)
    monkeypatch.setattr(pg.generate, "generate", fake_generate)
    monkeypatch.setattr(pg.tune_v2, "sampler_for", lambda *a, **k: None)


def test_cli_defaults_reproduce_the_devg2_run(tmp_path, monkeypatch):
    calls = {}
    _stub_main(monkeypatch, calls)
    monkeypatch.setattr(pg, "OUT", tmp_path / "default")
    assert pg.main(["--workers", "1"]) == 0
    assert calls["namespace"] == "devg2" and calls["seed"] == 3002
    assert calls["out"] == tmp_path / "default" / "tasks_gap.jsonl"
    import json
    d = json.loads((tmp_path / "default" / "summary.json").read_text())
    assert (d["namespace"], d["seed"]) == ("devg2", 3002)


def test_cli_namespace_seed_out_are_threaded_through(tmp_path, monkeypatch):
    import json
    calls = {}
    _stub_main(monkeypatch, calls)
    out = tmp_path / "custom"
    assert pg.main(["--workers", "1", "--namespace", "devg3", "--seed", "3003", "--out", str(out)]) == 0
    assert calls["namespace"] == "devg3" and calls["seed"] == 3003
    assert calls["out"] == out / "tasks_gap.jsonl"
    d = json.loads((out / "summary.json").read_text())
    assert (d["namespace"], d["seed"]) == ("devg3", 3003)
    assert (out / "summary.md").exists()
