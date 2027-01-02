"""R5 set-level diagnostics (v2b plan Task 5)."""
from capacitybench import generate as gen
from capacitybench import search
from capacitybench import set_diagnostics as sd
from capacitybench.schema import Config, ConfigSpace, OracleResult, Targets, TaskSpec, TrafficSpec

KEYS = ("gpu", "max_batch_size", "wait_ms", "min_containers", "buffer_containers", "max_containers", "scaledown_window_s")


def test_r5_thresholds_exact():
    assert sd.R5 == {"gamma_max": 0.60, "fixed_template_max": 0.30, "off_template_min": 0.25,
                     "gpu_max_share": 0.50, "gpu_effective_min": 3.0, "distinct_min": 40}


def _m(**kw):
    base = dict(template_probe_mean=0.60, gamma=0.60, fstar="template_probe", family_means={m: 0.1 for m in sd.shortcut_gate.MEMBERS}, family_missing={}, fixed_template_mean=0.30, distinct_oracle_configs=40, check_rc=0,
                off_template_share={k: 0.25 for k in sd.TEMPLATE_VALUES},
                gpu_share={"T4": 0.2, "L4": 0.3, "A10": 0.2, "A100-40GB": 0.3})
    base.update(kw); return base


def test_r5_verdict_boundaries_inclusive():
    assert all(sd.r5_verdict(_m()).values())
    assert not sd.r5_verdict(_m(gamma=0.6001))["gamma"]
    assert sd.r5_verdict(_m(template_probe_mean=0.99))["gamma"]  # template_probe alone no longer gates; Gamma does
    assert not sd.r5_verdict(_m(fixed_template_mean=0.3001))["fixed_template"]
    assert not sd.r5_verdict(_m(distinct_oracle_configs=39))["distinct"]
    v = sd.r5_verdict(_m(off_template_share={**{k: 0.25 for k in sd.TEMPLATE_VALUES}, "max_containers": 0.2499}))
    assert not v["off_max_containers"] and v["off_wait_ms"]
    assert not sd.r5_verdict(_m(check_rc=1))["acceptance"]


def _family(tasks, **over):
    ids = [t.task_id for t in tasks]
    return {m: {i: over.get(m, 0.1) for i in ids} for m in ("naive", "over_provision", "heuristic", "random_uniform",
            "fixed_template", "reference_rule", "template_probe", "template_probe_long", "constant_loco")}


def _tasks_with_oracles(cfgs):
    gpus = gen.load_profiles(gen.PROFILES_PATH)["embed-small"]
    out = []
    for i, vals in enumerate(cfgs):
        tid = f"hand-{['steady', 'burst'][i % 2]}-embed-small-t{[0.8, 1.0][i // 2 % 2]}-k0-a{i}"
        out.append(TaskSpec(task_id=tid, scenario=["steady", "burst"][i % 2], profile="embed-small", gpus=gpus,
                            traffic=TrafficSpec(kind="steady", base_rps=20.0),
                            targets=Targets(p95_ms=10_000.0, idle_budget_usd=10.0), space=ConfigSpace(),
                            oracle=OracleResult(config=Config(**dict(zip(KEYS, vals))), oracle_cost_usd=1.0,
                                                heldout_cost_usd=1.0, heldout_passes=5, evaluated=1),
                            **gen.task_seeds(tid)))
    return out


def test_shares_and_distinct_on_hand_oracles():
    tasks = _tasks_with_oracles([("L4", 32, 0, 1, 0, 4, 10), ("L4", 32, 20, 1, 0, 8, 10),
                                 ("T4", 16, 0, 0, 1, 4, 60), ("L4", 32, 0, 1, 0, 4, 10)])
    tp = {t.task_id: s for t, s in zip(tasks, (1.0, 0.5, 0.0, 0.5))}
    ft = {t.task_id: 0.0 for t in tasks}
    m = sd.set_metrics(tasks, check_rc=0, scores_override=(tp, ft), family_override=_family(tasks))
    assert m["off_template_share"] == {"wait_ms": 0.25, "buffer_containers": 0.25, "max_containers": 0.25, "scaledown_window_s": 0.25}
    assert m["gpu_share"] == {"T4": 0.25, "L4": 0.75, "A100-40GB": 0.0} and m["distinct_oracle_configs"] == 3
    assert m["n_tasks"] == 4 and m["template_probe_mean"] == 0.5 and m["template_probe_pass"] == 0.75
    assert m["fixed_template_mean"] == 0.0 and m["substitutions"] == 0 and m["check_rc"] == 0
    assert m["by_stratum"]["scenario"] == {"burst": 0.5, "steady": 0.5}
    assert m["by_stratum"]["tightness"] == {"0.8": 0.75, "1.0": 0.25}
    assert m["by_stratum"]["profile"] == {"embed-small": 0.5}


def test_scores_are_template_probe_choice_graded_on_heldout(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    want = search.grade_config(t, search.choose(t, search.template_probe_search(t, search.dev_probe(t), 8), 0.0)).score
    assert sd.template_probe_scores([t]) == {t.task_id: want}
    assert sd.fixed_template_scores([t]) == {t.task_id: 0.0}  # HAND task: the A100 template is invalid


def test_cli_exit_code(monkeypatch, tmp_path):
    (tmp_path / "x.jsonl").write_text("")
    monkeypatch.setattr(sd, "set_metrics", lambda *a, **k: _m()); monkeypatch.setattr(gen, "check", lambda *a, **k: 0)
    assert sd.main(["--tasks", str(tmp_path / "x.jsonl"), "--json", str(tmp_path / "d.json")]) == 0
    assert (tmp_path / "d.json").exists()
    monkeypatch.setattr(sd, "set_metrics", lambda *a, **k: _m(distinct_oracle_configs=10))
    assert sd.main(["--tasks", str(tmp_path / "x.jsonl")]) == 1


def test_gamma_gate_is_max_over_family_and_prints_every_member(capsys):
    tasks = _tasks_with_oracles([("L4", 32, 0, 1, 0, 4, 10), ("L4", 32, 20, 1, 0, 8, 10)])
    tp = {t.task_id: 0.2 for t in tasks}; ft = {t.task_id: 0.0 for t in tasks}
    m = sd.set_metrics(tasks, 0, scores_override=(tp, ft), family_override=_family(tasks, template_probe_long=0.7))
    assert m["gamma"] == 0.7 and m["fstar"] == "template_probe_long" and m["family_missing"] == {}
    assert set(m["family_means"]) == set(sd.shortcut_gate.MEMBERS)
    v = sd.r5_verdict(m)
    assert v["gamma"] is False
    print("\n".join(sd._table(m, v)))
    out = capsys.readouterr().out
    assert all(name in out for name in sd.shortcut_gate.MEMBERS) and "Gamma" in out


def test_missing_family_member_blocks_pass():
    tasks = _tasks_with_oracles([("L4", 32, 0, 1, 0, 4, 10), ("L4", 32, 20, 1, 0, 8, 10)])
    fam = _family(tasks); del fam["constant_loco"]
    tp = {t.task_id: 0.2 for t in tasks}; ft = {t.task_id: 0.0 for t in tasks}
    m = sd.set_metrics(tasks, 0, scores_override=(tp, ft), family_override=fam)
    assert "constant_loco" in m["family_missing"] and m["gamma"] == 0.1
    assert sd.r5_verdict(m)["gamma"] is False


def test_family_scores_computed_for_the_new_members(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    fam = sd.family_scores([t])
    assert set(fam) >= {"fixed_template", "reference_rule", "template_probe", "template_probe_long"}
    assert "constant_loco" not in fam and "naive" not in fam  # no slots / no generation-time baselines on this task
    hist = search.template_probe_long_search(t, search.dev_probe(t), 8)
    assert fam["template_probe_long"] == {t.task_id: search.grade_config(t, search.choose(t, hist, 0.0)).score}
    assert fam["reference_rule"] == {t.task_id: search.grade_config(t, search.reference_rule_config(t)).score}


def test_constant_loco_needs_a_verified_cell_map(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    assert "constant_loco" not in sd.family_scores([t], slots={})  # task absent from the map: leave-one-out, refused
    assert "constant_loco" not in sd.family_scores([t], slots={t.task_id: 99})
    assert "constant_loco" in sd.family_scores([t], slots={t.task_id: 3})
    m = sd.set_metrics([t], 0, family_override={k: v for k, v in _family([t]).items() if k != "constant_loco"}, slots={})
    assert "cannot verify the cell map" in m["family_missing"]["constant_loco"]


def test_dev_namespaces_use_the_v2b_slot_map():
    """Ruling: dev<N> draws use main_slots_v2b(namespace=...), whose slot indices are 400 + k*48 + j for any namespace."""
    from capacitybench import generate_v2 as g2
    a, b = g2.main_slots_v2b(namespace="dev1"), g2.main_slots_v2b(namespace="v2b")
    assert [s.index for s in a] == [s.index for s in b] and min(s.index for s in a) == g2.V2B_SLOT_BASE == 400


def test_gpu_gate_max_share_and_effective_count():
    """I4 (Deviations row, 2026-12-23): no GPU above 0.5 of oracle picks, and 1 / sum(p^2) >= 3."""
    third = {"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}
    v = sd.r5_verdict(_m(gpu_share=third))
    assert v["gpu_max_share"] and v["gpu_effective"]  # exactly 3 (inclusive, float-safe)
    v = sd.r5_verdict(_m(gpu_share={"a": 0.5, "b": 0.25, "c": 0.125, "d": 0.125}))
    assert v["gpu_max_share"] and not v["gpu_effective"]  # 0.5 inclusive; 1 / 0.34375 = 2.91 < 3
    assert not sd.r5_verdict(_m(gpu_share={"a": 0.5001, "b": 0.1667, "c": 0.1666, "d": 0.1666}))["gpu_max_share"]
    assert not sd.r5_verdict(_m(gpu_share={"a": 0.4, "b": 0.3, "c": 0.3}))["gpu_effective"]  # 2.94
    assert sd.r5_verdict(_m(gpu_share={g: 1 / 6 for g in "abcdef"}))["gpu_effective"]
    assert not any(k.startswith("gpu_") and k not in ("gpu_max_share", "gpu_effective") for k in v)
    assert sd.gpu_effective_n({"a": 0.5, "b": 0.5, "c": 0.0}) == 2.0


# ---------------------------------------------------------------- report-only diagnostics (plan 2026-12-24 Task 5)

import math  # noqa: E402

import pytest  # noqa: E402

from capacitybench.schema import SimResult, derive_seed  # noqa: E402


def _r(ok: bool, cost: float = 1.0) -> SimResult:
    return SimResult(p95_ms=1.0 if ok else 1e9, mean_latency_ms=1.0, served_frac=1.0, idle_usd=0.0, cost_usd=cost,
                     n_requests=10, n_dropped=0, billed_s=1.0, busy_s=1.0, cold_start_s=0.0)


def test_reliability_audit_math(monkeypatch, tiny_task_with_oracle):
    t = tiny_task_with_oracle.model_copy(update={"targets": tiny_task_with_oracle.targets.model_copy(
        update={"p95_ms": 10.0})})
    assert sd.p_at_least(0.8) == pytest.approx(0.73728, abs=1e-12)
    assert sd.p_at_least(1.0) == 1.0 and sd.p_at_least(0.0) == 0.0
    lo, hi = sd.clopper_pearson(80, 100)
    assert lo == pytest.approx(0.7082, abs=5e-4) and hi == pytest.approx(0.8733, abs=5e-4)
    assert sd.clopper_pearson(0, 30) == (0.0, pytest.approx(1 - 0.025 ** (1 / 30), abs=1e-9))
    assert sd.clopper_pearson(30, 30) == (pytest.approx(0.025 ** (1 / 30), abs=1e-9), 1.0)
    cheap = t.oracle.config.model_copy(update={"min_containers": 0})
    monkeypatch.setattr(sd, "_near_oracle_configs", lambda task, frac=0.10: [task.oracle.config, cheap])

    def runs(task, config, seeds):  # the oracle passes 80 of 100 at cost 1; `cheap` passes 100 of 100 at cost 0.5
        if config == cheap:
            return [_r(True, 0.5) for _ in seeds]
        return [_r(i % 5 != 0, 1.0) for i in range(len(seeds))]

    monkeypatch.setattr(sd, "_runs", runs)
    a = sd.reliability_audit(t, m=100)
    o, c = a["configs"]
    assert o["oracle"] and o["passes"] == 80 and o["p_hat"] == 0.8 and o["p_4of5"] == pytest.approx(0.73728)
    assert o["ci95"] == [pytest.approx(lo), pytest.approx(hi)] and o["expected_score"] == pytest.approx(0.73728)
    assert not c["oracle"] and c["p_4of5"] == 1.0 and c["expected_score"] == 1.0
    assert a["ceiling"] == 1.0 and a["m"] == 100


def test_diagnostics_use_stability_seeds(monkeypatch, tiny_task_with_oracle):
    """Rule 14: every diagnostic draws its seeds from derive_seed(task_id, "stability", i) and never simulates a
    held-out, validation or dev seed. The oracle seeds are read only to find the audit's near-oracle configs (the
    registered pass rule)."""
    from capacitybench import grade, oracle

    t = tiny_task_with_oracle
    roles, seen = [], []
    real_derive, real_eval = sd.derive_seed, grade.evaluate

    def derive(task_id, role, i):
        roles.append(role)
        return real_derive(task_id, role, i)

    def ev(task, config, seeds, *, fail_fast=False):
        seen.extend(seeds)
        return real_eval(task, config, seeds, fail_fast=fail_fast)

    monkeypatch.setattr(sd, "derive_seed", derive)
    monkeypatch.setattr(grade, "evaluate", ev)
    monkeypatch.setattr(oracle, "evaluate", ev)
    sd.reliability_audit(t, m=5)
    sd.resolve_spread(t, n=2)
    sd.chance_constrained_oracle(t, n=5, p_min=0.4)
    sd.score_intervals([{"task_id": t.task_id, "config": t.oracle.config.model_dump()}], [t], n_boot=10)
    assert roles and set(roles) == {"stability"}
    stability = {real_derive(t.task_id, "stability", i) for i in range(300)}
    forbidden = {t.dev_seed, *t.heldout_seeds, *t.validation_seeds}
    assert seen and set(seen) <= stability | set(t.oracle_seeds) and not set(seen) & forbidden
    assert set(seen) & stability


def test_chance_constrained_tiny(tiny_task_with_oracle):
    """The result meets its own Clopper-Pearson bound, and no config that also meets it is cheaper (brute force)."""
    from capacitybench import grade
    from capacitybench.sim import meets

    t = tiny_task_with_oracle
    r = sd.chance_constrained_oracle(t, n=30, p_min=0.8)
    assert r["k_needed"] == 29 and r["config"] is not None
    assert r["passes"] >= 29 and sd.clopper_pearson(r["passes"], 30)[0] >= 0.8
    seeds = [derive_seed(t.task_id, "stability", i) for i in range(30)]
    best = math.inf
    for c in t.space.enumerate(t.gpus):
        rs = grade.evaluate(t, c, seeds)
        k = sum(all(meets(t, x).values()) for x in rs)
        if sd.clopper_pearson(k, 30)[0] >= 0.8:
            best = min(best, sum(x.cost_usd for x in rs) / 30)
    assert r["cost_usd"] == pytest.approx(best, rel=1e-12)
    ref = grade.evaluate(t, t.oracle.config, seeds)
    assert r["cost_vs_oracle"] == pytest.approx(r["cost_usd"] / (sum(x.cost_usd for x in ref) / 30), rel=1e-12)


def test_resolve_spread_and_score_intervals(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    r = sd.resolve_spread(t, n=3)
    assert len(r["resolves"]) == 3 and 0.0 <= r["changed_frac"] <= 1.0
    assert set(r["oracle_cost_quantiles"]) == {"0", "0.25", "0.5", "0.75", "1"}
    for j, x in enumerate(r["resolves"]):
        assert x["oracle_seeds"] == [derive_seed(t.task_id, "stability", 100 + 5 * j + i) for i in range(5)]
        assert 0.0 <= x["score"] <= 1.0
    rows = [{"task_id": t.task_id, "config": t.oracle.config.model_dump()}]
    a = sd.score_intervals(rows, [t], n_boot=200, seed=0)
    assert a == sd.score_intervals(rows, [t], n_boot=200, seed=0)
    assert a["n_tasks"] == 1 and a["n_sets"] == 5 and len(a["per_set_mean"]) == 5
    assert a["ci95"][0] <= a["mean"] <= a["ci95"][1]
    bad = sd.score_intervals([{"task_id": t.task_id, "config": None}], [t], n_boot=20)
    assert bad["mean"] == 0.0 and bad["ci95"] == [0.0, 0.0]
