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
