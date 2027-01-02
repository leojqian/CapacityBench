"""v2 analysis (analysis/v2_report.py)."""
import importlib.util
import json
import math
from collections import Counter
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
_spec = importlib.util.spec_from_file_location("v2_report", ROOT / "analysis" / "v2_report.py")
v2 = importlib.util.module_from_spec(_spec)
sys.modules["v2_report"] = v2
_spec.loader.exec_module(v2)


def test_headroom_gain():
    assert v2.headroom_gain(0.5, 0.75) == 0.5
    assert v2.headroom_gain(0.9, 0.88) == pytest.approx(-0.2)
    assert math.isnan(v2.headroom_gain(1.0, 1.0))


def test_ranking_stability_perfect_separation_is_one():
    ts = {"A": {str(i): 1.0 for i in range(20)}, "B": {str(i): 0.0 for i in range(20)}}
    assert v2.ranking_stability(ts, [2, 10, 20]) == {2: 1.0, 10: 1.0, 20: 1.0}


def test_ranking_stability_full_set_is_one_and_noisy_small_k_below_one():
    rng = np.random.default_rng(0)
    ts = {m: {str(i): float(rng.uniform()) + 0.02 * j for i in range(40)} for j, m in enumerate("ABC")}
    out = v2.ranking_stability(ts, [4, 40], n_draws=200)
    assert out[40] == 1.0 and out[4] < 1.0


def test_baseline_summary_averages_reps_within_task():
    rows = [dict(task_id="t1", baseline="random", score=s) for s in (0.0, 1.0)] + [dict(task_id="t2", baseline="random", score=1.0)]
    (r,) = v2.baseline_summary(rows)
    assert r["baseline"] == "random" and r["mean_score"] == pytest.approx(0.75)


def test_dev_percentile_in_unit_range(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    c = t.oracle.config
    lt, eq = v2.dev_percentile(t, c)
    assert 0.0 <= lt <= lt + eq <= 1.0
    assert (lt * 5) == pytest.approx(round(lt * 5)) and (eq * 5) == pytest.approx(round(eq * 5))


def _sr(p95):
    return SimpleNamespace(p95_ms=p95)


def test_dev_percentile_reports_ties(monkeypatch, tiny_task_with_oracle):
    task, cfg = tiny_task_with_oracle, tiny_task_with_oracle.oracle.config
    p95s = iter([50.0, 40.0, 50.0, 50.0, 60.0, 70.0])  # dev first, then the 5 held-out traces
    monkeypatch.setattr(v2.G, "evaluate", lambda t, c, seeds, fail_fast=False: [_sr(next(p95s)) for _ in seeds])
    assert v2.dev_percentile(task, cfg) == (0.2, 0.4)


def test_v6_drops_undefined_headroom_and_names_the_models():
    recs = []
    for m, (o, lt) in {"p/a": (0.5, 0.75), "p/b": (0.6, 0.7), "p/c": (0.8, 0.9), "p/d": (1.0, 1.0)}.items():
        for mode, s in (("oneshot", o), ("loadtest", lt)):
            recs.append(dict(model=m, mode=mode, task_id="t1", epoch=0, score=s, passed=s > 0))
    hr = v2.headroom_rows(recs)
    line = v2.v6_line(hr)
    assert "n_models=3" in line and "excluded (undefined headroom gain): p/d" in line
    assert line.startswith("V6 Spearman(oneshot score, headroom gain) across models: rho=")
    assert "n/a" in v2.v6_line(hr[:2] + hr[3:])  # 2 defined gains: fewer than 3


# ------------------------------------------------------------------ slot-clustered inference (Task 12)

def _t_ci_ref(vals, crit):
    v = np.asarray(vals, float)
    se = v.std(ddof=1) / math.sqrt(len(v))
    return v.mean(), v.mean() - crit * se, v.mean() + crit * se


def test_t_crit_known_values():
    assert v2.t_crit(23) == pytest.approx(2.0687, abs=1e-3)
    assert v2.t_crit(1) == pytest.approx(12.706, abs=1e-2)
    assert v2.t_crit(95) == pytest.approx(1.985, abs=1e-3)
    assert v2.t_two_sided_p(2.0687, 23) == pytest.approx(0.05, abs=1e-3)


def test_cluster_t_ci_copies_add_no_precision():
    rng = np.random.default_rng(1)
    means = rng.normal(0.2, 0.3, size=24)
    diffs = {f"t{c}_{k}": float(means[c]) for c in range(24) for k in range(4)}
    clusters = {f"t{c}_{k}": f"s{c}" for c in range(24) for k in range(4)}
    m, lo, hi = v2.cluster_t_ci(diffs, clusters)
    rm, rlo, rhi = _t_ci_ref(means, v2.t_crit(23))
    assert (m, lo, hi) == pytest.approx((rm, rlo, rhi))
    # a task-level interval on the 96 copies would be about 2x narrower
    _, tlo, thi = v2.cluster_t_ci(diffs, {t: t for t in diffs})
    assert (thi - tlo) < 0.6 * (hi - lo)


def test_cluster_t_ci_missing_task_is_its_own_cluster():
    diffs = {"a": 0.0, "b": 1.0, "c": 5.0}
    m, lo, hi = v2.cluster_t_ci(diffs, {"a": "s0", "b": "s0"})  # c missing: own cluster
    assert m == pytest.approx((0.5 + 5.0) / 2)  # mean of 2 cluster means, c not dropped
    assert v2.cluster_means(diffs, {"a": "s0", "b": "s0"}) == {"s0": 0.5, "c": 5.0}


def test_cluster_t_ci_one_cluster_is_nan_interval():
    m, lo, hi = v2.cluster_t_ci({"a": 1.0, "b": 2.0}, {"a": "s", "b": "s"})
    assert m == 1.5 and math.isnan(lo) and math.isnan(hi)


def test_tost_rejects_inside_margin_only():
    rng = np.random.default_rng(3)
    cl = {f"t{i}": f"s{i}" for i in range(40)}
    tight = {t: float(rng.normal(0.0, 0.05)) for t in cl}
    p, ok = v2.tost(tight, cl, margin=0.10)
    assert ok and p < 0.05
    wide = {t: float(rng.normal(0.0, 0.5)) for t in cl}
    p2, ok2 = v2.tost(wide, cl, margin=0.10)
    assert not ok2 and p2 >= 0.05
    off = {t: float(rng.normal(0.2, 0.02)) for t in cl}
    assert not v2.tost(off, cl, margin=0.10)[1]


def test_interaction_v2_uses_tasks_feasible_at_both_deltas_only():
    cl = {t: f"s{i}" for i, t in enumerate("abcdef")}
    opus0 = dict(a=1.0, b=1.0, c=1.0, d=1.0, e=1.0, f=1.0)
    hai0 = dict(a=0.5, b=0.5, c=0.5, d=0.5, e=0.5, f=0.5)
    opus45 = dict(a=1.0, b=1.0, c=1.0, d=1.0)  # e, f infeasible at 45
    hai45 = dict(a=0.9, b=0.9, c=0.9, d=0.9, e=0.0)
    res = v2.interaction_v2(opus0, hai0, opus45, hai45, cl)
    assert res["n_tasks"] == 4 and res["n_clusters"] == 4
    assert res["gap0"] == pytest.approx(0.5) and res["gap45"] == pytest.approx(0.1)
    assert res["diff"] == pytest.approx(0.4)  # gap(0) - gap(45), e and f excluded
    assert res["p_one_sided"] == 0.0 or res["p_one_sided"] < 0.5


def test_cluster_paired_helpers_pair_over_shared_tasks():
    a = {"t1": 1.0, "t2": 0.0, "t3": 0.5}
    b = {"t1": 0.5, "t2": 0.0}
    assert v2.paired_diff_dict(a, b) == {"t1": 0.5, "t2": 0.0}


def test_maxt_intervals_wider_than_single_and_cover_point():
    rng = np.random.default_rng(4)
    clusters = {f"t{i}": f"s{i % 24}" for i in range(96)}
    dm = {m: {t: float(rng.normal(0.2 + 0.1 * j, 0.3)) for t in clusters} for j, m in enumerate("ABCDEF")}
    rows = v2.maxt_intervals(dm, clusters, reps=400, seed=0)
    assert {r["model"] for r in rows} == set("ABCDEF")
    for r in rows:
        m, lo, hi = v2.cluster_t_ci(dm[r["model"]], clusters)
        assert r["diff"] == pytest.approx(m) and r["ci_lo"] < lo and r["ci_hi"] > hi


def test_ranking_stability_k_equals_n_is_exactly_one_on_near_ties():
    base = 0.1
    ts = {"A": {str(i): base + 1e-17 * i for i in range(30)}, "B": {str(i): base for i in range(30)}}
    assert v2.ranking_stability(ts, [30], n_draws=50)[30] == 1.0


def test_rank_intervals_and_split_half_tau():
    rng = np.random.default_rng(5)
    clusters = {f"t{i}": f"s{i % 24}" for i in range(96)}
    ts = {m: {t: float(np.clip(rng.normal(0.2 * j, 0.1), -1, 2)) for t in clusters} for j, m in enumerate("ABCD")}
    ri = {r["model"]: r for r in v2.rank_intervals(ts, clusters, reps=200, seed=0)}
    assert ri["D"]["rank"] == 1 and ri["A"]["rank"] == 4 and ri["D"]["rank_lo"] == 1
    tau, lo, hi = v2.split_half_tau(ts, clusters, draws=100, seed=0)
    assert tau > 0.9 and lo <= tau <= hi


def test_headroom_rows_pair_over_shared_tasks():
    recs = [dict(model="m", mode="oneshot", task_id=t, score=s) for t, s in (("a", 0.0), ("b", 0.0), ("c", 1.0))]
    recs += [dict(model="m", mode="loadtest", task_id=t, score=s) for t, s in (("a", 1.0), ("b", 1.0))]
    (row,) = v2.headroom_rows(recs)
    assert row["oneshot"] == 0.0 and row["loadtest"] == 1.0 and row["n_tasks"] == 2  # c unpaired, dropped


def test_pass_hat_k_and_metric_rows():
    recs = []
    for t, passes in (("a", (1, 1, 1)), ("b", (1, 1, 0)), ("c", (0, 0, 0))):
        for e, p in enumerate(passes, 1):
            recs.append(dict(model="m", mode="oneshot", task_id=t, epoch=e, score=float(p), passed=bool(p),
                             valid=True, errored=False, tightness=0.6 if t != "c" else 1.5))
    cl = {"a": "s0", "b": "s1", "c": "s2"}
    rows = {(r["metric"]): r for r in v2.metric_rows(recs, cl, subset="all")}
    assert rows["pass^3"]["value"] == pytest.approx(1 / 3)
    assert rows["score@tightness=0.6"]["value"] == pytest.approx((1.0 + 2 / 3) / 2)
    assert rows["score@hard(0.6+0.8)"]["n_tasks"] == 2
    assert rows["score|valid"]["value"] == pytest.approx(np.mean([1.0, 2 / 3, 0.0]))


def test_valid_conditional_excludes_invalid_answers():
    recs = [dict(model="m", mode="oneshot", task_id="a", epoch=1, score=1.0, passed=True, valid=True, errored=False, tightness=1.0),
            dict(model="m", mode="oneshot", task_id="a", epoch=2, score=0.0, passed=False, valid=False, errored=False, tightness=1.0)]
    rows = {r["metric"]: r for r in v2.metric_rows(recs, {"a": "s0"}, subset="all")}
    assert rows["score|valid"]["value"] == 1.0 and rows["valid_rate"]["value"] == 0.5


def test_token_rows_sum_model_usage_and_prices():
    class U:
        def __init__(s, i, o, r): s.input_tokens, s.output_tokens, s.reasoning_tokens = i, o, r
    class S:
        def __init__(s, id_, epoch, u): s.id, s.epoch, s.model_usage = id_, epoch, u
    class Ev:
        task, model, created, task_args = "capacitybench", "x/m", "2026-01-01", {"mode": "oneshot"}
    class Lg:
        eval = Ev
        samples = [S("a", 1, {"x/m": U(1000, 200, 50)}), S("b", 1, {"x/m": U(3000, 400, None)})]
    rows = v2.token_rows([Lg], prices=None)
    (r,) = rows
    assert r["input_tokens"] == 4000 and r["output_tokens"] == 600 and r["reasoning_tokens"] == 50 and r["n_samples"] == 2
    assert r["cost_usd"] is None
    (rp,) = v2.token_rows([Lg], prices={"x/m": {"input_per_mtok": 1.0, "output_per_mtok": 10.0}})
    assert rp["cost_usd"] == pytest.approx(4000e-6 * 1.0 + 600e-6 * 10.0)


def test_baseline_delta_filter():
    rows = [dict(task_id="t", baseline="plan_probe", score="1", delta="0.0"),
            dict(task_id="t", baseline="plan_probe", score="0.5", delta="25.0"),
            dict(task_id="t", baseline="random", score="0.2", delta="0.0"),
            dict(task_id="t", baseline="random", score="0.9", delta="25.0")]
    kept = v2.filter_baseline_delta(rows, 25.0)
    assert sorted((r["baseline"], r["score"]) for r in kept) == [("plan_probe", "0.5"), ("random", "0.2")]
    # no delta column: everything is delta 0
    assert len(v2.filter_baseline_delta([dict(task_id="t", baseline="random", score="1")], 25.0)) == 1


def test_missing_baseline_names_give_na_not_crash():
    recs = [dict(model="m", mode="oneshot", task_id="a", epoch=1, score=1.0, passed=True, valid=True, errored=False,
                 tightness=1.0, efficiency=1.0)]
    out = v2.build_headlines(recs, [], [], {"a": "s0"}, sens=None)
    text = "\n".join(out["lines"])
    assert "V3" in text and "V4" in text and "n/a" in text


def test_baseline_records_and_dev_percentile_rows(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    rows = [dict(task_id=t.task_id, baseline="random", rep="1", score="0.5", passed="true", valid="1",
                 efficiency="0.5", config=t.oracle.config.model_dump_json())]
    (b,) = v2.baseline_records(rows)
    assert b["model"] == "baseline:random" and b["epoch"] == 1 and b["passed"] is True and b["valid"] is True
    out = v2.dev_percentile_rows([b], {t.task_id: t})
    assert len(out) == 1 and out[0]["model"] == "baseline:random" and "dev_percentile" not in out[0]
    r = out[0]
    assert 0.0 <= r["dev_lt"] <= 1.0 and r["dev_midrank"] == pytest.approx(r["dev_lt"] + r["dev_eq"] / 2)
    assert v2.dev_percentile_rows([dict(b, errored=True)], {t.task_id: t}) == []
    assert v2.dev_percentile_rows([dict(b, task_id="nope")], {t.task_id: t}) == []


def test_v1_bootstrap_uses_fixed_stratum_set_and_reports_skips():
    rng = np.random.default_rng(7)
    rows, clusters = [], {}
    for model in ("big1", "big2"):
        for i in range(288):
            t = f"{model}_t{i % 24}"
            clusters[t] = f"s{i % 24}"
            e = float(rng.uniform(0.5, 1))
            rows.append(dict(model=model, mode="oneshot", task_id=t, efficiency=e,
                             slack_ms=float(rng.integers(0, 3)) * 15 if model == "big2" else -e * 10 + float(rng.normal(0, 1))))
    for i in range(3):  # tiny single-cluster stratum
        rows.append(dict(model="tiny", mode="oneshot", task_id="tiny_t", efficiency=0.5 + 0.1 * i, slack_ms=30.0 - 10 * i))
    clusters["tiny_t"] = "sT"
    v = v2.v1_stats(rows, clusters, reps=200, seed=0)
    assert v["fixed_strata"] == ["big1|oneshot", "big2|oneshot"]
    assert v["excluded_small"] == ["tiny|oneshot"]
    pt = {s["stratum"]: s["rho"] for s in v["strata"]}
    assert v["mean_rho"] == pytest.approx((pt["big1|oneshot"] + pt["big2|oneshot"]) / 2)
    assert 0 <= v["skipped"] <= v["reps"] and v["reps"] == 200
    # the interval brackets a quantity of the same two-stratum average, not a mixture with a third stratum
    assert v["ci"][0] < v["mean_rho"] < v["ci"][1]
    assert v["ci"][1] - v["ci"][0] < 0.3


def test_v1_skips_replicates_with_undefined_fixed_stratum():
    # one stratum whose slack is non-constant only in one cluster: most resamples without it are undefined
    rows, clusters = [], {}
    for i in range(30):
        t = f"a{i}"
        clusters[t] = f"s{i}"
        rows.append(dict(model="m", mode="oneshot", task_id=t, efficiency=0.5 + i / 100, slack_ms=15.0 if i == 0 else 0.0))
    v = v2.v1_stats(rows, clusters, reps=300, seed=1)
    assert v["fixed_strata"] == ["m|oneshot"] and v["skipped"] > 100


def test_v3_line_reports_exact_cluster_sign_flip_not_a_bootstrap():
    # 6 clusters x 3 tasks; the within-cluster spread makes the task and cluster bootstraps differ
    rng = np.random.default_rng(3)
    clusters, recs, base = {}, [], []
    for c in range(6):
        shift = rng.normal(0, 0.3)
        for k in range(3):
            t = f"c{c}k{k}"
            clusters[t] = f"s{c}"
            recs.append(dict(model="anthropic/claude-opus-5-5", mode="loadtest", task_id=t, epoch=1,
                             score=float(np.clip(0.6 + shift + rng.normal(0, 0.2), 0, 1)), passed=True, valid=True,
                             errored=False, tightness=1.0, efficiency=1.0))
            base.append(dict(model="baseline:plan_probe", mode="n/a", task_id=t, epoch=0,
                             score=float(rng.uniform(0, 0.6))))
    out = v2.build_headlines(recs, base, [], clusters, sens=None, v1_reps=50, maxt_reps=50, boot_reps=500)
    (line,) = [x for x in out["lines"] if x.startswith("V3 anthropic/claude-opus-5-5 loadtest")]
    a = v2.report.task_means(recs, "anthropic/claude-opus-5-5", "loadtest", "score")
    b = v2.report.task_means(base, "baseline:plan_probe", "n/a", "score")
    d = v2.paired_diff_dict(a, b)
    assert f"exact slot-cluster sign-flip p={v2.sign_flip_p(d, clusters):.4f}" in line
    assert "registered p: t" in line and "bootstrap" not in line


def test_confirmatory_block_verdicts_and_holm():
    # raw p 0.002, 0.02, 0.30 -> Holm 0.006, 0.04, 0.30
    entries = {"V3": (-0.20, 0.002), "V4": (0.10, 0.02), "V5": (0.05, 0.30)}
    text = "\n".join(v2.confirmatory_block(entries))
    assert "WARNING" not in text
    assert "V3: estimate=-0.200 raw p=0.0020 (two-sided) Holm p=0.0060 predicted > 0 verdict=significant against prediction" in text
    assert "V4: estimate=+0.100 raw p=0.0200 (two-sided) Holm p=0.0400 predicted > 0 verdict=confirmed" in text
    assert "V5: estimate=+0.050 raw p=0.3000 (two-sided) Holm p=0.3000 predicted > 0 verdict=not confirmed" in text


def test_confirmatory_family_is_v3_v5():
    assert v2.CONFIRMATORY == (("V3", "two-sided"), ("V4", "two-sided"), ("V5", "two-sided"))
    L = v2.confirmatory_block({"V3": (0.2, 0.001), "V4": (0.1, 0.02), "V5": (0.3, 0.0001)})
    assert L[0] == "Confirmatory family (Holm across V3-V5; predicted sign > 0 for all three):"
    assert not any(l.strip().startswith("V2") for l in L)
    assert "verdict=confirmed" in [l for l in L if "V4" in l][0]  # Holm p for V4 = 0.02 < 0.05
    # a V2 entry, if one is ever passed, is ignored: it is not in the family
    assert v2.confirmatory_block({"V2": (0.5, 0.0), "V3": (0.2, 0.001), "V4": (0.1, 0.02), "V5": (0.3, 0.0001)}) == L


def test_confirmatory_block_missing_input_never_runs_holm_on_fewer_than_three():
    for missing in (None, (float("nan"), float("nan"))):
        entries = {"V3": missing, "V4": (0.3, 0.001), "V5": (0.3, 0.001)}
        text = "\n".join(v2.confirmatory_block(entries))
        assert "WARNING: family incomplete (missing input: V3)" in text
        assert "V3: missing input" in text
        assert "verdict=confirmed" not in text and "Holm p=0" not in text
        assert text.count("not evaluated (family incomplete)") == 2
    # build_headlines with no baselines: V3 and V4 are missing and the warning is printed
    recs = [dict(model="m", mode="oneshot", task_id="a", epoch=1, score=1.0, passed=True, valid=True, errored=False,
                 tightness=1.0, efficiency=1.0)]
    out = v2.build_headlines(recs, [], [], {"a": "s0"}, sens=None)
    assert any("WARNING: family incomplete" in x for x in out["lines"])


# ---- final-review fixes (I1, I3, M2, M3c, M3d)

def test_main_requires_slots(capsys):
    with pytest.raises(SystemExit) as e:
        v2.main(["no-such-logs"])
    assert e.value.code == 2 and "--slots" in capsys.readouterr().err


def test_main_missing_sens_pertask_is_an_error(tmp_path, capsys):
    missing = tmp_path / "pertask_shifted.csv"
    with pytest.raises(SystemExit) as e:
        v2.main([str(tmp_path), "--slots", str(ROOT / "data/v2/generation_log.jsonl"), "--sens-pertask", str(missing)])
    assert e.value.code == 2 and "--sens-pertask file not found" in capsys.readouterr().err


def test_log_refusal_checks_task_file_and_variant():
    v2_args = {"mode": "oneshot", "budget": 8, "tasks_path": "data/v2/tasks.jsonl", "epochs": 3, "variant": 0}
    v1_args = {"mode": "oneshot", "budget": 8, "tasks_path": "data/tasks.jsonl", "epochs": 3}
    ok = v2.log_refusal("a.eval", "capacitybench/inspect_task_v2.py", v2_args, 0)
    assert ok is None
    assert v2.log_refusal("a.eval", "capacitybench/inspect_task_v2.py", dict(v2_args, variant=1), 1) is None
    why = v2.log_refusal("b.eval", "capacitybench/inspect_task_v2.py", dict(v2_args, variant=1), 0)
    assert why.startswith("b.eval:") and "variant=1" in why
    why = v2.log_refusal("c.eval", "capacitybench/inspect_task.py", v1_args, 0)
    assert why.startswith("c.eval:") and "inspect_task.py" in why
    assert v2.log_refusal("c.eval", "capacitybench/inspect_task.py", v1_args, 0, allow_v1=True) is None
    assert v2.log_refusal("c.eval", "capacitybench/inspect_task.py", v1_args, 1, allow_v1=True) is not None
    assert v2.log_refusal("d.eval", None, {}, 0) is not None  # no task file recorded: refused


def test_main_refuses_a_real_v1_log_by_name(tmp_path):
    import shutil
    src = sorted((ROOT / "logs").glob("*.eval"))[0]  # a committed v1 log: task_file capacitybench/inspect_task.py
    d = tmp_path / "logs-v2"
    d.mkdir()
    shutil.copy(src, d / src.name)
    with pytest.raises(SystemExit) as e:
        v2.main([str(d), "--slots", str(ROOT / "data/v2/generation_log.jsonl"), "--out", str(tmp_path / "out")])
    assert src.name in str(e.value.code) and "inspect_task_v2.py" in str(e.value.code)
    assert v2.check_logs([d], 0, allow_v1=True) == []


def test_main_lists_skipped_incomplete_logs(tmp_path, monkeypatch):
    import types
    monkeypatch.setattr(v2, "check_logs", lambda *a, **k: [])
    monkeypatch.setattr(v2, "load_token_rows", lambda *a, **k: [])

    def fake_load(d, skipped_logs=None, **kw):
        skipped_logs.append(("anthropic/claude-opus-5-5", "loadtest", "error"))
        return []

    monkeypatch.setitem(sys.modules, "_logs", types.SimpleNamespace(load_samples=fake_load))
    out = tmp_path / "out"
    sub = tmp_path / "sub.jsonl"  # a subset of the committed tasks: the full-set design check does not apply
    sub.write_text("".join(ln + "\n" for ln in _COMMITTED_LINES()[:2]))
    log = _v2b_log_for(_committed_ids(), tmp_path / "log.jsonl")
    assert v2.main(["logs-v2", "--slots", str(log), "--tasks", str(sub), "--out", str(out), "--reps", "10"]) == 0
    text = (out / "report_output.txt").read_text()
    assert "Incomplete logs skipped (model, mode, status): anthropic/claude-opus-5-5 loadtest error" in text
    assert "placeholder" not in text and "computed in code by the registered decision rule" in text


def test_clustered_paired_drops_stale_holm_when_cluster_p_is_nan():
    recs = []
    for m, tasks in (("m/a", ("t1", "t2", "t3")), ("m/b", ("t1", "t2", "t3")), ("m/c", ("t1",))):
        for i, t in enumerate(tasks):
            recs.append(dict(model=m, mode="oneshot", task_id=t, epoch=1, score=0.1 * i + (m == "m/a") * 0.3))
    rows = {(r["model_a"], r["model_b"]): r for r in v2.clustered_paired(recs, {}, h5=("x/p", "x/q"))
            if r["hypothesis"] == "pairs"}
    assert math.isnan(rows[("m/a", "m/c")]["p_value"]) and math.isnan(rows[("m/a", "m/c")]["p_holm"])
    assert not math.isnan(rows[("m/a", "m/b")]["p_holm"])


def test_delta_star_reads_search_and_fails_loudly_on_broken_import(monkeypatch):
    import capacitybench
    from capacitybench import search
    assert v2._delta_star() == search.DELTA_STAR
    monkeypatch.delattr(capacitybench, "search")
    monkeypatch.setitem(sys.modules, "capacitybench.search", None)
    with pytest.raises(ImportError):
        v2._delta_star()


def test_interaction_v2_p_matches_hand_computation():
    # per-task D = gap(0) - gap(45) over 5 one-task clusters: D = m + z, z = -2..2 -> sd = sqrt(2.5), se = sqrt(0.5)
    t975_df4 = 2.7764451052  # Student t, 97.5% quantile, df 4
    m = t975_df4 * math.sqrt(0.5)
    tasks = [f"t{i}" for i in range(5)]
    cl = {t: f"s{i}" for i, t in enumerate(tasks)}
    zero = {t: 0.0 for t in tasks}
    for sign, p1 in ((1, 0.025), (-1, 0.975)):
        a0 = {t: sign * m + z for t, z in zip(tasks, (-2, -1, 0, 1, 2))}
        res = v2.interaction_v2(a0, zero, zero, zero, cl)
        assert res["diff"] == pytest.approx(sign * m)
        assert res["p_two_sided"] == pytest.approx(0.05, abs=1e-6)
        assert res["p_one_sided"] == pytest.approx(p1, abs=1e-6)  # negative estimate: p > 0.5, never "against"


def test_build_headlines_feeds_registered_p_values_to_confirmatory_block():
    opus, haiku = v2.report.DEFAULT_H5
    rng = np.random.default_rng(11)
    clusters, recs, base, sens = {}, [], [], []
    for c in range(8):
        for k in range(2):
            t = f"c{c}k{k}"
            clusters[t] = f"s{c}"
            so, sh = float(rng.uniform(0.5, 1)), float(rng.uniform(0, 0.6))
            for model, s in ((opus, so), (haiku, sh)):
                for mode in ("oneshot", "loadtest"):
                    recs.append(dict(model=model, mode=mode, task_id=t, epoch=1, score=s, passed=s > 0, valid=True,
                                     errored=False, tightness=1.0, efficiency=1.0))
                    sens.append(dict(model=model, mode=mode, delta_ms="0", task_id=t, score=str(s), block="pre-registered"))
                    sens.append(dict(model=model, mode=mode, delta_ms="45", task_id=t, score=str(s * rng.uniform(0.3, 1)),
                                     block="pre-registered"))
            for arm in ("plan_probe", "queueing_v2"):
                base.append(dict(model=f"baseline:{arm}", mode="n/a", task_id=t, epoch=0, score=float(rng.uniform(0, 0.7))))
    out = v2.build_headlines(recs, base, [], clusters, sens=sens, v1_reps=20, maxt_reps=20, boot_reps=20)
    block = "\n".join(out["lines"][out["lines"].index(next(x for x in out["lines"] if x.startswith("Confirmatory"))):])
    ser = lambda model, d: {r["task_id"]: float(r["score"]) for r in sens  # noqa: E731
                            if r["model"] == model and r["mode"] == "oneshot" and float(r["delta_ms"]) == d}
    iv = v2.interaction_v2(ser(opus, 0), ser(haiku, 0), ser(opus, 45), ser(haiku, 45), clusters)
    want = {}
    tm = lambda recs_, m, mode: v2.report.task_means(recs_, m, mode, "score")  # noqa: E731
    for h, (a, b) in {"V3": (tm(recs, opus, "loadtest"), tm(base, "baseline:plan_probe", "n/a")),
                      "V4": (tm(recs, opus, "oneshot"), tm(base, "baseline:queueing_v2", "n/a")),
                      "V5": (tm(recs, opus, "oneshot"), tm(recs, haiku, "oneshot"))}.items():
        m, _lo, _hi, p, _g = v2._cluster_t(v2.paired_diff_dict(a, b), clusters)
        want[h] = (m, p, "two-sided")
    assert "WARNING" not in block and "  V2:" not in block
    for h, (est, p, side) in want.items():
        assert f"  {h}: estimate={est:+.3f} raw p={p:.4f} ({side}) Holm p=" in block
    (v2line,) = [x for x in out["lines"] if x.startswith("V2 (exploratory) oneshot (primary) interaction")]
    assert f"diff={iv['diff']:+.3f}" in v2line
    assert not any(x.startswith("V2 ") and not x.startswith("V2 (exploratory)") for x in out["lines"])


def test_merge_log_dirs_refuses_a_sample_in_two_directories():
    a = [{"model": "m", "mode": "oneshot", "task_id": "t1", "epoch": 1, "score": 1.0}]
    b = [{"model": "m", "mode": "oneshot", "task_id": "t2", "epoch": 1, "score": 0.0}]
    assert [r["task_id"] for r in v2.merge_log_dirs([a, b])] == ["t1", "t2"]
    with pytest.raises(ValueError, match="m oneshot t1 epoch 1"):
        v2.merge_log_dirs([a, [dict(a[0], score=0.5)]])


# ---- hardening: the log's tasks_path must be the report's --tasks file

V2_HDR = "capacitybench/inspect_task_v2.py"


def test_log_refusal_checks_tasks_path(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    a = {"mode": "oneshot", "variant": 0, "tasks_path": "data/v2/tasks.jsonl"}
    # relative, absolute and ./-prefixed spellings of the same file all match
    for want in ("data/v2/tasks.jsonl", str(ROOT / "data/v2/tasks.jsonl"), "./data/v2/../v2/tasks.jsonl"):
        assert v2.log_refusal("a.eval", V2_HDR, a, 0, tasks=want) is None
    assert v2.log_refusal("a.eval", V2_HDR, dict(a, tasks_path=str(ROOT / "data/v2/tasks.jsonl")), 0,
                          tasks="data/v2/tasks.jsonl") is None
    # a v2-harness log scored on the default (v1) task file: refused by name
    why = v2.log_refusal("b.eval", V2_HDR, dict(a, tasks_path="data/tasks.jsonl"), 0, tasks="data/v2/tasks.jsonl")
    assert why.startswith("b.eval:") and "tasks_path" in why and "data/tasks.jsonl" in why
    # arg absent: the harness default (data/tasks.jsonl) applies
    no_arg = {"mode": "oneshot", "variant": 0}
    assert v2.log_refusal("c.eval", V2_HDR, no_arg, 0, tasks="data/v2/tasks.jsonl") is not None
    assert v2.log_refusal("c.eval", V2_HDR, no_arg, 0, tasks="data/tasks.jsonl") is None
    # no tasks given: check skipped (old callers)
    assert v2.log_refusal("d.eval", V2_HDR, dict(a, tasks_path="elsewhere.jsonl"), 0) is None


def test_log_refusal_tasks_path_applies_to_allowed_v1_logs(monkeypatch):
    monkeypatch.chdir(ROOT)
    v1 = {"mode": "oneshot", "tasks_path": "data/tasks.jsonl"}
    v1_hdr = "capacitybench/inspect_task.py"
    assert v2.log_refusal("e.eval", v1_hdr, v1, 0, allow_v1=True, tasks="data/tasks.jsonl") is None
    assert v2.log_refusal("e.eval", v1_hdr, v1, 0, allow_v1=True, tasks="data/v2/tasks.jsonl") is not None


def test_main_refuses_log_with_wrong_tasks_path(tmp_path, monkeypatch):
    import types
    monkeypatch.chdir(ROOT)
    hdr = types.SimpleNamespace(eval=types.SimpleNamespace(
        task="capacitybench", task_file=V2_HDR,
        task_args={"mode": "oneshot", "variant": 0, "tasks_path": "data/tasks.jsonl"}))
    import inspect_ai.log as L
    monkeypatch.setattr(L, "list_eval_logs", lambda *a, **k: [types.SimpleNamespace(name="x/forgot.eval")])
    monkeypatch.setattr(L, "read_eval_log", lambda *a, **k: hdr)
    with pytest.raises(SystemExit) as e:
        v2.main([str(tmp_path), "--slots", str(ROOT / "data/v2/generation_log.jsonl"),
                 "--tasks", "data/v2/tasks.jsonl", "--out", str(tmp_path / "o")])
    assert "forgot.eval" in str(e.value.code) and "tasks_path" in str(e.value.code)


def test_require_v2_logs_gate(tmp_path, monkeypatch):
    import shutil
    monkeypatch.chdir(ROOT)
    src = sorted((ROOT / "logs").glob("*.eval"))[0]
    d = tmp_path / "l"
    d.mkdir()
    shutil.copy(src, d / src.name)
    assert v2.is_v2_tasks("data/v2/tasks.jsonl") and v2.is_v2_tasks(str(ROOT / "data/v2/tasks.jsonl"))
    assert not v2.is_v2_tasks("data/tasks.jsonl")
    v2.require_v2_logs([d], "data/tasks.jsonl")  # v1 task file: no check
    with pytest.raises(SystemExit) as e:
        v2.require_v2_logs([d], "data/v2/tasks.jsonl")
    assert src.name in str(e.value.code)


# ---- fix round 1: content-based task-file compatibility, content-based v2-ness, --variant

def _subset(tmp_path, n=24, name="subset24.jsonl", edit=None):
    lines = [ln for ln in (ROOT / "data/v2/tasks.jsonl").read_text().splitlines() if ln.strip()][:n]
    if edit:
        lines[0] = edit(lines[0])
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n")
    return p


def test_tasks_compat_subset_and_foreign_path(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    sub = _subset(tmp_path)
    a = {"variant": 0, "tasks_path": "data/v2/tasks.jsonl"}
    assert v2.log_refusal("a.eval", V2_HDR, a, 0, tasks=str(sub)) is None  # subset vs full
    foreign = dict(a, tasks_path="/home/p2/CapacityBench/data/v2/tasks.jsonl")  # other checkout
    assert v2.log_refusal("b.eval", V2_HDR, foreign, 0, tasks=str(sub)) is None
    gone = dict(a, tasks_path="/nowhere/at/all.jsonl")
    why = v2.log_refusal("c.eval", V2_HDR, gone, 0, tasks=str(sub))
    assert why.startswith("c.eval:") and "/nowhere/at/all.jsonl" in why
    v1 = dict(a, tasks_path="data/tasks.jsonl")  # no shared task ids
    assert "shares no task id" in v2.log_refusal("d.eval", V2_HDR, v1, 0, tasks=str(sub))


def test_tasks_compat_refuses_differing_shared_line(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    changed = _subset(tmp_path, name="changed.jsonl", edit=lambda ln: ln.replace("{", '{"x_extra": 1, ', 1))
    a = {"variant": 0, "tasks_path": "data/v2/tasks.jsonl"}
    why = v2.log_refusal("e.eval", V2_HDR, a, 0, tasks=str(changed))
    assert why.startswith("e.eval:") and "differs" in why


def test_is_v2_tasks_is_content_based(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    assert v2.is_v2_tasks(str(_subset(tmp_path)))  # outside data/v2
    assert not v2.is_v2_tasks(str(_subset(tmp_path, name="chg.jsonl", edit=lambda ln: ln.replace("{", '{"x": 1, ', 1))))
    assert not v2.is_v2_tasks("data/tasks.jsonl")
    empty = tmp_path / "e.jsonl"
    empty.write_text("\n")
    assert not v2.is_v2_tasks(str(empty))


OPUS_CFG = {"max_tokens": 16000, "temperature": 1.0, "reasoning_effort": "medium"}  # models_v2.txt


def _fake_log_dir(monkeypatch, variant, tasks_path="data/v2/tasks.jsonl"):
    import types
    import inspect_ai.log as L
    hdr = types.SimpleNamespace(eval=types.SimpleNamespace(
        task="capacitybench", task_file=V2_HDR, model="anthropic/claude-opus-5-5", model_generate_config=OPUS_CFG,
        task_args={"mode": "oneshot", "variant": variant, "tasks_path": tasks_path}))
    monkeypatch.setattr(L, "list_eval_logs", lambda *a, **k: [types.SimpleNamespace(name="x/v.eval")])
    monkeypatch.setattr(L, "read_eval_log", lambda *a, **k: hdr)


def test_require_v2_logs_subset_outside_data_v2_and_variant(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    sub = str(_subset(tmp_path))
    _fake_log_dir(monkeypatch, 1)
    v2.require_v2_logs([tmp_path], sub, variant=1)
    with pytest.raises(SystemExit) as e:
        v2.require_v2_logs([tmp_path], sub)  # default variant 0
    assert "v.eval" in str(e.value.code) and "variant=1" in str(e.value.code)


# ---- fix round 2

def test_candidates_are_ordered_cwd_first(tmp_path, monkeypatch):
    (tmp_path / "data/v2").mkdir(parents=True)
    other = tmp_path / "data/v2/tasks.jsonl"
    other.write_text('{"task_id": "zzz"}\n')
    monkeypatch.chdir(tmp_path)
    cs = v2._candidates("data/v2/tasks.jsonl")
    assert cs == [other.resolve(), (v2._ROOT / "data/v2/tasks.jsonl").resolve()]
    assert v2._locate("data/v2/tasks.jsonl") == other.resolve()  # cwd wins over the repo root


def test_tasks_compat_requires_coverage(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    full = _subset(tmp_path, 10, "ten.jsonl")
    big = _subset(tmp_path, 6, "six.jsonl")
    a = {"variant": 0, "tasks_path": str(big)}
    why = v2.log_refusal("s.eval", V2_HDR, a, 0, tasks=str(full))  # log file (6) lacks 4 of --tasks (10)
    assert why.startswith("s.eval:") and "lacks 4 task id" in why
    assert v2.log_refusal("s.eval", V2_HDR, dict(a, tasks_path=str(full)), 0, tasks=str(big)) is None  # superset ok


def test_require_v2_logs_refuses_partial_overlap(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    lines = (ROOT / "data/v2/tasks.jsonl").read_text().splitlines()
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_text(lines[0] + "\n" + '{"task_id": "foreign-1"}\n')
    with pytest.raises(SystemExit) as e:
        v2.require_v2_logs([tmp_path], str(mixed))
    assert "neither the v2 task set" in str(e.value.code)
    v1 = tmp_path / "v1.jsonl"
    v1.write_text('{"task_id": "foreign-1"}\n')
    v2.require_v2_logs([tmp_path], str(v1))  # disjoint: gate skipped


# ---- pre-tag rank 6: close the run forks

def test_duplicate_success_logs_refused_unless_extra_is_allow_listed():
    entries = [("a.eval", "m/x", "oneshot", "success"), ("b.eval", "m/x", "oneshot", "success"),
               ("c.eval", "m/x", "loadtest", "success"), ("d.eval", "m/x", "loadtest", "error")]
    (why,) = v2.duplicate_log_refusals(entries, allow=set())
    assert "m/x oneshot" in why and "a.eval" in why and "b.eval" in why and "--allow-extra-log" in why
    assert v2.duplicate_log_refusals(entries, allow={"b.eval"}) == []  # one log not on the list: fine
    assert v2.duplicate_log_refusals(entries, allow={"a.eval"}) == []
    assert v2.duplicate_log_refusals(entries + [("e.eval", "m/x", "oneshot", "success")], allow={"b.eval"}) != []


def test_main_refuses_a_second_success_log_by_name(tmp_path, monkeypatch):
    import types
    import inspect_ai.log as L
    monkeypatch.chdir(ROOT)

    def hdr(name):
        return types.SimpleNamespace(status="success", eval=types.SimpleNamespace(
            task="capacitybench", task_file=V2_HDR, model="anthropic/claude-opus-5-5",
            task_args={"mode": "oneshot", "variant": 0, "tasks_path": "data/v2/tasks.jsonl"}))
    infos = [types.SimpleNamespace(name=f"x/{n}") for n in ("first.eval", "rerun.eval")]
    monkeypatch.setattr(L, "list_eval_logs", lambda *a, **k: infos)
    monkeypatch.setattr(L, "read_eval_log", lambda info, **k: hdr(info.name))
    args = [str(tmp_path), "--slots", str(ROOT / "data/v2/generation_log.jsonl"), "--tasks", "data/v2/tasks.jsonl",
            "--out", str(tmp_path / "o")]
    with pytest.raises(SystemExit) as e:
        v2.main(args)
    assert "first.eval" in str(e.value.code) and "rerun.eval" in str(e.value.code)
    assert v2.check_logs([tmp_path], 0, False, "data/v2/tasks.jsonl", allow_extra={"rerun.eval"}) == []


def _rec(model, mode, task, epoch, error=None):
    return dict(model=model, mode=mode, task_id=task, epoch=epoch, score=0.0 if error else 1.0, passed=not error,
                valid=not error, errored=bool(error), error=error)


def test_admission_coverage_and_infrastructure_error_cap():
    tasks = [f"t{i}" for i in range(50)]  # 50 tasks x 3 epochs = 150 samples; cap 2% -> at most 3 infra errors
    full = [_rec("m/ok", "oneshot", t, e) for t in tasks for e in (1, 2, 3)]
    gap = [_rec("m/gap", "oneshot", t, e) for t in tasks for e in (1, 2, 3)][1:]
    infra = [_rec("m/infra", "oneshot", t, e, "error:APIConnectionError" if i < 4 and e == 1 else None)
             for i, t in enumerate(tasks) for e in (1, 2, 3)]
    edge = [_rec("m/edge", "oneshot", t, e, "error:RateLimitError" if i < 3 and e == 1 else None)
            for i, t in enumerate(tasks) for e in (1, 2, 3)]
    ctx = [_rec("m/ctx", "loadtest", t, e, "error:context_length" if i < 20 and e == 1 else None)
           for i, t in enumerate(tasks) for e in (1, 2, 3)]
    base = [dict(model="baseline:plan_probe", mode="n/a", task_id="t0", epoch=0, score=0.5)]
    rows = {(r["model"], r["mode"]): r for r in v2.admission_rows(full + gap + infra + edge + ctx + base, tasks, 3)}
    assert ("baseline:plan_probe", "n/a") not in rows
    assert rows[("m/ok", "oneshot")]["admitted"] and rows[("m/ok", "oneshot")]["n_present"] == 150
    assert not rows[("m/gap", "oneshot")]["admitted"] and "coverage" in rows[("m/gap", "oneshot")]["reason"]
    assert not rows[("m/infra", "oneshot")]["admitted"] and "infrastructure" in rows[("m/infra", "oneshot")]["reason"]
    assert rows[("m/edge", "oneshot")]["admitted"] and rows[("m/edge", "oneshot")]["n_infra_errors"] == 3
    r = rows[("m/ctx", "loadtest")]  # context overflow is the model's error (R25): never counted against the cap
    assert r["admitted"] and r["n_model_errors"] == 20 and r["n_infra_errors"] == 0
    kept = v2.admit(full + gap + base, v2.admission_rows(full + gap + base, tasks, 3))
    assert {x["model"] for x in kept} == {"m/ok", "baseline:plan_probe"}


@pytest.fixture
def pin_r(monkeypatch):
    """REPLICATES pinned (default 2), whatever data/v2/replicates.json says; returns a setter."""
    from capacitybench import generate_v2 as g2

    def pin(r: int) -> None:
        monkeypatch.setattr(g2, "REPLICATES", r)

    pin(2)
    return pin


def test_cluster_design_problems(pin_r):
    slots = {f"t{c}_{k}": c for c in range(48) for k in range(2)}
    ids = sorted(slots)
    assert v2.cluster_design_problems(ids, slots, full_set=True) == []
    assert v2.cluster_design_problems(ids[:24], slots, full_set=False) == []
    (p,) = v2.cluster_design_problems(ids + ["stray"], slots, full_set=False)
    assert "stray" in p and "generation log" in p
    bad = dict(slots, t0_1=1)  # cluster s0 has 1 task, s1 has 3
    probs = v2.cluster_design_problems(ids, bad, full_set=True)
    assert probs and any("1 to 2 tasks" in x for x in probs)
    assert v2.cluster_design_problems(ids[:95], slots, full_set=True) == []  # unequal cells are the design (spec 10)


def test_cluster_design_48_by_2(pin_r):
    ids = [f"t{i}" for i in range(96)]
    sl = {t: i % 48 for i, t in enumerate(ids)}
    assert v2.cluster_design_problems(ids, sl, full_set=True) == []
    bad = {t: i % 24 for i, t in enumerate(ids)}  # the Amendment-A shape: 24 clusters of 4
    (p,) = v2.cluster_design_problems(ids, bad, full_set=True)
    assert "1 to 2 tasks in each non-empty cell" in p and "found 96 tasks in 24 clusters of sizes [4]" in p


def _v2b_log(path, accepted=range(400, 496), extra=()):
    """A synthetic v2b generation log: one accepted row per slot index (plus a rejected attempt before each)."""
    rows = []
    for i in accepted:
        rows.append(dict(task_id=f"x{i}-a0", slot_index=i, attempt=0, accepted=False))
        rows.append(dict(task_id=f"x{i}-a1", slot_index=i, attempt=1, accepted=True))
    rows += list(extra)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


# §6.2, written out by hand: the 12 (shape, profile) pairs in lexicographic order, even index {0.6, 1.0},
# odd index {0.8, 1.5}. Independent of generate_v2.cells() ordering.
SUBSET_6_2 = {
    ("burst", "embed-bge-m3-k8", 0.6), ("burst", "embed-bge-m3-k8", 1.0),
    ("burst", "rerank-deep", 0.8), ("burst", "rerank-deep", 1.5),
    ("burst", "rerank-qwen3-std", 0.6), ("burst", "rerank-qwen3-std", 1.0),
    ("burst", "rerank-std", 0.8), ("burst", "rerank-std", 1.5),
    ("ramp", "embed-bge-m3-k8", 0.6), ("ramp", "embed-bge-m3-k8", 1.0),
    ("ramp", "rerank-deep", 0.8), ("ramp", "rerank-deep", 1.5),
    ("ramp", "rerank-qwen3-std", 0.6), ("ramp", "rerank-qwen3-std", 1.0),
    ("ramp", "rerank-std", 0.8), ("ramp", "rerank-std", 1.5),
    ("steady", "embed-bge-m3-k8", 0.6), ("steady", "embed-bge-m3-k8", 1.0),
    ("steady", "rerank-deep", 0.8), ("steady", "rerank-deep", 1.5),
    ("steady", "rerank-qwen3-std", 0.6), ("steady", "rerank-qwen3-std", 1.0),
    ("steady", "rerank-std", 0.8), ("steady", "rerank-std", 1.5),
}
_V2B_ID = __import__("re").compile(r"^v2b-(steady|ramp|burst)-(.+)-t([\d.]+)-k(\d+)-a\d+$")


def _registered_v2b_log(path):
    """A v2b log built from the generator's own slots (main_slots_v2b): accepted attempt 1 of every slot."""
    from capacitybench import generate_v2 as g2

    rows = []
    for sl in g2.main_slots_v2b():
        rows += [dict(task_id=sl.task_id(0), slot_index=sl.index, attempt=0, accepted=False),
                 dict(task_id=sl.task_id(1), slot_index=sl.index, attempt=1, accepted=True)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_subset_ids_v2_is_the_balanced_24_task_rule(tmp_path):
    ids = v2.subset_ids_v2(_registered_v2b_log(tmp_path / "log.jsonl"))
    assert len(ids) == 24 == len(set(ids))
    parsed = [_V2B_ID.match(t).groups() for t in ids]
    assert {k for *_, k in parsed} == {"0"}  # replicate 0 only
    assert {(sc, prof, float(t)) for sc, prof, t, _k in parsed} == SUBSET_6_2
    assert Counter(float(t) for _s, _p, t, _k in parsed) == {0.6: 6, 0.8: 6, 1.0: 6, 1.5: 6}


@pytest.fixture
def amend_a(tmp_path, monkeypatch):
    """The Amendment A set (96 tasks, slots 200+, data/v2/superseded/) laid out as data/v2/tasks.jsonl under a temp
    repo root that v2_report treats as the committed scored set; returns (tasks path, its ids)."""
    root = tmp_path / "amend_a_root"
    (root / "data/v2").mkdir(parents=True)
    dst = root / "data/v2/tasks.jsonl"
    dst.write_text((ROOT / "data/v2/superseded/tasks.jsonl").read_text())
    (root / "models_v2.txt").write_text((ROOT / "models_v2.txt").read_text())
    monkeypatch.setattr(v2, "_ROOT", root)
    return dst, [json.loads(ln)["task_id"] for ln in dst.read_text().splitlines() if ln.strip()]


def _COMMITTED_LINES():
    return [ln for ln in (ROOT / "data/v2/tasks.jsonl").read_text().splitlines() if ln.strip()]


def _committed_ids():
    return [json.loads(ln)["task_id"] for ln in _COMMITTED_LINES()]


def _v2b_log_for(ids, path, n=96):
    """A v2b log that puts task ids[i] at slot index 400 + i (cell i % 48) for the first n ids."""
    path.write_text("".join(json.dumps(dict(task_id=t, slot_index=400 + i, attempt=0, accepted=True)) + "\n"
                            for i, t in enumerate(ids[:n])))
    return path


def test_v2_cluster_map_uses_the_48_cells_full_and_subset(tmp_path, amend_a):
    tasks_path, ids = amend_a
    log = _v2b_log_for(ids, tmp_path / "log.jsonl")
    tasks = {t: None for t in ids}
    sl, clusters, full = v2.v2_cluster_map(log, tasks, tasks_path)
    assert full and len(set(clusters.values())) == 48
    assert all(clusters[t] == f"s{i % 48}" for i, t in enumerate(ids))  # j and j + 24 never merge
    assert clusters[ids[0]] != clusters[ids[24]] and clusters[ids[0]] == clusters[ids[48]]
    sub = tmp_path / "sub.jsonl"
    lines_a = tasks_path.read_text().splitlines()
    sub.write_text("".join(ln + "\n" for ln in (lines_a[0], lines_a[24])))
    sl2, c2, full2 = v2.v2_cluster_map(log, {ids[0]: None, ids[24]: None}, sub)
    assert not full2 and c2 == {ids[0]: "s0", ids[24]: "s24"} and len(set(sl2.values())) == 48


def test_v2_cluster_map_accepts_a_log_without_48_cells_and_refuses_another_design(tmp_path, pin_r):
    ids = _committed_ids()
    sub = tmp_path / "sub.jsonl"
    sub.write_text(_COMMITTED_LINES()[0] + "\n")
    sl, c, full = v2.v2_cluster_map(_v2b_log_for(ids, tmp_path / "log.jsonl", n=24), {ids[0]: None}, sub)  # cells 0..23
    assert not full and c == {ids[0]: "s0"} and len(set(sl.values())) == 24  # empty cells are allowed (spec 10)
    stale = tmp_path / "stale.jsonl"  # an Amendment-A style log (slot index 200+)
    stale.write_text(json.dumps(dict(task_id=ids[0], slot_index=203, attempt=0, accepted=True)) + "\n")
    with pytest.raises(SystemExit) as e:
        v2.v2_cluster_map(stale, {ids[0]: None}, sub)
    assert "203" in str(e.value.code)


def test_main_on_a_v2b_log_reports_48_clusters(tmp_path, monkeypatch, amend_a):
    tasks_path, ids_a = amend_a
    import types
    monkeypatch.setattr(v2, "check_logs", lambda *a, **k: [])
    monkeypatch.setattr(v2, "load_token_rows", lambda *a, **k: [])
    monkeypatch.setitem(sys.modules, "_logs", types.SimpleNamespace(load_samples=lambda d, skipped_logs=None, **k: []))
    log = _v2b_log_for(ids_a, tmp_path / "log.jsonl")
    out = tmp_path / "out"
    assert v2.main(["logs-v2", "--slots", str(log), "--tasks", str(tasks_path), "--out", str(out),
                    "--reps", "10"]) == 0
    assert "Inference unit: slot cluster (48 clusters over 96 tasks)" in (out / "report_output.txt").read_text()


def test_subset_ids_v2_refuses_a_log_from_another_design(tmp_path):
    p = _v2b_log(tmp_path / "log.jsonl", extra=[dict(task_id="old", slot_index=203, accepted=True)])
    with pytest.raises(ValueError, match="203"):
        v2.subset_ids_v2(p)


def test_v2_with_too_few_feasible_clusters_is_not_testable_and_outside_the_family():
    opus, haiku = v2.report.DEFAULT_H5
    clusters, recs, sens = {}, [], []
    for c in range(6):  # 6 feasible clusters < V2_MIN_CLUSTERS
        t = f"c{c}"
        clusters[t] = f"s{c}"
        for model, s in ((opus, 0.9), (haiku, 0.4)):
            recs.append(dict(model=model, mode="oneshot", task_id=t, epoch=1, score=s, passed=True, valid=True,
                             errored=False, tightness=1.0, efficiency=1.0))
            for d in ("0", "45"):
                sens.append(dict(model=model, mode="oneshot", delta_ms=d, task_id=t, score=str(s), block="pre-registered"))
    assert v2.V2_MIN_CLUSTERS == 7
    out = v2.build_headlines(recs, [], [], clusters, sens=sens, v1_reps=10, maxt_reps=10, boot_reps=10)
    text = "\n".join(out["lines"])
    assert "WARNING: family incomplete (missing input: V3, V4)" in text  # no baselines here; V2 is never in it
    assert "V2 (exploratory) oneshot (primary): not testable (6 feasible clusters < 7" in text
    assert "  V2:" not in text


# ---- v2b redesign (Task 10): V3 comparator, fixed-template reference, exact sign-flip at 48, power

def _base(name, scores, prefix="t"):
    return [dict(model=f"baseline:{name}", mode="n/a", task_id=f"{prefix}{i}", epoch=0, score=s)
            for i, s in enumerate(scores)]


def test_v3_comparator_picks_stronger_tie_plan_probe():
    recs = _base("template_probe", [0.9, 0.7]) + _base("plan_probe", [0.5, 0.6])
    assert v2.v3_comparator(recs) == "template_probe"
    assert v2.v3_comparator(_base("template_probe", [0.5, 0.6]) + _base("plan_probe", [0.5, 0.6])) == "plan_probe"
    assert v2.v3_comparator(_base("template_probe", [0.1, 0.2]) + _base("plan_probe", [0.5, 0.6])) == "plan_probe"
    assert v2.v3_comparator(_base("plan_probe", [0.5, 0.6])) == "plan_probe"  # no template_probe rows
    # only tasks both arms have count: t2 (template_probe 0.0) is not shared
    recs = _base("template_probe", [0.6, 0.7, 0.0]) + _base("plan_probe", [0.5, 0.6])
    assert v2.v3_comparator(recs) == "template_probe"


def _v3_v4_fixture(arm_scores):
    opus = v2.report.DEFAULT_H5[0]
    rng = np.random.default_rng(5)
    clusters, recs, base = {}, [], []
    for c in range(8):
        for k in range(2):
            t = f"c{c}k{k}"
            clusters[t] = f"s{c}"
            for mode in ("oneshot", "loadtest"):
                recs.append(dict(model=opus, mode=mode, task_id=t, epoch=1, score=float(rng.uniform(0.5, 1)),
                                 passed=True, valid=True, errored=False, tightness=1.0, efficiency=1.0))
            for arm, (lo, hi) in arm_scores.items():
                base.append(dict(model=f"baseline:{arm}", mode="n/a", task_id=t, epoch=0, score=float(rng.uniform(lo, hi))))
    return opus, clusters, recs, base


def test_v3_uses_the_comparator_arm_and_prints_both_means():
    arms = {"template_probe": (0.6, 0.9), "plan_probe": (0.0, 0.5), "queueing_v2": (0.0, 0.5), "fixed_template": (0.0, 0.4)}
    opus, clusters, recs, base = _v3_v4_fixture(arms)
    out = v2.build_headlines(recs, base, [], clusters, sens=None, v1_reps=10, maxt_reps=10, boot_reps=10)
    tm = lambda m: v2.report.task_means(base, f"baseline:{m}", "n/a", "score")  # noqa: E731
    (cl,) = [x for x in out["lines"] if x.startswith("V3 comparator:")]
    assert cl.startswith("V3 comparator: template_probe ")
    assert f"template_probe={np.mean(list(tm('template_probe').values())):.3f}" in cl
    assert f"plan_probe={np.mean(list(tm('plan_probe').values())):.3f}" in cl
    (line,) = [x for x in out["lines"] if x.startswith(f"V3 {opus} loadtest - ")]
    assert line.startswith(f"V3 {opus} loadtest - template_probe:")
    m, *_ = v2._cluster_t(v2.paired_diff_dict(v2.report.task_means(recs, opus, "loadtest", "score"), tm("template_probe")),
                          clusters)
    assert f"diff={m:+.3f}" in line
    assert {r["arm"] for r in out["maxt"] if r["mode"] == "loadtest"} == {"template_probe"}
    assert any(x.startswith("V3 secondary:") and "vs template_probe (loadtest)" in x for x in out["lines"])
    assert "chosen on" not in cl
    # an explicit arm (chosen in main on the --tasks set) overrides the subset's own choice; the label says where
    for full, where in ((True, "chosen on the full scored set"), (False, "chosen on the --tasks set")):
        out2 = v2.build_headlines(recs, base, [], clusters, sens=None, v1_reps=10, maxt_reps=10, boot_reps=10,
                                  v3_arm="plan_probe", v3_full_set=full)
        assert any(x.startswith(f"V3 {opus} loadtest - plan_probe at delta*=") for x in out2["lines"])
        (c2,) = [x for x in out2["lines"] if x.startswith("V3 comparator:")]
        assert where in c2 and c2.count("chosen on") == 1


def test_v4_fixed_template_reference_is_descriptive_and_outside_the_family():
    arms = {"plan_probe": (0.0, 0.5), "queueing_v2": (0.0, 0.5), "fixed_template": (0.0, 0.4)}
    opus, clusters, recs, base = _v3_v4_fixture(arms)
    out = v2.build_headlines(recs, base, [], clusters, sens=None, v1_reps=10, maxt_reps=10, boot_reps=10)
    (ref,) = [x for x in out["lines"] if x.startswith("V4 reference (descriptive):")]
    assert ref.startswith(f"V4 reference (descriptive): {opus} oneshot - fixed_template: diff=")
    lines = out["lines"]
    start = lines.index(next(x for x in lines if x.startswith("Confirmatory")))
    block = lines[start:lines.index(next(x for x in lines if x.startswith("Family 2")))]  # the V3-V5 family only
    assert sum("fixed_template" in x for x in block) == 0
    (v4,) = [x for x in block if x.startswith("  V4:")]
    m, *_ = v2._cluster_t(v2.paired_diff_dict(v2.report.task_means(recs, opus, "oneshot", "score"),
                                              v2.report.task_means(base, "baseline:queueing_v2", "n/a", "score")), clusters)
    assert f"estimate={m:+.3f}" in v4
    out2 = v2.build_headlines(recs, [b for b in base if "fixed" not in b["model"]], [], clusters, sens=None,
                              v1_reps=10, maxt_reps=10, boot_reps=10)
    assert any(x.startswith("V4 reference (descriptive):") and "n/a" in x for x in out2["lines"])


def test_v8_label_is_dev_trace_search_reference():
    base = _base("dev_exhaustive", [1.0, 0.0])
    for b in base:
        b["passed"] = b["score"] > 0
    out = v2.build_headlines([], base, [], {}, sens=None, v1_reps=10, maxt_reps=10, boot_reps=10)
    (line,) = [x for x in out["lines"] if x.startswith("V8")]
    assert line == "V8 dev_exhaustive (dev-trace search reference) pass rate: 0.500 over 2 tasks"
    assert not any("ceiling reference" in x for x in out["lines"])


def test_v7_stability_line_is_at_k_equal_to_the_number_of_cells(monkeypatch):
    from capacitybench import slots as S

    recs = []
    for m, s in (("p/a", 0.9), ("p/b", 0.4)):
        recs += [dict(model=m, mode="oneshot", task_id=f"t{i}", epoch=1, score=s, passed=True, valid=True,
                      errored=False, tightness=1.0, efficiency=1.0) for i in range(96)]
    clusters = {f"t{i}": f"s{i % 48}" for i in range(96)}
    for legacy in (24, 48):  # the slots.py default (24 until Task 7) must not matter: k is the number of cells
        monkeypatch.setattr(S, "N_SLOTS", legacy)
        out = v2.build_headlines(recs, [], [], clusters, sens=None, v1_reps=10, maxt_reps=10, boot_reps=10)
        assert "V7 ranking_stability at k=48 (descriptive): oneshot=1.000" in out["lines"]


def test_sign_flip_exact_at_48_clusters():
    assert v2.SIGN_FLIP_EXACT_MAX == 48
    rng = np.random.default_rng(0)
    d = {f"t{c}_{k}": float(rng.normal(0.1, 0.3)) for c in range(48) for k in range(2)}
    cl = {t: t.split("_")[0] for t in d}
    p1, p2 = v2.sign_flip_p(d, cl, seed=1), v2.sign_flip_p(d, cl, seed=2)
    assert p1 == p2 and (p1 * 2.0**48) == round(p1 * 2.0**48)
    pos = {f"t{i}": 0.1 + i for i in range(48)}
    assert v2.sign_flip_p(pos, {t: t for t in pos}, "greater") == 2.0 ** -48


def test_mde_reproduces_old_table_and_new_design():
    assert [round(v2.mde(0.385, 24, 4, r, 0.0125), 3) for r in (0.05, 0.25, 0.5)] == [0.150, 0.185, 0.222]
    assert [round(v2.mde(0.385, 48, 2, r, 0.05 / 3), 3) for r in (0.05, 0.25, 0.5)] == [0.134, 0.146, 0.160]
    assert [round(v2.mde(0.44, 48, 2, r, 0.05 / 3), 3) for r in (0.05, 0.25, 0.5)] == [0.153, 0.167, 0.183]


# ---- pre-tag rank 7: exact sign-flip, floor/ceiling rule, max-T tilt, rank sets

def _brute_sign_flip(cm, side):
    import itertools
    obs = sum(cm)
    n = 0
    for s in itertools.product((1, -1), repeat=len(cm)):
        v = sum(a * b for a, b in zip(s, cm))
        n += (abs(v) >= abs(obs) - 1e-12) if side == "two-sided" else (v >= obs - 1e-12)
    return n / 2 ** len(cm)


def test_sign_flip_p_is_exact():
    rng = np.random.default_rng(12)
    for g in (3, 9, 12):
        cm = [float(x) for x in rng.normal(0.1, 0.3, size=g)]
        diffs = {f"t{i}_{k}": cm[i] for i in range(g) for k in range(2)}
        cl = {t: t.split("_")[0] for t in diffs}
        for side in ("two-sided", "greater"):
            assert v2.sign_flip_p(diffs, cl, side) == pytest.approx(_brute_sign_flip(cm, side), abs=1e-15), (g, side)
    pos = {f"t{i}": 0.1 + i for i in range(24)}
    own = {t: t for t in pos}
    assert v2.sign_flip_p(pos, own, "greater") == 2.0 ** -24 and v2.sign_flip_p(pos, own) == 2.0 ** -23
    assert v2.sign_flip_p({t: 0.0 for t in pos}, own) == 1.0
    assert math.isnan(v2.sign_flip_p({}, {}))


def test_floor_ceiling_rule_switches_registered_p_to_sign_flip():
    cl = {f"t{i}": f"s{i}" for i in range(10)}
    floor = {t: 0.0 for t in cl}
    floor.update(t0=0.2, t1=0.4, t2=0.1)  # 7 of 10 cluster means exactly 0
    mid = {t: 0.3 + 0.01 * i for i, t in enumerate(cl)}
    assert v2.at_bound(floor, cl) and not v2.at_bound(mid, cl)
    assert v2.at_bound({t: 1.0 for t in cl}, cl)
    line, est, p = v2._paired_line("X", mid, floor, cl)
    assert p == v2.sign_flip_p(v2.paired_diff_dict(mid, floor), cl) and "registered p: exact sign-flip" in line
    line2, _e, p2 = v2._paired_line("Y", mid, {t: v - 0.1 for t, v in mid.items()}, cl)
    assert "registered p: t" in line2 and "sign-flip p=" in line2 and "bootstrap" not in line2


def test_maxt_degenerate_replicates_are_not_set_to_zero():
    # one column is constant in all but one cluster: many bootstrap replicates have zero SE for it
    G = 12
    clusters = {f"t{i}": f"s{i}" for i in range(G)}
    rng = np.random.default_rng(1)
    dm = {"A": {t: float(rng.normal(0.2, 0.3)) for t in clusters}, "B": {t: (1.0 if t == "t0" else 0.0) for t in clusters}}
    # a replicate with zero bootstrap SE is studentised by the full-sample SE instead of being set to t* = 0
    t = v2._studentise(np.array([[0.1, 1.0, 0.5]]), np.array([0.1, 0.5, 0.5]), np.array([[0.0, 0.0, 0.2]]),
                       np.array([0.1, 0.25, 0.1]))
    assert t.tolist() == [[0.0, 2.0, 0.0]]
    rows = {r["model"]: r for r in v2.maxt_intervals(dm, clusters, reps=500, seed=0)}
    idx = np.random.default_rng(0).integers(0, G, size=(500, G))  # the old rule (t* = 0) on the same draws
    _m, _l, C = v2._cluster_matrix(dm, clusters)
    Cb = C[idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        old = np.abs(Cb.mean(axis=1) - C.mean(axis=0)) / (Cb.std(axis=1, ddof=1) / math.sqrt(G))
    old = float(np.quantile(np.where(np.isfinite(old), old, 0.0).max(axis=1), 0.95))
    se = C.std(axis=0, ddof=1) / math.sqrt(G)
    new = v2._studentise(Cb.mean(axis=1), C.mean(axis=0), Cb.std(axis=1, ddof=1) / math.sqrt(G), se)
    assert rows["A"]["crit"] == pytest.approx(float(np.quantile(new.max(axis=1), 0.95))) and rows["A"]["crit"] >= old
    const = {"A": dm["A"], "C": {t: 0.25 for t in clusters}}  # zero full-sample SE: excluded from the max
    rc = {r["model"]: r for r in v2.maxt_intervals(const, clusters, reps=500, seed=0)}
    assert rc["C"]["ci_lo"] == rc["C"]["ci_hi"] == pytest.approx(0.25) and math.isfinite(rc["A"]["crit"])


def test_rank_sets_from_simultaneous_pairwise_intervals():
    rng = np.random.default_rng(5)
    clusters = {f"t{i}": f"s{i % 24}" for i in range(96)}
    ts = {m: {t: float(rng.normal(mu, 0.1)) for t in clusters} for m, mu in (("A", 0.0), ("B", 0.5), ("C", 0.52), ("D", 1.0))}
    ri = {r["model"]: r for r in v2.rank_intervals(ts, clusters, reps=400, seed=0)}
    assert (ri["D"]["rank"], ri["D"]["rank_lo"], ri["D"]["rank_hi"]) == (1, 1, 1)
    assert (ri["A"]["rank"], ri["A"]["rank_lo"], ri["A"]["rank_hi"]) == (4, 4, 4)
    assert ri["B"]["rank_lo"] == 2 and ri["B"]["rank_hi"] == 3 and ri["C"]["rank_lo"] == 2 and ri["C"]["rank_hi"] == 3
    pw = {(r["model_a"], r["model_b"]): r for r in v2.pairwise_maxt(ts, clusters, reps=400, seed=0)}
    assert pw[("B", "C")]["ci_lo"] < 0 < pw[("B", "C")]["ci_hi"] and pw[("A", "D")]["ci_hi"] < 0


# ---- fix round 1 (PR #5): generate-config check, shared admission, registered families

def test_models_file_parse_registered_and_expected_config():
    mf = v2.load_models_file(ROOT / "models_v2.txt")
    assert len(mf["registered"]) == 7 and "openai/gpt-6.3-astra" in mf["models"]
    assert "openai/gpt-6.3-astra" not in mf["registered"]
    assert mf["h5"] == ("anthropic/claude-opus-5-5", "anthropic/claude-haiku-5-5")
    q = v2.expected_generate_config(mf["models"]["openai-api/cbqwen/qwen3-30b-a3b"])
    assert q == dict(max_tokens=16000, temperature=0.7, top_p=0.8, top_k=None, reasoning_effort=None,
                     reasoning_tokens=None, extra_body={"top_k": 20})
    o = v2.expected_generate_config(mf["models"]["openai/gpt-6.3-astra"])
    assert o["temperature"] is None and o["reasoning_effort"] == "medium" and o["max_tokens"] == 16000


def test_generate_config_refusal_names_the_field():
    mf = v2.load_models_file(ROOT / "models_v2.txt")
    ok = {"max_connections": 16, "max_tokens": 16000, "temperature": 1.0, "reasoning_effort": "medium"}
    assert v2.generate_config_refusal("a.eval", "anthropic/claude-opus-5-5", ok, mf) is None
    why = v2.generate_config_refusal("b.eval", "anthropic/claude-opus-5-5", dict(ok, reasoning_effort="high"), mf)
    assert "b.eval" in why and "reasoning_effort" in why and "'high'" in why and "'medium'" in why
    why = v2.generate_config_refusal("c.eval", "anthropic/claude-opus-5-5", dict(ok, max_tokens=8192), mf)
    assert "max_tokens" in why
    assert "not in" in v2.generate_config_refusal("d.eval", "openai/gpt-5", ok, mf)
    q = {"max_tokens": 16000, "temperature": 0.7, "top_p": 0.8, "extra_body": {"top_k": 20}}
    assert v2.generate_config_refusal("e.eval", "openai-api/cbqwen/qwen3-30b-a3b", q, mf) is None
    assert "extra_body" in v2.generate_config_refusal("f.eval", "openai-api/cbqwen/qwen3-30b-a3b",
                                                       dict(q, extra_body=None), mf)


def test_check_logs_refuses_a_log_run_with_other_flags(tmp_path, monkeypatch):
    import types
    import inspect_ai.log as L
    monkeypatch.chdir(ROOT)
    gcfg = types.SimpleNamespace(model_dump=lambda **k: {"max_tokens": 16000, "temperature": 1.0,
                                                          "reasoning_effort": "high"})
    hdr = types.SimpleNamespace(status="success", eval=types.SimpleNamespace(
        task="capacitybench", task_file=V2_HDR, model="anthropic/claude-haiku-5-5", model_generate_config=gcfg,
        task_args={"mode": "oneshot", "variant": 0, "tasks_path": "data/v2/tasks.jsonl"}))
    monkeypatch.setattr(L, "list_eval_logs", lambda *a, **k: [types.SimpleNamespace(name="x/hi.eval")])
    monkeypatch.setattr(L, "read_eval_log", lambda *a, **k: hdr)
    mf = v2.load_models_file(ROOT / "models_v2.txt")
    (why,) = v2.check_logs([tmp_path], 0, False, "data/v2/tasks.jsonl", models=mf)
    assert "hi.eval" in why and "reasoning_effort" in why
    with pytest.raises(SystemExit) as e:
        v2.require_v2_logs([tmp_path], "data/v2/tasks.jsonl")  # the gate of the other scripts checks it too
    assert "reasoning_effort" in str(e.value.code)


def _full_records(model, mode, ids, infra_on=()):
    return [dict(model=model, mode=mode, task_id=t, epoch=e, score=0.0 if (t, e) in infra_on else 1.0,
                 errored=(t, e) in infra_on, error="error:RateLimitError" if (t, e) in infra_on else None)
            for t in ids for e in (1, 2, 3)]


def test_variant0_admission_uses_the_full_run_even_for_a_subset(amend_a):
    """2 infra errors on subset tasks: 2/72 = 2.8% on the 24-task subset, 2/288 = 0.7% on the full run. The base
    (variant 0) is admitted on the full run in every analysis; a variant run is judged on its own subset."""
    full = sorted(v2._task_lines(amend_a[0]))
    sub = full[::4]  # any 24 tasks of the run: admission does not depend on which subset
    assert len(full) == 96 and len(sub) == 24
    recs = _full_records("m/x", "oneshot", full, infra_on={(sub[0], 1), (sub[1], 1)})
    assert v2.admission_task_ids(sub, variant=0, v2_content=True) == full
    kept, rows = v2.admit_v2(recs, sub, variant=0, v2_content=True)
    assert rows[0]["admitted"] and rows[0]["n_expected"] == 288 and {r["model"] for r in kept} == {"m/x"}
    sub_recs = [r for r in recs if r["task_id"] in set(sub)]
    kept1, rows1 = v2.admit_v2(sub_recs, sub, variant=1, v2_content=True)
    assert not rows1[0]["admitted"] and rows1[0]["n_expected"] == 72 and kept1 == []
    assert v2.admission_task_ids(["a", "b"], variant=0, v2_content=False) == ["a", "b"]  # v1: the given tasks


def test_registered_families_ignore_secondary_models():
    rng = np.random.default_rng(3)
    clusters = {f"t{i}": f"s{i % 24}" for i in range(48)}
    reg = ["anthropic/claude-opus-5-5", "anthropic/claude-haiku-5-5", "m/c"]

    def recs(models):
        out = []
        for j, m in enumerate(models):
            for mode in ("oneshot", "loadtest"):
                for t in clusters:
                    out.append(dict(model=m, mode=mode, task_id=t, epoch=1, score=float(np.clip(rng.normal(0.3 + 0.1 * j, 0.2), 0, 1)),
                                    passed=True, valid=True, errored=False, tightness=1.0, efficiency=1.0))
        return out
    base = recs(reg)
    extra = [dict(r, model="m/secondary") for r in recs(["x"]) if r["task_id"] != "t0"]  # incomplete secondary
    fam, sec = v2.split_family(base + extra, reg)
    assert {r["model"] for r in sec} == {"m/secondary"} and {r["model"] for r in fam} == set(reg)
    h1 = v2.build_headlines(fam, [], [], clusters, sens=None, v1_reps=20, maxt_reps=50, boot_reps=20)
    h2 = v2.build_headlines(v2.split_family(base, reg)[0], [], [], clusters, sens=None, v1_reps=20, maxt_reps=50, boot_reps=20)
    assert h1["lines"] == h2["lines"] and h1["ranking"] == h2["ranking"]
    assert v2.clustered_paired(fam, clusters) == v2.clustered_paired(v2.split_family(base, reg)[0], clusters)
    rows = v2.secondary_rows(sec, [], clusters)
    assert {(r["model"], r["mode"]) for r in rows} == {("m/secondary", "oneshot"), ("m/secondary", "loadtest")}
    assert all(r["n_tasks"] == 47 for r in rows)
    assert v2.split_family(base + extra, []) == (base + extra, [])  # no REGISTERED list: everything is family


def test_v2_cluster_map_refuses_a_slot_past_the_two_v2b_replicates(tmp_path, pin_r):
    """Review finding 3: v2b has 48 cells x 2 replicates, slots 400..495. Slot 496 is from another design and is
    refused, not re-clustered into cell 0 (load_slots got the v1 default of 4 replicates)."""
    ids = _committed_ids()
    log = _v2b_log_for(ids, tmp_path / "log.jsonl")
    with log.open("a") as f:
        f.write(json.dumps(dict(task_id="stale-x", slot_index=496, attempt=0, accepted=True)) + "\n")
    with pytest.raises(SystemExit) as e:
        v2.v2_cluster_map(log, {t: None for t in ids}, ROOT / "data/v2/tasks.jsonl")
    assert "outside [400, 496)" in str(e.value.code)


# ---------------------------------------------------------------- spec 10 step 1c: unequal cells

def test_s10_unequal(tmp_path, pin_r, amend_a):
    """Cells hold 1 to R tasks and empty cells are allowed; V7 runs at k = G (the non-empty cells); the split-half
    tau compares floor(G/2) against ceil(G/2) cells."""
    slots = {f"t{c}_{k}": c for c in range(40) for k in range(1 + c % 2)}  # 40 non-empty cells of 1 or 2, 8 empty
    ids = sorted(slots)
    assert v2.cluster_design_problems(ids, slots, full_set=True) == []
    three = dict(slots, t0_extra=1)  # cell 1 holds 3
    assert v2.cluster_design_problems(sorted(three), three, full_set=True)
    pin_r(3)
    assert v2.cluster_design_problems(sorted(three), three, full_set=True) == []
    four = dict(three, t0_extra2=1)
    assert v2.cluster_design_problems(sorted(four), four, full_set=True)
    # the full committed set with unequal cells (R = 3): replicate 2 of cell 0 holds the last task, cell 47 holds 1
    cids = amend_a[1]
    log = tmp_path / "log.jsonl"
    log.write_text("".join(json.dumps(dict(task_id=t, slot_index=400 + i if i < 95 else 400 + 96, attempt=0,
                                           accepted=True)) + "\n" for i, t in enumerate(cids)))
    sl, clusters, full = v2.v2_cluster_map(log, {t: None for t in cids}, amend_a[0])
    sizes = Counter(clusters.values())
    assert full and sizes["s0"] == 3 and sizes["s47"] == 1 and len(sizes) == 48
    pin_r(2)
    with pytest.raises(SystemExit):  # slot 496 is outside 48 x 2
        v2.v2_cluster_map(log, {t: None for t in cids}, amend_a[0])
    # V7 at k = G
    recs = []
    for m, sc in (("p/a", 0.9), ("p/b", 0.4)):
        recs += [dict(model=m, mode="oneshot", task_id=t, epoch=1, score=sc, passed=True, valid=True, errored=False,
                      tightness=1.0, efficiency=1.0) for t in ids]
    cl = {t: f"s{c}" for t, c in slots.items()}
    out = v2.build_headlines(recs, [], [], cl, sens=None, v1_reps=10, maxt_reps=10, boot_reps=10)
    assert "V7 ranking_stability at k=40 (descriptive): oneshot=1.000" in out["lines"]
    assert any(r["k"] == 40 for r in out["stability"]) and [r["k"] for r in out["stability"]][:5] == list(v2.KS)
    # split-half with G = 3: one cell against the other two, so every draw reverses the order here
    ts = {"A": {"c1": 1.0, "c2": 1.0, "c3": 0.0}, "B": {"c1": 0.0, "c2": 0.0, "c3": 3.0}}
    tau, lo, hi = v2.split_half_tau(ts, {"c1": "s1", "c2": "s2", "c3": "s3"}, draws=50)
    assert tau == lo == hi == -1.0


def test_s10_subset(tmp_path, pin_r):
    """One task per selected non-empty cell (at most 24): the lowest accepted replicate of each selected cell."""
    from capacitybench import generate_v2 as g2

    cells = g2.cells()
    pairs = sorted({(sh, pr) for sh, pr, _ in cells})
    want = {pair: ({0.6, 1.0} if i % 2 == 0 else {0.8, 1.5}) for i, pair in enumerate(pairs)}
    sel = [j for j, (sh, pr, t) in enumerate(cells) if t in want[(sh, pr)]]
    assert len(sel) == 24
    a, b = sel[0], sel[1]
    full = v2.subset_ids_v2(_v2b_log(tmp_path / "full.jsonl"))
    assert full == [f"x{400 + j}-a1" for j in sel]
    # cell a lost replicate 0: its replicate 1 stands in; cell b lost both replicates: empty, not filled
    log = _v2b_log(tmp_path / "log.jsonl", accepted=[i for i in range(400, 496) if i not in (400 + a, 400 + b, 448 + b)])
    got = v2.subset_ids_v2(log)
    assert len(got) == 23 and f"x{448 + a}-a1" in got and not any(t in got for t in (f"x{400 + b}-a1", f"x{448 + b}-a1"))
    pin_r(3)  # replicate 2 is used only when replicates 0 and 1 are missing
    log3 = _v2b_log(tmp_path / "log3.jsonl", accepted=[i for i in range(400, 544) if i not in (400 + a, 448 + a)])
    assert f"x{496 + a}-a1" in v2.subset_ids_v2(log3) and len(v2.subset_ids_v2(log3)) == 24
    with pytest.raises(ValueError, match="203"):  # a log from another design is still refused
        v2.subset_ids_v2(_v2b_log(tmp_path / "old.jsonl", extra=[dict(task_id="old", slot_index=203, accepted=True)]))


import test_v2_report_tierc as _tierc  # noqa: E402  (its balanced 48 x 2 main fixture and the 57742bb GOLDEN hashes)

tierc_main_fixture = _tierc.tierc_main_fixture


@pytest.mark.parametrize("r", [2, 3])
def test_s10_byte_identical_57742bb(tierc_main_fixture, tmp_path, monkeypatch, r, amend_a):
    """On a balanced 48 x 2 input the report is byte-identical to analysis/v2_report.py at 57742bb (prereg Addendum 6
    item 1, as edited by spec 10): every output of the main fixture's run matches the GOLDEN sha256s recorded at
    57742bb, at R = 2 and at R = 3; the cluster design on a balanced v2b log is accepted with the 48 cells of 2."""
    from capacitybench import generate_v2 as g2

    monkeypatch.setattr(g2, "REPLICATES", r)
    assert _tierc._outputs(tierc_main_fixture.run()) == _tierc.GOLDEN
    cids = amend_a[1]
    sl, clusters, full = v2.v2_cluster_map(_v2b_log_for(cids, tmp_path / "log.jsonl"), {t: None for t in cids},
                                           amend_a[0])
    assert full and set(Counter(clusters.values()).values()) == {2} and len(set(clusters.values())) == 48
    assert v2.cluster_design_problems(cids, sl, full_set=True) == []


def test_s10_fix1_slot_replicates(tmp_path, pin_r):
    """R for the cell map: the log's own for a dev task file (dev10 at R = 4), REPLICATES for the scored set,
    never below REPLICATES."""
    from capacitybench import generate_v2 as g2

    s = {x.index: x for x in g2.main_slots_v2b(replicates=4, namespace="dev10")}
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps(dict(slot=s[591].name, task_id="a", slot_index=591, accepted=True)) + "\n"
                   + json.dumps(dict(task_id="b", slot_index=999, accepted=False)) + "\n")
    assert v2.slot_replicates(log, tmp_path / "dev.jsonl") == 4
    log.write_text(json.dumps(dict(slot=s[401].name, task_id="a", slot_index=401, accepted=True)) + "\n")
    assert v2.slot_replicates(log, tmp_path / "dev.jsonl") == 2


def _design_log(path, slots):
    path.write_text("".join(json.dumps(dict(slot=x.name, slot_index=x.index, task_id=x.task_id(0), accepted=True))
                            + "\n" for x in slots))
    return path


def test_s10_fix2_slot_replicates_refuses_another_design(tmp_path, pin_r):
    """Fix round 2: a log of another design (a 3-profile set: 36 cells, R = 3) is refused, as load_slots refused
    it at R = 2; the dev10-shaped log (48 cells, R = 4) is accepted; a row without its slot name is refused."""
    from capacitybench import generate_v2 as g2

    dev = tmp_path / "dev.jsonl"
    log = _design_log(tmp_path / "a.jsonl", g2.main_slots_v2b(replicates=4, namespace="dev10"))
    assert v2.slot_replicates(log, dev) == 4
    three = g2.main_slots_v2b(replicates=3, namespace="dev11", profiles=g2.PROFILES_V2[:3])
    assert max(x.index for x in three) < 400 + 48 * 3  # the slot indices alone cannot tell the designs apart
    with pytest.raises(SystemExit, match="48-cell"):
        v2.slot_replicates(_design_log(tmp_path / "b.jsonl", three), dev)
    log.write_text(json.dumps(dict(task_id="a", slot_index=401, accepted=True)) + "\n")
    with pytest.raises(SystemExit, match="48-cell"):
        v2.slot_replicates(log, dev)
