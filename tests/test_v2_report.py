"""v2 analysis (analysis/v2_report.py)."""
import importlib.util
import math
import sys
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
    p = v2.dev_percentile(t, c)
    assert 0.0 <= p <= 1.0 and (p * 5) == pytest.approx(round(p * 5))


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


def test_cluster_bootstrap_ci_deterministic_and_brackets_mean():
    rng = np.random.default_rng(2)
    diffs = {f"t{i}": float(rng.normal(0.3, 0.2)) for i in range(48)}
    clusters = {f"t{i}": f"s{i % 12}" for i in range(48)}
    a = v2.cluster_bootstrap_ci(diffs, clusters, reps=500, seed=3)
    b = v2.cluster_bootstrap_ci(diffs, clusters, reps=500, seed=3)
    assert a == b and a[1] < a[0] < a[2]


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
    assert len(out) == 1 and 0.0 <= out[0]["dev_percentile"] <= 1.0 and out[0]["model"] == "baseline:random"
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


def test_v3_secondary_interval_is_cluster_bootstrap_not_task_bootstrap():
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
    _, lo, hi = v2.cluster_bootstrap_ci(d, clusters, reps=500)
    assert f"secondary slot-cluster bootstrap CI [{lo:+.3f}, {hi:+.3f}]" in line
    _, tlo, thi = v2.report.bootstrap_ci(list(d.values()))
    assert (round(tlo, 3), round(thi, 3)) != (round(lo, 3), round(hi, 3))
    assert "task-bootstrap" not in line


def test_confirmatory_block_verdicts_and_holm():
    # raw p 0.001, 0.002, 0.04, 0.30 -> Holm 0.004, 0.006, 0.08, 0.30
    entries = {"V2": (0.30, 0.001), "V3": (-0.20, 0.002), "V4": (0.10, 0.04), "V5": (0.05, 0.30)}
    text = "\n".join(v2.confirmatory_block(entries))
    assert "WARNING" not in text
    assert "V2: estimate=+0.300 raw p=0.0010 (one-sided) Holm p=0.0040 predicted > 0 verdict=confirmed" in text
    assert "V3: estimate=-0.200 raw p=0.0020 (two-sided) Holm p=0.0060 predicted > 0 verdict=significant against prediction" in text
    assert "V4: estimate=+0.100 raw p=0.0400 (two-sided) Holm p=0.0800 predicted > 0 verdict=not confirmed" in text
    assert "V5: estimate=+0.050 raw p=0.3000 (two-sided) Holm p=0.3000 predicted > 0 verdict=not confirmed" in text


def test_confirmatory_block_missing_input_never_runs_holm_on_fewer_than_four():
    for missing in (None, (float("nan"), float("nan"))):
        entries = {"V2": missing, "V3": (0.3, 0.001), "V4": (0.3, 0.001), "V5": (0.3, 0.001)}
        text = "\n".join(v2.confirmatory_block(entries))
        assert "WARNING: family incomplete (missing input: V2)" in text
        assert "V2: missing input" in text
        assert "verdict=confirmed" not in text and "Holm p=0" not in text
        assert text.count("not evaluated (family incomplete)") == 3
    # build_headlines with no sensitivity CSV: V2 is missing and the warning is printed
    recs = [dict(model="m", mode="oneshot", task_id="a", epoch=1, score=1.0, passed=True, valid=True, errored=False,
                 tightness=1.0, efficiency=1.0)]
    out = v2.build_headlines(recs, [], [], {"a": "s0"}, sens=None)
    assert any("WARNING: family incomplete" in x for x in out["lines"])
