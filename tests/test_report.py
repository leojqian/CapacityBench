"""Tests for analysis/report.py, on synthetic flat records (no real Inspect logs)."""
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "report", Path(__file__).resolve().parent.parent / "analysis" / "report.py"
)
report = importlib.util.module_from_spec(_spec)
sys.modules["report"] = report
_spec.loader.exec_module(report)

SCEN = ["steady", "burst", "diurnal", "steady"]


def make_records(models=("m/a", "m/b"), n_tasks=4, epochs=3, mode="oneshot"):
    """2 models x 4 tasks x 3 epochs; model a scores higher than b; epochs vary within a task."""
    recs = []
    for mi, m in enumerate(models):
        for t in range(n_tasks):
            for e in range(epochs):
                score = max(0.0, min(1.0, 0.3 + 0.2 * t - 0.15 * mi + 0.05 * e))
                passed = score > 0.45
                recs.append(
                    dict(
                        model=m, mode=mode, task_id=f"t{t}", epoch=e + 1,
                        scenario=SCEN[t], profile="p", tightness=t % 4,
                        score=score, passed=passed, valid=(e != 2 or t != 0),
                        efficiency=score if passed else 0.0, mean_cost_usd=2.0,
                        oracle_cost_usd=1.0, overclaim=(None if e == 0 else (not passed)),
                        predicted_pass=(e != 0), viol_p95=int(not passed), viol_served=0, viol_idle=0,
                    )
                )
    return recs


def test_bootstrap_clustered():
    recs = make_records()
    by_task = report.task_means(recs, "m/a", "oneshot", "score")
    assert len(by_task) == 4  # epochs averaged within task first
    vals = np.array(list(by_task.values()))
    boots = report.bootstrap_means(vals, n_boot=2000, seed=0)
    mean, lo, hi = report.bootstrap_ci(vals, n_boot=2000, seed=0)
    assert lo <= mean <= hi
    assert mean == pytest.approx(vals.mean())
    # Resampling by task: each bootstrap mean is a mean of 4 task means, so there are at most
    # C(4+4-1, 4) = 35 distinct values. Record-level resampling of 12 records would give far more.
    assert len(np.unique(np.round(boots, 9))) <= 35
    # deterministic
    assert np.array_equal(boots, report.bootstrap_means(vals, n_boot=2000, seed=0))


def test_summary_columns():
    recs = make_records() + make_records(mode="loadtest")
    rows = report.summarize(recs, baselines=[])
    assert list(rows[0].keys()) == report.SUMMARY_COLUMNS
    assert report.SUMMARY_COLUMNS == [
        "model", "mode", "n", "pass_rate", "pass_ci_lo", "pass_ci_hi", "mean_score",
        "score_ci_lo", "score_ci_hi", "median_overspend_on_pass", "overclaim_rate",
        "invalid_rate", "viol_p95", "viol_served", "viol_idle",
    ]
    assert len(rows) == 4  # model x mode
    a = next(r for r in rows if r["model"] == "m/a" and r["mode"] == "oneshot")
    assert a["score_ci_lo"] <= a["mean_score"] <= a["score_ci_hi"]
    # invalid rate from valid==False: 1 of 12 records
    assert a["invalid_rate"] == pytest.approx(1 / 12)
    assert 0.0 <= a["overclaim_rate"] <= 1.0
    # overspend = 2.0/1.0 - 1 = 1.0 on passing answers
    assert a["median_overspend_on_pass"] == pytest.approx(1.0)


def test_overclaim_rate_ignores_none():
    recs = [dict(make_records()[0], overclaim=o) for o in (None, None, True, False)]
    assert report.overclaim_rate(recs) == pytest.approx(0.5)
    assert np.isnan(report.overclaim_rate([dict(recs[0], overclaim=None)]))


def test_overspend_falls_back_to_efficiency():
    r = dict(make_records()[0], passed=True, oracle_cost_usd=None, efficiency=0.5, mean_cost_usd=None)
    assert report.overspend(r) == pytest.approx(1.0)


def test_holm():
    assert report.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_baseline_rows_and_paired():
    recs = make_records()
    tasks = [
        dict(
            task_id=f"t{t}", scenario=SCEN[t],
            baselines={
                "naive": dict(score=0.0, passed=False, valid=True, efficiency=0.0),
                "heuristic": dict(score=0.2, passed=True, valid=True, efficiency=0.2, mean_cost_usd=3.0),
                "random": dict(mean_score=0.1),
            },
        )
        for t in range(4)
    ]
    brecs = report.baseline_records(tasks)
    assert {r["model"] for r in brecs} == {"baseline:naive", "baseline:heuristic", "baseline:random"}
    assert all(r["mode"] == "n/a" for r in brecs)
    rows = report.summarize(recs, baselines=brecs)
    assert any(r["model"] == "baseline:heuristic" and r["mode"] == "n/a" for r in rows)
    diffs = report.paired_diffs(recs + brecs, h5=("m/a", "m/b"))
    h5 = [d for d in diffs if d["hypothesis"] == "H5"]
    assert {d["mode"] for d in h5} == {"oneshot"}
    assert h5[0]["diff"] > 0 and h5[0]["ci_lo"] > 0
    assert any(d["hypothesis"] == "H6" for d in diffs)


def test_h5_pair_from_models_file(tmp_path):
    f = tmp_path / "models.txt"
    f.write_text("# H5: x/one vs y/two\nx/one --temperature 0\n")
    assert report.read_h5_pair(f) == ("x/one", "y/two")
    assert report.read_h5_pair(tmp_path / "missing.txt") == (
        "anthropic/claude-opus-5-5",
        "anthropic/claude-haiku-5-5",
    )


def test_write_outputs(tmp_path):
    recs = make_records() + make_records(mode="loadtest")
    report.write_outputs(recs, [], tmp_path, h5=("m/a", "m/b"))
    for f in ["summary.csv", "paired_diffs.csv", "fig_score_by_model.png", "fig_score_by_scenario.png"]:
        assert (tmp_path / f).exists()
    with open(tmp_path / "summary.csv") as fh:
        assert next(csv.reader(fh)) == report.SUMMARY_COLUMNS


def test_sample_adapter_and_read_logs(tmp_path):
    from inspect_ai.log import EvalConfig, EvalDataset, EvalLog, EvalSample, EvalSpec, write_eval_log
    from inspect_ai.scorer import Score

    meta = dict(valid=True, error=None, passes=4, passed=True, mean_cost_usd=2.0, efficiency=0.5,
                score=0.5, violations={"p95": 1, "served": 0, "idle": 0}, overclaim=None,
                p95_rel_error=None, cost_rel_error=None, oracle_cost_usd=1.0)
    value = dict(score=0.5, passed=1, efficiency=0.5, valid=1, overclaim=0)
    s = EvalSample(id="t0", epoch=2, input="x", target="",
                   metadata=dict(scenario="burst", profile="p", tightness=1),
                   scores={"capacity_scorer": Score(value=value, metadata=meta)})
    r = report.sample_to_record("m/a", "oneshot", s)
    assert r["overclaim"] is None and r["epoch"] == 2 and r["scenario"] == "burst" and r["viol_p95"] == 1
    spec = EvalSpec(created="2026-12-05T00:00:00+00:00", task="capacitybench", task_id="abc",
                    task_version=0, model="m/a", dataset=EvalDataset(), config=EvalConfig(),
                    task_args={"mode": "oneshot"})
    write_eval_log(EvalLog(eval=spec, status="success", samples=[s]), str(tmp_path / "a.eval"))
    recs = report.read_logs(tmp_path)
    assert len(recs) == 1 and recs[0]["mode"] == "oneshot" and recs[0]["model"] == "m/a"

    # an errored sample with no score is counted as skipped, not silently lost
    bad = EvalSample(id="t1", epoch=1, input="x", target="", metadata=dict(scenario="burst"))
    write_eval_log(EvalLog(eval=spec, status="success", samples=[s, bad]), str(tmp_path / "a.eval"))
    skipped = {}
    recs = report.read_logs(tmp_path, skipped)
    assert len(recs) == 1 and skipped == {("m/a", "oneshot"): 1}


def test_invalid_causes_by_error():
    recs = make_records()
    recs = [dict(r, error="off-grid gpu" if not r["valid"] else None) for r in recs]
    rows = report.invalid_causes(recs)
    assert rows and all(r["cause"] == "off-grid gpu" for r in rows)
    assert sum(r["count"] for r in rows) == sum(not r["valid"] for r in recs)


def test_coverage_warnings():
    recs = make_records()
    assert report.coverage_warnings(recs) == []
    short = [r for r in recs if not (r["model"] == "m/b" and r["task_id"] == "t3")]
    msgs = report.coverage_warnings(short)
    assert len(msgs) == 1 and "m/b" in msgs[0]
    assert report.coverage_warnings(recs, skipped={("m/a", "oneshot"): 2})
    assert report.coverage_warnings(recs, expected_tasks=["t0", "t1", "t2", "t3", "t9"])


def test_h5_missing_warns(capsys):
    report.paired_diffs(make_records(), h5=("m/a", "m/zzz"))
    assert "H5 SKIPPED" in capsys.readouterr().err
