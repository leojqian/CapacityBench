"""Spec 13 item 1: analysis/budget_curve.py on small fixtures, plus one real mock-model log per budget."""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import v2_report as v  # noqa: E402

_spec = importlib.util.spec_from_file_location("budget_curve", ROOT / "analysis/budget_curve.py")
bc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bc)

CL = {"t1": "s0", "t2": "s0", "t3": "s1", "t4": "s2", "t5": "s3"}
IDS = sorted(CL)


def _recs(model, mode, scores: dict[str, list[float]], errored=()):
    out = []
    for t, ss in scores.items():
        for e, s in enumerate(ss, 1):
            err = (t, e) in errored
            out.append(dict(model=model, mode=mode, task_id=t, epoch=e, score=0.0 if err else s,
                            errored=err, error="error:RateLimitError" if err else None))
    return out


def test_points_are_v2_reports_task_means_and_cluster_intervals():
    sc = {t: [0.2 * i, 0.2 * i + 0.1, 0.2 * i] for i, t in enumerate(IDS)}
    recs = {8: _recs("m", "loadtest", sc) + _recs("m", "oneshot", {t: [0.0] * 3 for t in IDS})}
    vals, excl = bc.model_values(recs, IDS, epochs=3)
    assert excl == [] and list(vals) == [("m", "loadtest", 8)]  # oneshot records are ignored at B >= 1
    tm = v.report.task_means(recs[8], "m", "loadtest", "score")
    assert vals[("m", "loadtest", 8)] == tm
    (p,) = bc.points(vals, CL)
    assert (p["mean_score"], p["ci_lo"], p["ci_hi"]) == v.cluster_t_ci(tm, CL)
    assert p["n_tasks"] == 5 and p["n_clusters"] == 4 and p["log2_budget"] == 3.0 and p["kind"] == "model"


def test_budget_0_reads_oneshot_only():
    recs = {0: _recs("m", "oneshot", {t: [0.5] * 3 for t in IDS}) + _recs("m", "loadtest", {t: [1.0] * 3 for t in IDS})}
    vals, _ = bc.model_values(recs, IDS)
    (p,) = bc.points(vals, CL)
    assert list(vals) == [("m", "oneshot", 0)] and p["mean_score"] == 0.5 and p["log2_budget"] is None


def test_baseline_points_match_v2_report_baseline_summary(tmp_path):
    rows = []
    for i, t in enumerate(IDS):
        for rep in range(3):
            rows.append(dict(task_id=t, baseline="random", rep=rep, delta=0.0, score=(i + rep) / 10))
        rows.append(dict(task_id=t, baseline="plan_probe", rep=0, delta=0.0, score=i / 5))
        rows.append(dict(task_id=t, baseline="plan_probe", rep=0, delta=0.1, score=1.0))  # dropped: delta* = 0
    p = tmp_path / "b8.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    pts = bc.baseline_points({8: str(p)}, IDS, CL)
    from capacitybench import search
    ref = {s["baseline"]: s for s in v.baseline_summary(v.filter_baseline_delta(
        list(csv.DictReader(open(p))), search.DELTA_STAR), CL)}
    assert [q["series"] for q in pts] == ["baseline:plan_probe", "baseline:random"]
    for q in pts:
        r = ref[q["series"][len("baseline:"):]]
        assert (q["mean_score"], q["ci_lo"], q["ci_hi"]) == (r["mean_score"], r["ci_lo"], r["ci_hi"])
    # restricting to a subset of tasks restricts every point
    assert all(q["n_tasks"] == 2 for q in bc.baseline_points({8: str(p)}, ["t1", "t3"], CL))


def test_flags_rising_and_not_rising():
    up = {("a", "loadtest", b): {t: s for t in IDS} for b, s in ((1, 0.1), (8, 0.4), (16, 0.6))}
    flat = {("b", "loadtest", b): {t: s for t in IDS} for b, s in ((8, 0.5), (16, 0.5))}
    one = {("c", "loadtest", 16): {t: 0.9 for t in IDS}, ("c", "oneshot", 0): {t: 0.1 for t in IDS}}
    rows = {r["series"]: r for r in bc.flag_rows({**up, **flat, **one}, CL)}
    assert set(rows) == {"a", "b"}  # c has a single budget >= 1: no flag
    assert rows["a"]["flag"] == bc.RISING and (rows["a"]["max_budget"], rows["a"]["prev_budget"]) == (16, 8)
    assert rows["a"]["diff"] == pytest.approx(0.2) and rows["a"]["n_common_tasks"] == 5
    assert rows["b"]["flag"] == bc.NOT_RISING


def test_admission_excludes_incomplete_and_infrastructure_errors():
    full = {t: [1.0] * 3 for t in IDS}
    short = {t: [1.0] * 3 for t in IDS[:-1]}
    recs = {16: _recs("ok", "loadtest", full) + _recs("short", "loadtest", short)
            + _recs("infra", "loadtest", full, errored={("t1", 1)})}
    vals, excl = bc.model_values(recs, IDS)
    # 1 of 15 infrastructure errors = 6.7% > the 2% cap
    assert set(m for m, _, _ in vals) == {"ok"} and {e["model"] for e in excl} == {"short", "infra"}


def test_log_refusals():
    ok = dict(mode="loadtest", budget=16, variant=0)
    assert bc.arm_log_refusal("a", bc.HARNESS_BUDGET, ok, 16) is None
    assert bc.arm_log_refusal("a", "/x/" + bc.HARNESS_BUDGET, ok, 16) is None
    assert "harness" in bc.arm_log_refusal("a", bc.HARNESS_REGISTERED, ok, 16)
    assert bc.arm_log_refusal("a", bc.HARNESS_REGISTERED, dict(ok, budget=8), 8) is None
    assert bc.arm_log_refusal("a", bc.HARNESS_REGISTERED, dict(mode="oneshot", budget=8), 0) is None
    assert "budget" in bc.arm_log_refusal("a", bc.HARNESS_BUDGET, dict(ok, budget=4), 16)
    assert "variant" in bc.arm_log_refusal("a", bc.HARNESS_BUDGET, dict(ok, variant=1), 16)
    assert "capacitybench/inspect_task.py" not in (bc.HARNESS_BUDGET, bc.HARNESS_REGISTERED)
    assert bc.arm_log_refusal("a", "capacitybench/inspect_task.py", dict(ok, budget=8), 8) is not None


def test_generate_config_matches_any_line_for_the_model(tmp_path):
    mf = tmp_path / "m.txt"
    mf.write_text("# c\nx/opus --max-tokens 16000 --reasoning-effort medium\nx/opus --max-tokens 16000 --reasoning-effort low\n")
    lines = bc.read_model_lines([mf])
    assert len(lines["x/opus"]) == 2  # unlike v2_report.load_models_file, both effort lines are kept
    for eff in ("medium", "low"):
        assert bc.config_refusal("l", "x/opus", {"max_tokens": 16000, "reasoning_effort": eff}, lines) is None
    assert "none of its 2 lines" in bc.config_refusal("l", "x/opus", {"max_tokens": 16000, "reasoning_effort": "high"}, lines)
    assert "not in the models file" in bc.config_refusal("l", "x/haiku", {}, lines)
    assert bc.matched_line("x/opus", {"max_tokens": 16000, "reasoning_effort": "low"}, lines)[-1] == "low"


def test_subset_on_the_committed_baselines(tmp_path):
    rc = bc.main(["--tasks", "data/v2/tasks.jsonl", "--slots", "data/v2/generation_log.jsonl", "--subset",
                  "--baselines", "8=results/v2/search_baselines.csv", "--out", str(tmp_path)])
    rows = list(csv.DictReader(open(tmp_path / "budget_curve.csv")))
    # sibling has no row on a task whose cell holds no other task
    assert rc == 0 and rows and all(r["n_tasks"] == "24" and r["budget"] == "8" for r in rows
                                    if r["series"] != "baseline:sibling")
    assert {r["series"] for r in rows} >= {"baseline:plan_probe", "baseline:queueing_v2", "baseline:template_probe"}


def _mock_log(log_dir: Path, tasks_path: str, budget: int, answer: str):
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import ModelOutput, get_model
    from capacitybench.inspect_task import load_tasks

    spec = load_tasks(tasks_path)[0]
    cfg = json.dumps(spec.oracle.config.model_dump())
    outs = [ModelOutput.for_tool_call("mockllm/model", "load_test", {"config_json": cfg}),
            ModelOutput.for_tool_call("mockllm/model", "submit", {"answer": answer})]
    inspect_eval(str(ROOT / bc.HARNESS_BUDGET), task_args=dict(mode="loadtest", budget=budget, tasks_path=tasks_path,
                 epochs=1), model=get_model("mockllm/model", custom_outputs=outs), display="none",
                 log_dir=str(log_dir))
    return spec


def test_end_to_end_with_real_mock_model_logs(tmp_path):
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text((ROOT / "data/v2/tasks.jsonl").read_text().splitlines()[0] + "\n")
    spec = _mock_log(tmp_path / "b1", str(tasks), 1, "{}")  # invalid answer: score 0
    _mock_log(tmp_path / "b2", str(tasks), 2, json.dumps({"config": spec.oracle.config.model_dump()}))
    mf = tmp_path / "models.txt"
    mf.write_text("mockllm/model\n")
    out = tmp_path / "out"
    rc = bc.main(["--tasks", str(tasks), "--slots", "data/v2/generation_log.jsonl", "--epochs", "1",
                  "--model-logs", f"1={tmp_path / 'b1'}", f"2={tmp_path / 'b2'}", "--models-file", str(mf),
                  "--out", str(out)])
    pts = {int(r["budget"]): float(r["mean_score"]) for r in csv.DictReader(open(out / "budget_curve.csv"))}
    (flag,) = list(csv.DictReader(open(out / "budget_flags.csv")))
    assert rc == 0 and pts == {1: 0.0, 2: 1.0} and flag["flag"] == bc.RISING
    # the same logs read as the wrong budget are refused by name
    with pytest.raises(SystemExit, match="budget"):
        bc.main(["--tasks", str(tasks), "--slots", "data/v2/generation_log.jsonl", "--epochs", "1",
                 "--model-logs", f"4={tmp_path / 'b1'}", "--models-file", str(mf), "--out", str(out)])


def test_main_run_budgets_admit_on_the_full_scored_set_like_v2_report():
    """Review finding 2 (PR #22): for B = 0 and 8 (the main run's logs-v2), a subset curve admits a (model, mode) on
    the full scored set, as v2_report does; 2 infrastructure errors on subset tasks are 2/72 of the subset (over
    the 2% cap) but 2/387 of the full run (under it), so the model is admitted and scored on the subset only."""
    full = v.admission_task_ids([], 0, True)
    sub = v.subset_ids_v2(str(ROOT / "data/v2/generation_log.jsonl"))
    assert len(full) == 129 and len(sub) == 24
    err = {(sub[0], 1), (sub[1], 2)}
    for b, mode in ((8, "loadtest"), (0, "oneshot")):
        recs = _recs("m", mode, {t: [0.5] * 3 for t in full}, errored=err)
        vals, excl = bc.model_values({b: recs}, sub, 3, v2_content=True)
        assert excl == [] and list(vals) == [("m", mode, b)] and sorted(vals[("m", mode, b)]) == sorted(sub)
        kept, rows = v.admit_v2(recs, sub, 0, True, 3)  # v2_report admits the same (model, mode)
        assert [r["admitted"] for r in rows] == [True] and {r["task_id"] for r in kept} == set(full)
        # a budget only the arms run on (or content that is not v2) is admitted on the analysed tasks: excluded
        for bb, v2c in ((b, False), (4 if b else None, True)):
            if bb is None:
                continue
            recs_b = _recs("m", "loadtest" if bb else "oneshot", {t: [0.5] * 3 for t in sub}, errored=err)
            _, ex = bc.model_values({bb: recs_b}, sub, 3, v2_content=v2c)
            assert [e["budget"] for e in ex] == [bb]


def test_duplicate_successful_logs_are_refused_unless_named(tmp_path):
    """Review finding 3 (PR #22): two successful logs of one (model, mode) in a budget directory would silently
    merge; they are refused by name unless all but one are given with --allow-extra-log, as in v2_report."""
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text((ROOT / "data/v2/tasks.jsonl").read_text().splitlines()[0] + "\n")
    _mock_log(tmp_path / "b1", str(tasks), 1, "{}")
    _mock_log(tmp_path / "b1", str(tasks), 1, "{}")
    names = sorted(p.name for p in (tmp_path / "b1").iterdir())
    assert len(names) == 2
    mf = tmp_path / "models.txt"
    mf.write_text("mockllm/model\n")
    base = ["--tasks", str(tasks), "--slots", "data/v2/generation_log.jsonl", "--epochs", "1",
            "--model-logs", f"1={tmp_path / 'b1'}", "--models-file", str(mf), "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="2 successful logs"):
        bc.main(base)
    assert bc.main(base + ["--allow-extra-log", names[1]]) == 0
