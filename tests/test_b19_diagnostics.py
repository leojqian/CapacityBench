"""analysis/b19_diagnostics.py: the registered B1.9 report-only diagnostics on the scored set (spec 18)."""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
_spec = importlib.util.spec_from_file_location("b19_diagnostics", ROOT / "analysis" / "b19_diagnostics.py")
b = importlib.util.module_from_spec(_spec)
sys.modules["b19_diagnostics"] = b
_spec.loader.exec_module(b)

import sensitivity as S  # noqa: E402
from capacitybench import set_diagnostics as sd  # noqa: E402
from capacitybench.grade import grade  # noqa: E402
from capacitybench.schema import Config  # noqa: E402


def _cfg(t, **kw):
    return t.oracle.config.model_copy(update=kw)


def _base_rows(t):
    """Registered-CSV-shaped baseline rows for one task: a deterministic baseline, a 2-rep one and an empty config."""
    cheap = _cfg(t, min_containers=0)
    return [
        dict(task_id=t.task_id, baseline="template_probe", rep="0", delta="0.0", config=json.dumps(t.oracle.config.model_dump()),
             score="1.0", passed="True", valid="True", efficiency="1.0"),
        dict(task_id=t.task_id, baseline="random", rep="0", delta="0.0", config=json.dumps(cheap.model_dump()),
             score="0.5", passed="True", valid="True", efficiency="0.5"),
        dict(task_id=t.task_id, baseline="random", rep="1", delta="0.0", config="", score="0.0", passed="False",
             valid="False", efficiency="0.0"),
    ]


# ---------------------------------------------------------------- the registered items, unit by unit


def test_resolve_units_assemble_to_resolve_spread(tiny_task_with_oracle):
    """The 10 re-solves are checkpointed one (task, j) at a time; put back together they equal
    set_diagnostics.resolve_spread exactly (the registered function)."""
    t = tiny_task_with_oracle
    rows = [b.resolve_one(t, j) for j in range(3)]
    rows = [json.loads(json.dumps(r)) for r in rows]  # survive the checkpoint file
    assert b.assemble_resolve(t, list(reversed(rows))) == sd.resolve_spread(t, n=3)


def test_interval_bootstrap_matches_score_intervals(tiny_task_with_oracle):
    """Cells computed per task and bootstrapped afterwards equal set_diagnostics.score_intervals on the same rows."""
    t1 = tiny_task_with_oracle
    t2 = t1.model_copy(update={"task_id": "tiny-steady-2", "trace_sha256": {}})
    rows = [dict(task_id=t1.task_id, config=t1.oracle.config.model_dump()),
            dict(task_id=t2.task_id, config=_cfg(t2, min_containers=0).model_dump()),
            dict(task_id=t2.task_id, config=None)]
    want = sd.score_intervals(rows, [t1, t2], n_boot=300, seed=0)
    S_ = np.array([b.interval_cell(t, [r for r in rows if r["task_id"] == t.task_id]) for t in (t1, t2)])
    got = b.bootstrap_mean(S_, n_boot=300, seed=0)
    assert got == want


def test_latall_scales_every_gpu_table_and_nothing_else(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    a = b.latall_task(t, 1.05)
    assert a.oracle is None and a.targets == t.targets and a.traffic == t.traffic and a.space == t.space
    for n, g in t.gpus.items():
        assert a.gpus[n].latency_ms == {k: v * 1.05 for k, v in g.latency_ms.items()}
        assert a.gpus[n].cold_start_ms == g.cold_start_ms and a.gpus[n].price_per_s == g.price_per_s


@pytest.mark.parametrize("arm", ["arm-shift45", "arm-latall-x1.05"])
def test_arm_unit_uses_the_registered_solver_and_grader(tiny_task_with_oracle, arm):
    """shift45 is sensitivity.py's --shift-target re-solve at 45 ms; latall-x1.05 is the same solver at delta 0 on the
    scaled task (robustness_arms.solve_arm's method). Kept baselines are re-graded by the grader against the
    re-solved oracle."""
    t = tiny_task_with_oracle
    rows = _base_rows(t)
    rec = b.arm_unit(t, arm, rows)
    arm_t, delta, shift = (t, 45.0, True) if arm == "arm-shift45" else (b.latall_task(t, 1.05), 0.0, False)
    ref = S._solve_one((arm_t, delta, shift, True))
    assert rec["task_id"] == t.task_id and rec["arm"] == arm
    assert rec["config"] == ref["oracle"].config.model_dump()
    assert rec["validation_passes"] == ref["validation_passes"]
    assert rec["heldout_cost_usd"] == ref["oracle"].heldout_cost_usd
    assert rec["same_as_frozen"] == (ref["oracle"].config == t.oracle.config)
    assert rec["kept"] == (ref["validation_passes"] >= 4)
    graded = S.perturb(arm_t, delta, shift_target=shift).model_copy(update={"oracle": ref["oracle"]})
    want = grade(graded, json.dumps({"config": t.oracle.config.model_dump()})).score
    assert rec["scores"]["template_probe"] == [want]
    assert len(rec["scores"]["random"]) == 2 and rec["scores"]["random"][1] == 0.0


def test_units_are_deterministic(tiny_task_with_oracle, monkeypatch):
    """The same seeds give the same record, byte for byte."""
    monkeypatch.setattr(b, "AUDIT_M", 8)
    monkeypatch.setattr(b, "CC_N", 6)
    monkeypatch.setattr(b, "CC_P", 0.5)
    t = tiny_task_with_oracle
    rows = _base_rows(t)
    for item in ("audit", "cc", "intervals"):
        a = json.dumps(b.run_unit(item, t, None, rows), sort_keys=True)
        assert a == json.dumps(b.run_unit(item, t, None, rows), sort_keys=True), item


# ---------------------------------------------------------------- summaries


def _audit_rec(tid, rows):
    return dict(task_id=tid, m=100, ceiling=max(r["expected_score"] for r in rows), configs=rows)


def _arow(oracle, passes, exp):
    return dict(config={"gpu": "X"}, oracle=oracle, passes=passes, p_hat=passes / 100, ci95=list(sd.clopper_pearson(passes, 100)),
                p_4of5=sd.p_at_least(passes / 100), mean_cost_usd=1.0, expected_score=exp)


def test_summarize_audit():
    recs = [_audit_rec("a", [_arow(True, 100, 1.0)]),
            _audit_rec("b", [_arow(True, 70, sd.p_at_least(0.7)), _arow(False, 95, 0.9)])]
    s = b.summarize_audit(recs)
    assert s["n_tasks"] == 2
    assert s["ceiling_mean"] == pytest.approx((1.0 + 0.9) / 2)
    assert s["oracle_expected_mean"] == pytest.approx((1.0 + sd.p_at_least(0.7)) / 2)
    assert s["n_ceiling_above_oracle"] == 1 and s["n_oracle_p_below_0.8"] == 1
    assert s["n_oracle_ci_below_0.8"] == 1  # 70/100: upper bound 0.79 < 0.8


def test_summarize_arm_counts_and_tau():
    ids = ["t1", "t2", "t3"]
    frozen = {t: {"gpu": "A"} for t in ids}
    recs = [dict(task_id="t1", arm="x", config={"gpu": "A"}, validation_passes=5, heldout_passes=5, heldout_cost_usd=1.0,
                 same_as_frozen=True, kept=True, scores={"p": [1.0], "q": [0.0], "constant": [0.5]}),
            dict(task_id="t2", arm="x", config={"gpu": "B"}, validation_passes=4, heldout_passes=3, heldout_cost_usd=1.0,
                 same_as_frozen=False, kept=True, scores={"p": [0.0], "q": [1.0], "constant": [0.5]}),
            dict(task_id="t3", arm="x", config=None, validation_passes=None, heldout_passes=None, heldout_cost_usd=None,
                 same_as_frozen=None, kept=False, scores=None)]
    ident = {"p": {"t1": 1.0, "t2": 1.0, "t3": 1.0}, "q": {"t1": 0.0, "t2": 0.0, "t3": 0.0},
             "constant": {"t1": 0.2, "t2": 0.2, "t3": 0.2}}
    s = b.summarize_arm(recs, ident, {t: t for t in ids}, frozen)
    assert (s["n_tasks"], s["n_kept"], s["n_infeasible"], s["n_weak"]) == (3, 2, 1, 0)
    assert s["n_same_as_frozen"] == 1 and s["n_changed"] == 1
    assert s["scores"] == {"p": 0.5, "q": 0.5, "constant": 0.5}
    # identity order p > constant > q; arm: all tied at 0.5 -> every pair contributes 0
    assert s["tau_a_all"] == 0.0 and s["tau_a_competitors"] == 0.0
    assert s["oracle_gpus"] == {"A": 1, "B": 1}


# ---------------------------------------------------------------- CLI: resumable and byte-deterministic


def _write_tasks(path, tasks):
    path.write_text("".join(t.model_dump_json() + "\n" for t in tasks))


def test_cli_resumes_and_is_byte_deterministic(tiny_task_with_oracle, tmp_path, monkeypatch):
    monkeypatch.setattr(b, "CC_N", 6)
    monkeypatch.setattr(b, "CC_P", 0.5)
    t1 = tiny_task_with_oracle
    t2 = t1.model_copy(update={"task_id": "tiny-steady-2", "trace_sha256": {}})
    tasks = tmp_path / "tasks.jsonl"
    _write_tasks(tasks, [t1, t2])
    base = tmp_path / "base.csv"
    rows = _base_rows(t1) + _base_rows(t2)
    with open(base, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    args = ["--tasks", str(tasks), "--baselines", str(base), "--workers", "1"]
    one, two = tmp_path / "one", tmp_path / "two"
    assert b.main(["run", "cc", *args, "--out", str(one)]) == 0
    assert b.main(["run", "cc", *args, "--out", str(two), "--limit", "1"]) == 0
    assert len((two / "raw" / "cc.jsonl").read_text().splitlines()) == 1
    assert b.main(["run", "cc", *args, "--out", str(two)]) == 0  # resumes: only the missing task runs
    assert (one / "raw" / "cc.jsonl").read_bytes() == (two / "raw" / "cc.jsonl").read_bytes()
    assert b.main(["summarize", *args, "--out", str(one)]) == 0
    assert b.main(["summarize", *args, "--out", str(two)]) == 0
    for f in ("cc.csv", "summary.json", "summary.md"):
        assert (one / f).read_bytes() == (two / f).read_bytes(), f
    monkeypatch.setattr(b, "GZIP_OVER", 0)  # a large finished file is stored gzipped; it resumes and summarizes the same
    assert b.main(["run", "cc", *args, "--out", str(two)]) == 0
    assert not (two / "raw" / "cc.jsonl").exists() and (two / "raw" / "cc.jsonl.gz").exists()
    assert b.main(["summarize", *args, "--out", str(two)]) == 0
    for f in ("cc.csv", "summary.json", "summary.md"):
        assert (one / f).read_bytes() == (two / f).read_bytes(), f
    s = json.loads((one / "summary.json").read_text())
    assert s["cc"]["n_tasks"] == 2 and "audit" not in s  # items not run are absent, never invented
