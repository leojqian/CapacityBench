"""Task 14: exhaustive oracle verification and fresh-trace re-grading."""
import importlib.util
from pathlib import Path

import pytest

from capacitybench.oracle import solve
from capacitybench.schema import Config, derive_seed

_A = Path(__file__).resolve().parent.parent / "analysis"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _A / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


verify_oracles = _load("verify_oracles")
robust_regrade = _load("robust_regrade")


@pytest.fixture
def solved_task(tiny_task):
    o = solve(tiny_task)
    assert o is not None
    return tiny_task.model_copy(update={"oracle": o})


def test_verify_agrees_with_stored_oracle(solved_task):
    r = verify_oracles.verify(solved_task)
    assert r["verified"] and r["config_match"] and r["cost_match"]
    assert r["exhaustive_cost"] == pytest.approx(solved_task.oracle.oracle_cost_usd, rel=1e-9)
    assert r["n_configs"] == 96 and r["n_passing"] >= 1


def test_verify_detects_a_wrong_stored_oracle(solved_task):
    worse = Config(gpu="HAND", max_batch_size=16, wait_ms=20, min_containers=1,
                   buffer_containers=0, max_containers=8, scaledown_window_s=60)
    assert worse != solved_task.oracle.config
    bad = solved_task.model_copy(update={"oracle": solved_task.oracle.model_copy(update={"config": worse})})
    assert not verify_oracles.verify(bad)["verified"]


def test_verify_flags_heldout_below_4_without_rejecting(solved_task):
    t = solved_task.model_copy(update={"oracle": solved_task.oracle.model_copy(update={"heldout_passes": 3})})
    r = verify_oracles.verify(t)
    assert r["heldout_below_4"] is True and r["verified"]


def test_robust_seeds_disjoint(tiny_task):
    seeds = robust_regrade.robust_seeds(tiny_task.task_id, 50)
    assert seeds == [derive_seed(tiny_task.task_id, "robust", i) for i in range(50)]
    assert len(set(seeds)) == 50
    used = {tiny_task.dev_seed, *tiny_task.oracle_seeds, *tiny_task.heldout_seeds, *tiny_task.validation_seeds}
    assert not used & set(seeds)


def test_regrade_deterministic_and_consistent(solved_task):
    cfg = solved_task.oracle.config
    a = robust_regrade.regrade(solved_task, cfg, n=6)
    b = robust_regrade.regrade(solved_task, cfg, n=6)
    assert a == b
    assert a["n"] == 6 and 0 <= a["n_pass"] <= 6 and a["pass_rate"] == a["n_pass"] / 6
    assert a["pass_5of5"] <= a["pass_4of5"] <= a["pass_3of5"]
    assert a["first5_passes"] <= 5


def test_regrade_failing_config_has_zero_rate(tiny_task):
    bad = Config(gpu="HAND", max_batch_size=1, wait_ms=0, min_containers=0,
                 buffer_containers=0, max_containers=4, scaledown_window_s=10)
    r = robust_regrade.regrade(tiny_task, bad, n=5)
    assert r["n_pass"] == 0 and not r["pass_3of5"]


# ---- final-review fix I6: flip rate, memoisation, skipped answers, empty config, delta-column reader

_GOOD = Config(gpu="HAND", max_batch_size=16, wait_ms=20, min_containers=1,
               buffer_containers=0, max_containers=8, scaledown_window_s=60)
_BAD = Config(gpu="HAND", max_batch_size=1, wait_ms=0, min_containers=0,
              buffer_containers=0, max_containers=4, scaledown_window_s=10)


def json_config(c):
    import json
    return json.dumps({"config": c.model_dump()})


def test_regrade_rows_memoises_and_computes_flips(tiny_task, monkeypatch):
    calls = []
    real = robust_regrade.regrade
    monkeypatch.setattr(robust_regrade, "regrade", lambda t, c, n: calls.append(c) or real(t, c, n))
    tid = tiny_task.task_id
    rows = [dict(task_id=tid, config=_BAD.model_dump_json(), passed="True"),   # held-out pass, fresh fail: flip
            dict(task_id=tid, config=_BAD.model_dump_json(), passed="False"),  # same pair: simulated once
            dict(task_id=tid, config=json_config(_BAD), passed=False)]          # same config, wrapped JSON
    out = robust_regrade.regrade_rows(rows, {tid: tiny_task}, n=5)
    assert len(calls) == 1
    assert [r["pass_fresh"] for r in out] == [False] * 3
    assert [r["flip"] for r in out] == [True, False, False]
    assert robust_regrade.flip_rate(out) == pytest.approx(1 / 3)
    assert all(r["passed"] == rows[i]["passed"] for i, r in enumerate(out))  # held-out verdict carried through


def test_fresh_pass_rule_is_four_fifths(tiny_task, monkeypatch):
    tid = tiny_task.task_id
    for rate, want in ((0.8, True), (0.78, False)):
        monkeypatch.setattr(robust_regrade, "regrade", lambda t, c, n, r=rate: {"pass_rate": r})
        (row,) = robust_regrade.regrade_rows([dict(task_id=tid, config=_GOOD.model_dump_json(), passed=True)],
                                             {tid: tiny_task}, n=50)
        assert row["pass_fresh"] is want and row["flip"] is (not want)


def test_read_log_answers_carries_passed_and_counts_skips(tiny_task, monkeypatch):
    import sys
    import types
    tid = tiny_task.task_id
    recs = [dict(task_id=tid, model="m", mode="oneshot", epoch=1, passed=True, answer=json_config(_GOOD)),
            dict(task_id=tid, model="m", mode="oneshot", epoch=2, passed=False, answer=None),
            dict(task_id=tid, model="m", mode="oneshot", epoch=3, passed=False, answer="no json"),
            dict(task_id="other", model="m", mode="oneshot", epoch=1, passed=False, answer=None)]
    monkeypatch.setitem(sys.modules, "_logs", types.SimpleNamespace(load_samples=lambda d: recs))
    skipped = []
    out = robust_regrade.read_log_answers("unused", {tid: tiny_task}, skipped)
    assert len(out) == 1 and out[0]["passed"] is True and out[0]["epoch"] == 1
    assert [r["epoch"] for r in skipped] == [2, 3]


def test_baseline_reader_keeps_delta_and_skips_empty_config(tiny_task, tmp_path, capsys):
    import csv
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(tiny_task.model_dump_json() + "\n")
    base = tmp_path / "search_baselines.csv"
    with open(base, "w", newline="") as f:  # the columns search.py writes
        w = csv.writer(f)
        w.writerow(["task_id", "baseline", "rep", "delta", "config", "n_probes", "valid", "passed", "efficiency", "score"])
        w.writerow([tiny_task.task_id, "plan_probe", 0, 0.05, _BAD.model_dump_json(), 8, True, True, 1.0, 1.0])
        w.writerow([tiny_task.task_id, "plan_probe", 0, 0.1, _BAD.model_dump_json(), 8, True, False, 0.0, 0.0])
        w.writerow([tiny_task.task_id, "broken", 0, 0.0, "", 0, False, False, 0.0, 0.0])
    out = tmp_path / "robust.csv"
    assert robust_regrade.main(["--tasks", str(tasks), "--baselines", str(base), "--n", "5", "--out", str(out)]) == 0
    rows = list(csv.DictReader(open(out)))
    assert [r["delta"] for r in rows] == ["0.05", "0.1"]
    assert [r["flip"] for r in rows] == ["True", "False"] and all(r["pass_fresh"] == "False" for r in rows)
    text = capsys.readouterr().out
    assert "1 baseline rows without a config" in text and "(1 distinct task-config pairs)" in text
    assert "baseline: pass-flip rate" in text and "= 0.5000 (1 of 2)" in text


def test_read_baselines_missing_passed_column_is_a_clear_error(tmp_path):
    p = tmp_path / "b.csv"
    p.write_text("task_id,gpu\nt1,A100\n")
    with pytest.raises(ValueError, match=r"passed"):
        robust_regrade.read_baselines(str(p))
    ok = tmp_path / "ok.csv"
    ok.write_text("task_id,passed\nt1,True\n")
    assert robust_regrade.read_baselines(str(ok)) == [{"task_id": "t1", "passed": "True"}]


def test_robust_regrade_refuses_wrong_harness_logs_on_v2_tasks(tmp_path, monkeypatch):
    import shutil
    root = _A.parent
    monkeypatch.chdir(root)
    monkeypatch.syspath_prepend(str(_A))
    src = sorted((root / "logs").glob("*.eval"))[0]  # committed v1 log
    d = tmp_path / "l"
    d.mkdir()
    shutil.copy(src, d / src.name)
    with pytest.raises(SystemExit) as e:
        robust_regrade.main(["--tasks", "data/v2/tasks.jsonl", "--logs", str(d), "--out", str(tmp_path / "o.csv")])
    assert src.name in str(e.value.code)


def test_regrade_and_sensitivity_gate_take_variant(tmp_path, monkeypatch):
    import sys
    import types
    import inspect_ai.log as L
    monkeypatch.chdir(_A.parent)
    monkeypatch.syspath_prepend(str(_A))
    hdr = types.SimpleNamespace(eval=types.SimpleNamespace(
        task="capacitybench", task_file="capacitybench/inspect_task_v2.py", model="anthropic/claude-opus-5-5",
        model_generate_config={"max_tokens": 16000, "temperature": 1.0, "reasoning_effort": "medium"},
        task_args={"variant": 1, "tasks_path": "data/v2/tasks.jsonl"}))
    monkeypatch.setattr(L, "list_eval_logs", lambda *a, **k: [types.SimpleNamespace(name="x/v1.eval")])
    monkeypatch.setattr(L, "read_eval_log", lambda *a, **k: hdr)
    import v2_report
    v2_report.require_v2_logs([tmp_path], "data/v2/tasks.jsonl", 1)
    with pytest.raises(SystemExit):
        robust_regrade.main(["--tasks", "data/v2/tasks.jsonl", "--logs", str(tmp_path), "--out", str(tmp_path / "o.csv")])
    # with --variant 1 the gate passes; stop right after it (no inspect samples to read)
    monkeypatch.setitem(sys.modules, "_logs", types.SimpleNamespace(
        load_samples=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("past the gate"))))
    with pytest.raises(RuntimeError, match="past the gate"):
        robust_regrade.main(["--tasks", "data/v2/tasks.jsonl", "--logs", str(tmp_path), "--variant", "1",
                             "--out", str(tmp_path / "o.csv")])


def _two_success_logs(monkeypatch):
    import types
    import inspect_ai.log as L
    cfg = {"max_tokens": 16000, "temperature": 1.0, "reasoning_effort": "medium"}
    hdr = types.SimpleNamespace(status="success", eval=types.SimpleNamespace(
        task="capacitybench", task_file="capacitybench/inspect_task_v2.py", model="anthropic/claude-opus-5-5",
        model_generate_config=cfg, task_args={"mode": "oneshot", "variant": 0, "tasks_path": "data/v2/tasks.jsonl"}))
    monkeypatch.setattr(L, "list_eval_logs", lambda *a, **k: [types.SimpleNamespace(name=f"x/{n}")
                                                              for n in ("first.eval", "rerun.eval")])
    monkeypatch.setattr(L, "read_eval_log", lambda *a, **k: hdr)


def test_regrade_and_sensitivity_refuse_a_second_success_log_unless_allowed(tmp_path, monkeypatch):
    import sys
    import types
    monkeypatch.chdir(_A.parent)
    monkeypatch.syspath_prepend(str(_A))
    _two_success_logs(monkeypatch)
    import sensitivity
    for run in (lambda extra: robust_regrade.main(["--tasks", "data/v2/tasks.jsonl", "--logs", str(tmp_path),
                                                   "--out", str(tmp_path / "o.csv")] + extra),
                lambda extra: sensitivity.main([str(tmp_path), "--tasks", "data/v2/tasks.jsonl", "--shift-target",
                                                "--deltas", "0", "45", "--out", str(tmp_path / "o")] + extra)):
        with pytest.raises(SystemExit) as e:
            run([])
        assert "first.eval" in str(e.value.code) and "rerun.eval" in str(e.value.code)
        monkeypatch.setitem(sys.modules, "_logs", types.SimpleNamespace(
            load_samples=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("past the gate"))))
        with pytest.raises(RuntimeError, match="past the gate"):
            run(["--allow-extra-log", "rerun.eval"])
        monkeypatch.delitem(sys.modules, "_logs")


def _recs(model, ids, infra=0):
    out = []
    for i, t in enumerate(ids):
        for e in (1, 2, 3):
            bad = i < infra and e == 1
            out.append(dict(model=model, mode="oneshot", task_id=t, epoch=e, score=0.0 if bad else 1.0, passed=not bad,
                            errored=bad, error="error:RateLimitError" if bad else None, answer=None))
    return out


def test_regrade_and_sensitivity_drop_the_arms_v2_report_excludes(tmp_path, monkeypatch):
    import sys
    import types
    root = tmp_path / "amend_a_root"  # the Amendment A set (96 tasks) as the committed data/v2/tasks.jsonl
    (root / "data/v2").mkdir(parents=True)
    (root / "data/v2/tasks.jsonl").write_text((_A.parent / "data/v2/superseded/tasks.jsonl").read_text())
    monkeypatch.chdir(root)
    monkeypatch.syspath_prepend(str(_A))
    import v2_report
    monkeypatch.setattr(v2_report, "_ROOT", root)
    ids = sorted(v2_report._task_lines(root / "data/v2/tasks.jsonl"))
    recs = _recs("anthropic/claude-opus-5-5", ids) + _recs("anthropic/claude-haiku-5-5", ids, infra=10)  # 10/288
    tasks = {t: None for t in ids}
    skipped: list = []
    monkeypatch.setitem(sys.modules, "_logs", types.SimpleNamespace(load_samples=lambda *a, **k: list(recs)))
    out = robust_regrade.read_log_answers(str(tmp_path), tasks, skipped,
                                          admit=lambda r: v2_report.admit_v2(r, ids, 0, True)[0])
    assert out == [] and {r["model"] for r in skipped} == {"anthropic/claude-opus-5-5"}
    monkeypatch.setattr(v2_report, "require_v2_logs", lambda *a, **k: True)
    seen = {}

    def spy(records, task_ids, variant, v2_content, epochs=3):
        seen.update(models={r["model"] for r in records}, n_ids=len(task_ids), variant=variant)
        raise RuntimeError("admission called")
    monkeypatch.setattr(v2_report, "admit_v2", spy)
    import sensitivity
    monkeypatch.setattr(sensitivity, "load_samples", lambda *a, **k: list(recs), raising=False)
    monkeypatch.setitem(sys.modules, "_logs", types.SimpleNamespace(load_samples=lambda *a, **k: list(recs)))
    with pytest.raises(RuntimeError, match="admission called"):
        sensitivity.main([str(tmp_path), "--tasks", "data/v2/tasks.jsonl", "--shift-target", "--deltas", "0", "45",
                          "--out", str(tmp_path / "o")])
    assert seen == dict(models={"anthropic/claude-opus-5-5", "anthropic/claude-haiku-5-5"}, n_ids=96, variant=0)
