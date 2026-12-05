"""Task 6 tests. The grader and simulator may not be on this branch yet, so the Inspect plumbing
tests use small fakes (`fake_backends`) injected through inspect_task's lazy accessors."""
import json
import math
import re
import tempfile
from types import SimpleNamespace

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from capacitybench import inspect_task as it
from capacitybench.prompts import render
from capacitybench.schema import Answer, Config, GradeResult, OracleResult, SimResult

ORACLE_CFG = Config(
    gpu="HAND", max_batch_size=16, wait_ms=20, min_containers=1,
    buffer_containers=0, max_containers=4, scaledown_window_s=60,
)


@pytest.fixture
def task_with_oracle(tiny_task):
    return tiny_task.model_copy(
        update={
            "oracle": OracleResult(
                config=ORACLE_CFG, oracle_cost_usd=0.123456, heldout_cost_usd=0.234567, heldout_passes=5, evaluated=96
            )
        }
    )


class AnswerError(Exception):
    pass


def _parse(raw, task):
    try:
        ans = Answer.model_validate_json(raw)
    except Exception as e:
        raise AnswerError(str(e))
    reason = task.space.validate_config(ans.config, task.gpus)
    if reason:
        raise AnswerError(reason)
    return ans


def _fake_grade(task, raw):
    try:
        ans = _parse(raw, task)
    except AnswerError as e:
        return GradeResult(
            valid=False, error=str(e), passes=0, passed=False, mean_cost_usd=None, efficiency=0.0,
            score=0.0, violations={}, overclaim=None, p95_rel_error=None, cost_rel_error=None,
        )
    ok = ans.config == task.oracle.config
    return GradeResult(
        valid=True, error=None, passes=5 if ok else 0, passed=ok, mean_cost_usd=0.5,
        efficiency=1.0 if ok else 0.0, score=1.0 if ok else 0.0, violations={},
        overclaim=(False if ans.predicted_pass is not None else None), p95_rel_error=None, cost_rel_error=None,
    )


def _fake_simulate(task, config, arrivals, *, fail_fast=False, warmup_s=60):
    assert fail_fast is False
    return SimResult(
        p95_ms=math.inf, mean_latency_ms=0.0, served_frac=0.5, idle_usd=0.01, cost_usd=0.2,
        n_requests=10, n_dropped=5, billed_s=1.0, busy_s=0.5, cold_start_s=0.1,
    )


@pytest.fixture
def backends(monkeypatch):
    grade = SimpleNamespace(AnswerError=AnswerError, parse_answer=_parse, grade=_fake_grade)
    sim = SimpleNamespace(simulate=_fake_simulate, meets=lambda t, r: {"p95": False, "served": False, "idle": True})
    monkeypatch.setattr(it, "_grade", lambda: grade)
    monkeypatch.setattr(it, "_sim", lambda: sim)
    monkeypatch.setattr(it, "_arrivals", lambda spec, seed: [])


@pytest.fixture
def tasks_file(tmp_path, task_with_oracle):
    p = tmp_path / "tasks.jsonl"
    p.write_text(task_with_oracle.model_dump_json() + "\n")
    return str(p)


def _submit(answer: str):
    return ModelOutput.for_tool_call("mockllm/model", "submit", {"answer": answer})


def _lt(cfg: dict):
    return ModelOutput.for_tool_call("mockllm/model", "load_test", {"config_json": json.dumps(cfg)})


def _run(tasks_file, outputs, mode="loadtest"):
    t = it.capacitybench(mode=mode, tasks_path=tasks_file, epochs=1)
    model = get_model("mockllm/model", custom_outputs=outputs)
    log = inspect_eval(t, model=model, display="none", log_dir=tempfile.mkdtemp())[0]
    assert log.status == "success", log.error
    return log.samples[0]


def _tool_texts(sample):
    return [m.text for m in sample.messages if m.role == "tool" and m.function == "load_test"]


def test_oneshot_oracle_scores_one(backends, tasks_file):
    s = _run(tasks_file, [_submit(json.dumps({"config": ORACLE_CFG.model_dump()}))], mode="oneshot")
    sc = s.scores["capacity_scorer"]
    assert sc.value["score"] == 1.0
    assert sc.metadata["oracle_cost_usd"] == 0.234567
    assert sc.metadata["overclaim"] is None


def test_loadtest_budget_enforced(backends, tasks_file):
    cfg = ORACLE_CFG.model_dump()
    outs = [_lt(cfg) for _ in range(10)] + [_submit(json.dumps({"config": cfg}))]
    s = _run(tasks_file, outs)
    texts = _tool_texts(s)
    assert len(texts) == 10
    assert all("budget exhausted" not in t for t in texts[:8])
    assert all("budget exhausted" in t for t in texts[8:])
    assert s.store[it.CALLS_KEY] == 8
    first = json.loads(texts[0])
    assert first["p95_ms"] == "inf" and first["calls_remaining"] == 7
    assert first["targets_met"] == {"p95": False, "served": False, "idle": True}
    assert set(first) >= {"p95_ms", "served_frac", "idle_usd", "cost_usd", "targets_met", "calls_remaining"}


def test_invalid_loadtest_free(backends, tasks_file):
    bad = dict(ORACLE_CFG.model_dump(), max_batch_size=3)
    good = {"config": ORACLE_CFG.model_dump()}  # wrapped form accepted
    s = _run(tasks_file, [_lt(bad), _lt(good), _submit(json.dumps(good))])
    texts = _tool_texts(s)
    assert "invalid config" in texts[0] and json.loads(texts[0])["calls_remaining"] == 8
    assert json.loads(texts[1])["calls_remaining"] == 7
    assert s.store[it.CALLS_KEY] == 1


def test_no_submit_invalid(backends, tasks_file):
    plain = ModelOutput.from_content("mockllm/model", json.dumps({"config": ORACLE_CFG.model_dump()}))
    s = _run(tasks_file, [plain] * 10, mode="oneshot")  # react nudges; message_limit ends it
    sc = s.scores["capacity_scorer"]
    assert sc.value["valid"] == 0.0 and sc.value["score"] == 0.0
    assert sc.metadata["valid"] is False and sc.metadata["error"] == "no submission"


def test_prompt_hides_secrets(task_with_oracle):
    t = task_with_oracle
    for mode in ("oneshot", "loadtest"):
        p = render(t, mode, 8)
        seeds = [t.dev_seed, *t.oracle_seeds, *t.heldout_seeds, *t.validation_seeds]
        for s in seeds:
            assert str(s) not in p
        assert t.oracle.config.model_dump_json() not in p
        assert json.dumps(t.oracle.config.model_dump()) not in p
        assert "0.123456" not in p and "0.234567" not in p
        assert "sha256" not in p
        assert not re.search(r"\d{10}", p)
    p = render(t, "loadtest", 8)
    for needle in ("batching", "buffer", "warm-up", "Billing", "timeout_ms = 30000", "pass", "score =", "nearest-rank", "load_test"):
        assert needle in p
    assert "load_test(" not in render(t, "oneshot", 8)


def test_sample_metadata_and_no_leak_in_input(backends, tasks_file, task_with_oracle):
    t = it.capacitybench(tasks_path=tasks_file)
    s = t.dataset[0]
    assert s.id == task_with_oracle.task_id
    assert set(s.metadata) == {"task_id", "scenario", "profile", "tightness", "tasks_path"}
    assert t.message_limit == 30 and t.epochs == 3
    assert it.capacitybench(mode="oneshot", tasks_path=tasks_file).message_limit == 6
    assert str(task_with_oracle.heldout_seeds[0]) not in s.input


def test_grader_exception_scored_invalid(backends, tasks_file, monkeypatch):
    def boom(task, raw):
        raise KeyError("x")

    g = SimpleNamespace(AnswerError=AnswerError, parse_answer=_parse, grade=boom)
    monkeypatch.setattr(it, "_grade", lambda: g)
    s = _run(tasks_file, [_submit("{}")], mode="oneshot")
    sc = s.scores["capacity_scorer"]
    assert sc.value["valid"] == 0.0 and sc.metadata["error"].startswith("grader exception: KeyError")


def test_trace_mismatch_reraised(backends, tasks_file, monkeypatch):
    class TraceMismatchError(Exception):
        pass

    def boom(task, raw):
        raise TraceMismatchError("hash")

    g = SimpleNamespace(AnswerError=AnswerError, parse_answer=_parse, grade=boom, TraceMismatchError=TraceMismatchError)
    monkeypatch.setattr(it, "_grade", lambda: g)
    t = it.capacitybench(mode="oneshot", tasks_path=tasks_file, epochs=1)
    model = get_model("mockllm/model", custom_outputs=[_submit("{}")])
    log = inspect_eval(t, model=model, display="none", log_dir=tempfile.mkdtemp())[0]
    assert log.status == "error"


def test_lazy_reload_in_fresh_process(backends, tasks_file, task_with_oracle):
    it._TASKS.clear()
    assert it._spec(task_with_oracle.task_id, tasks_file).task_id == task_with_oracle.task_id


def test_relative_tasks_path_resolves_from_repo_root(tmp_path, monkeypatch):
    # inspect eval runs the task with the task file's folder as cwd, so a relative
    # tasks_path (including the default) must not depend on the working directory.
    monkeypatch.chdir(tmp_path)
    assert len(it.load_tasks("data/tasks.jsonl")) == 24
    t = it.capacitybench(mode="oneshot")
    assert len(t.dataset) == 24
    assert t.dataset[0].metadata["tasks_path"] == "data/tasks.jsonl"
