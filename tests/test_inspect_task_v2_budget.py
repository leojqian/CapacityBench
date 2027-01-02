"""Spec 13 item 1: the budget-curve harness is the registered v2 task with only message_limit changed."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from capacitybench import inspect_task_v2 as reg
from capacitybench import inspect_task_v2_budget as bud
from capacitybench.inspect_task import load_tasks

ROOT = Path(__file__).resolve().parent.parent
V2_TASKS = str(ROOT / "data/v2/tasks.jsonl")

# every Task attribute except the registry bookkeeping; solver, scorer and metrics compared by name
_SKIP = {"__registry_info__", "__registry_params__", "__task_all_params__", "__task_file__", "dataset", "solver", "scorer", "metrics"}


def _fields(t) -> dict:
    out = {k: v for k, v in vars(t).items() if k not in _SKIP}
    out["samples"] = [(s.id, s.input, s.metadata, s.target) for s in t.dataset]
    out["solver"] = [type(s).__qualname__ for s in (t.solver if isinstance(t.solver, list) else [t.solver])]
    out["scorer"] = [getattr(s, "__qualname__", repr(s)) for s in (t.scorer or [])]
    return out


def _diff(a, b) -> set[str]:
    fa, fb = _fields(a), _fields(b)
    return {k for k in fa.keys() | fb.keys() if fa.get(k) != fb.get(k)}


@pytest.fixture(scope="module")
def tasks_file(tmp_path_factory):
    p = tmp_path_factory.mktemp("t") / "tasks.jsonl"
    p.write_text("\n".join(ln for ln in Path(V2_TASKS).read_text().splitlines()[:2]) + "\n")
    return str(p)


@pytest.mark.parametrize("budget", [1, 2, 4, 16])
def test_loadtest_differs_only_in_message_limit(tasks_file, budget):
    a = reg.capacitybench(mode="loadtest", budget=budget, tasks_path=tasks_file)
    b = bud.capacitybench(mode="loadtest", budget=budget, tasks_path=tasks_file)
    assert _diff(a, b) == {"message_limit"}
    assert a.message_limit == 30 and b.message_limit == 2 * budget + 14
    assert b.dataset[0].input == a.dataset[0].input  # the budget reaches the rendered prompt as registered


def test_budget_8_is_the_registered_task(tasks_file):
    a = reg.capacitybench(mode="loadtest", budget=8, tasks_path=tasks_file)
    b = bud.capacitybench(mode="loadtest", budget=8, tasks_path=tasks_file)
    assert _diff(a, b) == set() and b.message_limit == 30


def test_oneshot_is_the_registered_task(tasks_file):
    for budget in (8, 16):
        a = reg.capacitybench(mode="oneshot", budget=budget, tasks_path=tasks_file)
        b = bud.capacitybench(mode="oneshot", budget=budget, tasks_path=tasks_file)
        assert _diff(a, b) == set() and b.message_limit == 6


def test_loadtest_refuses_budget_below_1(tasks_file):
    with pytest.raises(ValueError):
        bud.capacitybench(mode="loadtest", budget=0, tasks_path=tasks_file)
    with pytest.raises(ValueError):
        bud.message_limit("loadtest", 0)


def _run_full_budget(harness: str, budget: int):
    """Run by file path, as `inspect eval` does, so the log's task name is `capacitybench`."""
    spec = load_tasks(V2_TASKS)[0]
    cfg = spec.oracle.config.model_dump()
    outs = [ModelOutput.for_tool_call("mockllm/model", "load_test", {"config_json": json.dumps(cfg)})
            for _ in range(budget)]
    outs.append(ModelOutput.for_tool_call("mockllm/model", "submit", {"answer": json.dumps({"config": cfg})}))
    args = dict(mode="loadtest", budget=budget, tasks_path=V2_TASKS, epochs=1)
    log = inspect_eval(str(ROOT / "capacitybench" / harness), task_args=args, model=get_model("mockllm/model", custom_outputs=outs), display="none",
                       log_dir=tempfile.mkdtemp(), sample_id=spec.task_id)[0]
    return log, log.samples[0]


def test_budget_16_fits_the_whole_budget_where_the_registered_harness_does_not():
    log, s = _run_full_budget("inspect_task_v2_budget.py", 16)
    calls = [m for m in s.messages if m.role == "tool" and m.function == "load_test"]
    assert log.status == "success" and s.limit is None and len(calls) == 16
    assert json.loads(calls[-1].text)["calls_remaining"] == 0
    assert "capacity_scorer" in s.scores and log.eval.config.message_limit == 46
    assert log.eval.task == "capacitybench" and log.eval.task_file.endswith("inspect_task_v2_budget.py")
    _, s_reg = _run_full_budget("inspect_task_v2.py", 16)
    assert s_reg.limit is not None and s_reg.limit.type == "message"  # why the new harness exists
