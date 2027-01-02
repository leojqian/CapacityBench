"""Spec 13 item 3: the code-execution harness is the registered v2 task plus Inspect's python() tool in a Docker
sandbox. Only the live test needs Docker; it skips when the daemon is down."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
import yaml
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from capacitybench import inspect_task_v2 as reg
from capacitybench import inspect_task_v2_python as pyh
from capacitybench import prompts_v2
from capacitybench.inspect_task import load_tasks

ROOT = Path(__file__).resolve().parent.parent
V2_TASKS = str(ROOT / "data/v2/tasks.jsonl")
SANDBOX = ROOT / "capacitybench" / "sandbox"

_SKIP = {"__registry_info__", "__registry_params__", "__task_all_params__", "dataset", "solver", "scorer", "metrics",
         "sandbox", "message_limit"}


@pytest.fixture(scope="module")
def tasks_file(tmp_path_factory):
    p = tmp_path_factory.mktemp("t") / "tasks.jsonl"
    p.write_text("\n".join(Path(V2_TASKS).read_text().splitlines()[:2]) + "\n")
    return str(p)


@pytest.mark.parametrize("mode", ["oneshot", "loadtest"])
def test_differs_only_in_solver_sandbox_and_message_limit(tasks_file, mode):
    a = reg.capacitybench(mode=mode, tasks_path=tasks_file)
    b = pyh.capacitybench(mode=mode, tasks_path=tasks_file)
    assert {k: v for k, v in vars(a).items() if k not in _SKIP} == {k: v for k, v in vars(b).items() if k not in _SKIP}
    assert [(s.id, s.input, s.metadata) for s in a.dataset] == [(s.id, s.input, s.metadata) for s in b.dataset]
    assert [type(s).__qualname__ for s in a.scorer] == [type(s).__qualname__ for s in b.scorer]
    assert a.sandbox is None and b.sandbox.type == "docker" and Path(b.sandbox.config) == SANDBOX / "compose.yaml"
    assert b.message_limit == a.message_limit + 2 * pyh.PYTHON_CALLS
    assert b.message_limit == {"oneshot": 38, "loadtest": 62}[mode]


@pytest.mark.parametrize("mode", ["oneshot", "loadtest"])
def test_tools(tasks_file, mode, monkeypatch):
    seen = {}
    real = pyh.react

    def spy(**kw):
        seen.update(kw)
        return real(**kw)

    monkeypatch.setattr(pyh, "react", spy)
    pyh.capacitybench(mode=mode, tasks_path=tasks_file)
    from inspect_ai.tool import ToolDef
    names = [ToolDef(t).name for t in seen["tools"]]
    assert names == (["load_test", "python"] if mode == "loadtest" else ["python"])
    assert seen["submit"].answer_only and seen["submit"].keep_in_messages  # as registered


@pytest.mark.parametrize("mode", ["oneshot", "loadtest"])
def test_prompt_differs_only_in_the_tool_sentence(mode):
    old, new = prompts_v2.assistant_prompt(mode), pyh.assistant_prompt(mode)
    sent_old, sent_new = pyh.TOOL_SENTENCES[mode]
    assert sent_old in old and new == old.replace(sent_old, sent_new) and "python" in sent_new
    assert "no network" in sent_new


def test_prompt_refuses_when_the_registered_sentence_moves(monkeypatch):
    monkeypatch.setattr(pyh, "_registered_prompt", lambda mode: "something else")
    with pytest.raises(RuntimeError):
        pyh.assistant_prompt("loadtest")


def test_sandbox_files_isolate_the_agent():
    comp = yaml.safe_load((SANDBOX / "compose.yaml").read_text())
    svc = comp["services"]["default"]
    assert svc["network_mode"] == "none" and "volumes" not in svc and float(svc["cpus"]) == 1.0
    assert svc["build"]["dockerfile"] == "Dockerfile"
    docker = (SANDBOX / "Dockerfile").read_text()
    assert "FROM python:3.12-bookworm" in docker and "numpy==2.4.6" in docker and "scipy==1.18.1" in docker
    assert "COPY" not in docker and "ADD " not in docker  # nothing from the repo enters the image


def _docker_up() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.mark.skipif(not _docker_up(), reason="Docker daemon is not running (spec 13 AC-14 runs before the arm)")
def test_live_python_tool_runs_in_the_sandbox():
    spec = load_tasks(V2_TASKS)[0]
    cfg = spec.oracle.config.model_dump()
    code = "import numpy, scipy, socket\nprint(numpy.__version__, scipy.__version__)\n" \
           "try:\n    socket.create_connection(('1.1.1.1', 53), timeout=3); print('net')\nexcept OSError:\n    print('no-net')"
    outs = [ModelOutput.for_tool_call("mockllm/model", "python", {"code": code}),
            ModelOutput.for_tool_call("mockllm/model", "submit", {"answer": json.dumps({"config": cfg})})]
    log = inspect_eval(str(ROOT / "capacitybench/inspect_task_v2_python.py"),
                       task_args=dict(mode="oneshot", tasks_path=V2_TASKS, epochs=1),
                       model=get_model("mockllm/model", custom_outputs=outs), display="none",
                       log_dir=tempfile.mkdtemp(), sample_id=spec.task_id)[0]
    s = log.samples[0]
    out = next(m for m in s.messages if m.role == "tool" and m.function == "python").text
    assert log.status == "success" and "2.4.6 1.18.1" in out and "no-net" in out and "capacity_scorer" in s.scores
