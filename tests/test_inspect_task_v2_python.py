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

_SKIP = {"__registry_info__", "__registry_params__", "__task_all_params__", "__task_file__", "dataset", "solver", "scorer", "metrics",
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
    assert [(s.id, s.metadata, s.target) for s in a.dataset] == [(s.id, s.metadata, s.target) for s in b.dataset]
    old, new = pyh.user_tools_paragraph(mode, 0, 8)
    assert [s.input.replace(old, new) for s in a.dataset] == [s.input for s in b.dataset]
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


@pytest.mark.parametrize("mode", ["oneshot", "loadtest"])
@pytest.mark.parametrize("variant", prompts_v2.VARIANTS)
def test_user_message_states_the_python_tool(tasks_file, mode, variant):
    """Review finding 1 (PR #22): render's tools paragraph said "exactly one tool ... nothing to run" (oneshot) or
    "two tools" (loadtest). The harness replaces exactly that paragraph and nothing else, in every variant."""
    for budget in (8, 16):
        a = reg.capacitybench(mode=mode, budget=budget, tasks_path=tasks_file, variant=variant)
        b = pyh.capacitybench(mode=mode, budget=budget, tasks_path=tasks_file, variant=variant)
        old, new = pyh.user_tools_paragraph(mode, variant, budget)
        for sa, sb in zip(a.dataset, b.dataset):
            assert sa.input.count(old) == 1 and sb.input == sa.input.replace(old, new)
            assert "python(code)" in sb.input and "no network" in sb.input and old not in sb.input
            assert "working directory, /tmp" in sb.input
            assert sb.input.split("\n\n")[:-2] == sa.input.split("\n\n")[:-2]  # only the tools paragraph moves
        low = new.lower()
        assert "exactly one tool" not in low and "nothing to run" not in low and "only tool" not in low
        if mode == "oneshot":  # still says there is no load_test / simulator to run
            assert "no load_test tool" in low or "cannot run the simulator" in low
        else:
            assert "two tools" not in low
        if mode == "loadtest":
            assert f"{budget} valid" in new and "does not use the load_test budget" in new


def test_user_message_refuses_when_the_paragraph_is_missing():
    with pytest.raises(RuntimeError):
        pyh.user_input("a prompt without the tools paragraph", "oneshot", 0, 8)
    old, _ = pyh.user_tools_paragraph("loadtest", 1, 8)
    with pytest.raises(RuntimeError):  # twice is refused too
        pyh.user_input(old + "\n\n" + old, "loadtest", 1, 8)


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


def test_sandbox_is_hardened():
    """Spec 13b: a runaway python() in one sample (a fork bomb, a full disk) must not break concurrent sandboxes or
    push infrastructure errors into the 2% admission cap: a process cap, no capabilities, a read-only root."""
    svc = yaml.safe_load((SANDBOX / "compose.yaml").read_text())["services"]["default"]
    assert svc["pids_limit"] == 256 and svc["cap_drop"] == ["ALL"] and "cap_add" not in svc
    assert svc["read_only"] is True and svc["tmpfs"] == ["/tmp:size=256m"]
    assert "privileged" not in svc and svc["network_mode"] == "none"
    # pids_limit counts threads: BLAS and OpenMP pools are held to one thread, matching cpus 1.0
    assert svc["environment"] == {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    assert float(svc["cpus"]) == 1.0
    # the working directory is the writable tmpfs, so relative-path writes work under the read-only root
    assert "WORKDIR /tmp" in (SANDBOX / "Dockerfile").read_text().splitlines()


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
    # spec 13b: the fork bomb fails inside the container (the parent's own unreaped children alone reach the cap)
    # spec 13b: the fork bomb fails inside the container (the parent's own unreaped children alone reach the cap).
    # Its orphaned tree drained by itself in about 5 s on an idle host, but far slower on a loaded one, so the bomb
    # runs in its own process group and then kills that group, to keep the test deterministic.
    bomb = ("import os, signal, time\nos.setpgrp()\nme = os.getpid()\ntry:\n    [os.fork() for _ in range(300)]\n"
            "    r = 'fork-unlimited'\nexcept OSError as e:\n    r = 'fork-failed ' + type(e).__name__\n"
            "if os.getpid() != me:\n    os._exit(0)\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "for _ in range(100):\n    os.killpg(0, signal.SIGTERM)\n"
            "    while True:\n        try:\n            if os.waitpid(-1, os.WNOHANG)[0] == 0:\n                break\n"
            "        except ChildProcessError:\n            break\n"
            "    if int(open('/sys/fs/cgroup/pids.current').read()) < 16:\n        break\n    time.sleep(0.3)\n"
            "print(r, 'drained', int(open('/sys/fs/cgroup/pids.current').read()) < 16)")
    check = ("import os\ntry:\n    open('/probe', 'w'); print('root-writable')\nexcept OSError:\n    print('root-read-only')\n"
             "open('/tmp/probe', 'w').write('x'); print('tmp-writable')\n"
             "print('pids.max', open('/sys/fs/cgroup/pids.max').read().strip())\n"
             "open('out.csv', 'w').write('a,b\\n1,2\\n'); print('relative', os.getcwd(), open('out.csv').read().split())\n"
             "print('capeff', [l.split()[1] for l in open('/proc/self/status') if l.startswith('CapEff')][0])")
    # pids_limit counts threads: a process pool with a BLAS call in each worker must finish under the cap
    pool = ("import multiprocessing as mp, numpy as np, scipy.linalg as sl\n"
            "def f(i):\n    a = np.random.default_rng(i).standard_normal((300, 300))\n"
            "    return float(np.linalg.svd(a @ a.T, compute_uv=False)[0] + sl.lu_factor(a)[0][0, 0])\n"
            "if __name__ == '__main__':\n    with mp.Pool(4) as p:\n        r = p.map(f, range(8))\n"
            "    import os\n    print('pool-ok', len(r), [os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',"
            " 'MKL_NUM_THREADS')])")
    outs = [ModelOutput.for_tool_call("mockllm/model", "python", {"code": code}),
            ModelOutput.for_tool_call("mockllm/model", "python", {"code": bomb}),
            ModelOutput.for_tool_call("mockllm/model", "python", {"code": check}),
            ModelOutput.for_tool_call("mockllm/model", "python", {"code": pool}),
            ModelOutput.for_tool_call("mockllm/model", "submit", {"answer": json.dumps({"config": cfg})})]
    log = inspect_eval(str(ROOT / "capacitybench/inspect_task_v2_python.py"),
                       task_args=dict(mode="oneshot", tasks_path=V2_TASKS, epochs=1),
                       model=get_model("mockllm/model", custom_outputs=outs), display="none",
                       log_dir=tempfile.mkdtemp(), sample_id=spec.task_id)[0]
    s = log.samples[0]
    out, bombed, checked, pooled = [m.text for m in s.messages if m.role == "tool" and m.function == "python"]
    assert log.status == "success" and "2.4.6 1.18.1" in out and "no-net" in out and "capacity_scorer" in s.scores
    assert "fork-failed" in bombed and "drained True" in bombed, bombed
    assert "root-read-only" in checked and "tmp-writable" in checked and "pids.max 256" in checked, checked
    assert "capeff 0000000000000000" in checked, checked
    assert "relative /tmp ['a,b', '1,2']" in checked, checked
    assert "pool-ok 8 ['1', '1', '1']" in pooled, pooled
    # the host is unaffected: it still forks and the daemon still answers
    assert subprocess.run(["true"]).returncode == 0 and _docker_up()


@pytest.mark.skipif(not _docker_up(), reason="Docker daemon is not running (spec 13 AC-14 runs before the arm)")
def test_live_orphaned_fork_bomb_is_a_tool_result_not_a_sample_error():
    """Spec 13b: a self-sustaining bomb (the parent exits, its detached children fork forever) fills the sample's
    process cap for the rest of the sample. The next python() call then returns the fork failure as an ordinary
    tool result: no sample error, the sample is scored, so it cannot count against the 2% infrastructure-error
    cap. Inspect tears the container down afterwards."""
    spec = load_tasks(V2_TASKS)[0]
    cfg = spec.oracle.config.model_dump()
    bomb = ("import os\nif os.fork() == 0:\n    os.setsid()\n    fd = os.open('/dev/null', os.O_RDWR)\n"
            "    [os.dup2(fd, i) for i in (0, 1, 2)]\n    while True:\n        try:\n            os.fork()\n"
            "        except OSError:\n            pass\nprint('parent-exit')")
    outs = [ModelOutput.for_tool_call("mockllm/model", "python", {"code": bomb}),
            ModelOutput.for_tool_call("mockllm/model", "python", {"code": "print('after-ok')"}),
            ModelOutput.for_tool_call("mockllm/model", "submit", {"answer": json.dumps({"config": cfg})})]
    log = inspect_eval(str(ROOT / "capacitybench/inspect_task_v2_python.py"),
                       task_args=dict(mode="oneshot", tasks_path=V2_TASKS, epochs=1),
                       model=get_model("mockllm/model", custom_outputs=outs), display="none",
                       log_dir=tempfile.mkdtemp(), sample_id=spec.task_id)[0]
    s = log.samples[0]
    tools = [m for m in s.messages if m.role == "tool" and m.function == "python"]
    assert log.status == "success" and s.error is None and "capacity_scorer" in s.scores
    assert "parent-exit" in tools[0].text and tools[1].error is None
    assert "after-ok" not in tools[1].text and "fork" in tools[1].text.lower(), tools[1].text
    assert s.scores["capacity_scorer"].value["score"] == 1.0  # the oracle answer still scores
