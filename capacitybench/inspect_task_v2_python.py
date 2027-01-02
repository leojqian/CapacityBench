"""Code-execution harness (spec 13 item 3, exploratory; "strong elicitation, system-to-system").

The registered v2 task (`inspect_task_v2.capacitybench`, imported, not copied) with Inspect's `python()` tool added
next to `load_test`, running in a Docker sandbox (`capacitybench/sandbox/`: numpy and scipy, no network, nothing from
the repo). Only the solver, the sandbox and `message_limit` change: the dataset, prompts to the user, the load_test
budget, the scorer and the epochs are the registered task's. The system prompt is the registered one with its tool
sentence replaced, so it states the tools truthfully. The message limit leaves room for PYTHON_CALLS python calls;
Inspect does not count them separately. Logs go in logs-v2-python, never logs-v2.
"""
from __future__ import annotations

from pathlib import Path

from inspect_ai import Task, task, task_with
from inspect_ai.agent import AgentPrompt, AgentSubmit, as_solver, react
from inspect_ai.tool import python

from capacitybench import inspect_task_v2 as _v2
from capacitybench.inspect_task import init_store
from capacitybench.prompts_v2 import assistant_prompt as _registered_prompt

COMPOSE = Path(__file__).resolve().parent / "sandbox" / "compose.yaml"
PYTHON_CALLS = 16  # message_limit room: 2 messages per python call
PYTHON_TIMEOUT_S = 60

_PY = ("python, to run a Python script in a sandbox with numpy and scipy (no network, no files from this task; "
       "print() what you need to see)")
TOOL_SENTENCES = {  # (registered sentence, replacement)
    "oneshot": ("The only tool you have is submit, which gives your final answer. ",
                f"You have two tools: {_PY}, and submit, which gives your final answer. "),
    "loadtest": ("You have two tools: load_test, to try a config on the development trace, and submit, to give your "
                 "final answer. ",
                 f"You have three tools: load_test, to try a config on the development trace, {_PY}, and submit, to "
                 "give your final answer. "),
}


def assistant_prompt(mode: str) -> str:
    """The registered system prompt with its tool sentence replaced; refuses if that sentence is not found."""
    base = _registered_prompt(mode)  # type: ignore[arg-type]
    old, new = TOOL_SENTENCES[mode]
    if base.count(old) != 1:
        raise RuntimeError(f"the registered {mode} prompt no longer holds its tool sentence; update TOOL_SENTENCES")
    return base.replace(old, new)


@task
def capacitybench(
    mode: str = "loadtest",
    budget: int = 8,
    tasks_path: str = "data/tasks.jsonl",
    epochs: int = 3,
    variant: int = 0,
) -> Task:
    base = _v2.capacitybench(mode=mode, budget=budget, tasks_path=tasks_path, epochs=epochs, variant=variant)
    tools = ([_v2.load_test_v2()] if mode == "loadtest" else []) + [python(timeout=PYTHON_TIMEOUT_S)]
    agent = react(
        prompt=AgentPrompt(assistant_prompt=assistant_prompt(mode)),
        tools=tools,
        submit=AgentSubmit(answer_only=True, keep_in_messages=True),
    )
    return task_with(
        base,
        solver=[init_store(budget), as_solver(agent)],
        sandbox=("docker", str(COMPOSE)),
        message_limit=base.message_limit + 2 * PYTHON_CALLS,
    )
