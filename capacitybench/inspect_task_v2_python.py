"""Code-execution harness (spec 13 item 3, exploratory; "strong elicitation, system-to-system").

The registered v2 task (`inspect_task_v2.capacitybench`, imported, not copied) with Inspect's `python()` tool added
next to `load_test`, running in a Docker sandbox (`capacitybench/sandbox/`: numpy and scipy, no network, nothing from
the repo). What changes: the solver, the sandbox, `message_limit`, and the tool text of both prompts, so that they
state the tools truthfully. The system prompt's tool sentence is replaced, and so is the tools paragraph of each
sample's user message (`prompts_v2.render`'s), by exact match; either replacement refuses to run if the registered
text is not found. Everything else (the rest of the user message, the load_test budget, the scorer, the epochs) is
the registered task's. The message limit leaves room for PYTHON_CALLS python calls; Inspect does not count them
separately. Logs go in logs-v2-python, never logs-v2.
"""
from __future__ import annotations

from pathlib import Path

from inspect_ai import Task, task, task_with
from inspect_ai.agent import AgentPrompt, AgentSubmit, as_solver, react
from inspect_ai.dataset import MemoryDataset
from inspect_ai.tool import python

from capacitybench import inspect_task_v2 as _v2
from capacitybench import prompts_v2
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


# The user message's tools paragraph (prompts_v2.render), per mode and variant.
_PY_USER = ("python(code) runs a Python script in a sandbox with numpy and scipy (no network and no files from this "
            "task; each run is a new Python process and shows only what you print(); files written in the working "
            "directory, /tmp, stay for later runs)")
_PY_NOUN = _PY_USER.replace("python(code) runs", "python(code), which runs", 1)
_ONESHOT_USER = (
    f"Tools: you have two tools. {_PY_USER}. There is no load_test tool and no simulator, so work from the "
    "description and your own calculations. submit(answer) gives your final answer; call it once, when you are done.",
    f"You can call two tools: {_PY_NOUN}; and submit(answer), which records your final answer. No load_test tool is "
    "available. Decide from the description above, then call submit once.",
    f"The tools available are {_PY_NOUN}; and submit(answer). Use submit, once, to give your final answer. You cannot "
    "run the simulator, so reason from the description and your own calculations.",
)
_LOADTEST_LEAD = (  # (registered opening, replacement), per variant; the python sentence is appended
    ("Tools: you have two tools. ", "Tools: you have three tools. "),
    ("Two tools are available. ", "Three tools are available. "),
    ("You can use load_test(config_json) and submit(answer). ",
     "You can use load_test(config_json), python(code) and submit(answer). "),
)


def user_tools_paragraph(mode: str, variant: int, budget: int) -> tuple[str, str]:
    """(the registered tools paragraph of render(task, mode, budget, variant), its python-arm replacement)."""
    if mode == "oneshot":
        return prompts_v2._TOOLS_ONESHOT[variant], _ONESHOT_USER[variant]
    old = prompts_v2._TOOLS_LOADTEST[variant].format(budget=budget)
    lead_old, lead_new = _LOADTEST_LEAD[variant]
    if not old.startswith(lead_old):
        raise RuntimeError(f"the registered loadtest tools paragraph (variant {variant}) changed; update _LOADTEST_LEAD")
    return old, lead_new + old[len(lead_old):] + f" {_PY_USER}; it does not use the load_test budget."


def user_input(rendered: str, mode: str, variant: int, budget: int) -> str:
    """The registered user message with its tools paragraph replaced; refuses if the paragraph is not found once."""
    old, new = user_tools_paragraph(mode, variant, budget)
    if rendered.count(old) != 1:
        raise RuntimeError(f"the rendered {mode} prompt (variant {variant}) does not hold its tools paragraph once")
    return rendered.replace(old, new)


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
    samples = [s.model_copy(update={"input": user_input(s.input, mode, int(variant), budget)}) for s in base.dataset]
    return task_with(
        base,
        dataset=MemoryDataset(samples),
        solver=[init_store(budget), as_solver(agent)],
        sandbox=("docker", str(COMPOSE)),
        message_limit=base.message_limit + 2 * PYTHON_CALLS,
    )
