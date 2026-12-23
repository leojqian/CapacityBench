"""v2 prompt rendering (Amendment A, Task 13). v1 `prompts.py` is frozen and untouched.

v2 reuses v1's task facts verbatim (same text, same order) and changes only the instruction wording:
- it states the tools truthfully in both modes (v1's oneshot prompt said "There are no tools" while the agent
  still had a `submit` tool; thesis A9);
- it offers three hand-written paraphrases of the instructions (`variant` 0, 1, 2) carrying the same numbers.
Never shows seeds, traces or the oracle.
"""
from __future__ import annotations

from typing import Literal

from capacitybench import prompts as v1
from capacitybench.schema import TaskSpec

VARIANTS = (0, 1, 2)

_INTRO = (
    "You are configuring a Modal deployment of a batched inference endpoint "
    "(`@modal.batched(max_batch_size, wait_ms)` with autoscaler settings `min_containers`, `buffer_containers`, "
    "`max_containers`, `scaledown_window`). Each request arrives individually. Choose the config that "
    "meets the targets at the lowest cost.",
    "Your job is to pick the settings of a Modal deployment of a batched inference endpoint "
    "(`@modal.batched(max_batch_size, wait_ms)`, plus the autoscaler settings `min_containers`, "
    "`buffer_containers`, `max_containers` and `scaledown_window`). Requests arrive one at a time. "
    "Find the cheapest config that still meets the targets.",
    "A batched inference endpoint is deployed on Modal with `@modal.batched(max_batch_size, wait_ms)` and the "
    "autoscaler settings `min_containers`, `buffer_containers`, `max_containers` and `scaledown_window`. "
    "Requests arrive individually. Your task is to choose the config with the lowest cost that meets the targets.",
)

_TOOLS_ONESHOT = (
    "Tools: you have exactly one tool, submit(answer), and you use it to give your final answer. There is no "
    "load_test tool and nothing to run, so work from the description alone and call submit once, when you are done.",
    "You can call one tool: submit(answer), which records your final answer. No load_test or other tool is "
    "available. Decide from the description above, then call submit once.",
    "The only tool available is submit(answer). Use it, once, to give your final answer. You cannot run any "
    "simulation or experiment, so reason from the description alone.",
)

_TOOLS_LOADTEST = (
    "Tools: you have two tools. load_test(config_json) simulates your config on one development trace (one fixed "
    "seed, different from the held-out traces) and returns p95_ms, served_frac, idle_usd, cost_usd, targets_met "
    "and calls_remaining. You have a budget of {budget} valid load_test calls; invalid configs return the reason and "
    "do not use up the budget. The development trace is only one sample, so leave a safety margin against the "
    "held-out traces. submit(answer) gives your final answer; call it once, when you are done.",
    "Two tools are available. load_test(config_json) runs your config on a single development trace (one fixed "
    "seed, not one of the held-out traces) and reports p95_ms, served_frac, idle_usd, cost_usd, targets_met and "
    "calls_remaining. The budget is {budget} valid calls; an invalid config returns the reason and costs nothing. "
    "Because the development trace is just one sample, keep a safety margin against the held-out traces. "
    "submit(answer) records your final answer; call it once.",
    "You can use load_test(config_json) and submit(answer). load_test simulates a config on one development trace "
    "(a single fixed seed, different from the held-out traces) and returns p95_ms, served_frac, idle_usd, cost_usd, "
    "targets_met and calls_remaining. You may make {budget} valid calls; invalid configs return the reason and are "
    "not counted. One development trace is only one sample, so leave a safety margin against the held-out "
    "traces. When you are done, call submit(answer) once to give your final answer.",
)

_OUTPUT_HEAD = (
    "Answer format: a JSON object, and nothing else, passed to the submit tool as its answer:",
    "Give your answer as a JSON object, and nothing else, as the argument of the submit tool:",
    "Format of the answer: submit a JSON object and nothing else, as the submit tool's answer:",
)

# Everything after the first line of v1's OUTPUT (the JSON template and the optional-fields note) is reused as is.
_OUTPUT_TAIL = v1.OUTPUT.split("\n", 1)[1]


def render(
    task: TaskSpec, mode: Literal["oneshot", "loadtest"], budget: int, variant: int = 0
) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if mode not in ("oneshot", "loadtest"):
        raise ValueError(f"mode must be 'oneshot' or 'loadtest', got {mode!r}")
    tg = task.targets
    tools = (_TOOLS_LOADTEST if mode == "loadtest" else _TOOLS_ONESHOT)[variant].format(budget=budget)
    parts = [
        _INTRO[variant],
        f"Endpoint profile: {task.profile}. Scenario: {task.scenario}.",
        "GPU options:\n" + v1._gpu_table(task),
        v1._traffic(task),
        f"Targets (per trace): p95 latency <= {tg.p95_ms:g} ms; served fraction >= {tg.served_frac:g}; "
        f"idle spend <= ${tg.idle_budget_usd:g}.",
        "Allowed values (the grid; anything else is invalid):\n" + v1._grid(task),
        v1.SEMANTICS.format(timeout_ms=task.timeout_ms),
        v1.RULES,
        tools,
        _OUTPUT_HEAD[variant] + "\n" + _OUTPUT_TAIL,
    ]
    return "\n\n".join(parts)


def assistant_prompt(mode: Literal["oneshot", "loadtest"]) -> str:
    """System-prompt text for the react agent, replacing Inspect's default ("You have several tools ...")."""
    if mode == "oneshot":
        return (
            "\nYou are a helpful assistant attempting to submit the best possible answer. "
            "The only tool you have is submit, which gives your final answer. "
            "Reason through the problem, then call submit once.\n"
        )
    return (
        "\nYou are a helpful assistant attempting to submit the best possible answer. "
        "You have two tools: load_test, to try a config on the development trace, and submit, to give your final answer. "
        "You will see the result of each load_test call right after sending the message. "
        "Reason before your actions, then call submit once when you are done.\n"
    )
