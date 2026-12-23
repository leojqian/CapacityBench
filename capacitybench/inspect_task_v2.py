"""v2 Inspect AI task (Amendment A, Task 13). v1 `inspect_task.py` is frozen and untouched.

Reuses v1's tools, scorer, store and task loading by import; swaps in `prompts_v2.render` and a react system
prompt that states the tools truthfully in both modes. Extra parameter: `variant` (0, 1, 2).
Run through scripts/run_all.sh with TASK_FILE=capacitybench/inspect_task_v2.py.
"""
from __future__ import annotations

from inspect_ai import Task, task
from inspect_ai.agent import AgentPrompt, AgentSubmit, as_solver, react
from inspect_ai.dataset import MemoryDataset, Sample

from capacitybench.inspect_task import (  # noqa: F401  (re-exported: v2 scoring is v1 scoring)
    _TASKS,
    _tightness,
    capacity_scorer,
    init_store,
    load_tasks,
    load_test,
)
from capacitybench.prompts_v2 import VARIANTS, assistant_prompt, render


@task
def capacitybench(
    mode: str = "loadtest",
    budget: int = 8,
    tasks_path: str = "data/tasks.jsonl",
    epochs: int = 3,
    variant: int = 0,
) -> Task:
    if mode not in ("oneshot", "loadtest"):
        raise ValueError(f"mode must be 'oneshot' or 'loadtest', got {mode!r}")
    variant = int(variant)
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    specs = load_tasks(tasks_path)
    samples = []
    for t in specs:
        _TASKS[t.task_id] = t
        samples.append(
            Sample(
                id=t.task_id,
                input=render(t, mode, budget, variant),  # type: ignore[arg-type]
                metadata={
                    "task_id": t.task_id,
                    "scenario": t.scenario,
                    "profile": t.profile,
                    "tightness": _tightness(t.task_id),
                    "tasks_path": tasks_path,
                    "variant": variant,
                },
            )
        )
    loadtest = mode == "loadtest"
    agent = react(
        prompt=AgentPrompt(assistant_prompt=assistant_prompt(mode)),  # type: ignore[arg-type]
        tools=[load_test()] if loadtest else [],
        submit=AgentSubmit(answer_only=True, keep_in_messages=True),
    )
    return Task(
        dataset=MemoryDataset(samples),
        solver=[init_store(budget), as_solver(agent)],
        scorer=capacity_scorer(),
        message_limit=30 if loadtest else 6,
        epochs=epochs,
    )
