"""Budget-curve harness (spec 13 item 1, exploratory). The registered v2 task with only `message_limit` changed.

`inspect_task_v2.py` is frozen and hard-codes message_limit=30 in loadtest, which B = 16 cannot fit (16 load tests
plus the system, user and submit messages need 36). Here loadtest gets 2 * budget + 14, which is 30 at the registered
B = 8, so at B = 8 this is the registered task; oneshot is unchanged. Everything else comes from
`inspect_task_v2.capacitybench` (imported, not copied): dataset, prompts, tools, solver, scorer and epochs.
Logs go in logs-v2-budget-B<B>, never logs-v2 (v2_report refuses this harness file by name).
"""
from __future__ import annotations

from inspect_ai import Task, task, task_with

from capacitybench import inspect_task_v2 as _v2


def message_limit(mode: str, budget: int) -> int | None:
    """loadtest: 2 * budget + 14 (budget >= 1); oneshot: None, meaning the registered limit is kept."""
    if mode != "loadtest":
        return None
    if int(budget) < 1:
        raise ValueError(f"budget must be at least 1 in loadtest, got {budget!r}")
    return 2 * int(budget) + 14


@task
def capacitybench(
    mode: str = "loadtest",
    budget: int = 8,
    tasks_path: str = "data/tasks.jsonl",
    epochs: int = 3,
    variant: int = 0,
) -> Task:
    limit = message_limit(mode, budget)
    base = _v2.capacitybench(mode=mode, budget=budget, tasks_path=tasks_path, epochs=epochs, variant=variant)
    return base if limit is None else task_with(base, message_limit=limit)
