"""v2 Inspect AI task (Amendment A, Task 13). v1 `inspect_task.py` is frozen and untouched.

Reuses v1's tools, scorer, store and task loading by import; swaps in `prompts_v2.render` and a react system
prompt that states the tools truthfully in both modes. Extra parameter: `variant` (0, 1, 2).
Run through scripts/run_all.sh with TASK_FILE=capacitybench/inspect_task_v2.py.
"""
from __future__ import annotations

import json

from inspect_ai import Task, task
from inspect_ai.agent import AgentPrompt, AgentSubmit, as_solver, react
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.tool import Tool, tool
from inspect_ai.util import store

from capacitybench import inspect_task as _v1
from capacitybench.inspect_task import (  # noqa: F401  (re-exported: v2 scoring is v1 scoring)
    CALLS_KEY,
    _TASKS,
    _num,
    _spec,
    _tightness,
    capacity_scorer,
    init_store,
    load_tasks,
    load_test,
)
from capacitybench.prompts_v2 import VARIANTS, assistant_prompt, render, served_overhead_ms


def with_overhead(out: str, over: float) -> str:
    """v1 load_test output with p95_ms made end to end (+ the non-blocking overhead). Exact for a constant overhead:
    nearest-rank p95 shifts with it. targets_met is unchanged (the stored target is the simulated one). Errors, inf
    and a zero overhead pass through byte for byte."""
    if not over:
        return out
    obj = json.loads(out)
    if not isinstance(obj.get("p95_ms"), (int, float)):
        return out
    obj["p95_ms"] = round(obj["p95_ms"] + over, 6)
    return json.dumps(obj)


async def _load_test(config_json: str) -> str:
    """v1 `load_test`, except that the simulation gets trace_seed = dev_seed (plan Task 4), so a task with a gap or
    handler model uses the dev seed's tables. v1 `inspect_task.py` is frozen, so its body is mirrored here; without
    a model trace_seed is ignored and the output is v1's byte for byte."""
    st = store()
    spec = _spec(st.get("task_id"), st.get("tasks_path"))
    budget = st.get("budget")
    used = st.get(CALLS_KEY, 0)
    grade, sim = _v1._grade(), _v1._sim()
    try:
        obj = json.loads(config_json)
        if isinstance(obj, dict) and "config" not in obj:
            obj = {"config": obj}
        ans = grade.parse_answer(json.dumps(obj), spec)
    except (ValueError, grade.AnswerError) as e:  # json errors are ValueError
        return json.dumps({"error": f"invalid config: {e}", "calls_remaining": budget - used})
    if used >= budget:
        return json.dumps({"error": "load_test budget exhausted", "calls_remaining": 0})
    if grade._has_models(spec) and spec.dev_seed not in spec.gap_sha256:
        raise grade.TraceMismatchError(f"{spec.task_id}: no gap/handler table hash for dev seed {spec.dev_seed}")
    grade._check_tables(spec, spec.dev_seed)
    st.set(CALLS_KEY, used + 1)
    arr = _v1._arrivals(spec.traffic, spec.dev_seed)
    r = sim.simulate(spec, ans.config, arr, fail_fast=False, trace_seed=spec.dev_seed)
    return json.dumps(
        {
            "p95_ms": _num(r.p95_ms),
            "served_frac": r.served_frac,
            "idle_usd": r.idle_usd,
            "cost_usd": r.cost_usd,
            "targets_met": sim.meets(spec, r),
            "calls_remaining": budget - used - 1,
        }
    )


@tool(name="load_test")
def load_test_v2() -> Tool:
    async def execute(config_json: str) -> str:
        """Simulate a config on the development trace (one fixed seed) and report results.

        Args:
            config_json: JSON for a config, either a bare config object or {"config": {...}}.
                Keys: gpu, max_batch_size, wait_ms, min_containers, buffer_containers,
                max_containers, scaledown_window_s. Values must be on the grid.

        Returns:
            JSON with p95_ms (end to end), served_frac, idle_usd, cost_usd, targets_met and calls_remaining.
            Invalid configs return the reason and do not use up the budget.
        """
        out = await _load_test(config_json)
        spec = _spec(store().get("task_id"), store().get("tasks_path"))
        return with_overhead(out, served_overhead_ms(spec))  # the task's own overhead, else data/v2/profiles.json

    return execute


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
        tools=[load_test_v2()] if loadtest else [],
        submit=AgentSubmit(answer_only=True, keep_in_messages=True),
    )
    return Task(
        dataset=MemoryDataset(samples),
        solver=[init_store(budget), as_solver(agent)],
        scorer=capacity_scorer(),
        message_limit=30 if loadtest else 6,
        epochs=epochs,
    )
