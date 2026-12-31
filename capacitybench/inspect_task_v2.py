"""v2 Inspect AI task (Amendment A, Task 13). v1 `inspect_task.py` is frozen and untouched.

Reuses v1's tools, store and task loading by import; swaps in `prompts_v2.render` and a react system
prompt that states the tools truthfully in both modes, and a scorer that grades the agent's end-to-end p95 forecast
less the overhead (spec 03 finding 9). Extra parameter: `variant` (0, 1, 2).
Run through scripts/run_all.sh with TASK_FILE=capacitybench/inspect_task_v2.py.
"""
from __future__ import annotations

import json
import math

from inspect_ai import Task, task
from inspect_ai.agent import AgentPrompt, AgentSubmit, as_solver, react
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Target, mean, scorer, stderr
from inspect_ai.solver import TaskState
from inspect_ai.tool import Tool, tool
from inspect_ai.util import store

from capacitybench import inspect_task as _v1
from capacitybench.inspect_task import (  # noqa: F401  (re-exported)
    CALLS_KEY,
    SCORE_KEYS,
    _TASKS,
    _num,
    _spec,
    _tightness,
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


def _graded_answer(raw: str, spec) -> tuple[str, float]:
    """The answer grade sees, and the overhead taken off it. The agent's predicted_p95_ms is end to end, like every
    p95 it is shown, but grade compares it with the simulated p95, so it is graded less served_overhead_ms (the
    overhead the prompt and load_test add) and p95_rel_error compares like with like (spec 03 finding 9). Only that
    field changes, and grade reads only the answer object. The raw text and 0 when there is no overhead, no finite
    prediction, or the answer does not parse."""
    g = _v1._grade()
    try:
        ans = g.parse_answer(raw, spec)
    except g.AnswerError:
        return raw, 0.0
    if ans.predicted_p95_ms is None or not math.isfinite(ans.predicted_p95_ms):
        return raw, 0.0
    over = served_overhead_ms(spec)
    if not over:
        return raw, 0.0
    obj = g._find_answer_object(raw)
    return json.dumps({**obj, "predicted_p95_ms": ans.predicted_p95_ms - over}), over


@scorer(metrics={k: [mean(), stderr()] for k in SCORE_KEYS})
def capacity_scorer():
    """v1's capacity_scorer (its body mirrored: v1 `inspect_task.py` is frozen), except that grade sees
    `_graded_answer`. Score.answer stays the agent's text; the metadata gains p95_overhead_ms when the prediction was
    shifted. Without a shift the Score is v1's. Same name as v1's, so logs and analysis/report.py read it unchanged."""

    async def score(state: TaskState, target: Target) -> Score:
        spec = _spec(str(state.sample_id), (state.metadata or {}).get("tasks_path"))
        raw = _v1._submitted_answer(state)
        over = 0.0
        if raw is None:
            res = _v1._no_submission()
        else:
            g = _v1._grade()
            try:
                graded, over = _graded_answer(raw, spec)
                res = g.grade(spec, graded)
            except getattr(g, "TraceMismatchError", ()):
                raise  # a trace-hash mismatch must fail loudly, never be scored
            except Exception as e:
                res = _v1._no_submission().model_copy(
                    update={"error": f"grader exception: {type(e).__name__}: {e}"}
                )
        value = {
            "score": float(res.score),
            "passed": float(res.passed),
            "efficiency": float(res.efficiency),
            "valid": float(res.valid),
            "overclaim": 0.0 if res.overclaim is None else float(res.overclaim),
        }
        meta = res.model_dump()
        meta.update(
            task_id=spec.task_id,
            scenario=spec.scenario,
            profile=spec.profile,
            oracle_cost_usd=spec.oracle.heldout_cost_usd if spec.oracle else None,
            predicted_pass=None if raw is None else _v1._predicted_pass(raw),
        )
        if over:
            meta.update(p95_overhead_ms=over)
        return Score(value=value, answer=raw, explanation=res.error, metadata=meta)

    return score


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
