"""Inspect AI task for CapacityBench: oneshot and loadtest modes (plan Task 6)."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from inspect_ai import Task, task
from inspect_ai.agent import AgentSubmit, as_solver, react
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageAssistant
from inspect_ai.scorer import Score, Target, mean, scorer, stderr
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import Tool, tool
from inspect_ai.util import store

from capacitybench.prompts import render
from capacitybench.schema import GradeResult, TaskSpec

SCORE_KEYS = ["score", "passed", "efficiency", "valid", "overclaim"]
CALLS_KEY = "load_test_calls_used"

# task_id -> TaskSpec, filled by capacitybench(). Never put in the prompt or the sample input.
_TASKS: dict[str, TaskSpec] = {}


def _grade():
    from capacitybench import grade

    return grade


def _sim():
    from capacitybench import sim

    return sim


def _arrivals(spec, seed):
    from capacitybench import traffic

    return traffic.arrivals(spec, seed)


def _tightness(task_id: str) -> float | None:
    m = re.search(r"(?<![\d.])(0\.6|0\.8|1\.0|1\.5)(?![\d])", task_id)
    return float(m.group(1)) if m else None


_REPO_ROOT = Path(__file__).resolve().parents[1]


def load_tasks(path: str) -> list[TaskSpec]:
    # A relative path is taken from the repo root: `inspect eval` builds the task with the
    # task file's folder as the working directory, so cwd-relative paths would not resolve.
    p = Path(path)
    if not p.is_absolute():
        p = _REPO_ROOT / p
    return [TaskSpec.model_validate_json(ln) for ln in p.read_text().splitlines() if ln.strip()]


def _spec(task_id: str, tasks_path: str | None) -> TaskSpec:
    """Look up a TaskSpec; reload from tasks_path in a fresh process (inspect score, eval-retry)."""
    if task_id not in _TASKS and tasks_path:
        for t in load_tasks(tasks_path):
            _TASKS[t.task_id] = t
    return _TASKS[task_id]


@solver
def init_store(budget: int) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        store().set("task_id", state.sample_id)
        store().set("budget", budget)
        store().set("tasks_path", (state.metadata or {}).get("tasks_path"))
        store().set(CALLS_KEY, 0)
        return state

    return solve


def _num(x: float) -> Any:
    return x if math.isfinite(x) else "inf"


@tool
def load_test() -> Tool:
    async def execute(config_json: str) -> str:
        """Simulate a config on the development trace (one fixed seed) and report results.

        Args:
            config_json: JSON for a config, either a bare config object or {"config": {...}}.
                Keys: gpu, max_batch_size, wait_ms, min_containers, buffer_containers,
                max_containers, scaledown_window_s. Values must be on the grid.

        Returns:
            JSON with p95_ms, served_frac, idle_usd, cost_usd, targets_met and calls_remaining.
            Invalid configs return the reason and do not use up the budget.
        """
        st = store()
        spec = _spec(st.get("task_id"), st.get("tasks_path"))
        budget = st.get("budget")
        used = st.get(CALLS_KEY, 0)
        grade, sim = _grade(), _sim()
        try:
            obj = json.loads(config_json)
            if isinstance(obj, dict) and "config" not in obj:
                obj = {"config": obj}
            ans = grade.parse_answer(json.dumps(obj), spec)
        except (ValueError, grade.AnswerError) as e:  # json errors are ValueError
            return json.dumps({"error": f"invalid config: {e}", "calls_remaining": budget - used})
        if used >= budget:
            return json.dumps({"error": "load_test budget exhausted", "calls_remaining": 0})
        st.set(CALLS_KEY, used + 1)
        r = sim.simulate(spec, ans.config, _arrivals(spec.traffic, spec.dev_seed), fail_fast=False)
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

    return execute


def _submitted_answer(state: TaskState) -> str | None:
    """The argument of the agent's last submit() call, or None if it never submitted."""
    ans = None
    for m in state.messages:
        if isinstance(m, ChatMessageAssistant) and m.tool_calls:
            for tc in m.tool_calls:
                if tc.function == "submit":
                    a = tc.arguments.get("answer")
                    ans = a if isinstance(a, str) else json.dumps(a)
    return ans


def _no_submission() -> GradeResult:
    return GradeResult(
        valid=False, error="no submission", passes=0, passed=False, mean_cost_usd=None,
        efficiency=0.0, score=0.0, violations={}, overclaim=None, p95_rel_error=None, cost_rel_error=None,
    )


def _predicted_pass(raw: str) -> bool | None:
    try:
        v = json.loads(raw).get("predicted_pass")
        return v if isinstance(v, bool) else None
    except Exception:
        return None


@scorer(metrics={k: [mean(), stderr()] for k in SCORE_KEYS})
def capacity_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        spec = _spec(str(state.sample_id), (state.metadata or {}).get("tasks_path"))
        raw = _submitted_answer(state)
        if raw is None:
            res = _no_submission()
        else:
            g = _grade()
            try:
                res = g.grade(spec, raw)
            except getattr(g, "TraceMismatchError", ()):
                raise  # a trace-hash mismatch must fail loudly, never be scored
            except Exception as e:
                res = _no_submission().model_copy(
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
            predicted_pass=None if raw is None else _predicted_pass(raw),
        )
        return Score(value=value, answer=raw, explanation=res.error, metadata=meta)

    return score


@task
def capacitybench(
    mode: str = "loadtest",
    budget: int = 8,
    tasks_path: str = "data/tasks.jsonl",
    epochs: int = 3,
) -> Task:
    if mode not in ("oneshot", "loadtest"):
        raise ValueError(f"mode must be 'oneshot' or 'loadtest', got {mode!r}")
    specs = load_tasks(tasks_path)
    samples = []
    for t in specs:
        _TASKS[t.task_id] = t
        samples.append(
            Sample(
                id=t.task_id,
                input=render(t, mode, budget),  # type: ignore[arg-type]
                metadata={
                    "task_id": t.task_id,
                    "scenario": t.scenario,
                    "profile": t.profile,
                    "tightness": _tightness(t.task_id),
                    "tasks_path": tasks_path,
                },
            )
        )
    loadtest = mode == "loadtest"
    agent = react(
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
