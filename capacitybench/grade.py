"""Grader and CLI (plan Task 3). No LLM, no fail-fast, held-out seeds only (AGENTS.md section 6)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys

import numpy as np
from pydantic import ValidationError

from capacitybench.schema import Answer, Config, GradeResult, SimResult, TaskSpec
from capacitybench.sim import meets, model_tables_sha256, p95, simulate  # noqa: F401  (p95 re-exported for callers)
from capacitybench.traffic import arrivals

TARGETS = ("p95", "served", "idle")
PASS_MIN = 4


class AnswerError(ValueError):
    """The raw answer could not be turned into a valid Answer."""


class TraceMismatchError(RuntimeError):
    """A regenerated trace does not match the task's stored trace_sha256 (or the hash is missing)."""


def _find_answer_object(raw: str) -> dict:
    """Last outermost JSON object in `raw` that has a "config" key."""
    dec = json.JSONDecoder()
    found = None
    i = 0
    while True:
        pos = raw.find("{", i)
        if pos < 0:
            break
        try:
            obj, end = dec.raw_decode(raw, pos)
        except ValueError:
            i = pos + 1
            continue
        if isinstance(obj, dict) and "config" in obj:
            found = obj
            i = end  # skip nested objects: the outermost one wins
        else:
            i = pos + 1
    if found is None:
        raise AnswerError('no JSON object with a "config" key found in the answer')
    return found


def parse_answer(raw: str, task: TaskSpec) -> Answer:
    obj = _find_answer_object(raw)
    try:
        ans = Answer.model_validate(obj)  # lax mode: "16" -> 16; extra/missing keys fail
    except ValidationError as e:
        msg = "; ".join(f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors())
        raise AnswerError(f"invalid answer fields: {msg}") from None
    reason = task.space.validate_config(ans.config, task.gpus)
    if reason is not None:
        raise AnswerError(reason)
    return ans


def _trace(task: TaskSpec, seed: int):
    arr = arrivals(task.traffic, seed)
    want = task.trace_sha256.get(seed)
    if want is not None:
        got = hashlib.sha256(arr.tobytes()).hexdigest()
        if got != want:
            raise TraceMismatchError(f"{task.task_id}: trace hash mismatch for seed {seed}")
    return arr


def _has_models(task: TaskSpec) -> bool:
    return task.gap_model is not None or task.handler_model is not None


def _check_tables(task: TaskSpec, seed: int) -> None:
    """Refuse a seed whose regenerated gap/handler tables do not match the stored gap_sha256 (preregistration B1.4)."""
    want = task.gap_sha256.get(seed)
    if want is not None and _has_models(task) and model_tables_sha256(task, seed) != want:
        raise TraceMismatchError(f"{task.task_id}: gap/handler table hash mismatch for seed {seed}")


def evaluate(task: TaskSpec, config: Config, seeds: list[int], *, fail_fast: bool = False) -> list[SimResult]:
    out = []
    for s in seeds:
        arr = _trace(task, s)
        _check_tables(task, s)
        out.append(simulate(task, config, arr, fail_fast=fail_fast, trace_seed=s))
    return out


def _rel_err(pred: float | None, actual: float) -> float | None:
    if pred is None or not math.isfinite(pred) or not math.isfinite(actual) or actual <= 0:
        return None
    return abs(pred - actual) / actual


def _invalid(msg: str) -> GradeResult:
    return GradeResult(valid=False, error=msg, passes=0, passed=False, mean_cost_usd=None, efficiency=0.0,
                       score=0.0, violations={k: 0 for k in TARGETS}, overclaim=None,
                       p95_rel_error=None, cost_rel_error=None)


def grade(task: TaskSpec, raw_answer: str) -> GradeResult:
    if task.oracle is None:
        raise ValueError(f"grading needs an oracle: task {task.task_id} has none")
    missing = [s for s in task.heldout_seeds if s not in task.trace_sha256]
    if missing:
        raise TraceMismatchError(f"{task.task_id}: no trace_sha256 for held-out seeds {missing}")
    if _has_models(task):
        missing = [s for s in task.heldout_seeds if s not in task.gap_sha256]
        if missing:
            raise TraceMismatchError(f"{task.task_id}: no gap_sha256 for held-out seeds {missing}")
    try:
        ans = parse_answer(raw_answer, task)
    except AnswerError as e:
        return _invalid(str(e))

    results = evaluate(task, ans.config, task.heldout_seeds, fail_fast=False)
    n = len(results)
    ok = [meets(task, r) for r in results]
    passes = sum(all(m.values()) for m in ok)
    passed = passes >= PASS_MIN
    violations = {k: sum(not m[k] for m in ok) for k in TARGETS}
    mean_cost = float(np.mean([r.cost_usd for r in results]))
    mean_p95 = float(np.mean([r.p95_ms for r in results]))
    efficiency = 1.0 if mean_cost <= 0 else min(1.0, task.oracle.heldout_cost_usd / mean_cost)
    return GradeResult(
        valid=True, error=None, passes=passes, passed=passed, mean_cost_usd=mean_cost,
        efficiency=efficiency, score=efficiency if passed else 0.0, violations=violations,
        overclaim=None if ans.predicted_pass is None else (ans.predicted_pass is True and not passed),
        p95_rel_error=_rel_err(ans.predicted_p95_ms, mean_p95),
        cost_rel_error=_rel_err(ans.predicted_cost_usd, mean_cost),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m capacitybench.grade")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    with open(a.tasks) as f:
        tasks = {t.task_id: t for t in (TaskSpec.model_validate_json(l) for l in f if l.strip())}
    answers: dict[str, str] = {}
    with open(a.answers) as f:
        for l in f:
            if l.strip():
                d = json.loads(l)
                if d["task_id"] not in tasks:
                    print(f"warning: answer for unknown task {d['task_id']} ignored", file=sys.stderr)
                    continue
                answers[d["task_id"]] = d["answer"]
    scores, npass = [], 0
    with open(a.out, "w") as out:
        for tid, task in tasks.items():
            if tid not in answers:
                print(f"warning: no answer for task {tid}; graded as invalid", file=sys.stderr)
            r = grade(task, answers.get(tid, ""))
            d = json.loads(r.model_dump_json())
            out.write(json.dumps({"task_id": tid, **d}) + "\n")
            scores.append(r.score)
            npass += r.passed
    n = len(scores)
    print(f"n={n} pass_rate={npass / n if n else 0:.3f} mean_score={sum(scores) / n if n else 0:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
