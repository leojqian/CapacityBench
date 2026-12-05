"""_logs.tool_configs and samples_from_logs on hand-built, Inspect-shaped objects."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

_spec = importlib.util.spec_from_file_location("cb_logs", Path(__file__).resolve().parents[1] / "analysis" / "_logs.py")
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)

CFG = dict(gpu="HAND", max_batch_size=16, wait_ms=20, min_containers=1, buffer_containers=0,
           max_containers=8, scaledown_window_s=60)


def _call(i, cfg, wrap=False):
    body = {"config": cfg} if wrap else cfg
    return NS(role="assistant", tool_calls=[NS(id=f"c{i}", function="load_test",
                                               arguments={"config_json": json.dumps(body)})])


def _res(i, body):
    return NS(role="tool", tool_call_id=f"c{i}", content=json.dumps(body))


def test_tool_configs_matches_ids_skips_errors_and_unwraps():
    other = {**CFG, "wait_ms": 0}
    msgs = [
        _call(1, CFG), _res(1, {"p95_ms": 1.0}),
        _call(2, {**CFG, "max_batch_size": 3}), _res(2, {"error": "invalid config: x", "calls_remaining": 7}),
        _call(3, other, wrap=True), _res(3, {"p95_ms": 2.0}),
        _call(4, CFG), _res(4, {"error": "load_test budget exhausted", "calls_remaining": 0}),
        _call(5, CFG),  # no result at all
        NS(role="assistant", tool_calls=[NS(id="s", function="submit", arguments={"answer": "{}"})]),
    ]
    # results arrive after calls in the list; id matching must not depend on adjacency
    msgs = [msgs[0], msgs[2], msgs[4], msgs[6], msgs[8], msgs[9], msgs[1], msgs[3], msgs[5], msgs[7]]
    assert L.tool_configs(NS(messages=msgs)) == [CFG, other]


def _sample(i, score, answer, errored=False, msgs=()):
    scores = {} if errored else {L.report.SCORER: NS(
        metadata={"score": score, "passed": score > 0, "valid": True, "efficiency": score}, value={}, answer=answer)}
    return NS(id=f"t{i}", epoch=1, scores=scores, metadata={}, messages=list(msgs),
              error=NS(message="BadRequestError: maximum context length", traceback="") if errored else None)


def test_samples_from_logs_handles_errored_and_later_log_wins():
    ev = lambda created: NS(model="m", task_args={"mode": "loadtest"}, created=created)
    old = NS(eval=ev("2026-01-01"), samples=[_sample(1, 0.1, "old")])
    new = NS(eval=ev("2026-01-02"), samples=[_sample(1, 0.9, "new", msgs=[_call(1, CFG), _res(1, {"p95_ms": 1})]),
                                             _sample(2, 0.0, None, errored=True)])
    recs = L.samples_from_logs([new, old])
    assert [r["task_id"] for r in recs] == ["t1", "t2"]
    assert recs[0]["answer"] == "new" and recs[0]["tool_configs"] == [CFG]
    assert recs[1]["errored"] and recs[1]["answer"] is None and recs[1]["error"] == "error:context_length"
    assert recs[1]["tool_configs"] == []


def test_trace_mismatch_raises():
    s = _sample(1, 0, None, errored=True)
    s.error = NS(message="TraceMismatchError: x", traceback="")
    lg = NS(eval=NS(model="m", task_args={"mode": "oneshot"}, created="x"), samples=[s])
    with pytest.raises(L.report.TraceMismatch):
        L.samples_from_logs([lg])
