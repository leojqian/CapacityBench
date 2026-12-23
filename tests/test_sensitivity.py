"""Post-hoc latency-overhead sensitivity (analysis/sensitivity.py). Uses the frozen tasks read-only."""
import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest

from capacitybench import grade as G
from capacitybench.oracle import solve
from capacitybench.schema import TaskSpec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))  # for spawn workers and `_logs`
_spec = importlib.util.spec_from_file_location("sensitivity", ROOT / "analysis" / "sensitivity.py")
sensitivity = importlib.util.module_from_spec(_spec)
sys.modules["sensitivity"] = sensitivity
_spec.loader.exec_module(sensitivity)

TASKS = [TaskSpec.model_validate_json(ln) for ln in (ROOT / "data" / "tasks.jsonl").read_text().splitlines()
         if ln.strip()]


def _strip(task: TaskSpec) -> dict:
    d = task.model_dump()
    d.pop("oracle")
    for g in d["gpus"].values():
        g.pop("latency_ms")
    return d


@pytest.mark.parametrize("delta", [0.0, 45.0, 90.0])
def test_perturb_adds_delta_to_every_latency_and_changes_nothing_else(delta):
    for task in TASKS:
        p = sensitivity.perturb(task, delta)
        assert p.oracle is None
        assert _strip(p) == _strip(task)
        assert set(p.gpus) == set(task.gpus)
        for name, g in task.gpus.items():
            assert set(p.gpus[name].latency_ms) == set(g.latency_ms)
            for b, v in g.latency_ms.items():
                assert p.gpus[name].latency_ms[b] == v + delta
        assert task.oracle is not None  # the frozen task is untouched


def test_perturb_zero_is_equal_except_cleared_oracle():
    for task in TASKS:
        assert sensitivity.perturb(task, 0.0) == task.model_copy(update={"oracle": None})


def test_perturbed_trace_hashes_still_verify():
    for task in TASKS:
        p = sensitivity.perturb(task, 90.0)
        assert p.trace_sha256 == task.trace_sha256
        for s in p.heldout_seeds + p.oracle_seeds:
            G._trace(p, s)  # the grader's own hash check; raises TraceMismatchError on mismatch


@pytest.mark.parametrize("delta", sensitivity.DELTAS)
def test_perturbed_per_item_latency_non_increasing(delta):
    for task in TASKS:
        assert sensitivity.per_item_non_increasing(sensitivity.perturb(task, delta)), task.task_id


def test_per_item_check_detects_violation(tiny_task):
    g = tiny_task.gpus["HAND"]
    bad = g.model_copy(update={"latency_ms": {**g.latency_ms, 32: 1000.0}})
    assert not sensitivity.per_item_non_increasing(tiny_task.model_copy(update={"gpus": {"HAND": bad}}))


def test_pruned_equals_exhaustive_at_delta_90(tiny_task_with_oracle):
    p = sensitivity.perturb(tiny_task_with_oracle, 90.0)
    t0 = time.time()
    ex = solve(p, exhaustive=True)
    if time.time() - t0 > 180:
        pytest.skip("exhaustive solve took > 3 minutes")
    pr = solve(p)
    assert (pr is None) == (ex is None)
    if pr is not None:
        assert pr.config == ex.config
        assert pr.heldout_cost_usd == ex.heldout_cost_usd


def test_regrade_frozen_oracle_at_zero_scores_one():
    task = min(TASKS, key=lambda t: t.traffic.base_rps)  # cheap to simulate
    t = sensitivity.with_oracle(sensitivity.perturb(task, 0.0), task.oracle)
    rec = dict(answer=json.dumps({"config": task.oracle.config.model_dump()}), errored=False)
    out = sensitivity.regrade(t, rec)
    assert out == dict(score=1.0, passed=True, valid=True)


def test_regrade_errored_or_missing_answer_scores_zero(tiny_task_with_oracle):
    for rec in (dict(answer=None, errored=True), dict(answer=None, errored=False),
                dict(answer="no json here", errored=False)):
        out = sensitivity.regrade(tiny_task_with_oracle, rec)
        assert out["score"] == 0.0 and out["passed"] is False and out["valid"] is False


@pytest.mark.parametrize("delta", [45.0, 90.0])
def test_shift_target_adds_delta_to_p95_target_only(delta):
    for task in TASKS:
        base = sensitivity.perturb(task, delta)
        s = sensitivity.perturb(task, delta, shift_target=True)
        assert s.targets.p95_ms == task.targets.p95_ms + delta
        assert s.targets.served_frac == task.targets.served_frac
        assert s.targets.idle_budget_usd == task.targets.idle_budget_usd
        assert s.model_copy(update={"targets": base.targets}) == base  # latency shift identical, rest untouched


def test_default_perturb_keeps_targets():
    for task in TASKS:
        assert sensitivity.perturb(task, 90.0).targets == task.targets
        assert sensitivity.perturb(task, 0.0, shift_target=True) == sensitivity.perturb(task, 0.0)


def test_models_file_sets_order_and_h5(tmp_path):
    mf = tmp_path / "models_x.txt"
    mf.write_text("# header\n# H5: m/b vs m/a\n\nm/a --max-tokens 5\n  # indented comment\nm/b\nm/c --x 1\n")
    order, h5 = sensitivity.load_models_file(mf)
    assert order == ("m/a", "m/b", "m/c")
    assert h5 == ("m/b", "m/a")
    summary = [dict(model=m, mode="oneshot", delta_ms=0.0, block="pre-registered", mean_score=s)
               for m, s in [("m/a", 0.5), ("m/b", 0.9), ("m/c", 0.1)]]
    ok, got = sensitivity.order_holds(summary, "oneshot", 0.0, order)
    assert not ok and got == ["m/b", "m/a", "m/c"]
    ok, _ = sensitivity.order_holds(summary, "oneshot", 0.0)  # default ORDER: none of these models present
    assert ok
