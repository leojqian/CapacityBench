"""Validation prerequisites Task 7: the overhead sensitivity script and the committed data/v2/overhead_estimate.json."""
import json
import re
from pathlib import Path

import pytest

from analysis import overhead_sensitivity as osens
from modal_profiling import build_profiles as bp
from modal_profiling import plan as P

ROOT = Path(__file__).resolve().parent.parent


def test_c_grid_is_zero_pooled_ci_bounds_and_the_dev8_value():
    est = {"pooled_ms": 4.10396, "ci95_ms": [-10.888, 19.0959]}
    assert osens.c_grid(est) == {"0": 0.0, "pooled": 4.2, "ci_low": -10.9, "ci_high": 19.1, "16.1": 16.1}


def test_summarise_lists_every_task_whose_oracle_gpu_changes():
    grid = {"0": 0.0, "pooled": 4.2, "ci_low": -10.9, "ci_high": 19.1, "16.1": 16.1}
    inf = float("inf")

    def row(**g):
        return {lab: {"p95_ms": inf if g.get(lab, "x") is None else 100.0, "gpu": g.get(lab, "L4")} for lab in grid}

    by_task = {"a": row(), "b": row(**{"0": "A10"}), "c": row(ci_high=None)}
    s = osens.summarise(grid, by_task)
    assert s["tasks_whose_oracle_gpu_changes"] == ["b", "c"]
    assert s["gpu_changes_vs_pooled"]["0"] == [{"task_id": "b", "gpu_at_pooled": "L4", "gpu_at_c": "A10"}]
    assert s["gpu_changes_vs_pooled"]["ci_high"] == [{"task_id": "c", "gpu_at_pooled": "L4", "gpu_at_c": None}]
    assert s["no_finite_target"]["ci_high"] == ["c"] and s["no_finite_target"]["0"] == []
    assert s["gpu_mix"]["0"] == {"A10": 1, "L4": 2} and s["n_tasks"] == 3


def test_redraw_at_the_dev8_value_reproduces_a_stored_draw():
    from capacitybench import generate as gen
    tasks = {t.task_id: t for t in gen.read_jsonl(ROOT / osens.TASKS)}
    rows = [json.loads(ln) for ln in (ROOT / osens.LOG).read_text().splitlines()]
    row = next(r for r in rows if r.get("task_id") in tasks and "slot_index" in r)
    t = osens.redraw(row, osens.BASE_C, ROOT / osens.PROFILES)
    assert t.targets == tasks[row["task_id"]].targets
    assert osens.redraw(row, 0.0, ROOT / osens.PROFILES).targets.p95_ms != t.targets.p95_ms


def test_committed_overhead_estimate():
    """data/v2/overhead_estimate.json: the estimate as computed from the stored data, the sensitivity at the grid,
    the echo probe cost labelled as needing the owner's go-ahead; repo-relative paths only."""
    doc = json.loads((ROOT / "data" / "v2" / "overhead_estimate.json").read_text())
    est = bp.nonblocking_estimate(json.loads((ROOT / doc["source"]).read_text())["gpus"])
    assert doc["estimate"] == json.loads(json.dumps(est))
    assert doc["shipped_nonblocking_overhead_ms"] == bp.shipped_nonblocking_ms(est["pooled_ms"])
    sens = doc["sensitivity"]
    assert sens["c_ms"] == osens.c_grid(est) and sens["n_tasks"] == 45
    assert set(sens["gpu_changes_vs_pooled"]) == {"0", "ci_low", "ci_high", "16.1"}
    assert all(set(v) == set(sens["c_ms"]) for v in sens["by_task"].values())
    assert doc["echo_probe"]["cost_usd_per_session"] == pytest.approx(P.probe_cost_usd("echo"), abs=1e-4)
    assert "go-ahead" in doc["echo_probe"]["status"]
    text = json.dumps(doc)
    assert not re.search(r"/(Users|private|tmp|home)/", text)  # repo-relative paths only


def test_c_grid_refuses_an_estimate_without_an_interval():
    with pytest.raises(ValueError, match="ci95_ms"):
        osens.c_grid({"pooled_ms": 4.1, "ci95_ms": None})
