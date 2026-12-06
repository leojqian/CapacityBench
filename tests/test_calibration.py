"""Pure-Python pieces of the A6 Modal calibration (Task 9): task construction, run parsing, cost."""
import math
import sys
from pathlib import Path

import pytest

# modal_calibration is not a packaged module (pyproject packages only capacitybench), and tests/ has
# no __init__.py, so pytest puts tests/ on sys.path, not the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modal_calibration.calib_task import (  # noqa: E402
    GPU_NAME,
    build_task,
    busy_seconds,
    container_seconds,
    measured_result,
    parse_run,
    rel_err,
    same_order,
    with_cold_start,
)
from capacitybench.schema import interp_latency


@pytest.fixture(scope="module")
def task():
    return build_task()


def test_calibration_task_meets_a6(task):
    g = task.gpus[GPU_NAME]
    lats = [interp_latency(g, b) for b in (1, 32)]
    assert 200 <= min(lats) and max(lats) <= 1500  # batch latencies about 200-1,500 ms
    per_item = [g.latency_ms[b] / b for b in sorted(g.latency_ms)]
    assert per_item == sorted(per_item, reverse=True)  # the oracle lower bound needs this
    assert task.traffic.kind == "burst" and 3 <= task.traffic.peak_rps <= 6
    assert task.targets.p95_ms >= 1000
    assert task.space.gpus == [GPU_NAME]


def test_with_cold_start_keeps_everything_else(task):
    t2 = with_cold_start(task, 1234)
    assert t2.gpus[GPU_NAME].cold_start_ms == 1234
    assert t2.targets == task.targets and t2.heldout_seeds == task.heldout_seeds
    assert t2.gpus[GPU_NAME].latency_ms == task.gpus[GPU_NAME].latency_ms


def test_container_seconds_clips_to_zero_and_end():
    # warm before t=0, stopped mid-run, live at end, started after end
    iv = [(-30.0, 10.0), (5.0, None), (50.0, 60.0), (120.0, None)]
    assert container_seconds(iv, end_s=100.0) == pytest.approx(10.0 + 95.0 + 10.0)
    assert busy_seconds([(-1.0, 2.0), (99.0, 101.0)], end_s=100.0) == pytest.approx(3.0)


def test_measured_result_verdict_inputs(task):
    lat = [100.0] * 18 + [5000.0, math.inf] + [9999.0]
    measured = [True] * 20 + [False]  # the last request arrived in the warm-up
    r = measured_result(task, lat, measured, intervals=[(0.0, None)], batches=[(1.0, 3.0)], end_s=300.0)
    assert r.n_requests == 20 and r.n_dropped == 1
    assert r.served_frac == pytest.approx(19 / 20)
    assert r.p95_ms == 5000.0  # nearest-rank: rank 19 of 20
    assert r.cost_usd == pytest.approx(300.0 * task.gpus[GPU_NAME].price_per_s)
    assert r.idle_usd == pytest.approx(298.0 * task.gpus[GPU_NAME].price_per_s)


def test_parse_run_aligns_to_t_zero_and_subtracts_rtt():
    tz = 1000.0
    run = {
        "t_zero": tz,
        "rtt_median_ms": 50.0,
        "records": [
            {"key": "a", "i": 0, "arr_ms": -5000.0, "t_send": tz - 5.0, "t_recv": tz - 4.0, "ok": True,
             "cid": "c1", "b": 1, "t0": tz - 4.9, "t1": tz - 4.4},
            {"key": "a", "i": 1, "arr_ms": 2000.0, "t_send": tz + 2.0, "t_recv": tz + 3.0, "ok": True,
             "cid": "c1", "b": 2, "t0": tz + 2.1, "t1": tz + 2.6},
            {"key": "a", "i": 2, "arr_ms": 2100.0, "t_send": tz + 2.1, "t_recv": tz + 3.0, "ok": True,
             "cid": "c1", "b": 2, "t0": tz + 2.1, "t1": tz + 2.6},
            {"key": "a", "i": 3, "arr_ms": 9000.0, "t_send": tz + 9.0, "t_recv": tz + 9.5, "ok": False},
            {"key": "b", "i": 0, "arr_ms": 0.0, "t_send": tz, "t_recv": tz + 1.0, "ok": True,
             "cid": "z", "b": 1, "t0": tz, "t1": tz + 0.5},
        ],
        "events_before_stop": {"a|c1|start": {"import": tz - 70.0, "enter": tz - 69.5},
                               "a|c2|start": {"import": tz + 10.0, "enter": tz + 10.2},
                               "a|c2|stop": tz + 80.0},
        "events_after_stop": {"a|c1|stop": tz + 500.0},
        "t_events_read": tz + 420.0,
    }
    p = parse_run(run, "a", horizon_s=300)
    assert p["measured"] == [False, True, True, True]
    assert p["latencies_ms"][1] == pytest.approx(1000.0 - 50.0)
    assert p["latencies_ms"][2] == pytest.approx(900.0 - 50.0)
    assert math.isinf(p["latencies_ms"][3])
    # one batch (deduplicated), times relative to t_zero
    assert sorted(p["batches"]) == [pytest.approx((-4.9, -4.4)), pytest.approx((2.1, 2.6))]
    # stops seen only after the apps were stopped count as live at the end of the run
    assert sorted(p["intervals"], key=lambda x: x[0]) == [(-70.0, None), (10.0, 80.0)]
    assert p["end_s"] == 300.0


def test_rel_err_and_order():
    assert rel_err(110.0, 100.0) == pytest.approx(0.1)
    assert rel_err(1.0, 0.0) is None and rel_err(math.inf, 1.0) is None
    assert same_order({"x": 1, "y": 2, "z": 3}, {"x": 10, "y": 20, "z": 30})
    assert not same_order({"x": 1, "y": 2}, {"x": 2, "y": 1})
