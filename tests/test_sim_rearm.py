"""TaskSpec.rearm_ms (v2 D1): a batch that opens below max_batch_size with wait_ms > 0 closes at open + W + R."""
import numpy as np
import pytest

from capacitybench.schema import Config, GpuOption
from capacitybench.sim import _simulate_run

R = 61.3
TABLE = {1: 40.0, 2: 44.0, 4: 52.0, 8: 70.0, 16: 105.0}


def _task(tiny_task, rearm_ms):
    gpu = GpuOption(name="HAND", price_per_s=0.0002, cold_start_ms=8000, max_batch=16, latency_ms=TABLE)
    return tiny_task.model_copy(update={"gpus": {"HAND": gpu}, "rearm_ms": rearm_ms})


def _starts(tiny_task, arr, B, W, rearm_ms=R):
    cfg = Config(gpu="HAND", max_batch_size=B, wait_ms=W, min_containers=1, buffer_containers=0,
                 max_containers=1, scaledown_window_s=60)
    arr = np.asarray(arr, dtype=float)
    run = _simulate_run(_task(tiny_task, rearm_ms), cfg, arr, warmup_s=0)
    return arr, run.latencies


def test_rearm_none_is_byte_identical(tiny_task):
    from capacitybench.traffic import arrivals

    cfg = Config(gpu="HAND", max_batch_size=16, wait_ms=20, min_containers=1, buffer_containers=0,
                 max_containers=4, scaledown_window_s=60)
    for seed in (1, 2, 3):
        arr = arrivals(tiny_task.traffic, seed)
        absent = _simulate_run(tiny_task, cfg, arr)
        none = _simulate_run(tiny_task.model_copy(update={"rearm_ms": None}), cfg, arr)
        assert absent.latencies.tobytes() == none.latencies.tobytes()
        assert absent.result == none.result
    assert "rearm_ms" not in tiny_task.model_dump()
    assert tiny_task.model_copy(update={"rearm_ms": R}).model_dump()["rearm_ms"] == R


def test_idle_arrival_closes_at_w_plus_r(tiny_task):
    arr, lat = _starts(tiny_task, [0.0], 16, 20)
    assert lat[0] == pytest.approx(20 + R + TABLE[1])


def test_busy_partial_closes_at_free_plus_w_plus_r(tiny_task):
    # The brief's arrival at 10 ms would join the forming first batch; 100 ms is inside its execution (81.3 to 121.3).
    arr, lat = _starts(tiny_task, [0.0, 100.0], 16, 20)
    end1 = 20 + R + TABLE[1]
    assert arr[1] + lat[1] == pytest.approx(end1 + 20 + R + TABLE[1])


def test_fill_executes_at_once(tiny_task):
    arr, lat = _starts(tiny_task, [0.0, 30.0], 2, 20)
    assert arr[1] + lat[1] == pytest.approx(30 + TABLE[2])


def test_w0_adds_nothing(tiny_task):
    arr, lat = _starts(tiny_task, [0.0], 16, 0)
    assert lat[0] == pytest.approx(TABLE[1])


def test_joiners_do_not_rearm(tiny_task):
    arr, lat = _starts(tiny_task, [0.0, 50.0, 70.0], 16, 20)
    start = 20 + R  # = 81.3: the batch closes there; the three arrivals are all in
    d = np.interp(3, [2, 4], [TABLE[2], TABLE[4]])
    assert arr + lat == pytest.approx([start + d] * 3)
