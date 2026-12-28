"""The report-only grader check: validate.simulate(rearm=True) batches exactly as the grader (capacitybench/sim.py) on
one always-warm container, and rearm=False (the registered B1.8a simulator) does not."""
import numpy as np

from capacitybench import sim
from capacitybench.schema import Config, GpuOption
from modal_profiling import validate as V

TABLE = {1: 40.0, 2: 44.0, 4: 52.0, 8: 70.0, 16: 105.0}


def _grader_lat(task, arrivals_s, wait_ms):
    gpu = GpuOption(name="HAND", price_per_s=0.0002, cold_start_ms=8000, max_batch=16, latency_ms=TABLE)
    t = task.model_copy(update={"gpus": {"HAND": gpu}})
    cfg = Config(gpu="HAND", max_batch_size=16, wait_ms=wait_ms, min_containers=1, buffer_containers=0,
                 max_containers=1, scaledown_window_s=60)
    run = sim._simulate_run(t, cfg, np.asarray(arrivals_s) * 1000, warmup_s=0)
    return run.latencies


def test_rearm_matches_the_grader_on_one_container(tiny_task):
    cap = V.capacity_rps(TABLE, 16)
    for load, wait in ((0.5, 10), (0.8, 10), (0.8, 100), (0.95, 10)):
        arr = V.poisson_arrivals(load * cap, 120.0, seed=7)
        g = _grader_lat(tiny_task, arr, wait)
        new = np.asarray(V.simulate(arr, TABLE, 16, wait, rearm=True))
        old = np.asarray(V.simulate(arr, TABLE, 16, wait))
        assert np.allclose(new, g, rtol=0, atol=1e-6), (load, wait)
        assert not np.allclose(old, g, rtol=0, atol=1e-6), (load, wait)  # the two rules differ on this trace


def _round(wait, gap2_ms, rep=0):
    """36 replies: a full batch [0, 0.15] s, then 4 in a batch starting gap2_ms after it ends."""
    b1 = {"n": 32, "batch_id": 1, "start": 0.0, "end": 0.15, "container_id": f"c{wait}"}
    s2 = 0.15 + gap2_ms / 1000
    b2 = {"n": 4, "batch_id": 2, "start": s2, "end": s2 + 0.15, "container_id": f"c{wait}"}
    return {"rep": rep, "wait_ms": wait, "replies": [b1] * 32 + [b2] * 4}


def test_rearm_probe_summary_reads_the_partial_batch_gap():
    no = [_round(10, 2.0), _round(100, 3.0), _round(10, 2.5, 1), _round(100, 2.0, 1)]
    s = V.rearm_probe_summary(no)
    assert s["n_pairs"] == {"10": 2, "100": 2} and s["rearm"] is False and abs(s["diff_100_minus_10_ms"]) < 1
    yes = [_round(10, 12.0), _round(100, 102.0)]
    assert V.rearm_probe_summary(yes)["rearm"] is True
    assert V.rearm_probe_summary([_round(10, 2.0)])["rearm"] is None
