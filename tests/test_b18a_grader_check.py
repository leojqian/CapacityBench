"""The report-only grader check: validate.simulate(rearm=True) batches exactly as the grader (capacitybench/sim.py) on
one always-warm container, and rearm=False (the registered B1.8a simulator) does not."""
import numpy as np
import pytest

from capacitybench import sim
from capacitybench.schema import Config, GpuOption
from modal_profiling import validate as V

TABLE = {1: 40.0, 2: 44.0, 4: 52.0, 8: 70.0, 16: 105.0}


def _grader_lat(task, arrivals_s, wait_ms, rearm_ms=None):
    gpu = GpuOption(name="HAND", price_per_s=0.0002, cold_start_ms=8000, max_batch=16, latency_ms=TABLE)
    t = task.model_copy(update={"gpus": {"HAND": gpu}, "rearm_ms": rearm_ms})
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


@pytest.mark.parametrize("rearm_ms", [None, 61.3])
def test_three_way_equivalence_with_rearm_ms(tiny_task, rearm_ms):
    cap = V.capacity_rps(TABLE, 16)
    for load in (0.5, 0.8, 0.95):
        arr = V.poisson_arrivals(load * cap, 120.0, seed=7)
        for wait in (0, 10, 20):
            g = _grader_lat(tiny_task, arr, wait, rearm_ms)
            one = np.asarray(V.simulate(arr, TABLE, 16, wait, rearm=True, rearm_ms=rearm_ms))
            many = V.simulate_many([arr], TABLE, 16, wait, rearm=True, rearm_ms=rearm_ms)[0]
            assert np.allclose(one, g, rtol=0, atol=1e-6), (load, wait, rearm_ms)
            assert np.allclose(many, one, rtol=0, atol=1e-6), (load, wait, rearm_ms)


def test_simulate_many_default_unchanged():
    cap = V.capacity_rps(TABLE, 16)
    for load in (0.5, 0.95):
        arr = V.poisson_arrivals(load * cap, 120.0, seed=3)
        for wait in (0, 10, 20):
            assert np.array_equal(V.simulate_many([arr], TABLE, 16, wait)[0], np.asarray(V.simulate(arr, TABLE, 16, wait)))


def test_rearm_ms_without_rearm_is_an_error():
    arr = V.poisson_arrivals(5.0, 5.0, seed=1)
    with pytest.raises(ValueError):
        V.simulate(arr, TABLE, 16, 10, rearm_ms=61.3)
    with pytest.raises(ValueError):
        V.simulate_many([arr], TABLE, 16, 10, rearm_ms=61.3)


def _round(wait, gap2_ms, rep=0, sizes=(1, 8)):
    """A lone first batch [0, 1] s, then the queued batch starting gap2_ms after it ends (same container)."""
    b1 = {"n": sizes[0], "batch_id": 1, "start": 0.0, "end": 1.0, "container_id": f"c{wait}"}
    s2 = 1.0 + gap2_ms / 1000
    b2 = {"n": sizes[1], "batch_id": 2, "start": s2, "end": s2 + 1.0, "container_id": f"c{wait}"}
    return {"rep": rep, "wait_ms": wait, "replies": [b1] * sizes[0] + [b2] * sizes[1]}


def test_rearm_probe_summary_reads_the_queued_batch_gap_and_checks_the_premise():
    no = [_round(w, g, k) for k in range(10) for w, g in ((10, 130.0 + k), (100, 132.0 + k))]
    s = V.rearm_probe_summary(no, min_rounds=10)
    assert s["n_counted"] == {"10": 10, "100": 10} and s["rearm"] is False and abs(s["diff_100_minus_10_ms"]) < 3
    yes = [_round(w, g, k) for k in range(10) for w, g in ((10, 138.0), (100, 228.0))]
    assert V.rearm_probe_summary(yes, min_rounds=10)["rearm"] is True
    bad = [_round(w, g, k, sizes=(2, 7)) for k in range(10) for w, g in ((10, 130.0), (100, 300.0))]  # premise fails
    s = V.rearm_probe_summary(bad, min_rounds=10)
    assert s["n_counted"] == {"10": 0, "100": 0} and s["rearm"] is None


def _round3(b, w, cid, kind, gap_ms, rep=0, late=False):
    """Design 3: a lone lead batch [0, 1] s, the queued batch gap_ms after it; queued calls accepted at 0.4 s (or late)."""
    q = b if kind == "full" else b // 2
    b1 = {"n": 1, "batch_id": 1, "start": 0.0, "end": 1.0, "wstart": 100.0, "wend": 101.0, "container_id": cid}
    s2 = 1.0 + gap_ms / 1000
    b2 = {"n": q, "batch_id": 2, "start": s2, "end": s2 + 1.0, "wstart": 100 + s2, "wend": 101 + s2, "container_id": cid}
    acc = 100.95 if late else 100.4
    return {"rep": rep, "batch": b, "wait_ms": w, "index": 0, "kind": kind, "queued": q, "accepted": [acc] * q,
            "replies": [b1] + [b2] * q}


def test_rearm3_summary_takes_delta_within_container_and_checks_acceptance():
    rounds = []
    for w in (0, 10, 20, 50, 100):
        for j, g in enumerate((90.0, 100.0, 110.0)):  # each container has its own gap; Delta = 40 + 0.5 W on all
            cid = f"c{w}-{j}"
            for k in range(6):
                rounds.append(_round3(16, w, cid, "full", g + k * 0.1, k))
                rounds.append(_round3(16, w, cid, "partial", g + 40 + 0.5 * w + k * 0.1, k))
            rounds.append(_round3(16, w, cid, "partial", g + 500, 9, late=True))  # accepted too late: not counted
    rounds += [_round3(1, 20, "s1", "full", 80.0, k) for k in range(6)]
    s = V.rearm3_summary(rounds)
    assert {k: v["median"] for k, v in s["delta_by_wait"].items()} == pytest.approx(
        {"0": 40.0, "10": 45.0, "20": 50.0, "50": 65.0, "100": 90.0})
    assert s["fit"]["d0_ms"] == pytest.approx(40.0) and s["fit"]["slope"] == pytest.approx(0.5)
    assert s["transport_ok"] is True and s["grader_delta_ms"]["10"] == pytest.approx(45.0)
    assert s["full_gap_by_batch"]["1"] == {"median": pytest.approx(80.0), "n": 1}
    assert s["full_gap_by_batch"]["16"] == {"median": pytest.approx(100.25), "n": 3}  # size 16 at wait 20 only
    assert s["n_rounds"]["16/0"] == 39 and s["n_counted"]["16/0"] == 36  # the late round is dropped
    few = [r for r in rounds if not (r["wait_ms"] == 50 and r["replies"][0]["container_id"] != "c50-0")]
    assert V.rearm3_summary(few)["grader_delta_ms"] is None  # wait 50 has one container: no grader values


def test_rearm3_summary_shifts_by_the_in_run_wait_10_value_when_transport_fails():
    rounds = [r for w in (0, 10, 20, 50, 100) for j in range(3) for k in range(6)
              for r in (_round3(16, w, f"c{w}-{j}", "full", 100.0, k),
                        _round3(16, w, f"c{w}-{j}", "partial", 100.0 + 20 + w, k))]
    rounds.append({"error": "boom", "batch": 16, "wait_ms": 0, "index": 9})
    s = V.rearm3_summary(rounds)
    assert s["transport_ok"] is False and len(s["errors"]) == 1  # probe wait-10 Delta 30, outside [42, 71]
    assert s["grader_delta_ms"] == pytest.approx({"0": 52.2, "10": 62.2, "20": 72.2, "50": 102.2, "100": 152.2})


def test_rearm4_summary_reads_send_times_and_refuses_an_unrepresentative_full_gap():
    def mk(g_full):
        out = []
        for w in (0, 10, 20, 50, 100):
            for j in range(3):
                for k in range(6):
                    for kind, g in (("full", g_full), ("partial", g_full + 40 + 0.5 * w)):
                        r = _round3(16, w, f"c{w}-{j}", kind, g, k)
                        r["sent"] = r.pop("accepted")
                        out.append(r)
        return out
    ok = V.rearm3_summary(mk(100.0), t_field="sent", full_transport=(80.0, 130.0))
    assert ok["full_transport_ok"] is True and ok["grader_delta_ms"]["10"] == pytest.approx(45.0)
    slow = V.rearm3_summary(mk(500.0), t_field="sent", full_transport=(80.0, 130.0))
    assert slow["full_transport_ok"] is False and slow["grader_delta_ms"] is None  # design 3's failure, now caught
