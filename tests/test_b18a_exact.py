"""B1.8a addendum 3: exact attribution. Each request row names the batch that served it; the analysis reads that
instead of a FIFO assignment, aligns the clocks on the send-side envelope, and keeps reordering and duplicates."""
import json

import numpy as np
import pytest

from modal_profiling import runner
from modal_profiling import specs as S
from modal_profiling import validate as V

CAL = {"1": 20.0, "2": 25.0, "4": 35.0, "8": 55.0, "16": 95.0}


def _exact_run(rate=20.0, dur=660.0, seed=3, skew_ppm=20.0, d_in=(4.0, 8.0), d_out=(3.0, 9.0), reorder_p=0.05,
               dup_p=0.0, gap_ms=30.0, step=None, wait_ms=10.0):
    """A batched server on the client's clock that dispatches mostly, not strictly, in arrival order: a request is
    queued at its arrival (send + d_in ms), with probability reorder_p held back by U(0, 30) ms. Batches of at most
    S.VALIDATION_BATCH start at max(server free, the 16th queued key, the first key + wait_ms), take 20 + 2 b ms and
    block gap_ms after. With probability dup_p a served request runs again (re-queued 0-50 ms after its batch ends)
    and the client keeps the first reply. Replies reach the client d_out ms after the batch ends. Container clock:
    500 s ahead, skew_ppm fast, rounded to 0.1 ms; `step` (t, ms) adds a clock step after client time t.
    Returns (record, truth) with truth["busy"] the true back-to-back flag of each consecutive pair."""
    rng = np.random.default_rng(seed)
    a = np.cumsum(rng.exponential(1 / rate, int(rate * dur * 1.3) + 50))
    send = a[a < dur]
    n = len(send)
    arrive = send + rng.uniform(*d_in, n) / 1000
    key = arrive + np.where(rng.random(n) < reorder_p, rng.uniform(0, 0.030, n), 0.0)
    queue = sorted((float(k), float(t), i) for i, (k, t) in enumerate(zip(key, arrive)))
    free, batches, reply, first_arrival = 0.0, [], {}, []
    import bisect
    while queue:
        mb = S.VALIDATION_BATCH
        t_full = queue[mb - 1][0] if len(queue) >= mb else float("inf")
        start = max(free, min(t_full, queue[0][0] + wait_ms / 1000))
        j = max(1, min(bisect.bisect_right([q[0] for q in queue[:mb]], start), mb))
        members, queue = queue[:j], queue[j:]
        end = start + (20 + 2 * j) / 1000
        bid = len(batches)
        batches.append((start, end, j, bid))
        first_arrival.append(min(m[1] for m in members))
        for k, _, i in members:
            if i not in reply:
                reply[i] = (bid, end)
                if rng.random() < dup_p:
                    t = end + rng.uniform(0, 0.050)
                    bisect.insort(queue, (t, t, i))
        free = end + gap_ms / 1000

    def clock(t):
        c = 500 + t * (1 + skew_ppm * 1e-6)
        return c + (step[1] / 1000 if step and t > step[0] else 0.0)

    recv = np.array([reply[i][1] for i in range(n)]) + rng.uniform(*d_out, n) / 1000
    lat = (recv - send) * 1000
    t_sched = send - rng.uniform(0, 0.0005, n)  # the client sends up to 0.5 ms late
    rows = sorted([[round(float(t_sched[i]), 6), round(float(lat[i]), 3), reply[i][0], round(float(send[i]), 6),
                    1_000_000 + i] for i in range(n)])
    rec = {"load": 0.8, "rate_rps": rate, "n": n, "seed": seed, "duration_s": dur, "ok": True,
           "measured_p95_ms": V.p95(lat), "protocol": S.B18A_PROTOCOL, "pit_seed_base": "validate:r2:T4:0.8:0",
           "attribution": "exact", "container_ids": ["ta-1"], "reply_mismatch": 0,
           "batches": [[round(clock(s), 4), round(clock(e), 4), k, b] for s, e, k, b in batches],
           "requests": rows, "host": {"cal_ms": CAL}, "overheads": {"o1_driver_ms": 10.0}}
    ends = np.array([b[1] for b in batches])
    truth = {"busy": np.array(first_arrival[1:]) < ends[:-1], "duplicates": sum(b[2] for b in batches) - n}
    return rec, truth


def test_an_exact_record_with_duplicates_and_reordering_is_analysed():
    rec, truth = _exact_run(dup_p=0.002)
    assert truth["duplicates"] > 0 and sum(b[2] for b in rec["batches"]) != rec["n"]  # the FIFO size check would raise
    line = V.clock_line(rec)
    assert line["exact"] and not line["excluded"] and line["duplicates"] == truth["duplicates"]
    assert line["reorder_share"] > 0.001  # the dispatcher reordered: kept, reported
    e = V.apply_b18(json.loads(json.dumps(rec)), other=rec)
    assert "b18_error" not in e and not e["paired"]["excluded"] and e["paired"]["fifo_slack_ms"] is None
    assert json.loads(json.dumps(e["paired"])) == e["paired"]  # the stored line summary is plain JSON
    assert "error" not in e["mechanism"]
    gaps = V.busy_gaps_ms(V.run_trace(rec)[0], rec["batches"], line)
    assert len(gaps) > 1000 and np.median(gaps) == pytest.approx(30.0 * (1 + 20e-6), abs=0.2)
    assert V.new_uswest_gaps({"gpus": {"T4": {"validation": [{**rec, "pinned_region": "us-west",
                                                               "where": {"fixed": {"container_ids": ["ta-1"]}}}]}}})


def test_the_send_side_envelope_classifies_busy_pairs_as_the_truth_does():
    rec, truth = _exact_run(skew_ppm=40.0, d_in=(4.0, 6.0), d_out=(2.0, 40.0))  # asymmetric return delays
    line = V.clock_line(rec)
    assert abs(line["delta_ppm"] - 40.0) < 5.0
    busy = V._busy(V.run_trace(rec)[0], rec["batches"], line)[2]
    assert truth["busy"].sum() > 1000 and np.mean(busy != truth["busy"]) < 0.01
    # the midpoint of the two-sided band would sit ~10 ms early: far more idle pairs counted as back-to-back
    mid = {**line, "theta0_ms": line["theta0_ms"] - 10.0}
    assert np.mean(V._busy(V.run_trace(rec)[0], rec["batches"], mid)[2] != truth["busy"]) > 2 * np.mean(busy != truth["busy"])


def test_a_clock_step_is_excluded_and_a_clean_run_is_not():
    clean, _ = _exact_run(dur=200.0)
    c = V.clock_line(clean)
    assert not c["excluded"] and c["n_violating"] == 0
    stepped, _ = _exact_run(dur=200.0, step=(100.0, -40.0))  # the container clock steps 40 ms back mid-run
    s = V.clock_line(stepped)
    assert s["excluded"] and s["reason"] == "clock" and s["n_violating"] > 0
    r = V.paired_log_ratio(stepped, n_sim=2, n_boot=10)
    assert r["excluded"] and r["reason"] == "clock" and "clock" in S.B18A_REASONS


@pytest.mark.parametrize("bad,match", [
    (lambda r: r.update(reply_mismatch=1), "replies carry"),
    (lambda r: r["requests"][5].__setitem__(2, 10 ** 6), "name no stored batch"),
    (lambda r: r["batches"][3].__setitem__(2, 0), "cited"),
    (lambda r: r["batches"].__setitem__(4, [r["batches"][4][0], r["batches"][4][1], r["batches"][4][2], 2]),
     "increase"),
])
def test_attribution_failures_raise(bad, match):
    rec, _ = _exact_run(dur=120.0)
    bad(rec)
    with pytest.raises(ValueError, match=match):
        V.clock_line(rec)


def test_an_unseen_batch_is_counted_and_never_back_to_back():
    rec, _ = _exact_run(dur=120.0)
    k = len(rec["batches"]) // 2
    hidden = rec["batches"].pop(k)
    rec["requests"] = [r for r in rec["requests"] if r[2] != hidden[3]]
    rec["n"] = len(rec["requests"])
    line = V.clock_line(rec)
    assert line["unseen_batches"] == 1
    busy = V._busy(V.run_trace(rec)[0], rec["batches"], line)[2]
    assert not busy[k - 1]  # the pair across the hidden batch


def test_runner_reconciles_exact_records_by_rows_and_containers_only(tmp_path):
    good, _ = _exact_run(dur=120.0, dup_p=0.01)
    dup_ok = {**good, "container_index": 0, "load": 0.5, "where": {"fixed": {"container_ids": ["ta-1"]}},
              "host": {**good["host"], "fp_before": {"name": "Tesla T4"}}}
    dup_ok2 = {**dup_ok, "load": 0.8}
    lost_row = {**dup_ok, "container_index": 1, "requests": dup_ok["requests"][:-1]}
    lost_row2 = {**lost_row, "load": 0.8, "requests": dup_ok["requests"]}
    two = {**dup_ok, "container_index": 2, "container_ids": ["ta-1", "ta-2"]}
    two2 = {**two, "load": 0.8, "container_ids": ["ta-1"]}
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"gpus": {"T4": {"validation": [dup_ok, dup_ok2, lost_row, lost_row2, two, two2]}}}))
    runner.analyse_b18a(p)
    v = json.loads(p.read_text())["gpus"]["T4"]["validation"]
    assert [e.get("reason") for e in v] == [None, None, "count_mismatch", "count_mismatch", "container_change",
                                            "container_change"]
    assert "paired" in v[0] and "paired" in v[1] and "container_change" in S.B18A_REASONS


def test_the_runner_refuses_a_pending_record_without_exact_attribution(tmp_path):
    rec, _ = _exact_run(dur=120.0)
    old = {k: v for k, v in rec.items() if k != "attribution"}
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"gpus": {"T4": {"validation": [{**old, "container_index": 0}]}}}))
    with pytest.raises(RuntimeError, match="exact"):
        runner.analyse_b18a(p, require_exact=True)


def test_restart_seeds_carry_the_round_tag():
    from capacitybench.schema import derive_seed

    arrival, base = V.b18a_seeds("L4", 0.5, 2)
    assert arrival == derive_seed("validate:r2:L4:0.5", "run", 2) and base == "validate:r2:L4:0.5:2"


def test_the_spend_floor_counts_the_pilot_file(tmp_path):
    stub = {"protocol": S.B18A_PROTOCOL, "container_index": 0, "where": {}, "load": 0.5}
    (tmp_path / "b18a_pilot.json").write_text(json.dumps({"gpus": {"T4": {"validation": [stub]}}}))
    m = tmp_path / "m.json"
    m.write_text(json.dumps({"gpus": {"L4": {"validation": [stub]}}}))
    from modal_profiling import plan as P

    assert runner.b18a_stored_usd(m) == pytest.approx(P.b18a_item("T4", 0).cost_usd() + P.b18a_item("L4", 0).cost_usd())


def test_the_driver_records_exact_attribution():
    """The validation body stores the five-column rows, the batch ids with their predecessors, the phase's serving
    containers and the reply check, on one client clock; Fixed numbers its batches and returns the previous one."""
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "modal_profiling" / "profile_modal.py").read_text()
    body = src[src.index("def _validation_body"):src.index("def _plan()")]
    for k in ('"attribution": "exact"', '"container_ids"', '"reply_mismatch"', "rid0 + i", 'r["batch_id"], round(t1 - t0, 6)',
              "V.batches_from_replies(load_rs)", "t0 = time.perf_counter()", "ex.map(fire, enumerate(arr))"):
        assert k in body, k
    assert "time.time() - t0" not in body[body.index("def fire"):body.index("ex.map(fire")]
    fixed = src[src.index("class Fixed:"):src.index("def o2_o3_driver")]
    assert "self.seq, self.prev = self.seq + 1, [t0, t1, len(xs)]" in fixed and '"prev": prev' in fixed
    assert "perf_counter_ns" not in fixed


def _reply(c, bid, prev, n=4):
    return {"container_id": c, "batch_id": bid, "start": bid + 0.1, "end": bid + 0.2, "n": n,
            "prev": None if prev is None else [bid - 0.9, bid - 0.8, n]}


def test_batch_assembly_recovers_uncited_batches_and_keeps_containers_apart():
    """Batch 3 is cited by nobody but recovered from 4's `prev`; 6 and 7 are uncited in a row, so 7 is recovered and
    6 stays unseen; 1 (before the phase's first cited batch, e.g. a probe's) is dropped; container B's ids repeat
    A's and are kept apart."""
    a = [_reply("A", b, True) for b in (2, 4, 5, 8)]
    assert [b[3] for b in V.batches_from_replies(a)] == [2, 3, 4, 5, 7, 8]
    assert V.batches_from_replies(a)[4] == [7.1, 7.2, 4, 7]  # from batch 8's `prev`
    both = V.batches_from_replies(a + [_reply("B", 2, True), _reply("B", 3, True)])
    assert sorted(b[3] for b in both) == [2, 2, 3, 3, 4, 5, 7, 8]  # B's 2 and 3 kept beside A's; B's 1 dropped


def test_a_run_served_by_two_containers_is_excluded(tmp_path):
    rec, _ = _exact_run(dur=120.0)
    e = {**rec, "container_index": 0, "load": 0.5, "where": {"fixed": {"container_ids": ["ta-1", "ta-2"]}},
         "host": {**rec["host"], "fp_before": {"name": "Tesla T4"}}}
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"gpus": {"T4": {"validation": [e, {**e, "load": 0.8}]}}}))
    runner.analyse_b18a(p)
    v = json.loads(p.read_text())["gpus"]["T4"]["validation"]
    assert [x.get("reason") for x in v] == ["container_change", "container_change"] and "paired" not in v[0]


def test_the_guard_refuses_an_analysed_record_without_exact_attribution(tmp_path):
    rec, _ = _exact_run(dur=120.0)
    old = {k: v for k, v in rec.items() if k != "attribution"}
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"gpus": {"T4": {"validation": [{**old, "container_index": 0, "paired": {"r": 1.0}}]}}}))
    with pytest.raises(RuntimeError, match="exact"):
        runner.analyse_b18a(p, require_exact=True)
    stub = {"protocol": S.B18A_PROTOCOL, "container_index": 1, "excluded": True, "reason": "wrong_gpu"}
    p.write_text(json.dumps({"gpus": {"T4": {"validation": [stub]}}}))
    runner.analyse_b18a(p, require_exact=True)  # exclusion stubs carry no batches and pass


def test_new_uswest_gaps_skips_excluded_phases():
    rec, _ = _exact_run(dur=120.0)
    e = {**rec, "pinned_region": "us-west", "where": {"fixed": {"container_ids": ["ta-new"]}}}
    assert any(k.startswith("validation T4") for k in V.new_uswest_gaps({"gpus": {"T4": {"validation": [e]}}}))
    two = dict(e, excluded=True, reason="container_change",
               batches=e["batches"] + [[b[0] + 1000, b[1] + 1000, b[2], b[3]] for b in e["batches"][:3]])
    clk = dict(e, paired={"excluded": True, "reason": "clock"})
    assert V.new_uswest_gaps({"gpus": {"T4": {"validation": [two, clk]}}}) == {}
