"""Task 5: v2b tier accounting in end_to_end_check and the three-way TOST outcome."""
import json
import math
import sys
from pathlib import Path

import pytest

from capacitybench.schema import GapModel
from modal_profiling import specs as S
from modal_profiling import validate as V

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_validation_b18 import FAST, _entry  # noqa: E402

TAB = {1: 100.0, 2: 130.0, 4: 200.0, 8: 330.0, 16: 600.0}
# end_to_end_check on the pre-change code (accounting not passed), json.dumps(sort_keys=True): no models, then a gap model
B18A_BEFORE = '[{"block_s": 10.0, "blocking_ms": 30.0, "check": "end_to_end", "decides": false, "excluded": false, "gap_model": null, "handler_model": null, "interval_90": [1.6952049283824502, 1.855798680584459], "log_ratio": 1.799044603850935, "measured_p95_ms": 104.01668445439327, "n_blocks": 6, "n_boot": 50, "n_requests": 1185, "n_sim": 1, "nonblocking_ms": 0.0, "ratio": 6.043870414647226, "se": 0.05492312615952118, "se_unpaired": 0.05907329187070309, "sim_p95_ms": 628.6633618036035, "trace": "reconstructed", "warmup_s": 60.0, "window_s": 60.0}, {"block_s": 10.0, "blocking_ms": 30.0, "check": "end_to_end", "decides": false, "excluded": false, "gap_model": {"cap_ms": 201.0, "df": 8.0, "family": "log_t", "lo_ms": 111.0, "median_ms": 134.0, "scale": 0.072, "straggler_boost": 0.3, "straggler_p": 0.0}, "handler_model": null, "interval_90": [2.4441600480870287, 2.599135412721677], "log_ratio": 2.534691717617649, "measured_p95_ms": 104.01668445439327, "n_blocks": 6, "n_boot": 50, "n_requests": 1185, "n_sim": 5, "nonblocking_ms": 0.0, "ratio": 12.612542024137046, "se": 0.04965476774786455, "se_unpaired": 0.05591421147227632, "sim_p95_ms": 1311.914803892438, "trace": "reconstructed", "warmup_s": 60.0, "window_s": 60.0}]'


def _b18a_inputs():
    e = _entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0)
    return [V.end_to_end_check(e, TAB, 30.0, None, n_sim=5, n_boot=50),
            V.end_to_end_check(e, TAB, 30.0, GapModel(median_ms=134.0), n_sim=5, n_boot=50)]


def test_b18a_default_unchanged():
    assert json.dumps(_b18a_inputs(), sort_keys=True) == B18A_BEFORE
    e = _entry(rate=20.0, gap=30.0, cal=FAST, o1=10.0)
    assert V.end_to_end_check(e, TAB, 30.0, None, n_sim=5, n_boot=50, accounting="b18a") == _b18a_inputs()[0]


def _hand_p95(arr, table, g, nb, B, W, R):
    """One container, FIFO: a batch opens at max(arrival of its oldest, free) and closes full or W + R after opening."""
    lat, i, free, busy = [], 0, 0.0, 0
    while i < len(arr):
        opens = max(arr[i], free)
        busy += free > arr[i]
        full_at = arr[i + B - 1] if i + B - 1 < len(arr) else math.inf
        start = free if (free > arr[i] and full_at <= free) else min(full_at, opens + (W + R) / 1000)
        j = i + 1
        while j < len(arr) and j - i < B and arr[j] <= start:
            j += 1
        end = start + (V.interp(table, j - i) + g) / 1000
        lat += [(end - arr[k]) * 1000 + nb if arr[k] >= 60.0 else None for k in range(i, j)]
        free, i = end, j
    return V.p95([x for x in lat if x is not None]), busy


def test_v2b_accounting_matches_hand_calculation():
    R, g, nb = 20.0, 134.0, 7.0
    h = {1: 50.0, 2: 60.0, 4: 80.0, 8: 120.0, 16: 200.0}  # h': handler time, nothing subtracted
    e = _entry(rate=3.0)
    arr, _, _ = V.run_trace(e)
    assert S.VALIDATION_WAIT_MS > 0
    want, _ = _hand_p95(arr, h, g, nb, S.VALIDATION_BATCH, S.VALIDATION_WAIT_MS, R)
    r = V.end_to_end_check(e, h, 999.0, GapModel(median_ms=g), n_sim=5, n_boot=50, accounting="v2b", rearm_ms=R,
                           nonblocking_ms=nb)
    assert not r["excluded"] and r["n_sim"] == 1
    assert r["sim_p95_ms"] == pytest.approx(want, abs=1e-6)
    assert (r["accounting"], r["max_batch"], r["wait_ms"], r["rearm_ms"], r["nonblocking_ms"]) == (
        "v2b", S.VALIDATION_BATCH, S.VALIDATION_WAIT_MS, R, nb)
    # blocking_ms is not subtracted and the R term matters
    assert V.end_to_end_check(e, h, 0.0, GapModel(median_ms=g), accounting="v2b", rearm_ms=R,
                              nonblocking_ms=nb)["sim_p95_ms"] == r["sim_p95_ms"]
    assert V.end_to_end_check(e, h, 0.0, GapModel(median_ms=g), accounting="v2b", rearm_ms=R + 40.0,
                              nonblocking_ms=nb)["sim_p95_ms"] > r["sim_p95_ms"]


def test_v2b_hand_calculation_with_batches_waiting_on_a_busy_container():
    R, g, nb = 20.0, 134.0, 7.0
    h = {1: 50.0, 2: 60.0, 4: 80.0, 8: 120.0, 16: 200.0}
    e = _entry(rate=12.0)  # service ~ h + g = 190 ms per batch: batches queue behind a busy container
    arr, _, _ = V.run_trace(e)
    want, busy = _hand_p95(arr, h, g, nb, S.VALIDATION_BATCH, S.VALIDATION_WAIT_MS, R)
    assert busy >= 5
    r = V.end_to_end_check(e, h, 0.0, GapModel(median_ms=g), n_sim=5, n_boot=50, accounting="v2b", rearm_ms=R,
                           nonblocking_ms=nb)
    assert r["sim_p95_ms"] == pytest.approx(want, abs=1e-6)


def test_v2b_requires_nonblocking_and_a_known_accounting():
    e = _entry(rate=3.0)
    with pytest.raises(ValueError):
        V.end_to_end_check(e, TAB, 0.0, GapModel(median_ms=134.0), accounting="v2b", rearm_ms=20.0)
    with pytest.raises(ValueError):
        V.end_to_end_check(e, TAB, 0.0, GapModel(median_ms=134.0), accounting="v2b", nonblocking_ms=7.0)
    with pytest.raises(ValueError):
        V.end_to_end_check(e, TAB, 0.0, GapModel(median_ms=134.0), accounting="nope")


def _runs(*xs):
    return [{"log_ratio": x} for x in xs]


def test_outcome3():
    lo, hi = V.EQ_MARGIN_LOG
    assert V.equivalence_over_runs(_runs(0.0, 0.01, -0.01, 0.005))["outcome3"] == "pass"
    assert V.equivalence_over_runs(_runs(0.5, 0.51, 0.49, 0.5))["outcome3"] == "fail"
    assert V.equivalence_over_runs(_runs(-0.5, -0.51, -0.49, -0.5))["outcome3"] == "fail"
    assert V.equivalence_over_runs(_runs(0.0, 0.2, -0.2, 0.1))["outcome3"] == "inconclusive"
    nt = V.equivalence_over_runs(_runs(0.0, 0.01))
    assert nt["outcome3"] == "not_testable" and nt["verdict"] == "not_testable"
    straddle = V.equivalence_over_runs(_runs(0.0, 0.2, -0.2, 0.1))
    assert straddle["verdict"] == "fail" and lo < 0 < hi
