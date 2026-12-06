"""Search-pattern statistic (Task 10). Hand-built sequences."""
import importlib.util
from pathlib import Path

from capacitybench.schema import Config

from conftest import HAND_PASSING_CONFIG

_spec = importlib.util.spec_from_file_location(
    "search_pattern", Path(__file__).resolve().parents[1] / "analysis" / "search_pattern.py")
sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sp)


def _c(**over):
    return Config(**{**HAND_PASSING_CONFIG, **over})


def test_one_knob_share_hand_sequence():
    a = _c()
    b = _c(max_batch_size=4)                  # A -> B: one knob (batch)
    c = _c(max_batch_size=4, wait_ms=0, min_containers=0)   # B -> C: two knobs (wait, min)
    assert sp.n_differing(a, b) == 1
    assert sp.n_differing(b, c) == 2
    s = sp.sample_stats([a, b, c], submitted=c)
    assert s["pairs"] == 2 and s["one_knob_pairs"] == 1
    assert s["calls"] == 3
    assert s["submitted_tested"] is True


def test_submitted_never_tested_and_empty():
    a, b = _c(), _c(wait_ms=0)
    s = sp.sample_stats([a], submitted=b)
    assert s["pairs"] == 0 and s["submitted_tested"] is False
    s0 = sp.sample_stats([], submitted=b)
    assert s0["calls"] == 0 and s0["submitted_tested"] is False
    assert sp.sample_stats([a], submitted=None)["submitted_tested"] is None


def test_aggregate_pools_pairs_not_samples():
    a = _c()
    b = _c(wait_ms=0)
    c = _c(wait_ms=0, min_containers=0, max_batch_size=4)
    s1 = sp.sample_stats([a, b], submitted=b)            # 1 pair, 1 one-knob
    s2 = sp.sample_stats([a, b, c, a], submitted=a)      # 3 pairs, 1 one-knob (a-b), b-c 2, c-a 3
    row = sp.aggregate("m", [s1, s2])
    assert row["pairs"] == 4 and row["one_knob_pairs"] == 2
    assert row["one_knob_share"] == 0.5
    assert row["mean_calls"] == 3.0
    assert row["share_submitted_tested"] == 1.0
    assert row["share_submitted_untested"] == 0.0
