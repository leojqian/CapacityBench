"""v2 analysis (analysis/v2_report.py)."""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
_spec = importlib.util.spec_from_file_location("v2_report", ROOT / "analysis" / "v2_report.py")
v2 = importlib.util.module_from_spec(_spec)
sys.modules["v2_report"] = v2
_spec.loader.exec_module(v2)


def test_headroom_gain():
    assert v2.headroom_gain(0.5, 0.75) == 0.5
    assert v2.headroom_gain(0.9, 0.88) == pytest.approx(-0.2)
    assert math.isnan(v2.headroom_gain(1.0, 1.0))


def test_ranking_stability_perfect_separation_is_one():
    ts = {"A": {str(i): 1.0 for i in range(20)}, "B": {str(i): 0.0 for i in range(20)}}
    assert v2.ranking_stability(ts, [2, 10, 20]) == {2: 1.0, 10: 1.0, 20: 1.0}


def test_ranking_stability_full_set_is_one_and_noisy_small_k_below_one():
    rng = np.random.default_rng(0)
    ts = {m: {str(i): float(rng.uniform()) + 0.02 * j for i in range(40)} for j, m in enumerate("ABC")}
    out = v2.ranking_stability(ts, [4, 40], n_draws=200)
    assert out[40] == 1.0 and out[4] < 1.0


def test_baseline_summary_averages_reps_within_task():
    rows = [dict(task_id="t1", baseline="random", score=s) for s in (0.0, 1.0)] + [dict(task_id="t2", baseline="random", score=1.0)]
    (r,) = v2.baseline_summary(rows)
    assert r["baseline"] == "random" and r["mean_score"] == pytest.approx(0.75)


def test_dev_percentile_in_unit_range(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    c = t.oracle.config
    p = v2.dev_percentile(t, c)
    assert 0.0 <= p <= 1.0 and (p * 5) == pytest.approx(round(p * 5))
