"""Layer-1 envelope and layer-5 plausibility checks (capacitybench/realism.py)."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest

from capacitybench import realism as rl
from capacitybench.schema import ConfigSpace, Targets, TaskSpec, TrafficSpec, derive_seed

ROOT = Path(__file__).resolve().parent.parent


def test_window_stats_poisson_is_near_one():
    rng = np.random.default_rng(1)
    x = np.sort(rng.uniform(0, 600, size=12000))  # 20 req/s Poisson
    s = rl.window_stats(x, 600)
    assert abs(s["rate"] - 20) < 1e-9 and 0.95 < s["iat_cv"] < 1.05
    assert all(0.8 < s[k] < 1.25 for k in ("idc_1", "idc_10")) and s["n_ge12"] == 0 and abs(s["lag1"]) < 0.1


def test_window_stats_counts_gaps_and_idle_time():
    x = np.concatenate([np.arange(0, 10, 0.1), np.arange(30, 40, 0.1)])  # one internal gap of 20.1 s
    s = rl.window_stats(x, 60)
    assert s["n_ge12"] == 1 and math.isclose(s["idle_ge12_frac"], (30 - 9.9) / 60, rel_tol=1e-9)
    assert s["share_ge12"] == pytest.approx(1 / 199) and s["share_ge30"] == 0


def test_rate_class_boundaries():
    assert [rl.rate_class(r) for r in (0.99, 1.0, 9.99, 10.0, 99.9, 100.0)] == [
        "<1", "1-10", "1-10", "10-100", "10-100", ">100"]


def test_reference_is_derived_numbers_from_the_committed_notes():
    ref = rl.load_reference()
    notes = ROOT / ref["source"]
    assert hashlib.sha256(notes.read_bytes()).hexdigest() == ref["source_sha256"]
    assert ref["window_s"] == 600 and set(ref["classes"]) == set(rl.CLASSES)
    for c in ("<1", "1-10", "10-100"):
        assert set(ref["classes"][c]["stats"]) == set(rl.STATS)
    assert ref["classes"][">100"]["real_windows"] == 0
    assert ref["classes"]["10-100"]["stats"]["idc_10"] == {"p50": 4.53, "p5": 1.67, "p95": 8.64}
    assert ref["classes"]["10-100"]["stats"]["n_ge12"]["p95"] == 0.0


def _row(cls, scenario="steady", **kw):
    r = {k: 1.0 for k in rl.STATS}
    r.update(cls=cls, scenario=scenario, rate={"<1": 0.5, "1-10": 5, "10-100": 50, ">100": 200}[cls], n_ge12=0)
    r.update(kw)
    return r


def test_envelope_inside_outside_and_not_represented():
    ref = rl.load_reference()
    rows = [_row("10-100", idc_10=5.0) for _ in range(8)] + [_row("10-100", idc_10=50.0) for _ in range(2)]
    rows += [_row(">100")]
    env = rl.envelope(rows, ref)
    assert env["10-100"]["steady"]["idc_10"] == {"inside": 0.8, "n": 10, "verdict": "inside"}
    assert env["10-100"]["all"]["idc_10"]["inside"] == 0.8
    assert env["10-100"]["steady"]["iat_cv"]["verdict"] == "outside"  # CV 1.0 < real p5 1.11
    assert env[">100"]["steady"]["idc_10"]["verdict"] == "not represented"


def test_plausibility_labels():
    assert rl.plausibility(_row("10-100", n_ge12=0)) == "realistic"
    assert rl.plausibility(_row("10-100", n_ge12=2)) == "stress"
    assert rl.plausibility(_row("1-10", n_ge12=5)) == "realistic"
    assert rl.plausibility(_row(">100")) == "extrapolated"
    assert rl.plausibility(_row("10-100", scenario="diurnal", peak60=1.5)) == "time-compressed"


def _task(tid, traffic, dev_seed=None):
    return TaskSpec(task_id=tid, scenario="steady", profile="embed-small", gpus={}, traffic=traffic,
                    targets=Targets(p95_ms=100, idle_budget_usd=1), space=ConfigSpace(gpus=[]),
                    dev_seed=derive_seed(tid, "dev", 0) if dev_seed is None else dev_seed,
                    oracle_seeds=[1], validation_seeds=[2], heldout_seeds=[3], trace_sha256={})


def test_dev_window_reads_only_the_dev_seed():
    t = _task("devr0-steady-embed-small-t1.0-k0-a0", TrafficSpec(kind="steady", horizon_s=600, base_rps=20.0))
    r = rl.dev_window(t)
    assert r["cls"] == "10-100" and r["task_id"] == t.task_id
    with pytest.raises(ValueError):
        rl.dev_window(t.model_copy(update={"dev_seed": t.dev_seed + 1}))
