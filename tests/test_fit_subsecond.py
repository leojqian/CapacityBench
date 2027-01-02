"""Pre-registered sub-second fit, oracle agreement and default-mode rule (analysis/fit_subsecond.py). Synthetic inputs only."""
import math

import pytest

from analysis import fit_subsecond as fs
from capacitybench.schema import SubsecondSpec, TrafficSpec, derive_seed
from capacitybench.traffic import arrivals


def _row(**kw):
    base = {s: 1.0 for s in fs.STATS}
    base.update(kw)
    return base


def test_objective_zero_on_identical():
    rows = [_row(cv=1.2, gap_lag1=-0.1, count_lag1=0.3, share_sub_ms=0.05)]
    assert fs.objective(rows, rows) == 0.0


def test_objective_symmetric_log():
    a, b = [_row()], [_row(cv=2.0)]
    assert fs.objective(b, a) == pytest.approx(math.log(2))
    assert fs.objective(a, b) == pytest.approx(math.log(2))


def test_objective_uses_medians():
    sim = [_row(cv=1.0), _row(cv=2.0), _row(cv=100.0)]
    real = [_row(cv=2.0)]
    assert fs.objective(sim, real) == 0.0


def _sim_rows(spec_kw, rate, tag, n=5):
    rows = []
    for i in range(n):
        spec = TrafficSpec(kind="steady", horizon_s=600, base_rps=rate, subsecond=SubsecondSpec(**spec_kw))
        t = arrivals(spec, derive_seed(tag, "realism", i), warmup_s=0)
        row = fs.window_stats_subsecond(t, 600)
        row["rate"] = float(rate)
        rows.append(row)
    return rows


def test_fit_picks_generating_params():
    truth = dict(mode="tick", tick_mean_ms=25.0, tick_cv=1.0, ou_s=0.30, ou_tau_s=20.0)
    other = dict(mode="tick", tick_mean_ms=15.0, tick_cv=1.0, ou_s=0.30, ou_tau_s=20.0)
    real = _sim_rows(truth, 20, "truth-other-seeds")
    got = fs.fit(real, "tick", grid=[truth, other], rates=(20,))
    assert got["10-25"]["params"]["tick_mean_ms"] == 25.0


def test_oracle_agreement_identity(tiny_task):
    fn = lambda task, seed: arrivals(task.traffic, seed)
    got = fs.oracle_agreement([tiny_task], fn, fn, n_seeds=2)
    assert got["same_oracle_frac"] == 1.0
    assert got["passfail_agreement"] == 1.0
    assert got["median_abs_log_cost_ratio"] == 0.0


@pytest.mark.parametrize("c1,c2,c3,want", [
    (True, True, True, "tick"),
    (False, True, True, "poisson"),
    (True, False, True, "poisson"),
    (True, None, True, "poisson"),
    (True, True, False, "poisson"),
    (False, False, False, "poisson"),
])
def test_default_rule(c1, c2, c3, want):
    assert fs.decide_default(c1, c2, c3) == want


def test_jaccard_and_kappa_known_value():
    a, b = [1, 1, 0, 0], [1, 0, 0, 0]
    assert fs.jaccard(a, b) == pytest.approx(0.5)
    assert fs.cohen_kappa(a, b) == pytest.approx(0.5)  # po 0.75, pe 0.5
    assert fs.jaccard([0, 0], [0, 0]) == 1.0
    assert fs.cohen_kappa([1, 1], [1, 1]) is None


def test_compare_profiles_conventions_and_full_grid():
    cfg = {"gpu": "HAND"}
    pa = [dict(task_id="x", config=None, cost=None, passfail=[False], passfail_full=[True, False, False]),
          dict(task_id="y", config=cfg, cost=1.0, passfail=[False], passfail_full=[True, True, False])]
    pb = [dict(task_id="x", config=None, cost=None, passfail=[False], passfail_full=[True, False, False]),
          dict(task_id="y", config=cfg, cost=1.0, passfail=[False], passfail_full=[True, False, False])]
    c = fs.compare_profiles(pa, pb)
    assert c["same_oracle_frac"] == 0.5  # R6: joint no-oracle is a disagreement
    assert c["same_oracle_frac_joint_none_agrees"] == 1.0
    assert c["per_task"][1]["jaccard_pass_sets"] == pytest.approx(0.5)
    assert c["exploratory_full_grid"]["mean_jaccard_pass_sets"] == pytest.approx(0.75)


def test_cross_evaluate_tiny(tiny_task):
    fn = lambda task, seed: arrivals(task.traffic, seed)
    cfg = dict(gpu="HAND", max_batch_size=16, wait_ms=20, min_containers=1, buffer_containers=0,
               max_containers=8, scaledown_window_s=60)
    x = fs.cross_evaluate(tiny_task, fn, cfg, n_seeds=5)
    assert x["passed"] and x["passes"] == 5 and x["fail_counts"] == {"p95": 0, "served": 0, "idle": 0}
    prof = fs.profile_source(tiny_task, fn, n_seeds=5)
    assert prof["cost"] is not None and len(prof["passfail_full"]) == 96
    assert fs.cross_evaluate(tiny_task, fn, prof["config"], n_seeds=5)["cost"] == pytest.approx(prof["cost"])
