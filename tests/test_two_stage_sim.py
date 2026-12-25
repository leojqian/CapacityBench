"""Simulated Potvin-B two-look procedure (analysis/two_stage_sim.py). Offline, no Modal calls."""
import json
import math
from pathlib import Path

import pytest

from analysis import two_stage_sim as ts
from analysis import validation_power as vp

DOC = json.loads((Path(vp.ROOT) / "data" / "v2" / "validation_power.json").read_text())
K = DOC["variants"]["L10_potvinB"]["summary"]["m10"]["k"]
PRICES = ts.prices_l10()
N = 20_000


def _sim(mu, sd, n=N, seed=0, budget=40.0, **kw):
    return ts.simulate(K, {g: sd for g in K}, mu, n, seed, budget, PRICES, **kw)


@pytest.mark.parametrize("edge", [math.log(1.10), math.log(0.90)])
@pytest.mark.parametrize("gpu", list(K))
def test_two_stage_false_pass_at_margin(gpu, edge):
    # the GPU under test sits at the margin edge, every other GPU is equivalent (mu = 0), so the 2-GPU abort cannot
    # censor its conditions; an unbinding cap lets the top-up run
    res = _sim({g: edge if g == gpu else 0.0 for g in K}, 0.05, budget=1e9)
    bound = 0.05 + 3 * math.sqrt(0.05 * 0.95 / N)
    rates = {c: v["pass"] for c, v in res["conditions"].items() if c.startswith(gpu + ":")}
    assert len(rates) == 2 and max(rates.values()) <= bound, rates
    assert res["false_abort"] < 0.01  # the abort is not masking the estimate
    assert res["topup_rate"] > 0  # the second look was exercised


def test_per_gpu_mu_only_moves_that_gpu():
    res = _sim({g: math.log(1.5) if g == "A10" else 0.0 for g in K}, 0.02, n=2000)
    assert all(v["nonequiv"] > 0.95 for c, v in res["conditions"].items() if c.startswith("A10:"))
    assert all(v["pass"] > 0.95 for c, v in res["conditions"].items() if not c.startswith("A10:"))
    assert res["false_abort"] == 0.0


def test_two_stage_exact_sim_no_abort():
    res = _sim(0.0, 0.10)
    assert res["false_abort"] < 0.01
    assert all(v["pending_at_abort"] <= res["false_abort"] for v in res["conditions"].values())


def test_two_stage_deterministic():
    assert _sim(0.0, 0.08, n=2000, seed=5) == _sim(0.0, 0.08, n=2000, seed=5)
    assert _sim(0.0, 0.08, n=2000, seed=5) != _sim(0.0, 0.08, n=2000, seed=6)


def test_states_partition_each_condition():
    res = _sim(math.log(1.10), 0.15, n=2000)
    for v in res["conditions"].values():
        assert v["pass"] + v["nonequiv"] + v["fail"] + v["pending_at_abort"] == pytest.approx(1.0)
        assert min(v.values()) >= 0.0


def test_far_offset_is_nonequiv_and_aborts():
    # round-robin: T4 and L4 are NONEQUIV at their 3rd container, which fires the abort before A10's 3rd
    res = _sim(math.log(1.5), 0.02, n=2000)
    for c, v in res["conditions"].items():
        assert (v["nonequiv"] if c.split(":")[0] in ("T4", "L4") else v["pending_at_abort"]) > 0.95, c
    assert res["false_abort"] > 0.99 and res["family_pass"] == 0.0


def test_topup_all_or_none_against_cap():
    planned = sum(K[g] * PRICES[g] for g in K)
    none = _sim(0.0, 0.15, n=2000, budget=planned)  # no room: no GPU is topped up
    assert none["topup_rate"] == 0.0 and all(v == 0.0 for v in none["mean_extra_k"].values())
    some = _sim(0.0, 0.15, n=2000, budget=1e9)
    assert some["topup_rate"] > 0 and sum(some["mean_extra_k"].values()) > 0
    assert all(some["mean_extra_k"][g] <= 2 * K[g] for g in K)  # total k is capped at 3 x planned


def test_exact_sim_joint_power_with_small_sd():
    res = _sim(0.0, 0.0, n=2000, within_se={g: {"0.5": 0.01, "0.8": 0.01} for g in K})
    assert res["family_pass"] > 0.95
    assert res["false_abort"] == 0.0
    assert all(v["nonequiv"] == 0.0 and v["pending_at_abort"] == 0.0 for v in res["conditions"].values())
