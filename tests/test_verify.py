"""Task 14: exhaustive oracle verification and fresh-trace re-grading."""
import importlib.util
from pathlib import Path

import pytest

from capacitybench.oracle import solve
from capacitybench.schema import Config, derive_seed

_A = Path(__file__).resolve().parent.parent / "analysis"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _A / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


verify_oracles = _load("verify_oracles")
robust_regrade = _load("robust_regrade")


@pytest.fixture
def solved_task(tiny_task):
    o = solve(tiny_task)
    assert o is not None
    return tiny_task.model_copy(update={"oracle": o})


def test_verify_agrees_with_stored_oracle(solved_task):
    r = verify_oracles.verify(solved_task)
    assert r["verified"] and r["config_match"] and r["cost_match"]
    assert r["exhaustive_cost"] == pytest.approx(solved_task.oracle.oracle_cost_usd, rel=1e-9)
    assert r["n_configs"] == 96 and r["n_passing"] >= 1


def test_verify_detects_a_wrong_stored_oracle(solved_task):
    worse = Config(gpu="HAND", max_batch_size=16, wait_ms=20, min_containers=1,
                   buffer_containers=0, max_containers=8, scaledown_window_s=60)
    assert worse != solved_task.oracle.config
    bad = solved_task.model_copy(update={"oracle": solved_task.oracle.model_copy(update={"config": worse})})
    assert not verify_oracles.verify(bad)["verified"]


def test_verify_flags_heldout_below_4_without_rejecting(solved_task):
    t = solved_task.model_copy(update={"oracle": solved_task.oracle.model_copy(update={"heldout_passes": 3})})
    r = verify_oracles.verify(t)
    assert r["heldout_below_4"] is True and r["verified"]


def test_robust_seeds_disjoint(tiny_task):
    seeds = robust_regrade.robust_seeds(tiny_task.task_id, 50)
    assert seeds == [derive_seed(tiny_task.task_id, "robust", i) for i in range(50)]
    assert len(set(seeds)) == 50
    used = {tiny_task.dev_seed, *tiny_task.oracle_seeds, *tiny_task.heldout_seeds, *tiny_task.validation_seeds}
    assert not used & set(seeds)


def test_regrade_deterministic_and_consistent(solved_task):
    cfg = solved_task.oracle.config
    a = robust_regrade.regrade(solved_task, cfg, n=6)
    b = robust_regrade.regrade(solved_task, cfg, n=6)
    assert a == b
    assert a["n"] == 6 and 0 <= a["n_pass"] <= 6 and a["pass_rate"] == a["n_pass"] / 6
    assert a["pass_5of5"] <= a["pass_4of5"] <= a["pass_3of5"]
    assert a["first5_passes"] <= 5


def test_regrade_failing_config_has_zero_rate(tiny_task):
    bad = Config(gpu="HAND", max_batch_size=1, wait_ms=0, min_containers=0,
                 buffer_containers=0, max_containers=4, scaledown_window_s=10)
    r = robust_regrade.regrade(tiny_task, bad, n=5)
    assert r["n_pass"] == 0 and not r["pass_3of5"]
