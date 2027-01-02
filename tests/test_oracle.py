"""Task 4: chance-constrained oracle with branch-and-bound (thesis A5 "Oracle", A6 lower bound).

Two kinds of test:
- *fake* tests monkeypatch `capacitybench.oracle.evaluate` / `meets` with deterministic functions of
  the config, so the search logic (pruning, tie-break, re-simulation, abandonment) is checked exactly;
- *real* tests run the real simulator through `grade.evaluate`.
"""
import numpy as np
import pytest

from capacitybench import oracle
from capacitybench.oracle import lower_bound_cost, measured_n_min, solve
from capacitybench.schema import ConfigSpace, GapModel, GpuOption, HandlerModel, SimResult, Targets, interp_latency
from capacitybench.traffic import arrivals

# A faster, pricier second GPU for 2-GPU spaces. Per-item latency is non-increasing in b.
FAST = GpuOption(
    name="FAST",
    price_per_s=0.0005,
    cold_start_ms=4000,
    max_batch=32,
    latency_ms={1: 40, 2: 44, 4: 52, 8: 64, 16: 88, 32: 136},
)

REDUCED_SPACE = ConfigSpace(  # 2 GPUs, 2 values per knob: 128 configs
    gpus=["HAND", "FAST"],
    max_batch_size=[1, 16],
    wait_ms=[0, 50],
    min_containers=[0, 1],
    buffer_containers=[0, 1],
    max_containers=[4, 8],
    scaledown_window_s=[10, 60],
)


@pytest.fixture
def two_gpu_task(tiny_task, hand_gpu):
    return tiny_task.model_copy(
        update={"task_id": "two-gpu", "gpus": {"HAND": hand_gpu, "FAST": FAST}, "space": REDUCED_SPACE}
    )


# Rule 8 parametrisation (plan Task 4): the bound and the pruned search are checked with and without the models.
MODELS = {
    "none": {},
    "gap": {"gap_model": GapModel()},
    "gap+handler": {"gap_model": GapModel(), "handler_model": HandlerModel()},
    "gap+stragglers": {"gap_model": GapModel(straggler_p=0.10)},
    "rearm": {"rearm_ms": 61.3},
    "gap+rearm": {"gap_model": GapModel(), "rearm_ms": 61.3},
}


@pytest.fixture
def real():
    """Marks tests that run the real simulator (Task 2) through grade.evaluate (Task 3)."""


# ---------------------------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------------------------


def _sr(cost: float, ok: bool = True, aborted: bool = False) -> SimResult:
    return SimResult(
        p95_ms=100.0 if ok else float("inf"),
        mean_latency_ms=50.0,
        served_frac=1.0 if ok else 0.5,
        idle_usd=0.0,
        cost_usd=cost,
        n_requests=1000,
        n_dropped=0 if ok else 500,
        billed_s=cost / 0.0002,
        busy_s=0.0,
        cold_start_s=0.0,
        aborted=aborted,
        abort_reason="drops" if aborted else None,
    )


def _fake_meets(task, r):
    return {
        "p95": r.p95_ms <= task.targets.p95_ms,
        "served": r.served_frac >= task.targets.served_frac,
        "idle": r.idle_usd <= task.targets.idle_budget_usd,
    }


def _install_fake(monkeypatch, outcome):
    """outcome(config, seed, fail_fast) -> SimResult. Returns the call log [(config, seed, fail_fast)]."""
    calls = []

    def fake_evaluate(task, config, seeds, *, fail_fast=False):
        out = []
        for s in seeds:
            calls.append((config, s, fail_fast))
            out.append(outcome(config, s, fail_fast))
        return out

    monkeypatch.setattr(oracle, "evaluate", fake_evaluate)
    monkeypatch.setattr(oracle, "meets", _fake_meets)
    return calls


def _brute_force(task, configs, cost_of, passes_of):
    """Exhaustive reference: min by (mean cost, enumeration index) over configs passing >= 4 of 5."""
    best = None
    for i, c in enumerate(configs):
        if passes_of(c) >= 4:
            key = (cost_of(c), i)
            if best is None or key < best:
                best = key
    return None if best is None else configs[best[1]]


# ---------------------------------------------------------------------------------------------
# Lower bound
# ---------------------------------------------------------------------------------------------


def test_lower_bound_formula(two_gpu_task):
    t = two_gpu_task
    c = next(c for c in t.space.enumerate(t.gpus) if c.gpu == "FAST" and c.max_batch_size == 16 and c.min_containers == 1)
    n = 1500
    busy = 0.8 * 0.995 * n * interp_latency(FAST, 16) / 16 / 1000
    assert lower_bound_cost(t, c, n) == pytest.approx(FAST.price_per_s * max(1 * 300, busy), rel=1e-12)
    c0 = c.model_copy(update={"gpu": "HAND", "max_batch_size": 1, "min_containers": 0})
    busy0 = 0.8 * 0.995 * n * 100 / 1 / 1000
    assert lower_bound_cost(t, c0, n) == pytest.approx(0.0002 * busy0, rel=1e-12)


def test_lower_bound_floor_formula(two_gpu_task):
    """With either model: per-item ms = min over b' <= B of (h(b') * m_lo + g_lo) / b' (preregistration B1.6)."""
    n = 1500
    for models, g_lo, m_lo in (
        ({"gap_model": GapModel()}, 111.0, 1.0),
        ({"handler_model": HandlerModel()}, 0.0, 0.85),
        ({"gap_model": GapModel(lo_ms=50.0, median_ms=60.0, cap_ms=90.0), "handler_model": HandlerModel(lo=0.9)}, 50.0, 0.9),
    ):
        t = two_gpu_task.model_copy(update=models)
        for c in t.space.enumerate(t.gpus):
            gpu = t.gpus[c.gpu]
            per = min((interp_latency(gpu, k) * m_lo + g_lo) / k for k in range(1, c.max_batch_size + 1))
            want = gpu.price_per_s * max(c.min_containers * 300, 0.8 * 0.995 * n * per / 1000)
            assert lower_bound_cost(t, c, n) == pytest.approx(want, rel=1e-12)
    # Not the median gap: the floor lo_ms enters, so a larger median leaves the bound unchanged.
    c = next(c for c in two_gpu_task.space.enumerate(two_gpu_task.gpus) if c.min_containers == 0)
    a = lower_bound_cost(two_gpu_task.model_copy(update={"gap_model": GapModel()}), c, n)
    b = lower_bound_cost(two_gpu_task.model_copy(update={"gap_model": GapModel(median_ms=180.0, cap_ms=300.0)}), c, n)
    assert a == b > lower_bound_cost(two_gpu_task, c, n)


def test_measured_n_min_counts_only_t_ge_0(tiny_task):
    counts = [int(np.count_nonzero(arrivals(tiny_task.traffic, s, warmup_s=60) >= 0)) for s in tiny_task.oracle_seeds]
    assert measured_n_min(tiny_task) == min(counts)


# ---------------------------------------------------------------------------------------------
# Search logic against a fake evaluate
# ---------------------------------------------------------------------------------------------


def test_pruned_equals_exhaustive_fake(monkeypatch, two_gpu_task):
    t = two_gpu_task
    n_min = measured_n_min(t)
    configs = list(t.space.enumerate(t.gpus))
    rng = np.random.default_rng(0)
    extra = {c: float(rng.uniform(0, 0.02)) for c in configs}  # cost = LB + offset, so LB stays valid
    fails = {c: set(rng.choice(5, size=int(rng.choice([0, 1, 2], p=[0.5, 0.3, 0.2])), replace=False)) for c in configs}

    def outcome(c, s, ff):
        k = t.oracle_seeds.index(s) if s in t.oracle_seeds else -1
        ok = k not in fails[c]
        return _sr(lower_bound_cost(t, c, n_min) + extra[c] + 0.001 * k, ok=ok)

    _install_fake(monkeypatch, outcome)
    pruned = solve(t)
    exhaustive = solve(t, exhaustive=True)
    assert pruned is not None and exhaustive is not None
    assert pruned.config == exhaustive.config
    assert pruned.oracle_cost_usd == exhaustive.oracle_cost_usd
    assert exhaustive.evaluated == len(configs)
    assert pruned.evaluated < exhaustive.evaluated  # pruning actually happened
    ref = _brute_force(
        t,
        configs,
        cost_of=lambda c: float(np.mean([lower_bound_cost(t, c, n_min) + extra[c] + 0.001 * k for k in range(5)])),
        passes_of=lambda c: 5 - len(fails[c]),
    )
    assert pruned.config == ref


def test_tie_break_lexicographic(monkeypatch, two_gpu_task):
    """Equal mean costs break by ConfigSpace.enumerate order, even when the earliest tied config's LB
    equals the incumbent's cost exactly (so a naive `LB >= best` stop would prune it)."""
    t = two_gpu_task
    n_min = measured_n_min(t)
    configs = list(t.space.enumerate(t.gpus))
    first = configs[0]
    C = lower_bound_cost(t, first, n_min)  # the first config's cost equals its own LB
    assert sum(lower_bound_cost(t, c, n_min) < C for c in configs) > 5  # cheaper-LB configs exist

    def outcome(c, s, ff):
        return _sr(max(lower_bound_cost(t, c, n_min), C))

    _install_fake(monkeypatch, outcome)
    res = solve(t)
    assert res.config == first
    assert res.config == solve(t, exhaustive=True).config


def test_tie_break_prefers_earlier_among_equal_lb(monkeypatch, two_gpu_task):
    t = two_gpu_task
    configs = list(t.space.enumerate(t.gpus))
    _install_fake(monkeypatch, lambda c, s, ff: _sr(1.0))  # every config passes at the same cost
    assert solve(t).config == configs[0]


def test_resimulates_aborted_failing_trace(monkeypatch, two_gpu_task):
    """Ruling R10: an aborted run's cost stops at the abort; it is re-simulated without fail-fast
    before its cost enters the mean."""
    t = two_gpu_task
    configs = list(t.space.enumerate(t.gpus))
    target = configs[5]
    bad_seed = t.oracle_seeds[2]

    def outcome(c, s, ff):
        if c != target:
            return _sr(100.0, ok=False, aborted=ff)
        if s == bad_seed:
            return _sr(0.001, ok=False, aborted=True) if ff else _sr(0.5, ok=False)
        return _sr(0.1)

    calls = _install_fake(monkeypatch, outcome)
    res = solve(t)
    assert res.config == target
    assert res.oracle_cost_usd == float(np.mean([0.1, 0.1, 0.5, 0.1, 0.1]))
    assert (target, bad_seed, False) in calls
    # the oracle seeds are simulated one at a time with fail-fast; passing seeds are not re-run
    oracle_calls = [(s, ff) for c, s, ff in calls if c == target and s in t.oracle_seeds]
    assert oracle_calls == [(s, True) for s in t.oracle_seeds] + [(bad_seed, False)]
    # held-out evaluation of the winner runs without fail-fast
    held = [(s, ff) for c, s, ff in calls if s in t.heldout_seeds]
    assert held == [(s, False) for s in t.heldout_seeds]
    assert res.heldout_passes == 5
    assert res.heldout_cost_usd == pytest.approx(0.1)


def test_abandons_after_two_failures(monkeypatch, two_gpu_task):
    t = two_gpu_task
    calls = _install_fake(monkeypatch, lambda c, s, ff: _sr(1.0, ok=s not in t.oracle_seeds[1:3], aborted=False))
    assert solve(t) is None
    per_config = {}
    for c, s, ff in calls:
        per_config.setdefault(c, []).append(s)
    assert all(seeds == t.oracle_seeds[:3] for seeds in per_config.values())
    assert len(per_config) == len(list(t.space.enumerate(t.gpus)))


def test_solve_none_when_infeasible_fake(monkeypatch, two_gpu_task):
    _install_fake(monkeypatch, lambda c, s, ff: _sr(1.0, ok=False, aborted=ff))
    assert solve(two_gpu_task) is None


# ---------------------------------------------------------------------------------------------
# Real simulator (Tasks 2 and 3)
# ---------------------------------------------------------------------------------------------


def _mean_cost(results):
    return float(np.mean([r.cost_usd for r in results]))


@pytest.mark.parametrize("models", sorted(MODELS))
def test_pruned_equals_exhaustive(real, two_gpu_task, models):
    from capacitybench.grade import evaluate
    from capacitybench.sim import meets

    t = two_gpu_task.model_copy(update=MODELS[models])
    configs = list(t.space.enumerate(t.gpus))
    pruned = solve(t)
    exhaustive = solve(t, exhaustive=True)
    assert pruned is not None and exhaustive is not None
    assert pruned.config == exhaustive.config
    assert pruned.oracle_cost_usd == exhaustive.oracle_cost_usd
    assert exhaustive.evaluated == len(configs)
    # Independent reference: full simulations only, no fail-fast, no early abandonment.
    full = {c: evaluate(t, c, t.oracle_seeds) for c in configs}
    ref = _brute_force(
        t,
        configs,
        cost_of=lambda c: _mean_cost(full[c]),
        passes_of=lambda c: sum(all(meets(t, r).values()) for r in full[c]),
    )
    assert exhaustive.config == ref
    assert exhaustive.oracle_cost_usd == _mean_cost(full[ref])


def test_parallel_waves_equal_sequential(real, two_gpu_task):
    seq = solve(two_gpu_task)
    par = solve(two_gpu_task, workers=2)
    assert par.config == seq.config
    assert par.oracle_cost_usd == seq.oracle_cost_usd
    assert par.heldout_cost_usd == seq.heldout_cost_usd


@pytest.mark.parametrize("models", sorted(MODELS))
def test_lower_bound_valid(real, tiny_task, hand_gpu, models):
    """LB <= simulated mean oracle-seed cost for every config that passes >= 4 of 5 oracle seeds."""
    from capacitybench.grade import evaluate
    from capacitybench.sim import meets

    burst = tiny_task.traffic.model_copy(update={"kind": "burst", "base_rps": 0.1, "peak_rps": 30.0, "bursts": [(40, 40), (180, 40)]})
    tasks = [
        tiny_task.model_copy(update={"gpus": {"HAND": hand_gpu, "FAST": FAST}, "space": ConfigSpace(gpus=["HAND", "FAST"])}),
        tiny_task.model_copy(
            update={
                "gpus": {"HAND": hand_gpu, "FAST": FAST},
                "space": ConfigSpace(gpus=["HAND", "FAST"]),
                "traffic": burst,
                "targets": Targets(p95_ms=2000.0, idle_budget_usd=0.2),
            }
        ),
    ]
    tasks = [t.model_copy(update=MODELS[models]) for t in tasks]
    checked = 0
    for t in tasks:
        n_min = measured_n_min(t)
        configs = list(t.space.enumerate(t.gpus))
        rng = np.random.default_rng(0)
        found = 0
        for i in rng.choice(len(configs), size=300, replace=False):
            c = configs[int(i)]
            screened = evaluate(t, c, t.oracle_seeds, fail_fast=True)
            if sum((not r.aborted) and all(meets(t, r).values()) for r in screened) < 4:
                continue
            full = evaluate(t, c, t.oracle_seeds, fail_fast=False)
            assert lower_bound_cost(t, c, n_min) <= _mean_cost(full) * (1 + 1e-9), c
            found += 1
            if found >= 50:
                break
        checked += found
    assert checked >= 20  # the check must not pass vacuously


def test_oracle_passes_heldout(real, tiny_task):
    from capacitybench.grade import evaluate

    res = solve(tiny_task)
    assert res is not None
    assert res.heldout_passes >= 4
    assert res.evaluated >= 1
    # R10: costs enter a mean only from full simulations
    assert res.oracle_cost_usd == _mean_cost(evaluate(tiny_task, res.config, tiny_task.oracle_seeds, fail_fast=False))
    assert res.heldout_cost_usd == _mean_cost(evaluate(tiny_task, res.config, tiny_task.heldout_seeds, fail_fast=False))


def test_solve_none_when_infeasible(real, tiny_task):
    t = tiny_task.model_copy(update={"targets": Targets(p95_ms=1.0, idle_budget_usd=0.05)})
    assert solve(t) is None


def test_oracle_cost_uses_full_sims(real, tiny_task, monkeypatch):
    """Force exactly one failing oracle trace with a monkeypatched meets: the oracle's cost is the
    mean over all 5 full (non-aborted) runs, the failing one included."""
    from capacitybench import sim
    from capacitybench.grade import evaluate

    counts = [int(np.count_nonzero(arrivals(tiny_task.traffic, s, warmup_s=60) >= 0)) for s in tiny_task.oracle_seeds]
    n_bad = counts[0]
    assert counts.count(n_bad) == 1  # identifies the first oracle trace uniquely

    def patched(task, r):
        m = dict(sim.meets(task, r))
        if r.n_requests == n_bad:
            m["p95"] = False
        return m

    monkeypatch.setattr(oracle, "meets", patched)
    res = solve(tiny_task)
    assert res is not None
    full = evaluate(tiny_task, res.config, tiny_task.oracle_seeds, fail_fast=False)
    assert not any(r.aborted for r in full)
    assert sum(all(patched(tiny_task, r).values()) for r in full) == 4
    assert res.oracle_cost_usd == _mean_cost(full)


def test_pruned_equals_exhaustive_fake_with_max_containers_32(monkeypatch, two_gpu_task):
    """v2b grid (profile design): max_containers adds 32. The lower bound does not use max_containers; check that
    pruning still returns the exhaustive answer on a reduced space that includes 32."""
    t = two_gpu_task.model_copy(update={"space": two_gpu_task.space.model_copy(update={"max_containers": [4, 32]})})
    configs = list(t.space.enumerate(t.gpus))
    assert any(c.max_containers == 32 for c in configs)
    n_min = measured_n_min(t)
    rng = np.random.default_rng(1)
    extra = {c: float(rng.uniform(0, 0.02)) for c in configs}
    fails = {c: set(rng.choice(5, size=int(rng.choice([0, 1, 2], p=[0.5, 0.3, 0.2])), replace=False)) for c in configs}

    def outcome(c, s, ff):
        k = t.oracle_seeds.index(s) if s in t.oracle_seeds else -1
        return _sr(lower_bound_cost(t, c, n_min) + extra[c] + 0.001 * k, ok=k not in fails[c])

    _install_fake(monkeypatch, outcome)
    pruned, exhaustive = solve(t), solve(t, exhaustive=True)
    assert pruned.config == exhaustive.config and pruned.oracle_cost_usd == exhaustive.oracle_cost_usd
    assert exhaustive.evaluated == len(configs)
