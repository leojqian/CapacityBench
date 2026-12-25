"""Chance-constrained oracle: the cheapest grid config that meets every target on >= 4 of 5
oracle seeds, found by branch-and-bound (thesis A5 "Oracle", A6 lower bound).

- Configs are visited in (lower bound, enumeration index) order.
- Each config's oracle seeds are simulated one at a time with fail-fast; the config is abandoned at
  its second failure. Fail-fast is exact (A6), so pass/fail decisions are the full-run ones.
- Costs enter a mean only from full simulations (AGENTS.md rule 13, Ruling R10): a passing config's
  aborted run (its one failing trace) is re-simulated without fail-fast first.
- Ties on mean cost break by `ConfigSpace.enumerate` order, so the result is deterministic.
- The search stops once the next lower bound exceeds the best passing mean cost. The result equals
  exhaustive search (`test_pruned_equals_exhaustive`).
"""
from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from capacitybench.grade import evaluate
from capacitybench.schema import Config, OracleResult, TaskSpec, interp_latency
from capacitybench.sim import meets
from capacitybench.traffic import arrivals

PASS_MIN = 4  # pass rule: targets met on >= 4 of the 5 oracle seeds
LB_FRAC = 0.8  # 4-of-5 rule: one trace may serve nothing, so >= 4/5 of the busy bound is billed on average
# Stop only when LB exceeds the incumbent by more than float noise: a config whose LB equals the
# incumbent's cost can still tie it and win on enumeration order (exact ties occur when the
# min_containers term is tight, e.g. cost == price * min_containers * horizon_s).
_STOP_RTOL = 1e-9


def lower_bound_cost(task: TaskSpec, config: Config, n_arrivals: int) -> float:
    """Valid lower bound on the mean oracle-seed cost of `config`, if it passes (thesis A6).

    LB = price * max(min_containers * horizon_s, 0.8 * 0.995 * n_min * latency(b)/b / 1000),
    b = max_batch_size, n_arrivals = the smallest measured arrival count over the oracle seeds.
    Needs per-item latency latency(b)/b non-increasing in b (a profile check).

    With a gap or handler model (preregistration B1.6) the per-item term is
    min over b' in 1..b of (latency(b') * m_lo + g_lo) / b', with g_lo = gap_model.lo_ms (0 without a gap model)
    and m_lo = handler_model.lo (1 without a handler model): the support floors, never the median or mean.
    """
    gpu = task.gpus[config.gpu]
    b = config.max_batch_size
    gm, hm = task.gap_model, task.handler_model
    if gm is None and hm is None:
        per_item_ms = interp_latency(gpu, b) / b
    else:
        g_lo = gm.lo_ms if gm is not None else 0.0
        m_lo = hm.lo if hm is not None else 1.0
        per_item_ms = min((interp_latency(gpu, k) * m_lo + g_lo) / k for k in range(1, b + 1))
    floor_term = config.min_containers * task.traffic.horizon_s
    busy_term = LB_FRAC * task.targets.served_frac * n_arrivals * per_item_ms / 1000.0
    return gpu.price_per_s * max(floor_term, busy_term)


def measured_n_min(task: TaskSpec) -> int:
    """Smallest count of measured arrivals (t >= 0) over the oracle seeds.

    Traces are generated exactly as grade.evaluate generates them (default 60 s warm-up).
    """
    return min(int(np.count_nonzero(arrivals(task.traffic, s) >= 0.0)) for s in task.oracle_seeds)


def _trace_ok(task: TaskSpec, r) -> bool:
    return (not r.aborted) and all(meets(task, r).values())


def _evaluate_config(task: TaskSpec, config: Config) -> float | None:
    """Mean full-simulation cost over the oracle seeds if `config` passes >= PASS_MIN of them, else None."""
    max_fail = len(task.oracle_seeds) - PASS_MIN
    fails = 0
    results = []
    for s in task.oracle_seeds:
        r = evaluate(task, config, [s], fail_fast=True)[0]
        results.append(r)
        if not _trace_ok(task, r):
            fails += 1
            if fails > max_fail:
                return None
    costs = []
    for s, r in zip(task.oracle_seeds, results):
        if r.aborted:  # its cost stops at the abort time and understates the full cost
            r = evaluate(task, config, [s], fail_fast=False)[0]
        costs.append(r.cost_usd)
    return float(np.mean(costs))


def config_costs(task: TaskSpec, configs: Sequence[Config]) -> list[float | None]:
    """Mean oracle-seed cost of each config if it passes >= PASS_MIN of the oracle seeds, else None."""
    return [_evaluate_config(task, c) for c in configs]


def solve(task: TaskSpec, workers: int | None = None, exhaustive: bool = False) -> OracleResult | None:
    """The oracle for `task`, or None when no config passes on >= 4 of 5 oracle seeds.

    workers None or 1: sequential. workers > 1: configs are evaluated in LB order in waves of
    `workers`, with the best-so-far cost updated between waves (same result as sequential).
    exhaustive=True evaluates every config (no pruning); used to check the pruned search.
    """
    n_min = measured_n_min(task)
    configs = list(task.space.enumerate(task.gpus))
    lbs = [lower_bound_cost(task, c, n_min) for c in configs]
    order = sorted(range(len(configs)), key=lambda i: (lbs[i], i))

    best: tuple[float, int] | None = None  # (mean cost, enumeration index)
    evaluated = 0

    def pruned(i: int) -> bool:
        return not exhaustive and best is not None and lbs[i] > best[0] * (1 + _STOP_RTOL)

    def record(i: int, cost: float | None) -> None:
        nonlocal best, evaluated
        evaluated += 1
        if cost is not None and (best is None or (cost, i) < best):
            best = (cost, i)

    if workers is None or workers <= 1:
        for i in order:
            if pruned(i):
                break  # every later config has an LB at least as large
            record(i, _evaluate_config(task, configs[i]))
    else:
        with ProcessPoolExecutor(workers) as pool:
            pos = 0
            while pos < len(order) and not pruned(order[pos]):
                wave = []
                while pos < len(order) and len(wave) < workers and not pruned(order[pos]):
                    wave.append(order[pos])
                    pos += 1
                costs = pool.map(_evaluate_config, [task] * len(wave), [configs[i] for i in wave])
                for i, cost in zip(wave, costs):
                    record(i, cost)

    if best is None:
        return None
    oracle_cost, idx = best
    winner = configs[idx]
    held = evaluate(task, winner, task.heldout_seeds, fail_fast=False)  # full runs: the score numerator
    return OracleResult(
        config=winner,
        oracle_cost_usd=oracle_cost,
        heldout_cost_usd=float(np.mean([r.cost_usd for r in held])),
        heldout_passes=sum(all(meets(task, r).values()) for r in held),
        evaluated=evaluated,
    )
