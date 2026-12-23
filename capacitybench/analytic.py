"""Simulator-free baselines: an analytic M/M/c queueing planner and a leave-one-out constant guess.
No LLM, no trace, no seed and no simulator call: only the task's declared parameters (and, for the
constant guess, the other tasks' oracle configs)."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import NamedTuple

from capacitybench.generate import erlang_c, reference_config, traffic_rates
from capacitybench.schema import Config, TaskSpec, interp_latency
from capacitybench.search import _values, config_rank
from capacitybench.slots import cluster_of


class Prediction(NamedTuple):
    p95_ms: float
    idle_usd: float
    cost_usd: float


def predict(task: TaskSpec, c: Config) -> Prediction:
    g, b = task.gpus[c.gpu], c.max_batch_size
    mean, peak = traffic_rates(task.traffic)
    H = float(task.traffic.horizon_s)
    s = interp_latency(g, b)                        # ms per batch
    mu = 1000.0 * b / s                             # rps per container, full batches
    k = c.max_containers
    if peak > 0 and peak >= k * mu:
        return Prediction(math.inf, math.inf, math.inf)
    a = peak / mu
    C = erlang_c(k, a) if peak > 0 else 0.0
    q95 = 0.0 if C <= 0.05 else 1000.0 * math.log(C / 0.05) / (k * mu - peak)
    fill = 0.0 if (b == 1 or peak <= 0) else min(c.wait_ms, 1000.0 * (b - 1) * k / peak)
    need = math.ceil(a / 0.85) if peak > 0 else 0
    cold = 0.0
    if task.traffic.kind == "burst" and c.min_containers + c.buffer_containers < need and mean > 0:
        share = sum(min(g.cold_start_ms / 1000.0, d) for _, d in task.traffic.bursts) * peak / (mean * H)
        cold = g.cold_start_ms if share > 0.05 else 0.0
    busy = mean * H * s / (1000.0 * b)
    events = {"burst": len(task.traffic.bursts), "diurnal": 1, "steady": 0}[task.traffic.kind]
    billed = max(c.min_containers * H, busy) + events * c.scaledown_window_s * max(0, need - c.min_containers)
    return Prediction(fill + s + q95 + cold, g.price_per_s * (billed - busy), g.price_per_s * billed)


def queueing_planner(task: TaskSpec) -> Config:
    """Cheapest predicted-feasible config; if none is feasible, the lowest predicted p95."""
    scored = [(c, predict(task, c)) for c in task.space.enumerate(task.gpus)]
    ok = [(c, p) for c, p in scored
          if p.p95_ms <= task.targets.p95_ms and p.idle_usd <= task.targets.idle_budget_usd]
    if ok:
        return min(ok, key=lambda cp: (cp[1].cost_usd, config_rank(task, cp[0])))[0]
    return min(scored, key=lambda cp: (cp[1].p95_ms, cp[1].cost_usd, config_rank(task, cp[0])))[0]


# ---- Planner v2 (Amendment A, Task 11). v1 `predict`/`queueing_planner` above stay unchanged: they
# are the pre-registered naive planner. v2 fixes v1's named blind spots one by one (effective batch,
# cold starts for every traffic kind with scale-up, buffer billing) and adds a p95 margin. Still a
# closed-form/iterative calculator over the rendered task parameters: no simulator, trace, seed or oracle.

PLANNER_MARGIN = 1.25  # tuned on v1 only (results/v2/calibration_v1.md), frozen before any v2 model run


def _containers_needed(task: TaskSpec, c: Config) -> int:
    """n: containers the autoscaler brings up at peak, ceil(peak / (0.85 * full-batch rate)), in [1, max]
    (v1's `need`; the simulator's target ceil(outstanding / B) aims at full batches)."""
    g, b = task.gpus[c.gpu], c.max_batch_size
    peak = traffic_rates(task.traffic)[1]
    if peak <= 0:
        return 1
    mu_full = 1000.0 * b / interp_latency(g, b)
    return min(max(1, math.ceil(peak / (0.85 * mu_full))), c.max_containers)


def effective_batch(task: TaskSpec, c: Config) -> float:
    """b_eff = clamp(lam_c * (wait_ms + s(b_eff)) / 1000, 1, max_batch_size), lam_c = peak / n, iterated
    from 1 at most 20 times. The map is increasing in b_eff, so the iterates rise monotonically."""
    g, b = task.gpus[c.gpu], c.max_batch_size
    lam_c = traffic_rates(task.traffic)[1] / _containers_needed(task, c)
    x = 1.0
    for _ in range(20):
        nx = min(max(lam_c * (c.wait_ms + interp_latency(g, max(1, round(x)))) / 1000.0, 1.0), float(b))
        if nx == x:
            break
        x = nx
    return x


def predict_v2(task: TaskSpec, c: Config) -> Prediction:
    g, b, k = task.gpus[c.gpu], c.max_batch_size, c.max_containers
    mean, peak = traffic_rates(task.traffic)
    H = float(task.traffic.horizon_s)
    n = _containers_needed(task, c)
    be = effective_batch(task, c)
    s = interp_latency(g, max(1, round(be)))      # ms per batch at the effective batch
    mu = 1000.0 * be / s                            # rps per container at the effective batch
    if peak > 0 and peak >= k * mu:
        return Prediction(math.inf, math.inf, math.inf)
    a = peak / mu
    C = erlang_c(k, a) if peak > 0 else 0.0
    q95 = 0.0 if C <= 0.05 else 1000.0 * math.log(C / 0.05) / (k * mu - peak)
    fill = 0.0 if (b == 1 or peak <= 0) else min(c.wait_ms, 1000.0 * (b - 1) * n / peak)
    cold = 0.0
    if mean > 0 and c.min_containers + c.buffer_containers < n:
        cs = g.cold_start_ms / 1000.0
        if task.traffic.kind == "burst":       # each burst is a scale-up
            up = sum(min(cs, d) for _, d in task.traffic.bursts)
        elif task.traffic.kind == "diurnal":   # one ramp per period (the period is the horizon)
            up = min(cs, H / 2)
        else:
            up = 0.0
        cold = g.cold_start_ms if up * peak / (mean * H) > 0.05 else 0.0
    busy = mean * H * s / (1000.0 * be)
    # buffer containers above what min and the serving containers keep live, billed while requests
    # are outstanding (~ the whole horizon when mean > 0)
    lo, hi = c.min_containers, k
    extra = (min(max(n + c.buffer_containers, lo), hi) - min(max(n, lo), hi)) if mean > 0 else 0
    events = {"burst": len(task.traffic.bursts), "diurnal": 1, "steady": 0}[task.traffic.kind]
    billed = (max(c.min_containers * H, busy) + extra * H
              + events * c.scaledown_window_s * max(0, n - c.min_containers))
    return Prediction(fill + s + q95 + cold, g.price_per_s * (billed - busy), g.price_per_s * billed)


def rank_v2(task: TaskSpec, margin: float) -> list[Config]:
    """All valid configs: those predicted feasible with p95 * margin (cheapest first), then the rest by
    predicted p95, then cost. Ties: lowest grid rank."""
    tg = task.targets
    scored = [(c, predict_v2(task, c)) for c in task.space.enumerate(task.gpus)]
    ok = [(c, p) for c, p in scored if margin * p.p95_ms <= tg.p95_ms and p.idle_usd <= tg.idle_budget_usd]
    okset = {c for c, _ in ok}
    rest = [(c, p) for c, p in scored if c not in okset]
    ok.sort(key=lambda cp: (cp[1].cost_usd, config_rank(task, cp[0])))
    rest.sort(key=lambda cp: (cp[1].p95_ms, cp[1].cost_usd, config_rank(task, cp[0])))
    return [c for c, _ in ok + rest]


def queueing_planner_v2(task: TaskSpec, margin: float) -> Config:
    """Cheapest config predicted feasible by `predict_v2` with p95 * margin; if none, the lowest predicted p95."""
    return rank_v2(task, margin)[0]


def _mode(xs: list):
    cnt = Counter(xs)
    return min(cnt, key=lambda v: (-cnt[v], v))


def _repair(task: TaskSpec, gpu: str, kn: dict) -> Config:
    allowed_b = [v for v in task.space.max_batch_size if v <= task.gpus[gpu].max_batch]
    if kn["max_batch_size"] not in allowed_b:
        kn["max_batch_size"] = max(allowed_b)  # the largest allowed value <= the GPU's max_batch
    if kn["max_containers"] < kn["min_containers"]:
        kn["max_containers"] = min(v for v in task.space.max_containers if v >= kn["min_containers"])
    return Config(gpu=gpu, **kn)


def _others_outside_cluster(task, others, slots):
    sl = slots or {}
    me = cluster_of(task.task_id, sl)
    return [(o, o.oracle.config) for o in others if o.oracle is not None and cluster_of(o.task_id, sl) != me]


def constant_guess(task: TaskSpec, others: Sequence[TaskSpec], slots: dict[str, int] | None = None) -> Config:
    """Per-knob mode of the oracle configs of the tasks outside this task's cluster (leave-slot-out
    when `slots` is given; with `slots=None` each task is its own cluster, i.e. leave-one-out by
    task_id). Tasks without an oracle are skipped. The GPU is the mode of the oracle's price rank
    within its own task, mapped to this task's GPU at that rank. With no usable task, falls back to
    `generate.reference_config(task)`."""
    ocs = _others_outside_cluster(task, others, slots)
    if not ocs:
        return reference_config(task)
    ranks = [_values(o, "gpu").index(c.gpu) for o, c in ocs]
    gpus = _values(task, "gpu")
    gpu = gpus[min(_mode(ranks), len(gpus) - 1)]
    kn = {k: _mode([getattr(c, k) for _, c in ocs]) for k in _KN}
    return _repair(task, gpu, kn)


_KN = ("max_batch_size", "wait_ms", "min_containers", "buffer_containers", "max_containers", "scaledown_window_s")


def sibling_guess(task: TaskSpec, others: Sequence[TaskSpec], slots: dict[str, int]) -> Config | None:
    """The oracle config of the same-cluster task nearest in mean arrival rate (tie: lowest task_id),
    repaired to validity. A reference, not a competitor. None when the task has no sibling with an oracle."""
    me = cluster_of(task.task_id, slots)
    sibs = [o for o in others if o.task_id != task.task_id and o.oracle is not None
            and cluster_of(o.task_id, slots) == me]
    if not sibs:
        return None
    mean = traffic_rates(task.traffic)[0]
    o = min(sibs, key=lambda s: (abs(traffic_rates(s.traffic)[0] - mean), s.task_id))
    c = o.oracle.config
    gpus = _values(task, "gpu")
    gpu = gpus[min(_values(o, "gpu").index(c.gpu), len(gpus) - 1)]
    return _repair(task, gpu, {k: getattr(c, k) for k in _KN})
