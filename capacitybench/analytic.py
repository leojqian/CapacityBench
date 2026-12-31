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
# cold starts for every traffic kind with scale-up, buffer billing) and adds a p95 margin. Pass 2 (Step 5b,
# after the first v1 calibration) adds on-demand start billing and a residual-service p95 term. Still a
# closed-form / bounded-iteration calculator over the rendered task parameters: no simulator, trace,
# seed or oracle.

PLANNER_MARGIN = 1.1  # tuned on v1 only (results/v2/calibration_v1.md, pass 2), frozen before any v2 model run


def _gpu(task: TaskSpec, c: Config):
    """c's GPU as planner v2 sees it. With a gap model, the gap's median_ms is added to every latency-table entry:
    the simulator runs a batch for h(b) x m + gap, and interp_latency is linear, so every batch size gets it.
    Ruling (review finding 3): the handler model is ignored, since its median multiplier is exactly 1
    (clip(exp(sigma_log Z), lo, hi) with lo < 1 < hi); the gap's spread and stragglers are ignored too."""
    g = task.gpus[c.gpu]
    if task.gap_model is None:
        return g
    gap = task.gap_model.median_ms
    return g.model_copy(update={"latency_ms": {b: v + gap for b, v in g.latency_ms.items()}})


def _containers_needed(task: TaskSpec, c: Config) -> int:
    """n: containers the autoscaler brings up at peak, ceil(peak / (0.85 * full-batch rate)), in [1, max]
    (v1's `need`; the simulator's target ceil(outstanding / B) aims at full batches)."""
    g, b = _gpu(task, c), c.max_batch_size
    peak = traffic_rates(task.traffic)[1]
    if peak <= 0:
        return 1
    mu_full = 1000.0 * b / interp_latency(g, b)
    return min(max(1, math.ceil(peak / (0.85 * mu_full))), c.max_containers)


def _eff_wait(task: TaskSpec, c: Config) -> float:
    """The time a non-full batch waits before it executes: wait_ms, plus the task's re-arm extra R when
    wait_ms > 0 (`TaskSpec.rearm_ms`); wait_ms = 0 executes at once. Equals wait_ms when rearm_ms is None.
    At max_batch_size 1 every batch is full when it opens and executes at once, so R is never added (sim.open_batch)."""
    return (c.wait_ms + task.rearm_ms if (task.rearm_ms is not None and c.wait_ms > 0 and c.max_batch_size > 1)
            else c.wait_ms)


def _batch_at(g, c: Config, lam_c: float, wait: float | None = None) -> float:
    """b_eff = clamp(lam_c * (wait + s(b_eff)) / 1000, 1, max_batch_size), iterated from 1 at most 20
    times (wait defaults to c.wait_ms). The map is increasing in b_eff, so the iterates rise monotonically."""
    w = c.wait_ms if wait is None else wait
    x = 1.0
    for _ in range(20):
        nx = min(max(lam_c * (w + interp_latency(g, max(1, round(x)))) / 1000.0, 1.0),
                 float(c.max_batch_size))
        if nx == x:
            break
        x = nx
    return x


def effective_batch(task: TaskSpec, c: Config) -> float:
    """The effective batch at peak, per container: lam_c = peak / n."""
    return _batch_at(_gpu(task, c), c, traffic_rates(task.traffic)[1] / _containers_needed(task, c),
                     _eff_wait(task, c))


WARMUP_S = 60.0     # the simulator's warm-up (thesis A5): min_containers warm at t = -60 s
DIURNAL_SEGMENTS = 24


def _rate(spec, t: float) -> float:
    """Instantaneous declared rate at t seconds (the formula `traffic` documents; no trace)."""
    if spec.kind == "diurnal":
        return spec.base_rps + (spec.peak_rps - spec.base_rps) * (1 - math.cos(2 * math.pi * t / spec.horizon_s)) / 2
    if spec.kind == "burst" and any(st <= t < st + d for st, d in spec.bursts):
        return spec.peak_rps
    return spec.base_rps


def _segments(spec) -> list[tuple[float, float]]:
    """[0, H) as (duration_s, rate) pieces: one for steady, one per burst / gap, 24 equal ones for diurnal."""
    H = float(spec.horizon_s)
    if spec.kind == "steady":
        return [(H, spec.base_rps)]
    if spec.kind == "diurnal":
        d = H / DIURNAL_SEGMENTS
        return [(d, _rate(spec, (i + 0.5) * d)) for i in range(DIURNAL_SEGMENTS)]
    cuts = sorted({0.0, H, *(min(max(float(x), 0.0), H) for st, du in spec.bursts for x in (st, st + du))})
    return [(b - a, _rate(spec, (a + b) / 2)) for a, b in zip(cuts, cuts[1:]) if b > a]


def _pois_sf(a: float, mmax: int) -> list[float]:
    """[P(Poisson(a) >= m) for m in 0..mmax]; exact recursion, exactly 0 far in the tail."""
    out = [1.0] * (mmax + 1)
    if a <= 0:
        return [1.0] + [0.0] * mmax
    term, cdf = math.exp(-a), 0.0
    cut = a + 12.0 * math.sqrt(a) + 30.0
    for m in range(1, mmax + 1):
        cdf += term
        term *= a / m
        out[m] = 0.0 if m > cut else min(1.0, max(0.0, 1.0 - cdf))
    return out


def _live_fraction(r: float, cs: float, sd: float) -> tuple[float, float]:
    """A container (re)started by triggers at Poisson rate r: each start bills the cold start, then it
    stays up until a gap of sd without a trigger (mean (e^{r sd} - 1)/r). Returns (fraction of time
    live, mean live period) from the alternating-renewal ratio."""
    if r <= 0:
        return 0.0, math.inf
    x = r * sd
    if x > 50:
        return 1.0, math.inf
    up = cs + math.expm1(x) / r
    return up / (up + 1.0 / r), up


def _on_demand(task: TaskSpec, c: Config, n: int) -> tuple[float, float, float]:
    """(billed container-s, cold container-s, live containers at peak) under the autoscaler's on-demand
    starts. Per segment and per container slot j = 1..max: slots j <= min are always live; slot j is
    triggered by an arrival that finds the autoscaler target ceil(outstanding/B) + buffer >= j
    (outstanding ~ Poisson(lam (wait + s)/1000)) or, once started, all j-1 lower slots occupied (LIFO
    keeps it in use). Live fraction from `_live_fraction`. Rate rises (the warm-up start and each
    burst) whose backlog over the cold start exceeds the live pool start ceil(backlog/B) + buffer slots,
    each billing cold + scale-down at least; a drop between segments bills scale-down tails."""
    g, B, k, mn, buf = _gpu(task, c), c.max_batch_size, c.max_containers, c.min_containers, c.buffer_containers
    cs, sd = g.cold_start_ms / 1000.0, float(c.scaledown_window_s)
    w_eff = _eff_wait(task, c)
    mu_full = 1000.0 * B / interp_latency(g, B)
    segs = _segments(task.traffic)
    trig = []  # per segment: (dur, lam, scale-trigger prob per slot, use-trigger prob per slot)
    for dur, lam in segs:
        be = _batch_at(g, c, lam / n, w_eff)
        s = interp_latency(g, max(1, round(be)))
        a_out = lam * (w_eff + s) / 1000.0
        sf_out = _pois_sf(a_out, max(0, (k - buf - 1) * B))
        sf_use = _pois_sf(a_out / be, k)
        ps = [1.0 if j <= buf + 1 else sf_out[(j - buf - 1) * B] for j in range(1, k + 1)]
        pu = [sf_use[j - 1] for j in range(1, k + 1)]
        trig.append((dur, lam, ps, pu))

    def live(started: int) -> list[tuple[float, float]]:
        out = []
        for dur, lam, ps, pu in trig:
            L, starts = 0.0, 0.0
            for j in range(1, k + 1):
                if j <= mn:
                    L += 1.0
                elif j <= started:
                    p, up = _live_fraction(lam * max(ps[j - 1], pu[j - 1]), cs, sd)
                    L += p
                    starts += dur * p / up
            out.append((L, starts))
        return out

    started = mn
    for dur, lam, ps, _ in trig:
        for j in range(mn + 1, k + 1):
            if lam * dur * ps[j - 1] >= 1.0:
                started = max(started, j)
    L0 = live(started)
    rises = []  # (segment index or -1 for warm-up, slots started by the backlog)
    prev_lam, prev_L = _rate(task.traffic, -WARMUP_S), float(mn)
    for i, (dur, lam, _, _) in enumerate([(None, prev_lam, None, None)] + trig):
        if i > 0:
            prev_L = L0[max(i - 2, 0)][0]  # the pool live just before (for t = 0: what the warm-up left)
        backlog = max(0.0, lam - max(round(prev_L), 0) * mu_full) * cs if (i == 0 or lam > prev_lam) else 0.0
        if backlog > 0:
            j_tr = min(k, max(mn, math.ceil(backlog / B) + buf))
            rises.append((i - 1, j_tr))
            started = max(started, j_tr)
        prev_lam = lam
    Ls = live(started)
    billed = sum(dur * L for (dur, *_), (L, _) in zip(trig, Ls))
    cold = cs * sum(st for _, st in Ls)
    billed += sd * sum(max(0.0, a[0] - b[0]) for a, b in zip(Ls, Ls[1:]))
    for i, j_tr in rises:
        if i < 0:  # warm-up start: only what outlives t = 0 is billed
            extra = max(0.0, j_tr - Ls[0][0])
            billed += max(0.0, cs + sd - WARMUP_S) * extra
            cold += max(0.0, cs - WARMUP_S) * extra
        elif i < len(Ls):
            extra = max(0.0, j_tr - Ls[i][0])
            billed += (cs + sd) * extra
            cold += cs * extra
    ipk = max(range(len(segs)), key=lambda i: (segs[i][1], -i))
    return billed, cold, Ls[ipk][0]


def predict_v2(task: TaskSpec, c: Config) -> Prediction:
    g, b, k = _gpu(task, c), c.max_batch_size, c.max_containers
    mean, peak = traffic_rates(task.traffic)
    H = float(task.traffic.horizon_s)
    n = _containers_needed(task, c)
    w = _eff_wait(task, c)
    be = effective_batch(task, c)
    s = interp_latency(g, max(1, round(be)))      # ms per batch at the effective batch
    mu = 1000.0 * be / s                            # rps per container at the effective batch
    if peak > 0 and peak >= k * mu:
        return Prediction(math.inf, math.inf, math.inf)
    a = peak / mu
    C = erlang_c(k, a) if peak > 0 else 0.0
    q95 = 0.0 if C <= 0.05 else 1000.0 * math.log(C / 0.05) / (k * mu - peak)
    od_billed, od_cold, L_peak = _on_demand(task, c, n)
    # residual service (pass 2): an arrival that finds every live container serving waits for the batch
    # in service; residual ~ U(0, s), so its p95 is s * (1 - 0.05 / P(busy)). Fades out as wait_ms -> s
    # (a forming batch absorbs arrivals instead).
    p_busy = erlang_c(max(1, min(k, round(L_peak))), peak * s / (1000.0 * be)) if peak > 0 else 0.0
    resid = s * (1.0 - 0.05 / p_busy) * max(0.0, 1.0 - w / s) if p_busy > 0.05 else 0.0
    fill = 0.0 if (b == 1 or peak <= 0) else min(w, 1000.0 * (b - 1) * n / peak)
    cold = 0.0
    if mean > 0 and c.min_containers < n:  # spec 08 F2: buffer containers count only while a request is outstanding (AGENTS.md rule 4)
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
    billed = max(billed, od_billed, busy)  # pass 2: on-demand starts and keep-alive; pass-1 terms stay a floor
    idle = max(0.0, billed - busy - od_cold)
    return Prediction(fill + s + max(q95, resid) + cold, g.price_per_s * idle, g.price_per_s * billed)


def ranked_v2(task: TaskSpec, margin: float) -> list[tuple[Config, Prediction]]:
    """All valid configs with their predictions: those predicted feasible with p95 * margin (cheapest
    first), then the rest by predicted p95, then cost. Ties: lowest grid rank."""
    tg = task.targets
    scored = [(c, predict_v2(task, c)) for c in task.space.enumerate(task.gpus)]
    ok = [(c, p) for c, p in scored if margin * p.p95_ms <= tg.p95_ms and p.idle_usd <= tg.idle_budget_usd]
    okset = {c for c, _ in ok}
    rest = [(c, p) for c, p in scored if c not in okset]
    ok.sort(key=lambda cp: (cp[1].cost_usd, config_rank(task, cp[0])))
    rest.sort(key=lambda cp: (cp[1].p95_ms, cp[1].cost_usd, config_rank(task, cp[0])))
    return ok + rest


def rank_v2(task: TaskSpec, margin: float) -> list[Config]:
    return [c for c, _ in ranked_v2(task, margin)]


def prediction_key(p: Prediction) -> tuple[str, str, str]:
    """Rounded prediction used to skip look-alike probes: p95 to 0.1 ms, cost and idle to 4 significant figures."""
    return (f"{p.p95_ms:.1f}", f"{p.cost_usd:.4g}", f"{p.idle_usd:.4g}")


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
