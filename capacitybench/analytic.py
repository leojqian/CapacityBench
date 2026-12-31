"""Simulator-free baselines: an analytic M/M/c queueing planner and a leave-one-out constant guess.
No LLM, no trace, no seed and no simulator call: only the task's declared parameters (and, for the
constant guess, the other tasks' oracle configs)."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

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
    triggered by an arrival that finds the autoscaler target ceil(outstanding/B) + buffer >= j or, once
    started, all j-1 lower slots busy (LIFO keeps it in use); spec 09 unit I takes both from the chain
    (`_slot_triggers`), and a slot ever starts when lam T_i ps >= 1. Live fraction from `_live_fraction`.
    Rate rises (the warm-up start and each burst) whose backlog over the cold start exceeds the live pool
    start ceil(backlog/B) + buffer slots, each billing cold + scale-down at least; a drop between segments
    bills scale-down tails."""
    g, B, k, mn, buf = _gpu(task, c), c.max_batch_size, c.max_containers, c.min_containers, c.buffer_containers
    cs, sd = g.cold_start_ms / 1000.0, float(c.scaledown_window_s)
    mu_full = 1000.0 * B / interp_latency(g, B)
    segs = _segments(task.traffic)
    st = _slot_triggers(task, c)
    trig = [(dur, lam, ps, pu) for dur, lam, ps, pu, _ in st]  # per segment: scale- and use-trigger prob per slot
    Ts = [T for *_, T in st]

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
    for (dur, lam, ps, _), T in zip(trig, Ts):
        for j in range(mn + 1, k + 1):
            if lam * T * ps[j - 1] >= 1.0:         # spec 09 unit I: triggers per trigger window T_i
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


# ---- Spec 09 unit Q (docs/tasks/09-planner-queue-model.md): the queue term is a bulk-service embedded Markov chain
# per serving container (steps 1-2), fed the number of containers the autoscaler keeps serving (step 3); with k of
# them sharing the simulator's one queue, the latency is step 3b's pooled variant (revision 6-8: a fast server s/k,
# Erlang C for all-busy, own service at the real s); the p95 is the nearest-rank 95th percentile of the segments'
# latency mixture (step 4). No fitted constants: every number below is fixed in the spec.

_TAIL = 1e-12        # M1: every Poisson draw is truncated where its upper tail is under this
_MASS = 1e-9         # I10: stationary mass allowed above N/2
_N_MAX = 5000        # I10: a chain needing more states is unstable
_OFFSETS = 24        # step 2: offsets inside a phase, equal midpoints
_CACHE_CAP = 400_000  # cached entries before the caches are dropped (every cached value is a pure function of its key)
_LAT_CAP_BYTES = 400_000_000  # latency distributions kept before that cache is dropped
_LAT_BYTES = 0


def _round3(x: float) -> float:
    """The per-container rate as cached and judged (M2): 3 significant figures."""
    return float(f"{x:.3g}")


_LOGFACT = np.zeros(1)


def _logfact(n: int) -> np.ndarray:
    """[log k! for k in 0..n]."""
    global _LOGFACT
    if len(_LOGFACT) <= n:
        m = max(n + 1, 2 * len(_LOGFACT))
        _LOGFACT = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, m, dtype=np.float64)))])
    return _LOGFACT[:n + 1]


def _pois_rows(a: np.ndarray) -> np.ndarray:
    """Truncated Poisson pmfs, one row per mean in `a` (M1): row i keeps 0..K_i, K_i the smallest k with
    P(X > k) < 1e-12, and adds the lost mass 1 - sum(kept) to entry K_i. Zeros beyond K_i."""
    a = np.asarray(a, dtype=np.float64)
    amax = float(a.max()) if a.size else 0.0
    kmax = int(amax + 20.0 * math.sqrt(amax) + 50.0)
    k = np.arange(kmax + 1, dtype=np.float64)
    pos = a > 0
    with np.errstate(divide="ignore"):
        la = np.where(pos, np.log(np.where(pos, a, 1.0)), 0.0)
    p = np.exp(-a[:, None] + k[None, :] * la[:, None] - _logfact(kmax)[None, :])
    p[~pos] = 0.0
    p[~pos, 0] = 1.0
    after = np.zeros_like(p)                       # after[:, k] = P(X > k)
    after[:, :-1] = np.cumsum(p[:, :0:-1], axis=1)[:, ::-1]
    K = np.argmax(after < _TAIL, axis=1)
    p[k[None, :] > K[:, None]] = 0.0
    rows = np.arange(len(a))
    p[rows, K] += 1.0 - p.sum(axis=1)
    return p[:, :int(K.max()) + 1] if a.size else p


_POIS: dict = {}


def _pois(a: float) -> np.ndarray:
    """Truncated Poisson(a) pmf (M1), 0..K."""
    r = _POIS.get(a)
    if r is None:
        r = _pois_rows(np.array([a]))[0]
        r = r[:int(np.flatnonzero(r)[-1]) + 1]
        _POIS[a] = r
    return r


def _forming(q0: int, B: int, W: float, lam: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Step 1's forming phase from q0 < B: (prob, f, b) per outcome, lam per ms. A_W ~ Poisson(lam W) arrivals join;
    if q0 + A_W < B it lasts W with b = q0 + A_W, otherwise the fluid fill time min(W, (B - q0)/lam) with b = B."""
    pa = _pois(lam * W)
    n = min(len(pa), B - q0)
    pr = np.empty(n + 1)
    pr[:n] = pa[:n]
    pr[n] = pa[n:].sum()
    f = np.full(n + 1, W)
    f[n] = min(W, (B - q0) / lam)
    b = np.concatenate([q0 + np.arange(n), [B]]).astype(np.int64)
    if pr[n] == 0.0:
        pr, f, b = pr[:n], f[:n], b[:n]
    return pr, f, b


class Chain(NamedTuple):
    """Step 1's stationary chain at one per-container rate, with step 2's outstanding count O."""
    stable: bool
    N: int
    pi: np.ndarray       # stationary distribution of q, the number waiting at a completion
    idle: float          # I: the idle phase's time share
    util: float          # U: the service phase's time share
    o_pmf: np.ndarray    # O seen by an arrival just before it is counted


_UNSTABLE = Chain(False, 0, np.zeros(0), 0.0, 1.0, np.zeros(0))
_FAMS: dict = {}       # (s(1..B), B, W) -> family id
_FAM_S: list = []      # family id -> (s array of length B, B, W)
_CHAINS: dict = {}     # (family, rho) -> Chain
_FORM: dict = {}       # (family, rho) -> forming tables
_LATS: dict = {}       # (family, rho) -> (sorted latency values, cumulative weights)
_CONVS: dict = {}      # (family, rho, m) -> CDF of O^(m) on 0..m*B-1
_SEARCH: dict = {}     # step 3 search results
_MIX: dict = {}        # p95 of a segment mixture
_SLOTS: dict = {}      # unit I: slot triggers per segment


def _cache_clear() -> None:
    global _LAT_BYTES
    for d in (_CHAINS, _FORM, _LATS, _CONVS, _SEARCH, _MIX, _POIS, _SLOTS):
        d.clear()
    _LAT_BYTES = 0


def _cache_guard() -> None:
    if len(_CHAINS) + len(_LATS) + len(_CONVS) + len(_SEARCH) + len(_MIX) + len(_POIS) + len(_SLOTS) > _CACHE_CAP:
        _cache_clear()


def _window(task: TaskSpec, c: Config) -> float:
    """The chain's window: W_e when windowed (wait_ms > 0 and B > 1), else 0 (a batch executes at once)."""
    return _eff_wait(task, c) if (c.wait_ms > 0 and c.max_batch_size > 1) else 0.0


def _family(g, B: int, W: float) -> int:
    return _family_s(tuple(interp_latency(g, b) for b in range(1, B + 1)), B, W)


def _fast_family(fam: int, k: int) -> int:
    """Step 3b's fast server: the same B and W_e with the service table s(b)/k."""
    S, B, W = _FAM_S[fam]
    return _family_s(tuple((S / k).tolist()), B, W)


def _family_s(S: tuple, B: int, W: float) -> int:
    key = (S, B, float(W))
    f = _FAMS.get(key)
    if f is None:
        f = _FAMS[key] = len(_FAM_S)
        _FAM_S.append((np.array(S), B, float(W)))
    return f


def _form_tables(fam: int, rho: float):
    """Per q0 in 1..B-1 (windowed only): outcome probabilities Pb[q0, b] (b = 1..B, index b-1), the fill
    probability, the fill time fB, and E[f], E[d]."""
    key = (fam, rho)
    r = _FORM.get(key)
    if r is None:
        S, B, W = _FAM_S[fam]
        lam = rho / 1000.0
        Pb = np.zeros((B, B))
        fill = np.zeros(B)
        fB = np.zeros(B)
        for q0 in range(1, B):
            pr, f, b = _forming(q0, B, W, lam)
            Pb[q0, b - 1] = pr
            fB[q0] = min(W, (B - q0) / lam)
            fill[q0] = pr[-1] if b[-1] == B else 0.0
        Ef = W * (Pb[:, :B - 1].sum(axis=1)) + fB * fill
        Ed = Pb @ S
        r = _FORM[key] = (Pb, fill, fB, Ef, Ed)
    return r


def _transition(fam: int, rho: float, N: int) -> np.ndarray:
    """Step 1's transition matrix on 0..N-1; mass beyond N-1 is kept in N-1."""
    S, B, W = _FAM_S[fam]
    lam = rho / 1000.0
    win = W > 0 and B > 1
    pb = [_pois(lam * S[b - 1]) for b in range(1, B + 1)]
    L = max(len(x) for x in pb)
    ext = np.zeros((N, N + L + B))
    if win:
        Pb = _form_tables(fam, rho)[0]
        rows = np.zeros((B, L))
        for b in range(1, B + 1):
            rows[:, :len(pb[b - 1])] += Pb[:, b - 1:b] * pb[b - 1]
        for q in range(min(B, N)):
            ext[q, :L] = rows[max(q, 1)]
    else:
        for q in range(min(B, N)):
            x = pb[max(q, 1) - 1]
            ext[q, :len(x)] = x
    if N > B:
        x = pb[B - 1]
        qs = np.arange(B, N)
        ext[qs[:, None], (qs - B)[:, None] + np.arange(len(x))[None, :]] = x[None, :]
    ext[:, N - 1] = ext[:, N - 1:].sum(axis=1)
    return ext[:, :N]


def _chain(fam: int, rho: float) -> Chain:
    """Step 1 and step 2's O at per-container rate rho (rps, already rounded)."""
    key = (fam, rho)
    ch = _CHAINS.get(key)
    if ch is not None:
        return ch
    S, B, W = _FAM_S[fam]
    if not (rho > 0 and rho * S[B - 1] / 1000.0 < B):
        _CHAINS[key] = _UNSTABLE
        return _UNSTABLE
    N = 4 * B + 64
    while True:
        P = _transition(fam, rho, N)
        A = P.T - np.eye(N)
        A[-1, :] = 1.0
        rhs = np.zeros(N)
        rhs[-1] = 1.0
        pi = np.clip(np.linalg.solve(A, rhs), 0.0, None)
        pi /= pi.sum()
        if pi[N // 2:].sum() < _MASS:
            break
        N *= 2
        if N > _N_MAX:
            _CHAINS[key] = _UNSTABLE
            return _UNSTABLE
    ch = _CHAINS[key] = _chain_summary(fam, rho, N, pi)
    return ch


def _phase_weights(fam: int, rho: float, N: int, pi: np.ndarray):
    """The time weights of step 1's phases, normalised by the mean cycle: (idle, per q0 forming, omega[b-1, r]
    service weight of batch b with r left waiting, Z) and the forming tables (None when not windowed)."""
    S, B, W = _FAM_S[fam]
    lam = rho / 1000.0
    win = W > 0 and B > 1
    qs = np.arange(N)
    q0 = np.maximum(qs, 1)
    pq0 = np.zeros(B)                               # state weight per q0 < B (q = 0 counts as q0 = 1)
    if B > 1:
        pq0[1:B] = pi[1:B]
        pq0[1] += pi[0]
    ft = _form_tables(fam, rho) if win else None
    Ed = np.where(q0 >= B, S[B - 1], 0.0)
    Ef = np.zeros(N)
    if win:
        Pb, fill, fB, Efq, Edq = ft
        Ef[q0 < B] = Efq[q0[q0 < B]]
        Ed[q0 < B] = Edq[q0[q0 < B]]
    else:
        Ed[q0 < B] = S[q0[q0 < B] - 1]
    EC = Ef + Ed
    EC[0] += 1.0 / lam
    Z = float(pi @ EC)
    idle = pi[0] / lam / Z
    omega = np.zeros((B, max(N - B, 1)))            # omega[b-1, r]
    if win:
        omega[:B - 1, 0] = (pq0[1:] @ Pb[1:, :B - 1]) * S[:B - 1] / Z
        omega[B - 1, 0] += float(pq0[1:] @ fill[1:]) * S[B - 1] / Z
    else:
        omega[:B - 1, 0] = pq0[1:] * S[:B - 1] / Z
    omega[B - 1, :N - B] += pi[B:] * S[B - 1] / Z    # q0 = q >= B: B leave, r = q - B stay
    if B == 1:
        omega[0, 0] += pi[0] * S[0] / Z              # q = 0: q0 = 1 = B, r = 0
    return idle, pq0, omega, Z, ft


def _offset_mix(lam: float, d: float) -> np.ndarray:
    """The mixture over the 24 midpoint offsets u of Poisson(lam u), u in (0, d)."""
    u = (np.arange(_OFFSETS) + 0.5) * d / _OFFSETS
    return _pois_rows(lam * u).sum(axis=0) / _OFFSETS


def _chain_summary(fam: int, rho: float, N: int, pi: np.ndarray) -> Chain:
    S, B, W = _FAM_S[fam]
    lam = rho / 1000.0
    idle, pq0, omega, Z, ft = _phase_weights(fam, rho, N, pi)
    util = float(omega.sum())
    parts = [(0, np.array([idle]))]
    if ft is not None:
        Pb, fill, fB, _, _ = ft
        mW = _offset_mix(lam, W)
        for q0 in range(1, B):
            if pq0[q0] == 0.0:
                continue
            wn = pq0[q0] * (1.0 - fill[q0]) * W / Z
            if wn > 0:
                parts.append(("cap", q0, wn * mW))
            if fill[q0] > 0:
                parts.append(("cap", q0, pq0[q0] * fill[q0] * fB[q0] / Z * _offset_mix(lam, fB[q0])))
    for b in range(1, B + 1):
        om = omega[b - 1]
        if not om.any():
            continue
        parts.append((b, np.convolve(om, _offset_mix(lam, S[b - 1]))))
    L = max((p[0] if isinstance(p[0], int) else 0) + len(p[-1]) for p in parts) + B
    o = np.zeros(L)
    for p in parts:
        if p[0] == "cap":
            _, q0, x = p
            n = len(x)
            idx = np.minimum(q0 + np.arange(n), B - 1)
            np.add.at(o, idx, x)
        else:
            sh, x = p
            o[sh:sh + len(x)] += x
    o = o[:int(np.flatnonzero(o)[-1]) + 1]
    return Chain(True, N, pi, float(idle), util, o)


def _chain_at(g, B: int, W: float, lam: float) -> Chain:
    """The chain for GPU g (latency table as planner v2 sees it), batch B, window W (0 if not windowed), at the
    per-container rate lam rounded to 3 significant figures."""
    return _chain(_family(g, B, W), _round3(lam))


def _latency(fam: int, rho: float, pool: tuple | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Step 2's tagged-request latency distribution at a stable rho: (sorted distinct values, cumulative weights).
    With pool = (real family, k, r, a_free, a_busy), step 3b's variant: fam and rho are the fast chain's, the
    request's own service uses the real table, a service phase's time to the next completion is the minimum of k
    residuals, and the phase weights are re-weighted (cached on (real family, r, k))."""
    key = (fam, rho) if pool is None else (pool[0], pool[2], pool[1])
    r = _LATS.get(key)
    if r is not None:
        return r
    ch = _chain(fam, rho)
    S, B, W = _FAM_S[fam]
    Sr = S if pool is None else _FAM_S[pool[0]][0]       # own service at the real s (step 3b change 1)
    lam = rho / 1000.0
    win = W > 0 and B > 1
    idle, pq0, omega, Z, ft = _phase_weights(fam, rho, ch.N, ch.pi)
    if pool is not None:                                 # change 3: re-weighting
        k, a_free, a_busy = pool[1], pool[3], pool[4]
        idle, pq0, omega = idle * a_free, pq0 * a_free, omega * a_busy
    sB = S[B - 1]
    sBr = Sr[B - 1]
    c = 1.0 - (np.arange(_OFFSETS) + 0.5) / _OFFSETS     # (f - v)/f at the midpoints
    vals, wts = [], []
    # own-batch latency h given Q_own requests (Q_own = B means >= B): G[Q-1, h], values hv
    if win:
        Pb, fill, fB, _, _ = ft
        hv = np.concatenate([W + Sr[:B - 1], fB[1:] + sBr, [sBr]])
        G = np.zeros((B, len(hv)))
        G[:B - 1, :B - 1] = Pb[1:, :B - 1]
        G[np.arange(B - 1), B - 1 + np.arange(B - 1)] = fill[1:]
        G[B - 1, -1] = 1.0
        # idle phase: the arrival opens a forming batch with q0 = 1
        vals.append(hv)
        wts.append(idle * G[0])
        # forming phases: (f - v) + s(b), outcome weights P * f
        wn = (pq0[1:, None] * Pb[1:, :B - 1]).sum(axis=0) * W / Z            # by b < B, f = W
        vals.append((W * c[:, None] + Sr[None, :B - 1]).ravel())
        wts.append(np.broadcast_to(wn[None, :] / _OFFSETS, (_OFFSETS, B - 1)).ravel())
        wf = pq0[1:] * fill[1:] * fB[1:] / Z                                  # fill outcomes, per q0
        vals.append((fB[None, 1:] * c[:, None] + sBr).ravel())
        wts.append(np.broadcast_to(wf[None, :] / _OFFSETS, (_OFFSETS, B - 1)).ravel())
    else:
        hv = Sr.copy()
        G = np.eye(B)
        vals.append(np.array([Sr[0]]))
        wts.append(np.array([idle]))
    # service phases
    jdx = np.arange(B - 1)
    tri = jdx[:, None] - jdx[None, :]                   # q - jj for the own-batch count Q = jj + 1 + K
    tmask = tri >= 0
    for b in range(1, B + 1):
        om = omega[b - 1]
        if not om.any():
            continue
        nz = int(np.flatnonzero(om)[-1]) + 1
        om = om[:nz]
        if pool is None:
            d = S[b - 1]
            u = (np.arange(_OFFSETS) + 0.5) * d / _OFFSETS
            res = d - u
        else:                                             # change 2: the minimum of k residuals on (0, s(b))
            p_ = (np.arange(_OFFSETS) + 0.5) / _OFFSETS
            res = Sr[b - 1] * (1.0 - (1.0 - p_) ** (1.0 / k))
            u = Sr[b - 1] * (1.0 - p_ ** (1.0 / k))
        pj = _pois_rows(lam * u)                          # [24, J]
        T = nz + pj.shape[1] - 1
        M = -(-T // B)
        tdist = np.zeros((_OFFSETS, M * B))
        for i in range(_OFFSETS):
            tdist[i, :T] = np.convolve(om, pj[i])
        tdist = tdist.reshape(_OFFSETS, M, B)             # [i, m, jj]
        base = res[:, None] + np.arange(M)[None, :] * sB
        kmean = lam * base                                # K ~ Poisson(lam (residual + m s(B)))
        if B > 1:
            pk = _pois_rows(kmean.ravel())
            if pk.shape[1] < B - 1:
                pk = np.pad(pk, ((0, 0), (0, B - 1 - pk.shape[1])))
            pk = pk[:, :B - 1].reshape(_OFFSETS, M, B - 1)
            Tm = np.where(tmask, pk[..., np.clip(tri, 0, None)], 0.0)    # [i, m, q, jj]
            Qd = np.einsum("imqj,imj->imq", Tm, tdist[..., :B - 1])
            Qfull = tdist.sum(axis=2) - Qd.sum(axis=2)
            Qall = np.concatenate([Qd, Qfull[..., None]], axis=2)       # [i, m, Q-1]
        else:
            Qall = tdist
        hw = Qall @ G                                     # [i, m, h]
        vals.append((base[..., None] + hv[None, None, :]).ravel())
        wts.append((hw / _OFFSETS).ravel())
    v = np.concatenate(vals)
    w = np.concatenate(wts)
    keep = w > 0
    v, w = v[keep], w[keep]
    o = np.argsort(v, kind="stable")
    v, w = v[o], w[o]
    uniq = np.empty(len(v), dtype=bool)
    uniq[:-1] = v[1:] != v[:-1]
    uniq[-1] = True
    cum = np.cumsum(w)[uniq]
    global _LAT_BYTES
    if _LAT_BYTES > _LAT_CAP_BYTES:
        _LATS.clear()
        _LAT_BYTES = 0
    r = _LATS[key] = (v[uniq], cum / cum[-1])
    _LAT_BYTES += r[0].nbytes + r[1].nbytes
    return r


def _erlang_c(k: int, a: float) -> float:
    """Erlang C: the probability that all k servers are busy at offered load a (1 if a >= k)."""
    if a >= k:
        return 1.0
    s, t = 1.0, 1.0
    for n in range(1, k):
        t *= a / n
        s += t
    t *= a / k
    pk = t * k / (k - a)
    return pk / (s + pk)


def _p_wait(k: int, U: float) -> float:
    """Step 3b's P_W = C(k, k U_f); U_f itself at k = 1."""
    return U if k == 1 else _erlang_c(k, k * U)


def _pooled(fam: int, k: int, r: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Step 3b: the latency distribution with k containers sharing one queue, r = round3(lam_i / k) at a rate step 3
    found stable. k = 1 is step 2 itself (V-10). The fast chain runs at k r with s(b)/k; None when it is unstable
    (its truncation would need N > 5,000), which makes the prediction inf."""
    if k == 1:
        return _latency(fam, r)
    hit = _LATS.get((fam, r, k))
    if hit is not None:
        return hit
    ff = _fast_family(fam, k)
    lam_f = k * r
    ch = _chain(ff, lam_f)
    if not ch.stable:
        return None
    U = ch.util
    pw = _p_wait(k, U)
    a_free = (1.0 - pw) / (1.0 - U) if 1.0 - U > 0 else 0.0
    a_busy = pw / U if U > 0 else 0.0
    return _latency(ff, lam_f, (fam, k, r, a_free, a_busy))


def _latency_at(g, B: int, W: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    return _latency(_family(g, B, W), _round3(lam))


def _quantile95(vals: np.ndarray, cum: np.ndarray) -> float:
    """Nearest rank: the smallest value whose cumulative weight is at least 0.95."""
    return float(vals[min(int(np.searchsorted(cum, 0.95, side="left")), len(vals) - 1)])


def _mix_p95(dists: list, ws: list[float]) -> float:
    """Step 4: the nearest-rank 95th percentile of a mixture of discrete distributions (weights normalised here)."""
    tot = float(sum(ws))
    ws = [w / tot for w in ws]
    qs = [_quantile95(v, c) for v, c in dists]
    if len(dists) == 1:
        return qs[0]

    def F(x: float) -> float:
        s = 0.0
        for (v, c), w in zip(dists, ws):
            i = int(np.searchsorted(v, x, side="right"))
            if i:
                s += w * c[i - 1]
        return s

    lo, hi = min(qs), max(qs)
    cand = np.unique(np.concatenate([v[np.searchsorted(v, lo, "left"):np.searchsorted(v, hi, "right")]
                                     for v, _ in dists]))
    a, b = 0, len(cand) - 1                               # F(cand[b]) >= 0.95 always (cand[b] = hi)
    while a < b:
        mid = (a + b) // 2
        if F(float(cand[mid])) >= 0.95:
            b = mid
        else:
            a = mid + 1
    return float(cand[a])


def _trigger(fam: int, rho: float, m: int, x: int) -> float:
    """P(O^(m) >= x): O^(m) the m-fold convolution of one container's O at rate rho; 1 when unstable. The CDF of
    O^(m) on 0..mB-1 is cached; values at or above x in any one container already make the sum >= x."""
    if x <= 0:
        return 1.0
    ch = _chain(fam, rho)
    if not ch.stable:
        return 1.0
    key = (fam, rho, m)
    cdf = _CONVS.get(key)
    B = _FAM_S[fam][1]
    if cdf is None:
        L = m * B
        base = np.zeros(L)                               # O's support can end below mB: pad with zeros
        n = min(L, len(ch.o_pmf))
        base[:n] = ch.o_pmf[:n]
        out = np.array([1.0])
        e = m
        while e:
            if e & 1:
                out = np.convolve(out, base)[:L]
            e >>= 1
            if e:
                base = np.convolve(base, base)[:L]
        cdf = _CONVS[key] = np.cumsum(out)
    if x - 1 >= len(cdf):
        raise ValueError(f"trigger at {x} beyond the cached range {len(cdf)}")
    return max(0.0, 1.0 - float(cdf[x - 1]))


def _idle_share(fam: int, lam: float, k: int) -> float:
    """I_k: the idle-phase time share of one container at lam/k; 0 when that rate is unstable (I-7)."""
    if k <= 0:
        return 0.0
    ch = _chain(fam, _round3(lam / k))
    return ch.idle if ch.stable else 0.0


def _trig_window(kind: str, dur: float, sd: float) -> float:
    """T_i (N8): sd for steady and diurnal tasks, min(dur_i, sd) for every segment of a burst-kind task."""
    return min(dur, sd) if kind == "burst" else sd


def _s_k(fam: int, lam: float, T: float, k: int, buf: int) -> int:
    """s_k = k + buf * [buffer in use at k]: in use if lam T (1 - I_k)^k >= 1."""
    if buf == 0:
        return k
    return k + (buf if lam * T * (1.0 - _idle_share(fam, lam, k)) ** k >= 1.0 else 0)


def _stable(fam: int, lam: float, m: int) -> bool:
    return m > 0 and _chain(fam, _round3(lam / m)).stable


def _search(fam: int, lam: float, T: float, buf: int, mx: int) -> int:
    """Step 3's search: s_{k_i}, for the first k (k + buf <= max) such that lam/s_k is stable and
    lam T P(O^(s_k) >= kB) < 1; if none qualifies, k_i = max - buf, s capped at max."""
    key = (fam, lam, T, buf, mx)
    r = _SEARCH.get(key)
    if r is not None:
        return r
    B = _FAM_S[fam][1]
    r = None
    for k in range(1, mx - buf + 1):
        s = _s_k(fam, lam, T, k, buf)
        if _stable(fam, lam, s) and lam * T * _trigger(fam, _round3(lam / s), s, k * B) < 1.0:
            r = s
            break
    if r is None:
        k = max(mx - buf, 1)
        r = min(mx, _s_k(fam, lam, T, k, buf))
    _SEARCH[key] = r
    return r


def _cut(fam: int, lam: float, T: float, x: int, mn: int) -> int:
    """cut_i(x): the largest c <= x such that container c is used at least once per window,
    lam T (1 - I_{c-1})^(c-1) >= 1; min if none."""
    for cc in range(x, 0, -1):
        if lam * T * (1.0 - _idle_share(fam, lam, cc - 1)) ** (cc - 1) >= 1.0:
            return cc
    return mn


_SEGS: dict = {}


def _segments_of(spec) -> tuple[list[tuple[float, float]], float]:
    """(`_segments(spec)`, `_rate(spec, -WARMUP_S)`), cached on the traffic parameters."""
    key = (spec.kind, spec.horizon_s, spec.base_rps, spec.peak_rps, tuple(map(tuple, spec.bursts)))
    r = _SEGS.get(key)
    if r is None:
        if len(_SEGS) > 1000:
            _SEGS.clear()
        r = _SEGS[key] = (_segments(spec), _rate(spec, -WARMUP_S))
    return r


def _serving(task: TaskSpec, c: Config) -> list[int | None] | None:
    """Step 3: the serving count per segment of `_segments` (None for a zero-rate segment), or None when a
    positive-rate segment is unstable at max_containers."""
    g, B = _gpu(task, c), c.max_batch_size
    fam = _family(g, B, _window(task, c))
    mn, buf, mx, sd = c.min_containers, c.buffer_containers, c.max_containers, float(c.scaledown_window_s)
    spec = task.traffic
    cs = g.cold_start_ms / 1000.0
    muB = 1000.0 * B / interp_latency(g, B)
    segs, lam_w = _segments_of(spec)

    def rise_start(lam: float, L: int) -> int:
        beta = max(0.0, lam - L * muB) * cs
        return min(mx, max(mn, math.ceil(beta / B) + buf))

    carried = rise_start(lam_w, mn) if lam_w > 0 else mn
    hist = [(0.0, max(carried, mn))]                     # (end_s, serving before the running max); w ends at 0
    prev_lam, L = lam_w, max(carried, mn)
    out: list[int | None] = []
    t0 = 0.0
    for dur, lam in segs:
        start, end = t0, t0 + dur
        t0 = end
        win = [s for e, s in hist if e > start - sd]
        if lam <= 0:
            carried = mn
            out.append(None)
            L = max([mn] + win)
            hist.append((end, mn))
            prev_lam = lam
            continue
        T = _trig_window(spec.kind, dur, sd)
        nxt = _cut(fam, lam, T, carried, mn)
        if lam > prev_lam:
            nxt = max(nxt, _cut(fam, lam, T, rise_start(lam, L), mn))
        carried = nxt
        pre = max(_search(fam, lam, T, buf, mx), carried, mn)
        if not _stable(fam, lam, pre):
            pre = next((m for m in range(pre + 1, mx + 1) if _stable(fam, lam, m)), None)
            if pre is None:
                return None
        hist.append((end, pre))
        serving = max(win + [pre])
        out.append(serving)
        L = serving
        prev_lam = lam
    return out


# ---- Spec 09 unit I (step 5): busy time and the on-demand slot triggers from the same chain.

def _busy_chain(task: TaskSpec, c: Config) -> float:
    """busy = sum_i dur_i * serving_i * U_i, U_i the chain's utilisation at lam_i / serving_i (container-s)."""
    g, B = _gpu(task, c), c.max_batch_size
    fam = _family(g, B, _window(task, c))
    serving = _serving(task, c)
    if serving is None:
        return math.inf
    busy = 0.0
    for (dur, lam), m in zip(_segments_of(task.traffic)[0], serving):
        if lam > 0:
            busy += dur * m * _chain(fam, _round3(lam / m)).util
    return busy


def _slot_triggers(task: TaskSpec, c: Config) -> list[tuple[float, float, list[float], list[float], float]]:
    """Per segment (dur, lam, ps, pu, T_i) for slots j = 1..max (step 5):
    ps_j = P(O^(m_j) >= (j - buf - 1) B), m_j = s_{j-buf-1} from step 3, and 1 for j <= buf + 1;
    pu_j = (1 - I_{j-1})^(j-1), all j - 1 lower slots busy (independence, as the buffer rule)."""
    g, B, k, buf = _gpu(task, c), c.max_batch_size, c.max_containers, c.buffer_containers
    fam = _family(g, B, _window(task, c))
    sd = float(c.scaledown_window_s)
    out = []
    for dur, lam in _segments_of(task.traffic)[0]:
        T = _trig_window(task.traffic.kind, dur, sd)
        key = (fam, lam, T, buf, k)
        hit = _SLOTS.get(key)
        if hit is not None:
            out.append((dur, lam, hit[0], hit[1], T))
            continue
        if lam <= 0:   # nothing outstanding: only the slots the buffer rule names trigger, and nothing is busy
            ps = [1.0 if j <= buf + 1 else 0.0 for j in range(1, k + 1)]
            pu = [1.0 if j == 1 else 0.0 for j in range(1, k + 1)]
        else:
            ps = []
            for j in range(1, k + 1):
                if j <= buf + 1:
                    ps.append(1.0)
                else:
                    kk = j - buf - 1
                    m = _s_k(fam, lam, T, kk, buf)
                    ps.append(_trigger(fam, _round3(lam / m), m, kk * B))
            pu = [1.0] + [(1.0 - _idle_share(fam, lam, j - 1)) ** (j - 1) for j in range(2, k + 1)]
        _SLOTS[key] = (ps, pu)
        out.append((dur, lam, ps, pu, T))
    return out


def _queue_p95(task: TaskSpec, c: Config) -> float:
    """Step 4 without the cold term: the nearest-rank p95 of the segments' step-3b latency mixture, weights
    lam_i dur_i; inf when a positive-rate segment is unstable or its fast chain needs N > 5,000."""
    _cache_guard()
    g, B = _gpu(task, c), c.max_batch_size
    W = _window(task, c)
    fam = _family(g, B, W)
    serving = _serving(task, c)
    if serving is None:
        return math.inf
    acc: dict[tuple[int, float], float] = {}
    for (dur, lam), m in zip(_segments_of(task.traffic)[0], serving):
        if lam > 0:                                      # step 3b at k = serving_i, r = round3(lam_i / k)
            kr = (m, _round3(lam / m))
            acc[kr] = acc.get(kr, 0.0) + lam * dur       # weights with the unrounded lam_i (W-8)
    if not acc:   # Ruling: no positive-rate segment; the lam -> 0 limit of step 2 (the idle phase's opener)
        return W + interp_latency(g, 1)
    key = (fam, tuple(sorted(acc.items())))
    r = _MIX.get(key)
    if r is None:
        items = sorted(acc.items())
        dists = [_pooled(fam, k, rr) for (k, rr), _ in items]
        if any(d is None for d in dists):               # a fast chain needing N > 5,000 (W-3)
            return math.inf
        r = _MIX[key] = _mix_p95(dists, [w for _, w in items])
    return r


def predict_v2(task: TaskSpec, c: Config) -> Prediction:
    g = _gpu(task, c)
    mean, peak = traffic_rates(task.traffic)
    H = float(task.traffic.horizon_s)
    n = _containers_needed(task, c)
    queue = _queue_p95(task, c)                     # spec 09 unit Q: replaces Erlang C, the residual and the fill
    if math.isinf(queue):
        return Prediction(math.inf, math.inf, math.inf)
    od_billed, od_cold, _ = _on_demand(task, c, n)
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
    busy = _busy_chain(task, c)                     # spec 09 unit I: replaces mean * H * s / (1000 * b_eff)
    # buffer containers above what min and the serving containers keep live, billed while requests
    # are outstanding (~ the whole horizon when mean > 0)
    lo, hi = c.min_containers, c.max_containers
    extra = (min(max(n + c.buffer_containers, lo), hi) - min(max(n, lo), hi)) if mean > 0 else 0
    events = {"burst": len(task.traffic.bursts), "diurnal": 1, "steady": 0}[task.traffic.kind]
    billed = (max(c.min_containers * H, busy) + extra * H
              + events * c.scaledown_window_s * max(0, n - c.min_containers))
    billed = max(billed, od_billed, busy)  # pass 2: on-demand starts and keep-alive; pass-1 terms stay a floor
    idle = max(0.0, billed - busy - od_cold)
    return Prediction(queue + cold, g.price_per_s * idle, g.price_per_s * billed)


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
