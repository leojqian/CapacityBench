"""Deterministic discrete-event simulator of one batched Modal endpoint (thesis A5; plan Task 2).

Semantics, all from thesis A5 unless marked "Ruling":

- Time is in ms. Events run in (time_ms, seq) order. Arrivals take seq 0..n-1 (they are merged from
  the sorted trace instead of being pushed on the heap), so at equal times an arrival precedes every
  other event.
- One global FIFO queue. A ready, free container opens a batch and takes up to max_batch_size
  queued requests; a full batch, or any batch when wait_ms == 0, executes at once. Otherwise new
  arrivals join the oldest open batch until it is full or wait_ms has passed since it opened.
- Ruling: when several containers are free, an arrival goes to the one that became idle most
  recently (LIFO). A5 does not fix this; LIFO is deterministic and lets the others reach the window.
- Autoscaler runs on every arrival, every batch completion, every 1000 ms tick and when a
  container's idle time reaches scaledown_window_s (IDLE_EXPIRE). Target:
  desired = clamp(ceil(outstanding/B) + (buffer if outstanding > 0 else 0), min, max).
  Below target it starts containers (ready after cold_start_ms); a ready container idle for at
  least the window is shut down while live > max(min, desired), longest-idle first.
- The clock starts at -warmup_s*1000 with min_containers warm. Only requests arriving at t >= 0
  are measured; billing, busy, cold-start and idle time count only from t = 0.
- A request not placed into a batch within timeout_ms is dropped. Ruling: drops are applied at the
  start of the first event at or after arrival + timeout_ms (before anything else at that ms),
  instead of through separate TIMEOUT_CHECK heap events. Same outcome, fewer events.
- The run ends at end = max(horizon, last request resolution). Ruling: a resolution is a completion
  or a drop (at its deadline), so containers kept up for a request that later times out are billed.
- Billing is continuous: container-ms from start request to shutdown (or end), clipped to [0, end].
  idle = (billed - busy - cold) * price.
- Optional per-container gap and handler factor (preregistration B1.4-B1.5), off unless the task sets
  `gap_model` or `handler_model`. Container k (creation order in this run, warm-up and scale-ups included) takes
  entry k of 4096-entry tables keyed by the trace seed, so configs share draws (common random numbers). Its batch
  time is latency(b) * m_k + g_k; an absent model contributes m = 1 or g = 0. A run needing more than 4096
  containers raises.
- Routing diagnostic (report only): `_simulate_run(..., routing="random")` sends an arrival to a free container picked
  uniformly from stream k = 5 of the trace seed, instead of the most recently idle one. Grading always uses "mru".
"""
from __future__ import annotations

import hashlib
import heapq
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np

from capacitybench.schema import Config, GapModel, HandlerModel, SimResult, TaskSpec, interp_latency

TICK_MS = 1000.0
TABLE_SIZE = 4096  # entries per gap / handler table; container k uses entry k
_GAP_STREAM, _HANDLER_STREAM, _ROUTING_STREAM = 3, 4, 5  # SeedSequence spawn keys (preregistration B1.1)

# Event kinds. ARRIVAL never goes on the heap (see module docstring); the rest do.
ARRIVAL, BATCH_CLOSE, BATCH_DONE, CONTAINER_READY, TICK, IDLE_EXPIRE = range(6)

_STARTING, _IDLE, _FORMING, _BUSY, _STOPPED = range(5)

_REASON_TARGET = {"drops": "served", "p95": "p95", "idle": "idle"}

_NAN = float("nan")
_INF = float("inf")


def p95(lat: np.ndarray) -> float:
    """Nearest-rank p95: the only p95 implementation in the codebase (AGENTS.md rule 3).

    Dropped requests must be passed as inf; the result is then inf, never NaN. Empty input gives 0.0.
    """
    a = np.asarray(lat, dtype=np.float64)
    if a.size == 0:
        return 0.0
    return float(np.percentile(a, 95, method="inverted_cdf"))


def _stream(trace_seed: int, k: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(trace_seed, spawn_key=(k,)))


def gap_table(gm: GapModel, trace_seed: int) -> np.ndarray:
    """4096 per-container gaps (ms) for one trace: g = clip(exp(ln median + scale * T), lo, cap), then stragglers.

    Stream 3 of the trace seed: one call for the 4096 T values, then one for 4096 straggler uniforms. Where
    u < straggler_p, g is multiplied by (1 + straggler_boost) after clipping, so a boosted gap may exceed cap_ms.
    """
    rng = _stream(trace_seed, _GAP_STREAM)
    if gm.family == "log_t":
        t = rng.standard_t(gm.df, TABLE_SIZE)
    else:
        t = rng.standard_normal(TABLE_SIZE)
    u = rng.random(TABLE_SIZE)
    g = np.clip(np.exp(np.log(gm.median_ms) + gm.scale * t), gm.lo_ms, gm.cap_ms)
    return np.where(u < gm.straggler_p, g * (1.0 + gm.straggler_boost), g)


def handler_table(hm: HandlerModel, trace_seed: int) -> np.ndarray:
    """4096 per-container handler multipliers for one trace: clip(exp(sigma_log * Z), lo, hi), stream 4."""
    z = _stream(trace_seed, _HANDLER_STREAM).standard_normal(TABLE_SIZE)
    return np.clip(np.exp(hm.sigma_log * z), hm.lo, hm.hi)


def model_tables_sha256(task: TaskSpec, trace_seed: int) -> str:
    """sha256 of the seed's float64 gap table bytes followed by its handler table bytes (absent models omitted).

    The value stored in `TaskSpec.gap_sha256`; the grader refuses to score on a mismatch.
    """
    h = hashlib.sha256()
    if task.gap_model is not None:
        h.update(gap_table(task.gap_model, trace_seed).tobytes())
    if task.handler_model is not None:
        h.update(handler_table(task.handler_model, trace_seed).tobytes())
    return h.hexdigest()


@lru_cache(maxsize=4096)
def _max_over_target(n: int) -> int:
    """Most requests (of n) that may exceed the p95 target while p95() still meets it.

    Derived from the rank p95() itself picks, so fail-fast agrees with it exactly for every n.
    """
    k = int(p95(np.arange(n, dtype=np.float64))) + 1  # 1-based rank of the order statistic used
    return n - k


def meets(task: TaskSpec, r: SimResult) -> dict[str, bool]:
    """Per-target verdict for one trace. An aborted (fail-fast) result fails its abort reason."""
    tg = task.targets
    m = {
        "p95": r.p95_ms <= tg.p95_ms,
        "served": r.served_frac >= tg.served_frac,
        "idle": r.idle_usd <= tg.idle_budget_usd,
    }
    if r.aborted and r.abort_reason is not None:
        m[_REASON_TARGET[r.abort_reason]] = False
    return m


@dataclass(frozen=True)
class SimRun:
    """Everything one simulation produced. `simulate` and `simulate_detailed` are views of this."""

    result: SimResult
    waits: np.ndarray  # per measured request, arrival order: batch execution start - arrival (ms); inf if dropped
    latencies: np.ndarray  # per measured request: completion - arrival (ms); inf if dropped; nan if unresolved (abort)
    containers: list[tuple[float, float | None, float | None]]  # (start_ms, ready_ms, stop_ms); stop None = live at end
    end_ms: float


class _Container:
    __slots__ = ("cid", "start", "ready", "stop", "warm", "state", "idle_since", "tok", "batch", "expired", "gap", "mult")

    def __init__(self, cid: int, start: float, warm: bool, gap: float = 0.0, mult: float = 1.0):
        self.cid = cid
        self.gap = gap  # g_k, ms added to every batch on this container
        self.mult = mult  # m_k, multiplier on the handler time latency(b)
        self.start = start
        self.ready = start if warm else None
        self.stop = None
        self.warm = warm
        self.state = _STARTING
        self.idle_since = start
        self.tok = 0  # bumped on every state change that invalidates pending BATCH_CLOSE / IDLE_EXPIRE
        self.batch = None
        self.expired = False


def _simulate_run(
    task: TaskSpec,
    config: Config,
    arrivals: np.ndarray,
    *,
    service: Literal["table", "exp"] = "table",
    seed: int = 0,
    fail_fast: bool = False,
    warmup_s: int = 60,
    trace_seed: int | None = None,
    routing: Literal["mru", "random"] = "mru",
) -> SimRun:
    if service not in ("table", "exp"):
        raise ValueError(f"service must be 'table' or 'exp', got {service!r}")
    if routing not in ("mru", "random"):
        raise ValueError(f"routing must be 'mru' or 'random', got {routing!r}")
    route_rng = None
    if routing == "random":
        if trace_seed is None:
            raise ValueError("routing='random' needs trace_seed (its draws come from stream 5 of the trace seed)")
        route_rng = _stream(trace_seed, _ROUTING_STREAM)
    gm, hm = task.gap_model, task.handler_model
    models = gm is not None or hm is not None
    if models:
        if service == "exp":
            raise ValueError("service='exp' cannot be combined with a gap or handler model")
        if trace_seed is None:
            raise ValueError(f"{task.task_id}: a task with a gap or handler model needs trace_seed (never a silent seed)")
        g_tab = gap_table(gm, trace_seed).tolist() if gm is not None else None
        m_tab = handler_table(hm, trace_seed).tolist() if hm is not None else None
    gpu = task.gpus[config.gpu]
    B = int(config.max_batch_size)
    W = float(config.wait_ms)
    R = 0.0 if task.rearm_ms is None else float(task.rearm_ms)  # v2 D1: a non-full batch closes at open + W + R
    mn = int(config.min_containers)
    buf = int(config.buffer_containers)
    mx = int(config.max_containers)
    sd_ms = config.scaledown_window_s * 1000.0
    cold_ms = float(gpu.cold_start_ms)
    price = float(gpu.price_per_s)
    timeout = float(task.timeout_ms)
    horizon_ms = task.traffic.horizon_s * 1000.0
    t_begin = -warmup_s * 1000.0
    if B < 1:
        raise ValueError(f"max_batch_size must be >= 1, got {B}")
    lat_tab = [0.0] + [interp_latency(gpu, b) for b in range(1, B + 1)]  # once per call

    arr = np.asarray(arrivals, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("arrivals must be a 1-D array of ms")
    N = int(arr.size)
    if N:
        if arr[0] < t_begin:
            raise ValueError(f"arrival at {arr[0]} ms precedes the warm-up start {t_begin} ms")
        if N > 1 and np.any(np.diff(arr) < 0):
            raise ValueError("arrivals must be sorted")
    first = int(np.searchsorted(arr, 0.0, side="left"))  # requests [first, N) are measured
    n = N - first
    arr_l = arr.tolist()

    rng = np.random.default_rng(seed) if service == "exp" else None
    draws: list[float] = []
    di = 0

    targets = task.targets
    p95_target = float(targets.p95_ms)
    served_target = float(targets.served_frac)
    idle_budget = float(targets.idle_budget_usd)
    allowed_over = _max_over_target(n) if (fail_fast and n) else 0
    idle_abort_usd = idle_budget * (1.0 + 1e-9) + 1e-12  # margin: abort only when certain despite rounding

    heap: list = []
    seq = N  # arrivals own seq 0..N-1
    containers: list[_Container] = []
    free: list[_Container] = []  # idle ready containers; most recently idle last
    expired: list[_Container] = []  # idle containers whose idle time reached the window
    forming: deque[_Container] = deque()  # containers with an open batch, oldest first
    q: deque[int] = deque()
    lat = [_NAN] * N
    waits = [_NAN] * N
    outstanding = 0
    n_live = 0
    live_int = 0.0  # integral of live containers over [0, live_mark]
    live_mark = 0.0
    busy_ms = 0.0  # execution time from t = 0, full batch committed at execution start
    cold_commit = 0.0  # cold-start time from t = 0, committed at container start
    n_dropped = 0
    n_over = 0  # measured requests resolved with latency > p95 target, drops included
    last_resolve = -_INF
    abort_reason = None
    t = t_begin

    def live_change(t: float, delta: int) -> None:
        nonlocal live_int, live_mark, n_live
        tt = t if t > 0.0 else 0.0
        live_int += n_live * (tt - live_mark)
        live_mark = tt
        n_live += delta

    def start_container(t: float, warm: bool) -> _Container:
        nonlocal seq, cold_commit
        k = len(containers)
        if models:
            if k >= TABLE_SIZE:
                raise ValueError(f"{task.task_id}: run needs more than {TABLE_SIZE} containers, the gap/handler table limit")
            c = _Container(k, t, warm, g_tab[k] if g_tab is not None else 0.0, m_tab[k] if m_tab is not None else 1.0)
        else:
            c = _Container(k, t, warm)
        containers.append(c)
        live_change(t, 1)
        if warm:
            become_idle(c, t)
        else:
            ce = t + cold_ms
            lo = t if t > 0.0 else 0.0
            if ce > lo:
                cold_commit += ce - lo
            heapq.heappush(heap, (ce, seq, CONTAINER_READY, c))
            seq += 1
        return c

    def become_idle(c: _Container, t: float) -> None:
        nonlocal seq
        c.state = _IDLE
        c.idle_since = t
        c.tok += 1
        free.append(c)
        heapq.heappush(heap, (t + sd_ms, seq, IDLE_EXPIRE, (c, c.tok)))
        seq += 1

    def execute(c: _Container, t: float) -> None:
        nonlocal seq, busy_ms, draws, di
        batch = c.batch
        d = lat_tab[len(batch)]
        if models:
            d = d * c.mult + c.gap
        if rng is not None:
            if di == len(draws):
                draws = rng.standard_exponential(4096).tolist()
                di = 0
            d *= draws[di]
            di += 1
        c.state = _BUSY
        e = t + d
        heapq.heappush(heap, (e, seq, BATCH_DONE, c))
        seq += 1
        lo = t if t > 0.0 else 0.0
        if e > lo:
            busy_ms += e - lo
        for j in batch:
            waits[j] = t - arr_l[j]

    def open_batch(c: _Container, batch: list, t: float) -> None:
        nonlocal seq
        c.batch = batch
        if len(batch) >= B or W <= 0.0:
            execute(c, t)
        else:
            c.state = _FORMING
            c.tok += 1
            forming.append(c)
            heapq.heappush(heap, (t + W + R, seq, BATCH_CLOSE, (c, c.tok)))
            seq += 1

    def autoscale(t: float) -> None:
        if outstanding:
            d = -(-outstanding // B) + buf
        else:
            d = 0
        if d < mn:
            d = mn
        if d > mx:
            d = mx
        if n_live < d:
            for _ in range(d - n_live):
                start_container(t, False)
            return
        floor = d if d > mn else mn
        if expired and n_live > floor:
            if len(expired) > 1:
                expired.sort(key=lambda c: (c.idle_since, c.cid))
            while expired and n_live > floor:
                c = expired.pop(0)
                c.expired = False
                c.state = _STOPPED
                c.stop = t
                c.tok += 1
                free.remove(c)
                live_change(t, -1)

    for _ in range(mn):
        start_container(t_begin, True)
    heapq.heappush(heap, (t_begin, seq, TICK, None))
    seq += 1

    ai = 0
    heappop = heapq.heappop
    while True:
        if ai < N and (not heap or arr_l[ai] <= heap[0][0]):
            t = arr_l[ai]
            kind = ARRIVAL
            payload = ai
            ai += 1
        elif heap:
            t, _, kind, payload = heappop(heap)
            if ai >= N and outstanding == 0 and t >= horizon_ms:
                break  # t >= end: nothing left can change the result
        else:
            break

        # Timeouts: requests still queued at arrival + timeout are dropped at that deadline.
        while q and arr_l[q[0]] + timeout <= t:
            j = q.popleft()
            outstanding -= 1
            dl = arr_l[j] + timeout
            if dl > last_resolve:
                last_resolve = dl
            lat[j] = _INF
            waits[j] = _INF
            if j >= first:
                n_dropped += 1
                n_over += 1
        if fail_fast and n:
            if (n - n_dropped) / n < served_target:
                abort_reason = "drops"
                break
            if n_over > allowed_over:
                abort_reason = "p95"
                break

        if kind == ARRIVAL:
            i = payload
            outstanding += 1
            if forming:
                c = forming[0]
                c.batch.append(i)
                if len(c.batch) >= B:
                    forming.popleft()
                    execute(c, t)
            elif free:
                c = free.pop() if route_rng is None else free.pop(int(route_rng.integers(len(free))))
                c.tok += 1
                if c.expired:
                    c.expired = False
                    expired.remove(c)
                open_batch(c, [i], t)
            else:
                q.append(i)
            autoscale(t)

        elif kind == BATCH_DONE:
            c = payload
            batch = c.batch
            c.batch = None
            for j in batch:
                L = t - arr_l[j]
                lat[j] = L
                if L > p95_target and j >= first:
                    n_over += 1
            outstanding -= len(batch)
            if t > last_resolve:
                last_resolve = t
            if q:
                take = B if len(q) >= B else len(q)
                open_batch(c, [q.popleft() for _ in range(take)], t)
            else:
                become_idle(c, t)
            autoscale(t)
            if fail_fast and n and n_over > allowed_over:
                abort_reason = "p95"
                break

        elif kind == BATCH_CLOSE:
            c, tok = payload
            if c.state == _FORMING and c.tok == tok:
                forming.remove(c)
                execute(c, t)

        elif kind == CONTAINER_READY:
            c = payload
            c.ready = t
            if q:
                take = B if len(q) >= B else len(q)
                open_batch(c, [q.popleft() for _ in range(take)], t)
            else:
                become_idle(c, t)

        elif kind == IDLE_EXPIRE:
            c, tok = payload
            if c.state == _IDLE and c.tok == tok:
                c.expired = True
                expired.append(c)
                autoscale(t)

        else:  # TICK
            autoscale(t)
            # Idle spend so far is a lower bound on the final idle spend while t <= end.
            if fail_fast and t >= 0.0 and (t <= horizon_ms or outstanding):
                live_now = live_int + n_live * (t - live_mark)
                if (live_now - busy_ms - cold_commit) / 1000.0 * price > idle_abort_usd:
                    abort_reason = "idle"
                    break
            nt = t + TICK_MS
            if nt < horizon_ms or outstanding or ai < N:
                heapq.heappush(heap, (nt, seq, TICK, None))
                seq += 1

    if abort_reason is not None:
        return _aborted_run(abort_reason, t, arr_l, first, lat, waits, n, n_dropped, live_int, live_mark,
                            n_live, busy_ms, cold_commit, price, containers)

    # Only reachable with max_containers < 1 (off-grid): nothing will ever serve these.
    while q:
        j = q.popleft()
        dl = arr_l[j] + timeout
        if dl > last_resolve:
            last_resolve = dl
        lat[j] = _INF
        waits[j] = _INF
        if j >= first:
            n_dropped += 1

    end = horizon_ms if horizon_ms > last_resolve else last_resolve
    billed = 0.0
    cold = 0.0
    for c in containers:
        lo = c.start if c.start > 0.0 else 0.0
        hi = c.stop if (c.stop is not None and c.stop < end) else end
        if hi > lo:
            billed += hi - lo
            if not c.warm:
                ce = c.start + cold_ms
                if ce > hi:
                    ce = hi
                if ce > lo:
                    cold += ce - lo

    lat_m = np.array(lat[first:], dtype=np.float64)
    served = lat_m[np.isfinite(lat_m)]
    billed_s = billed / 1000.0
    busy_s = busy_ms / 1000.0
    cold_s = cold / 1000.0
    idle_s = billed_s - busy_s - cold_s
    result = SimResult(
        p95_ms=p95(lat_m) if n else 0.0,
        mean_latency_ms=float(served.mean()) if served.size else 0.0,
        served_frac=(n - n_dropped) / n if n else 1.0,
        idle_usd=(idle_s if idle_s > 0.0 else 0.0) * price,
        cost_usd=billed_s * price,
        n_requests=n,
        n_dropped=n_dropped,
        billed_s=billed_s,
        busy_s=busy_s,
        cold_start_s=cold_s,
    )
    return SimRun(
        result=result,
        waits=np.array(waits[first:], dtype=np.float64),
        latencies=lat_m,
        containers=[(c.start, c.ready, c.stop) for c in containers],
        end_ms=end,
    )


def _aborted_run(reason, t, arr_l, first, lat, waits, n, n_dropped, live_int, live_mark, n_live,
                 busy_ms, cold_commit, price, containers) -> SimRun:
    """Partial statistics at the abort time. Only `aborted` and `abort_reason` are meaningful."""
    lat_m = np.array(lat[first:], dtype=np.float64)
    resolved = lat_m[~np.isnan(lat_m)]
    served = resolved[np.isfinite(resolved)]
    tt = t if t > 0.0 else 0.0
    billed_s = (live_int + n_live * (tt - live_mark)) / 1000.0
    busy_s = busy_ms / 1000.0
    cold_s = cold_commit / 1000.0
    result = SimResult(
        p95_ms=p95(resolved) if resolved.size else 0.0,
        mean_latency_ms=float(served.mean()) if served.size else 0.0,
        served_frac=(n - n_dropped) / n if n else 1.0,
        idle_usd=max(0.0, billed_s - busy_s - cold_s) * price,
        cost_usd=billed_s * price,
        n_requests=n,
        n_dropped=n_dropped,
        billed_s=billed_s,
        busy_s=busy_s,
        cold_start_s=cold_s,
        aborted=True,
        abort_reason=reason,
    )
    return SimRun(
        result=result,
        waits=np.array(waits[first:], dtype=np.float64),
        latencies=lat_m,
        containers=[(c.start, c.ready, c.stop) for c in containers],
        end_ms=t,
    )


def simulate(
    task: TaskSpec,
    config: Config,
    arrivals: np.ndarray,
    *,
    service: Literal["table", "exp"] = "table",
    seed: int = 0,
    fail_fast: bool = False,
    warmup_s: int = 60,
    trace_seed: int | None = None,
) -> SimResult:
    """Simulate `config` on one arrival trace (sorted ms, in [-warmup_s*1000, horizon)).

    service="exp" draws exponential service times with mean latency(b) from default_rng(seed); it
    exists only for the Erlang C test. fail_fast=True stops once failure is certain and returns
    aborted=True; only the oracle and acceptance use it, never grading or load_test.
    trace_seed: the seed the arrivals came from. Required (ValueError otherwise) when the task has a gap or handler
    model, whose per-container tables it keys; ignored otherwise.
    """
    return _simulate_run(
        task, config, arrivals, service=service, seed=seed, fail_fast=fail_fast, warmup_s=warmup_s,
        trace_seed=trace_seed,
    ).result


def simulate_detailed(
    task: TaskSpec,
    config: Config,
    arrivals: np.ndarray,
    *,
    service: Literal["table", "exp"] = "table",
    seed: int = 0,
    fail_fast: bool = False,
    warmup_s: int = 60,
    trace_seed: int | None = None,
) -> tuple[SimResult, np.ndarray]:
    """As `simulate`, plus per-request queue waits (ms) for measured requests; inf if dropped."""
    run = _simulate_run(
        task, config, arrivals, service=service, seed=seed, fail_fast=fail_fast, warmup_s=warmup_s,
        trace_seed=trace_seed,
    )
    return run.result, run.waits
