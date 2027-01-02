"""Task generation with acceptance filters (thesis A5; plan Task 5).

Rulings applied here (see the commit message):
- R3: acceptance step 3 checks the oracle on the task's `validation_seeds` (>= 4 of 5, no fail-fast).
  `heldout_passes` is recorded, never used to reject. Step 4 grades the baselines on held-out seeds.
- R12: one process per slot attempt (sequential `solve` inside); each attempt's rng is
  `default_rng([seed, slot.index, attempt])`; a slot's task is its lowest-numbered accepted attempt,
  so the output does not depend on scheduling. Reserves are interleaved with the main slots.
- R13: the heuristic uses batch 16; `max_containers` falls back to the grid maximum (16) and
  `min_containers` to the grid maximum (4).

The simulator, grader and oracle are reached through the `_evaluate`, `_meets`, `_grade` and `_solve`
hooks, imported lazily, so the loop logic can be tested with in-process fakes.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from capacitybench.schema import (
    GRID,
    Config,
    ConfigSpace,
    GpuOption,
    GradeResult,
    OracleResult,
    SimResult,
    Targets,
    TaskSpec,
    TrafficSpec,
    derive_seed,
    interp_latency,
)
from capacitybench.traffic import arrivals, load_profiles

REPO = Path(__file__).resolve().parent.parent
PROFILES_PATH = REPO / "data" / "profiles.json"

SCENARIOS = ("steady", "diurnal", "burst")
PROFILES = ("embed-small", "rerank-large")
TIGHTNESS = (0.6, 0.8, 1.0, 1.5)  # tightest first; a substitution moves one step right
# Slot order: the first 12 slots are the compute cut rule's {0.8, 1.0} set, so `--n 12` applies it.
SLOT_TIGHTNESS_ORDER = (0.8, 1.0, 0.6, 1.5)
MAX_ATTEMPTS = 15  # per slot and per tightness
N_SEEDS = 5
SCREEN_N = 300
SCREEN_MIN_PCT, SCREEN_MAX_PCT = 1, 40  # criterion 4: 1-40% of the grid passes
NAIVE_MAX_EFF, OVER_MAX_EFF = 0.5, 0.4  # criteria 2 and 3
N_RANDOM = 20
RESERVE_SCENARIOS = ("burst", "burst", "burst", "diurnal", "diurnal", "diurnal", "steady", "steady")
RESERVE_INDEX0 = 100  # reserve rng streams never collide with main slots
SEED_ROLES = ("oracle_seeds", "heldout_seeds", "validation_seeds")  # hashed roles
# Ruling R21: log-uniform rate ranges (rps). Burst base stays U[0, 0.2]; diurnal peak = base x U[3, 5].
RATES: dict[str, tuple[float, float]] = {
    "steady_base": (4.0, 120.0),
    "diurnal_base": (2.0, 40.0),
    "burst_peak": (20.0, 150.0),
}


# ---------------------------------------------------------------- hooks (lazy: Tasks 2-4)

def _evaluate(task: TaskSpec, config: Config, seeds: list[int], *, fail_fast: bool = False) -> list[SimResult]:
    from capacitybench.grade import evaluate

    return evaluate(task, config, seeds, fail_fast=fail_fast)


def _meets(task: TaskSpec, r: SimResult) -> dict[str, bool]:
    from capacitybench.sim import meets

    return meets(task, r)


def _grade(task: TaskSpec, raw_answer: str) -> GradeResult:
    from capacitybench.grade import grade

    return grade(task, raw_answer)


def _solve(task: TaskSpec, workers: int | None = None, exhaustive: bool = False) -> OracleResult | None:
    from capacitybench.oracle import solve

    return solve(task, workers=workers, exhaustive=exhaustive)


def _trace_ok(task: TaskSpec, r: SimResult) -> bool:
    """Every target met on one trace. An aborted (fail-fast) run is a certain failure."""
    return (not r.aborted) and all(_meets(task, r).values())


# ---------------------------------------------------------------- ids, seeds, hashes, io

def make_task_id(scenario: str, profile: str, tightness: float, attempt: int, reserve_k: int | None = None,
                 replicate: int | None = None, namespace: str | None = None) -> str:
    """v1: `{base}-a{attempt}`; v2 Amendment A: `{base}-k{replicate}-a{attempt}`. A namespace (v2b, dev rounds)
    prefixes the ID: seeds derive from the task ID only, so a fresh namespace gives fresh trace seeds."""
    base = f"{scenario}-{profile}-t{tightness}"
    if replicate is not None:
        tid = f"{base}-k{replicate}-a{attempt}"
    else:
        tid = f"{base}-a{attempt}" if reserve_k is None else f"{base}-r{reserve_k}-a{attempt}"
    return tid if namespace is None else f"{namespace}-{tid}"


def task_seeds(task_id: str) -> dict:
    """dev, oracle, held-out and validation seeds from sha256 of the task ID; all 16 distinct."""
    s = {
        "dev_seed": derive_seed(task_id, "dev", 0),
        "oracle_seeds": [derive_seed(task_id, "oracle", i) for i in range(N_SEEDS)],
        "heldout_seeds": [derive_seed(task_id, "heldout", i) for i in range(N_SEEDS)],
        "validation_seeds": [derive_seed(task_id, "validation", i) for i in range(N_SEEDS)],
    }
    flat = [s["dev_seed"], *s["oracle_seeds"], *s["heldout_seeds"], *s["validation_seeds"]]
    assert len(set(flat)) == len(flat), f"seed collision in {task_id}"
    return s


def trace_sha256(spec: TrafficSpec, seed: int) -> str:
    return hashlib.sha256(arrivals(spec, seed).tobytes()).hexdigest()


def trace_hashes(spec: TrafficSpec, seeds: dict) -> dict[int, str]:
    """sha256 of every oracle, held-out and validation trace (the grader checks them)."""
    return {s: trace_sha256(spec, s) for role in SEED_ROLES for s in seeds[role]}


def write_jsonl(path: str | Path, tasks: list[TaskSpec]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text("".join(t.model_dump_json() + "\n" for t in tasks))
    tmp.replace(p)


def append_jsonl(path: str | Path, task: TaskSpec) -> None:
    with open(path, "a") as f:
        f.write(task.model_dump_json() + "\n")
        f.flush()


def read_jsonl(path: str | Path) -> list[TaskSpec]:
    return [TaskSpec.model_validate_json(line) for line in Path(path).read_text().splitlines() if line.strip()]


@functools.lru_cache(maxsize=4)
def _load_profiles(path: str = str(PROFILES_PATH)) -> dict[str, dict[str, GpuOption]]:
    return load_profiles(path)


# ---------------------------------------------------------------- GPU roles and fixed configs

def _gpu_list(task: TaskSpec) -> list[GpuOption]:
    return [task.gpus[g] for g in task.space.gpus if g in task.gpus]


def cheapest_gpu(task: TaskSpec) -> str:
    """Lowest price_per_s (ties: space order)."""
    return min(_gpu_list(task), key=lambda g: g.price_per_s).name


def mid_gpu(task: TaskSpec) -> str:
    """The middle price_per_s."""
    gs = sorted(_gpu_list(task), key=lambda g: g.price_per_s)
    return gs[len(gs) // 2].name


def fastest_gpu(task: TaskSpec) -> str:
    """Lowest batch-32 latency."""

    def lat32(g: GpuOption) -> float:
        return interp_latency(g, 32) if max(g.latency_ms) >= 32 else math.inf

    return min(_gpu_list(task), key=lat32).name


def naive_config(task: TaskSpec) -> Config:
    return Config(gpu=cheapest_gpu(task), max_batch_size=1, wait_ms=0, min_containers=0,
                  buffer_containers=0, max_containers=16, scaledown_window_s=60)


def over_config(task: TaskSpec) -> Config:
    return Config(gpu=fastest_gpu(task), max_batch_size=32, wait_ms=20, min_containers=4,
                  buffer_containers=2, max_containers=16, scaledown_window_s=180)


def reference_config(task: TaskSpec) -> Config:
    """Sets the targets: mid GPU, batch 16, wait 20, min 1, buffer 1, max 8, scaledown 60."""
    return Config(gpu=mid_gpu(task), max_batch_size=16, wait_ms=20, min_containers=1,
                  buffer_containers=1, max_containers=8, scaledown_window_s=60)


# ---------------------------------------------------------------- heuristic and random baselines

def erlang_c(c: int, a: float) -> float:
    """Erlang C probability of waiting with c servers and offered load a (erlangs). 1 if c <= a."""
    if c <= 0 or a >= c:
        return 1.0
    if a <= 0:
        return 0.0
    b = 1.0  # Erlang B by recursion, numerically stable
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    return c * b / (c - a * (1.0 - b))


def traffic_rates(spec: TrafficSpec) -> tuple[float, float]:
    """(mean, peak) arrival rate in rps from the TrafficSpec parameters, not from a trace."""
    base = spec.base_rps
    if spec.kind == "steady":
        return base, base
    if spec.kind == "diurnal":  # mean of base + (peak-base)(1-cos)/2 over a full period
        return (base + spec.peak_rps) / 2, max(base, spec.peak_rps)
    h = float(spec.horizon_s)
    on = sum(max(0.0, min(s + d, h) - max(s, 0.0)) for s, d in spec.bursts)
    return base + (spec.peak_rps - base) * on / h, max(base, spec.peak_rps)


def heuristic_config(task: TaskSpec) -> Config:
    """A5 heuristic: cheapest GPU per unit of batch-16 throughput, batch 16, wait 20, buffer 1,
    scaledown 60; max = smallest grid value >= peak / (0.7 * mu); min = smallest grid value with
    Erlang C P(wait) <= 0.2 at the mean rate (c = 0 counts as 1). Fallbacks (R13): the grid maxima,
    16 for max and 4 for min on the A5 grid; max is raised to the smallest grid value >= min."""
    sp = task.space
    cands = [g for g in _gpu_list(task) if max(g.latency_ms) >= 16 and g.max_batch >= 16]
    gpu = min(cands, key=lambda g: g.price_per_s * interp_latency(g, 16) / 16000.0)
    mu = 16000.0 / interp_latency(gpu, 16)  # requests/s per container at batch 16
    mean, peak = traffic_rates(task.traffic)
    maxs, mins = sorted(sp.max_containers), sorted(sp.min_containers)
    max_c = next((m for m in maxs if m >= peak / (0.7 * mu)), maxs[-1])
    min_c = next((c for c in mins if erlang_c(c, mean / mu) <= 0.2), mins[-1])
    if max_c < min_c:
        max_c = next((m for m in maxs if m >= min_c), maxs[-1])
    return Config(gpu=gpu.name, max_batch_size=16, wait_ms=20, min_containers=min_c,
                  buffer_containers=1, max_containers=max_c, scaledown_window_s=60)


_VALID_CACHE: dict[tuple, tuple[Config, ...]] = {}


def _valid_configs(task: TaskSpec) -> tuple[Config, ...]:
    """The task's valid configs in enumerate() order, cached per (space, GPU caps)."""
    key = (task.space.model_dump_json(), tuple((n, g.max_batch) for n, g in sorted(task.gpus.items())))
    if key not in _VALID_CACHE:
        _VALID_CACHE[key] = tuple(task.space.enumerate(task.gpus))
    return _VALID_CACHE[key]


def random_configs(task: TaskSpec, rng: np.random.Generator, k: int = 20) -> list[Config]:
    """k uniform draws from the task's valid configs (without replacement when k <= grid size)."""
    valid = _valid_configs(task)
    idx = rng.choice(len(valid), size=k, replace=k > len(valid))
    return [valid[int(i)] for i in idx]


# ---------------------------------------------------------------- sampling

def _log_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _draw_traffic(rng: np.random.Generator, scenario: str) -> TrafficSpec:
    """Traffic draws (Ruling R21: log-uniform rate ranges, widened from the brief's so that
    containers and GPU choice matter). Rates are rounded so the rendered prompt shows the exact values."""
    if scenario == "steady":
        return TrafficSpec(kind="steady", base_rps=round(_log_uniform(rng, *RATES["steady_base"]), 2))
    if scenario == "diurnal":
        base = round(_log_uniform(rng, *RATES["diurnal_base"]), 2)
        return TrafficSpec(kind="diurnal", base_rps=base, peak_rps=round(base * float(rng.uniform(3, 5)), 2))
    if scenario == "burst":
        base = round(float(rng.uniform(0, 0.2)), 3)
        peak = round(_log_uniform(rng, *RATES["burst_peak"]), 2)
        s1, d1 = int(rng.integers(30, 91)), int(rng.integers(30, 46))
        s2, d2 = int(rng.integers(170, 231)), int(rng.integers(30, 46))
        assert s2 - (s1 + d1) >= 35  # always true for these ranges: 170 - (90 + 45) = 35
        return TrafficSpec(kind="burst", base_rps=base, peak_rps=peak, bursts=[(s1, d1), (s2, d2)])
    raise ValueError(f"unknown scenario {scenario!r}")


def sample_task(rng: np.random.Generator, scenario: str, profile: str, tightness: float, *,
                task_id: str | None = None, gpus: dict[str, GpuOption] | None = None) -> TaskSpec:
    """Draw traffic, store trace hashes, then set targets from the reference config's dev trace:
    p95_ms = tightness x reference p95; idle budget = U[0.5, 1.5] x reference idle spend."""
    gpus = gpus if gpus is not None else _load_profiles()[profile]
    tid = task_id or make_task_id(scenario, profile, tightness, 0)
    traffic = _draw_traffic(rng, scenario)
    idle_mult = float(rng.uniform(0.5, 1.5))  # independent of tightness
    seeds = task_seeds(tid)
    provisional = TaskSpec(
        task_id=tid, scenario=scenario, profile=profile, gpus=gpus, traffic=traffic,
        targets=Targets(p95_ms=math.inf, idle_budget_usd=math.inf), space=ConfigSpace(gpus=list(gpus)),
        **seeds, trace_sha256=trace_hashes(traffic, seeds),
    )
    (ref,) = _evaluate(provisional, reference_config(provisional), [seeds["dev_seed"]])
    targets = Targets(p95_ms=round(tightness * ref.p95_ms, 1) if math.isfinite(ref.p95_ms) else math.inf,
                      idle_budget_usd=round(idle_mult * ref.idle_usd, 5))
    return provisional.model_copy(update={"targets": targets})


# ---------------------------------------------------------------- acceptance

def _grade_config(task: TaskSpec, cfg: Config) -> GradeResult:
    return _grade(task, json.dumps({"config": cfg.model_dump()}))


def accept(task: TaskSpec) -> tuple[bool, dict]:
    """A5 acceptance, cheapest step first; the first failing step rejects.

    info: step (None if accepted, else "screen" | "oracle" | "validation" | "baselines"),
    grid_pass_frac, oracle (OracleResult), validation_passes, baselines, timing_s.
    Config sampling for the screen and the random baseline is seeded from the task ID, so
    accept() is a pure function of the task.
    """
    info: dict = {"step": None, "grid_pass_frac": None, "oracle": None, "validation_passes": None,
                  "baselines": {}, "timing_s": {}}
    t0 = time.perf_counter()

    def done(step: str | None, phase: str) -> tuple[bool, dict]:
        info["timing_s"][phase] = round(time.perf_counter() - t0, 3)
        info["step"] = step
        return step is None, info

    # 1. Screen (criterion 4): 300 random valid configs on one oracle seed, fail-fast.
    seed0 = task.oracle_seeds[0]
    screen = random_configs(task, np.random.default_rng(derive_seed(task.task_id, "screen", 0)), SCREEN_N)
    passes = sum(_trace_ok(task, _evaluate(task, c, [seed0], fail_fast=True)[0]) for c in screen)
    info["grid_pass_frac"] = passes / SCREEN_N
    if not (SCREEN_MIN_PCT * SCREEN_N <= 100 * passes <= SCREEN_MAX_PCT * SCREEN_N):
        return done("screen", "screen")
    info["timing_s"]["screen"] = round(time.perf_counter() - t0, 3)

    # 2. Oracle (sequential inside this process; generation parallelizes across attempts).
    oracle = _solve(task, workers=1)
    info["timing_s"]["oracle"] = round(time.perf_counter() - t0, 3)
    if oracle is None:
        return done("oracle", "oracle")
    info["oracle"] = oracle

    # 3. Oracle robustness (criterion 1, Ruling R3): validation seeds, full simulations.
    vres = _evaluate(task, oracle.config, task.validation_seeds)
    info["validation_passes"] = sum(_trace_ok(task, r) for r in vres)
    if info["validation_passes"] < 4:
        return done("validation", "validation")
    info["timing_s"]["validation"] = round(time.perf_counter() - t0, 3)

    # 4. Baselines (criteria 2 and 3), graded like answers on the held-out seeds.
    task_o = task.model_copy(update={"oracle": oracle})
    naive = _grade_config(task_o, naive_config(task))
    over = _grade_config(task_o, over_config(task))
    info["baselines"] = {"naive": naive.model_dump(), "over": over.model_dump()}
    naive_ok = (not naive.passed) or naive.efficiency <= NAIVE_MAX_EFF
    over_ok = (not over.passed) or over.efficiency <= OVER_MAX_EFF
    if not (naive_ok and over_ok):
        return done("baselines", "baselines")
    info["baselines"]["heuristic"] = _grade_config(task_o, heuristic_config(task)).model_dump()
    rand = [_grade_config(task_o, c)
            for c in random_configs(task, np.random.default_rng(derive_seed(task.task_id, "random", 0)), N_RANDOM)]
    info["baselines"]["random"] = {
        "mean_score": float(np.mean([r.score for r in rand])),
        "pass_rate": float(np.mean([r.passed for r in rand])),
        "n": N_RANDOM,
    }
    return done(None, "baselines")


# ---------------------------------------------------------------- slots and the loop

@dataclass(frozen=True)
class Slot:
    index: int  # rng stream id: default_rng([seed, index, attempt])
    scenario: str
    profile: str
    tightness: float  # the slot's own tightness; attempts may move looser
    reserve_k: int | None = None
    replicate: int | None = None  # v2: replicate k of a v1 slot combination
    namespace: str | None = None  # v2b: task-ID prefix (v2b, dev<N>), so every namespace has its own seeds

    @property
    def name(self) -> str:
        base = f"{self.scenario}-{self.profile}-t{self.tightness}"
        if self.replicate is not None:
            base = f"{base}-k{self.replicate}"
        base = base if self.reserve_k is None else f"{base}-r{self.reserve_k}"
        return base if self.namespace is None else f"{self.namespace}-{base}"

    @property
    def levels(self) -> tuple[float, ...]:
        return (self.tightness, *(t for t in TIGHTNESS if t > self.tightness))

    @property
    def n_attempts(self) -> int:
        return MAX_ATTEMPTS * len(self.levels)

    def attempt_tightness(self, a: int) -> float:
        return self.levels[a // MAX_ATTEMPTS]

    def task_id(self, a: int) -> str:
        return make_task_id(self.scenario, self.profile, self.attempt_tightness(a), a, self.reserve_k,
                            self.replicate, self.namespace)


def main_slots(n: int = 24) -> list[Slot]:
    combos = [(t, sc, pr) for t in SLOT_TIGHTNESS_ORDER for sc in SCENARIOS for pr in PROFILES]
    if not 1 <= n <= len(combos):
        raise ValueError(f"n must be in 1..{len(combos)}")
    return [Slot(i, sc, pr, t) for i, (t, sc, pr) in enumerate(combos)][:n]


def main_slots_v2(replicates: int = 4) -> list[Slot]:
    """v2: `replicates` copies of the 24 v1 slot combinations; indices 200+ are disjoint from v1."""
    base = main_slots(24)
    return [Slot(200 + k * len(base) + j, b.scenario, b.profile, b.tightness, replicate=k)
            for k in range(replicates) for j, b in enumerate(base)]


def reserve_slots() -> list[Slot]:
    """8 reserves: 3 burst, 3 diurnal, 2 steady, alternating profiles, starting at tightness 0.6."""
    return [Slot(RESERVE_INDEX0 + k, sc, PROFILES[k % 2], TIGHTNESS[0], reserve_k=k)
            for k, sc in enumerate(RESERVE_SCENARIOS)]


def _resolve(results: dict[int, bool], n_attempts: int) -> tuple[str, int | None]:
    """The lowest-numbered accepted attempt wins, once every lower attempt has been rejected."""
    for a in range(n_attempts):
        if a not in results:
            return "pending", None
        if results[a]:
            return "accepted", a
    return "empty", None


def _run_attempt(job: dict) -> dict:
    """One slot attempt, run in a worker process: sample (job["sampler"], default the v1 `sample_task`), then
    accept. A sampler must be a module-level function so it pickles into the worker."""
    slot: Slot = job["slot"]
    a: int = job["attempt"]
    t0 = time.perf_counter()
    tight = slot.attempt_tightness(a)
    rec: dict = {"slot": slot.name, "slot_index": slot.index, "attempt": a, "task_id": slot.task_id(a),
                 "tightness": tight, "accepted": False, "step": None}
    try:
        rng = np.random.default_rng([job["seed"], slot.index, a])
        task = (job.get("sampler") or sample_task)(rng, slot.scenario, slot.profile, tight, task_id=rec["task_id"])
        rec["targets"] = task.targets.model_dump()
        if not (math.isfinite(task.targets.p95_ms) and task.targets.idle_budget_usd > 0):
            rec["step"] = "reference"
        else:
            ok, info = accept(task)
            o = info["oracle"]
            rec.update(accepted=ok, step=info["step"], grid_pass_frac=info["grid_pass_frac"],
                       validation_passes=info["validation_passes"], timing_s=info["timing_s"],
                       heldout_passes=o.heldout_passes if o else None,
                       oracle_evaluated=o.evaluated if o else None)
            if ok:
                rec["task"] = task.model_copy(update={
                    "oracle": o, "baselines": info["baselines"], "reserve": slot.reserve_k is not None,
                    "substituted_from": slot.name if tight != slot.tightness else None,
                })
    except Exception as e:  # recorded and counted; never silently accepted
        rec.update(step="error", error=f"{type(e).__name__}: {e}")
    rec["wall_s"] = round(time.perf_counter() - t0, 3)
    return rec


class _InlineExecutor:
    """Runs each job at submit time; used for workers=1 and for tests (monkeypatches apply)."""

    def submit(self, fn, *args, **kwargs) -> Future:
        f: Future = Future()
        try:
            f.set_result(fn(*args, **kwargs))
        except BaseException as e:  # pragma: no cover
            f.set_exception(e)
        return f

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        pass


@dataclass
class SlotOutcome:
    slot: Slot
    task: TaskSpec | None = None
    attempts: int = 0  # attempts up to and including the winner (all of them if empty)
    evaluated: int = 0  # attempts actually run, including speculative ones
    results: dict[int, bool] = field(default_factory=dict)
    tasks: dict[int, TaskSpec] = field(default_factory=dict)
    inflight: set[int] = field(default_factory=set)
    next_attempt: int = 0
    status: str = "pending"


def run_slots(slots: list[Slot], seed: int, workers: int | None = None,
              on_resolved: Callable[[SlotOutcome], None] | None = None,
              on_attempt: Callable[[dict], None] | None = None,
              sampler: Callable | None = None) -> list[SlotOutcome]:
    """Fill every slot. Priority is list order; idle workers go to the slot with the fewest
    attempts in flight (ties: list order), so attempts for many slots run at once."""
    workers = workers or os.cpu_count() or 1
    assert len({s.index for s in slots}) == len(slots), "slot indexes must be unique"
    states = [SlotOutcome(slot=s) for s in slots]
    by_index = {st.slot.index: st for st in states}
    executor = _InlineExecutor() if workers == 1 else ProcessPoolExecutor(workers)
    inflight: dict[Future, tuple[int, int]] = {}

    def launchable(st: SlotOutcome) -> bool:
        if st.status != "pending" or st.next_attempt >= st.slot.n_attempts:
            return False
        return not any(ok for a, ok in st.results.items() if a < st.next_attempt)

    try:
        while any(st.status == "pending" for st in states):
            while len(inflight) < workers:
                cands = [(len(st.inflight), rank) for rank, st in enumerate(states) if launchable(st)]
                if not cands:
                    break
                st = states[min(cands)[1]]
                a = st.next_attempt
                st.next_attempt += 1
                st.inflight.add(a)
                fut = executor.submit(_run_attempt, {"slot": st.slot, "attempt": a, "seed": seed,
                                                     "sampler": sampler})
                inflight[fut] = (st.slot.index, a)
            if not inflight:
                break
            done, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
            for fut in sorted(done, key=lambda f: inflight[f]):
                idx, a = inflight.pop(fut)
                rec = fut.result()
                st = by_index[idx]
                st.inflight.discard(a)
                st.evaluated += 1
                st.results[a] = bool(rec["accepted"])
                if rec["accepted"]:
                    st.tasks[a] = rec.pop("task")
                if on_attempt:
                    on_attempt(rec)
                if st.status == "pending":
                    status, win = _resolve(st.results, st.slot.n_attempts)
                    if status != "pending":
                        st.status = status
                        st.attempts = win + 1 if win is not None else st.slot.n_attempts
                        st.task = st.tasks.get(win) if win is not None else None
                        if on_resolved:
                            on_resolved(st)
    finally:
        if isinstance(executor, ProcessPoolExecutor):
            procs = list((getattr(executor, "_processes", None) or {}).values())  # None after shutdown
            executor.shutdown(wait=False, cancel_futures=True)
            for p in procs:
                p.terminate()  # speculative attempts of resolved slots: their results are unused
    return states


def _interleave(main: list[Slot], reserves: list[Slot]) -> list[Slot]:
    """Priority order: one reserve after every 3 main slots."""
    out, r = [], list(reserves)
    for i, s in enumerate(main):
        out.append(s)
        if i % 3 == 2 and r:
            out.append(r.pop(0))
    return out + r


def generate(main: list[Slot], reserves: list[Slot], *, seed: int, out: str | Path,
             reserve_out: str | Path | None = None, workers: int | None = None,
             log_path: str | Path | None = None, echo: Callable[[str], None] | None = None,
             sampler: Callable | None = None) -> dict:
    """Run the loop, appending each task to its file as its slot resolves, then rewrite each file
    sorted by slot order (deterministic)."""
    echo = echo or (lambda s: print(s, file=sys.stderr, flush=True))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("")
    if reserves:
        assert reserve_out is not None
        Path(reserve_out).write_text("")
    log_f = open(log_path, "w") if log_path else None
    t_start = time.perf_counter()

    def on_attempt(rec: dict) -> None:
        if log_f:
            log_f.write(json.dumps(rec, default=str) + "\n")
            log_f.flush()
        el = time.perf_counter() - t_start
        msg = "ACCEPT" if rec["accepted"] else f"reject@{rec['step']}"
        extra = f" err={rec['error']}" if rec.get("error") else ""
        echo(f"[{el:7.1f}s] {rec['task_id']:<34} {msg:<18} frac={rec.get('grid_pass_frac')} "
             f"wall={rec['wall_s']}s{extra}")

    def on_resolved(st: SlotOutcome) -> None:
        el = time.perf_counter() - t_start
        if st.task is not None:
            append_jsonl(reserve_out if st.slot.reserve_k is not None else out, st.task)
            echo(f"[{el:7.1f}s] SLOT {st.slot.name}: {st.task.task_id} (attempts={st.attempts})")
        else:
            echo(f"[{el:7.1f}s] SLOT {st.slot.name}: EMPTY after {st.attempts} attempts")

    try:
        states = run_slots(_interleave(main, reserves), seed=seed, workers=workers,
                           on_resolved=on_resolved, on_attempt=on_attempt, sampler=sampler)
    finally:
        if log_f:
            log_f.close()
    by_index = {st.slot.index: st for st in states}
    main_tasks = [by_index[s.index].task for s in main if by_index[s.index].task is not None]
    write_jsonl(out, main_tasks)
    res_tasks = [by_index[s.index].task for s in reserves if by_index[s.index].task is not None]
    if reserves:
        write_jsonl(reserve_out, res_tasks)
    return {"wall_s": round(time.perf_counter() - t_start, 1), "main": len(main_tasks),
            "reserve": len(res_tasks), "states": states}


# ---------------------------------------------------------------- check and oracle answers

def check(path: str | Path, echo: Callable[[str], None] = print) -> int:
    """Report coverage, diversity, substitutions, hashes and oracle held-out passes. 0 = no problems."""
    tasks = read_jsonl(path)
    problems: list[str] = []
    echo(f"{len(tasks)} tasks in {path} ({sum(t.reserve for t in tasks)} reserve)")
    echo("by scenario/profile/tightness: " + ", ".join(
        f"{k}={v}" for k, v in sorted(Counter((t.scenario, t.profile, t.task_id.split('-t')[-1].split('-')[0])
                                             for t in tasks).items())))
    with_o = [t for t in tasks if t.oracle is not None]
    for t in tasks:
        if t.oracle is None:
            problems.append(f"{t.task_id}: no oracle")
    # Coverage: reported, never resampled.
    gpu_counts = Counter(t.oracle.config.gpu for t in with_o)
    all_gpus = list(dict.fromkeys(g for t in tasks for g in t.space.gpus))
    echo("oracle GPU distribution: " + ", ".join(f"{g}={gpu_counts.get(g, 0)}" for g in all_gpus))
    missing = [g for g in all_gpus if gpu_counts.get(g, 0) == 0]
    if missing:
        echo(f"  GPU never chosen by an oracle (reported, not resampled): {missing}")
    # Diversity.
    cfgs = Counter(t.oracle.config for t in with_o)
    echo(f"distinct oracle configs: {len(cfgs)} of {len(with_o)}")
    if cfgs:
        top, n_top = cfgs.most_common(1)[0]
        echo(f"  most common config ({n_top}x): {top.model_dump()}")
    for knob in ["gpu", *GRID]:
        c = Counter(getattr(t.oracle.config, knob) for t in with_o)
        echo(f"  {knob}: " + ", ".join(f"{v}={n}" for v, n in c.most_common()))
    # Substitutions.
    subs = [t for t in tasks if t.substituted_from]
    echo(f"substitutions: {len(subs)}")
    for t in subs:
        echo(f"  {t.substituted_from} -> {t.task_id}")
    # Seeds and trace hashes.
    n_checked = 0
    for t in tasks:
        flat = [t.dev_seed, *t.oracle_seeds, *t.heldout_seeds, *t.validation_seeds]
        if len(set(flat)) != len(flat):
            problems.append(f"{t.task_id}: seeds not distinct")
        if len(t.validation_seeds) != N_SEEDS:
            problems.append(f"{t.task_id}: {len(t.validation_seeds)} validation seeds")
        for s in [*t.oracle_seeds, *t.heldout_seeds, *t.validation_seeds]:
            if s not in t.trace_sha256:
                problems.append(f"{t.task_id}: no trace hash for seed {s}")
            elif t.trace_sha256[s] != trace_sha256(t.traffic, s):
                problems.append(f"{t.task_id}: trace hash mismatch for seed {s}")
            else:
                n_checked += 1
    echo(f"trace-hash check: {n_checked} traces match; "
         f"{sum('trace hash' in p for p in problems)} missing or mismatched")
    # Gap/handler table hashes (preregistration B1.4): only tasks that carry a model.
    model_tasks = [t for t in tasks if t.gap_model is not None or t.handler_model is not None]
    if model_tasks:
        from capacitybench import sim

        n_gap = 0
        for t in model_tasks:
            for s in [t.dev_seed, *t.oracle_seeds, *t.heldout_seeds, *t.validation_seeds]:
                if s not in t.gap_sha256:
                    problems.append(f"{t.task_id}: no gap hash for seed {s}")
                elif t.gap_sha256[s] != sim.model_tables_sha256(t, s):
                    problems.append(f"{t.task_id}: gap hash mismatch for seed {s}")
                else:
                    n_gap += 1
        echo(f"gap-hash check: {n_gap} seeds match; {sum('gap hash' in p for p in problems)} missing or mismatched")
    # Oracle held-out passes (R3: reported, not an acceptance requirement).
    hp = [t.oracle.heldout_passes for t in with_o]
    if hp:
        n_ok = sum(p >= 4 for p in hp)
        echo(f"oracle held-out pass rate: {n_ok}/{len(hp)} tasks with >= 4 of 5; "
             f"mean {np.mean(hp):.2f} of 5 traces; histogram {dict(sorted(Counter(hp).items()))}")
        for t in with_o:
            if t.oracle.heldout_passes < 4:
                echo(f"  below 4: {t.task_id} heldout_passes={t.oracle.heldout_passes}")
    # Baselines.
    for t in tasks:
        if set(t.baselines) != {"naive", "over", "heuristic", "random"}:
            problems.append(f"{t.task_id}: baselines {sorted(t.baselines)}")
    if tasks and not any("baselines" in p for p in problems):
        def rate(key: str, f: str) -> float:
            return float(np.mean([t.baselines[key][f] for t in tasks]))
        echo(f"baselines: naive pass {rate('naive', 'passed'):.2f} score {rate('naive', 'score'):.3f}; "
             f"over pass {rate('over', 'passed'):.2f} score {rate('over', 'score'):.3f}; "
             f"heuristic pass {rate('heuristic', 'passed'):.2f} score {rate('heuristic', 'score'):.3f}; "
             f"random pass {rate('random', 'pass_rate'):.2f} score {rate('random', 'mean_score'):.3f}")
    echo(f"problems: {len(problems)}")
    for p in problems:
        echo(f"  {p}")
    return 1 if problems else 0


def write_oracle_answers(tasks: list[TaskSpec], path: str | Path) -> None:
    """One {"task_id", "answer"} line per task; answer is a full Answer JSON string (R14)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"task_id": t.task_id, "answer": json.dumps({"config": t.oracle.config.model_dump()})})
             for t in tasks if t.oracle is not None]
    p.write_text("".join(line + "\n" for line in lines))


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m capacitybench.generate")
    ap.add_argument("--n", type=int, default=24, help="main slots; 12 = the cut rule's {0.8, 1.0} set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/tasks.jsonl")
    ap.add_argument("--reserve-out", default="data/reserve.jsonl")
    ap.add_argument("--no-reserve", action="store_true", help="skip the 8 reserve tasks")
    ap.add_argument("--replicates", type=int, default=None,
                    help="v2: K replicates of the 24 v1 slot combinations (implies --no-reserve)")
    ap.add_argument("--workers", type=int, default=None, help="default os.cpu_count()")
    ap.add_argument("--log", default=None, help="per-attempt JSONL log")
    ap.add_argument("--force", action="store_true",
                    help="allow overwriting an existing, non-empty --out / --reserve-out")
    ap.add_argument("--check", default=None, metavar="TASKS_JSONL", help="report on a task file and exit")
    ap.add_argument("--oracle-answers", default=None, metavar="OUT",
                    help="with --check: write the oracle answers of the checked file")
    args = ap.parse_args(argv)
    if args.check:
        rc = check(args.check)
        if args.oracle_answers:
            write_oracle_answers(read_jsonl(args.check), args.oracle_answers)
        return rc
    if args.replicates is not None:
        args.no_reserve = True
    reserves = [] if args.no_reserve else reserve_slots()
    if not args.force:
        for f in [args.out] + ([] if args.no_reserve else [args.reserve_out]):
            if Path(f).exists() and Path(f).stat().st_size > 0:
                print(f"error: refusing to overwrite existing non-empty {f}. The frozen task set is verified "
                      f"by its sha256 and `--check`, never by regenerating it. Pass --force only to "
                      f"deliberately replace the file.", file=sys.stderr)
                return 2
    slots = main_slots_v2(args.replicates) if args.replicates is not None else main_slots(args.n)
    summary = generate(slots, reserves, seed=args.seed, out=args.out,
                       reserve_out=args.reserve_out, workers=args.workers, log_path=args.log)
    print(f"done in {summary['wall_s']} s: {summary['main']} main tasks, {summary['reserve']} reserve tasks",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
