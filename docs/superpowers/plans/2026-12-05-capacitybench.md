# CapacityBench Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **New to this repo?** Read [`AGENTS.md`](../../../AGENTS.md) first. It covers the reading order, the shorthand used here (A1–A10, H1–H6, G1–G3, P1–P3), how to claim a task, and the rules you must not break.

**Goal:** Ship CapacityBench as specified in `docs/thesis.md`: 24 validated tasks, a deterministic grader CLI, an Inspect task with `oneshot` and `loadtest` modes, results for 4–5 models, and a write-up.

**Architecture:** The core is pure Python with no framework dependency (`schema` → `traffic` → `sim` → `grade` / `oracle` → `generate`), so the hosted platform can run `grade.py` directly on JSONL. A thin Inspect AI layer, `inspect_task.py`, handles model calls, the tool loop and logs. `analysis/report.py` turns Inspect logs into tables and figures.

**Tech Stack:** Python ≥ 3.11 (the run venv is Python 3.11.12), numpy (**pinned to an exact version** in `pyproject.toml`), pydantic v2, inspect-ai, pytest, matplotlib; `modal` for GPU measurement and calibration (Task 1b, Task 9).

**Spec:** `docs/thesis.md` (sections A1–A10 are referenced below)

## Global Constraints

- **Grid values exactly as in A5,** unless the G1 shrink rule (A8) fixes `buffer_containers = 0` and `scaledown_window_s = 60`. If it does, record that in A8.
  - `max_batch_size` {1,4,16,32}
  - `wait_ms` {0,20,50,100}
  - `min_containers` {0,1,2,4}
  - `buffer_containers` {0,1,2}
  - `max_containers` {4,8,16}
  - `scaledown_window_s` {10,60,180}
- **Traffic and timing constants:** horizon 300 s measured, after a **60 s warm-up** (`warmup_s = 60`); `timeout_ms` 30000; served-fraction floor 0.995; autoscaler tick 1000 ms.
  - `min_containers` are warm at t = −60 s.
  - Only requests arriving at t ≥ 0 count toward p95, drops and n. Billing and idle spend count only from t = 0.
  - Unit tests pass `warmup_s=0`.
  - See thesis A5 for why: without it, the t = 0 cold start distorts steady tasks.
- **Pass and seed rules:** a pass is ≥ 4 of 5 held-out traces. Seeds per task: 1 dev, 5 oracle, 5 validation, 5 held-out, all disjoint, derived from `task_id`:
  - seed = `schema.derive_seed(task_id, role, i)`, a 10-digit number from sha256 of `f"{task_id}:{role}:{i}"`, with `role` one of `dev`, `oracle`, `validation`, `heldout`;
  - never Python's `hash()`, which is salted per process and would break reproducibility;
  - the generator asserts that a task's 16 seeds are distinct.
- **What each seed set is for:** dev for `load_test`; oracle for choosing the oracle; validation only for accepting a task (the oracle's ≥ 4-of-5 robustness check); held-out only for grading and for recording the oracle's held-out cost and passes. Held-out results never accept or reject a task's oracle. If they did, "the oracle passes held-out" would be true by construction, and the held-out set would be tilted toward the oracle.
- **Score and agent limits:**
  - `score = pass × min(1, oracle_heldout_cost / agent_heldout_cost)`
  - Both costs are means over the 5 held-out traces. The numerator is `OracleResult.heldout_cost_usd`, never `oracle_cost_usd`, which is the oracle-seed mean the search uses.
  - `load_test` budget 8; message limit 30 (`loadtest`) or 6 (`oneshot`); 3 epochs, fewer if the full run launches late (thesis A8).
- **Determinism:** same inputs give byte-identical `SimResult`. Events are ordered by `(time_ms, seq)`.
- **Grading process:** no LLM anywhere in grading. Tasks and grader are frozen (git tag `frozen-v1` plus the sha256 of `data/tasks.jsonl` in the README) before scored runs.
  - **Frozen at the tag:** `data/tasks.jsonl`, `data/profiles.json`, `pyproject.toml`, `models.txt`, and `capacitybench/{schema,traffic,sim,grade,prompts,inspect_task}.py`.
  - After the tag, any change to these needs the team's agreement, a new tag, and a disclosure in A9.
- **Never shown to the agent:** held-out, oracle and validation seeds; the oracle config.
- **Priorities.** P1, P2 and P3 are the three people; priorities use words, never "P" labels:
  - **must:** required before the G2 freeze.
  - **required-late:** required, but runs after the full run is launched.
  - **stretch:** only if everything above is done.
- **p95 is nearest-rank:** `np.percentile(lat, 95, method="inverted_cdf")`, with dropped requests as `inf`. Never use NumPy's default interpolation. With it, fail-fast is inexact (2,682 of 2,980 trace sizes mismatched in a sweep), and drops can give NaN (A6).
- **Buffer only while active:** `desired = clamp(ceil(outstanding/b) + (buffer_containers if outstanding > 0 else 0), min_containers, max_containers)`. With no traffic, the count falls to `min_containers` after `scaledown_window_s` (A5; Modal docs).
- **Reproducible traces:** each task stores `trace_sha256` for every oracle and held-out seed. `grade` refuses to score on a mismatch.
- **Modal budget:** $280 of credits; expected spend $12–42 (Task 1b under $1, calibration under $2, open-weight serving $10–30, GPU spot check $1–9).
  - **Caps, per activity:** GPU measurement $10, calibration $10, serving open-weight models for the runs $60, GPU spot check $30, oracle fan-out $20.
  - **Total stop:** total spend over $120 stops all non-required Modal work. The caps add up to $130, so this stop overrides them.
  - Every Modal function sets `timeout=`.
  - Run `scripts/modal_teardown.sh` after every Modal session, and check `modal app list` at each gate. An app left deployed with `min_containers > 0` bills every second.
- **Profiles:** per-item latency `latency(b)/b` must be non-increasing in `b` for every GPU, including at the interpolated sizes the simulator uses. The oracle's bound depends on it.
- **Oracle bound (A6):** `LB = price · max(min_containers · horizon_s, 0.8 · 0.995 · n_min · latency(b)/b / 1000)`.
  - `b = max_batch_size`.
  - `n_min` is the smallest **measured** arrival count (t ≥ 0) over the oracle seeds. Warm-up arrivals are not billed, so counting them would raise the bound above the true cost and invalidate it.

## Review Focus

1. **Malformed answers.** JSON inside prose or code fences still parses, and string numbers are coerced. Missing or extra keys, values outside the grid, and text with no parseable JSON object give `valid=False`, score 0, never an exception. Tested in Task 3.
2. **Infeasible configs** (`max_containers < min_containers`, batch above the GPU cap) in answers *or* `load_test` calls: rejected with a message, and they use no budget. Tested in Tasks 3 and 6.
3. **Pathological overload** (`max_containers=4` under a 40 rps burst on the slowest GPU): the simulation finishes in < 2 s, drops by timeout, and never hangs. Tested in Task 2.
4. **Same-timestamp events and idle exactly at `scaledown_window_s`**: ordering is deterministic and the boundary is inclusive (shut down at ≥ window). Tested in Task 2.
5. **Budget exhaustion and repeated `load_test` calls**: the 9th valid call returns `"budget exhausted"` without simulating. Tested in Task 6.
6. **p95 at the 5% boundary** (6 of 110 requests just over target; 2 of 21 dropped): p95 is above target and fail-fast agrees; drops give `inf`, never NaN. Tested in Task 2.
7. **Idle buffer**: with no outstanding requests, buffer containers shut down after `scaledown_window_s`. Zero traffic with `buffer_containers=2`, `min_containers=0` costs $0. Tested in Task 2.
8. **Infeasible generation slots**: generation terminates when a slot never yields an oracle. Tested in Task 5.

---

### Shared interfaces: `capacitybench/schema.py` (part of Task 1, pushed by 13:45 so everyone codes against it)

```python
class GpuOption(BaseModel, frozen=True):
    name: str; price_per_s: float; cold_start_ms: int; max_batch: int
    latency_ms: dict[int, float]          # keys 1,2,4,8,16,32,64 (≤ max_batch)
class TrafficSpec(BaseModel, frozen=True):
    kind: Literal["steady", "diurnal", "burst"]; horizon_s: int = 300
    base_rps: float; peak_rps: float = 0.0; bursts: list[tuple[int, int]] = []  # (start_s, dur_s)
class Targets(BaseModel, frozen=True):
    p95_ms: float; served_frac: float = 0.995; idle_budget_usd: float
class Config(BaseModel, frozen=True):
    gpu: str; max_batch_size: int; wait_ms: int; min_containers: int
    buffer_containers: int; max_containers: int; scaledown_window_s: int
class ConfigSpace(BaseModel, frozen=True):   # defaults = Global Constraints grid
    gpus: list[str]; max_batch_size: list[int]; wait_ms: list[int]; min_containers: list[int]
    buffer_containers: list[int]; max_containers: list[int]; scaledown_window_s: list[int]
    def validate_config(self, c: Config, gpus: dict[str, GpuOption]) -> str | None: ...  # None = ok, else reason
    def enumerate(self, gpus: dict[str, GpuOption]) -> Iterator[Config]: ...           # valid configs only
class SimResult(BaseModel, frozen=True):
    p95_ms: float; mean_latency_ms: float; served_frac: float; idle_usd: float; cost_usd: float
    # mean_latency_ms covers served requests only. No measured requests: p95_ms = 0, mean_latency_ms = 0, served_frac = 1.0
    n_requests: int; n_dropped: int; billed_s: float; busy_s: float; cold_start_s: float
    aborted: bool = False                 # True only when fail_fast stopped the run (failure certain)
    abort_reason: Literal["drops", "p95", "idle"] | None = None   # set iff aborted; for debugging
class OracleResult(BaseModel, frozen=True):
    config: Config; oracle_cost_usd: float; heldout_cost_usd: float; heldout_passes: int; evaluated: int
    # oracle_cost_usd: mean over the oracle seeds (the search uses it). heldout_cost_usd: mean over the held-out seeds (the score uses it)
class TaskSpec(BaseModel, frozen=True):
    task_id: str; scenario: str; profile: str; gpus: dict[str, GpuOption]
    traffic: TrafficSpec; targets: Targets; space: ConfigSpace; timeout_ms: int = 30000
    dev_seed: int; oracle_seeds: list[int]; heldout_seeds: list[int]
    validation_seeds: list[int] = []     # acceptance only: the oracle's ≥ 4-of-5 robustness check (Task 5)
    trace_sha256: dict[int, str] = {}    # seed → sha256 of arrivals(spec, seed).tobytes(), oracle + held-out seeds
    oracle: OracleResult | None = None; baselines: dict[str, dict] = {}   # keys "naive", "over", "heuristic", "random" (Task 5)
    reserve: bool = False; substituted_from: str | None = None   # G2 reserve pool; slot substitution note
class Answer(BaseModel, frozen=True):
    config: Config; predicted_p95_ms: float | None = None
    predicted_cost_usd: float | None = None; predicted_pass: bool | None = None
class GradeResult(BaseModel, frozen=True):
    valid: bool; error: str | None; passes: int; passed: bool; mean_cost_usd: float | None   # the answer's held-out mean cost
    efficiency: float; score: float; violations: dict[str, int]   # keys "p95","served","idle"
    overclaim: bool | None; p95_rel_error: float | None; cost_rel_error: float | None

def interp_latency(gpu: GpuOption, b: int) -> float: ...  # linear interpolation over gpu.latency_ms; exact at table sizes
def derive_seed(task_id: str, role: str, i: int) -> int: ... # 10-digit, sha256-based; roles dev, oracle, validation, heldout
```

All models use `ser_json_inf_nan="constants"`, so an infinite p95 survives a JSON round trip. `Config` and `Answer` forbid extra keys. The code in `schema.py` is the contract; if this block and the code disagree, the code wins and this block gets fixed.

### File map

| File | Responsibility | Owner |
|---|---|---|
| `pyproject.toml`, `capacitybench/__init__.py`, `capacitybench/schema.py` | Package, dependencies, shared types | P2 |
| `capacitybench/traffic.py`, `data/profiles.json` | Arrival traces; GPU and model profiles | P2 |
| `capacitybench/sim.py` | Discrete-event simulator | P1 |
| `capacitybench/grade.py` | Answer parsing, grading, grader CLI | P2 |
| `capacitybench/oracle.py` | Chance-constrained, pruned, parallel oracle | P1 |
| `capacitybench/generate.py`, `data/tasks.jsonl` | Task generation and acceptance filters | P2 |
| `capacitybench/prompts.py`, `capacitybench/inspect_task.py` | Prompt rendering; Inspect task, `load_test` tool, scorer | P3 |
| `analysis/report.py`, `scripts/run_all.sh` | Run all models and modes; tables, CIs, figures | P3 |
| `docs/thesis.md`, `README.md` | Thesis (A1–A10, results filled in) and rerun instructions | P2 → all |
| `tests/test_*.py` | One test file per module | Module owner |
| `modal_profiling/measure_gpus.py` | Measure the `embed-small` latency table and cold start on T4, L4 and A100-40GB (must, falls back to synthetic at G1) | P3 |
| `modal_calibration/` | Real-deployment calibration (required-late); oracle fan-out only if G1 calls for it | P1 |
| `scripts/modal_teardown.sh` | Stop every CapacityBench Modal app; print `modal app list` | P3 |
| `probe/freeform.py` | Free-form probe with no grid (required-late) | P2 |

---

### Task 1: Scaffold, schema, traffic, profiles (P2)

**Files:**
- Create: `pyproject.toml`, `capacitybench/{__init__,schema,traffic}.py`, `data/profiles.json`
- Create: `tests/conftest.py`, holding only the fixtures shared across modules:
  - `hand_gpu`: `GpuOption(name="hand", price_per_s=0.0002, cold_start_ms=8000, max_batch=32, latency_ms={1: 100, 2: 110, 4: 130, 8: 160, 16: 220, 32: 340})`, for Task 2's hand-traced tests;
  - `tiny_task`: a small steady `TaskSpec` with `oracle=None`.

  Fixtures that only one module uses stay in that module's test file, so parallel tasks don't conflict in `conftest.py`.
- Test: `tests/test_traffic.py`

**Interfaces:**
- Produces: everything in `schema.py`, including `interp_latency(gpu, b)`. Task 2 and the profile monotonicity test both use it, so it lives here rather than in `sim.py`.
- Produces: `traffic.arrivals(spec: TrafficSpec, seed: int, warmup_s: int = 60) -> np.ndarray`, sorted float64 milliseconds in `[-warmup_s*1000, horizon_s*1000)`. The warm-up follows the same process, and for `burst` that is the base rate.
- Produces: `traffic.load_profiles(path="data/profiles.json") -> dict[str, dict[str, GpuOption]]`.

**Steps:**
- [ ] **Write the failing tests:**
  - `test_steady_rate`: `len(arrivals(steady 20 rps, seed=1, warmup_s=0))` within 5% of 6000.
  - `test_warmup_range`: with the default warm-up, the earliest arrival is ≥ −60,000 ms, and arrivals ≥ 0 number within 5% of 6000.
  - `test_seed_determinism`: same seed gives an equal array; a different seed gives an unequal one.
  - `test_burst_silent_outside`: `base_rps=0` → every arrival falls inside a `(start, start+dur)` window.
  - `test_diurnal_peak_mid_horizon`: count in [120 s, 180 s] > 2 × count in [0, 60 s].
  - `test_sorted_in_range`.
  - `test_config_space_validate`: `max_containers < min_containers` gives a reason string; `max_batch_size > gpu.max_batch` gives a reason; a valid config gives `None`.
  - `test_per_item_latency_nonincreasing`: for every profile and GPU, `interp_latency(b)/b` is non-increasing for each integer `b` from 1 to `max_batch`.
- [ ] **Run `pytest tests/test_traffic.py -v`** → expect FAIL (import error).
- [ ] **Implement `schema.py`** exactly as in Shared interfaces.
- [ ] **Implement `traffic.py`** using `np.random.default_rng(seed)`. Generate steady traffic as cumulative exponential gaps, and diurnal and burst traffic by thinning at `peak_rps`.
- [ ] **Write `profiles.json`** with 2 profiles (`embed-small`, `rerank-large`) × 3 GPUs (T4, L4, A100-40GB).
  - **Prices:** Modal list prices fetched 2026-12-05: T4 0.000150, L4 0.000206, A100-40GB 0.000608 $/s. Record `fetched_at` and the URL. They were not re-fetched at build time (`data/profiles.json` `_meta.note`; thesis A9).
  - **`rerank-large`:** synthetic. Latency follows `t0·(1+k·(b−1)^0.8)`, so per-item latency strictly decreases. Cold starts are 6–20 s. Label it `"synthetic"`.
  - **`embed-small`:** start with the same synthetic formula, and replace it with Task 1b's measured table when that lands. Label it `"measured"` or `"synthetic"` accordingly.
- [ ] **Pin numpy** to the exact installed version in `pyproject.toml`.
- [ ] Add `test_trace_hash_stable`: `sha256(arrivals(spec, seed).tobytes())` is the same across two calls.
- [ ] **Run the tests** → expect PASS.
- [ ] **Commit:** `feat: schema, traffic generator, profiles`.

### Task 1b: Measure `embed-small` on real Modal GPUs (P3, must; 0:20–1:10; falls back at G1)

**Files:**
- Create: `modal_profiling/measure_gpus.py`, `scripts/modal_teardown.sh`
- Modify: `data/profiles.json` (the `embed-small` entries)

**Steps:**
- [ ] **Check the Modal APIs with Context7** (`/websites/modal`): GPU selection, building an image with the model weights baked in, `@app.cls` with `@modal.enter` for model load, and `timeout=`.
- [ ] **Write the measurement function.** One function per GPU (T4, L4, A100-40GB) with `timeout=900`. It loads a small open embedding model (pick one at kickoff, and record its name and revision). It then times batches of size 1, 2, 4, 8, 16, 32, 64 at a fixed input length: 5 warm-up runs, then the median of 20.
- [ ] **Measure cold start.** Take it from the client side, from the first call to a cold container until its response, minus that batch's measured latency. Repeat 3 times per GPU, and record the median.
- [ ] **Run the three GPUs in parallel,** then run `scripts/modal_teardown.sh`. Expected cost is under $1; the cap is $10.
- [ ] **Write `embed-small` into `profiles.json`** with `"provenance": "measured"`, the date, the model name and revision.
  - If per-item latency is not non-increasing in `b`, replace it with its running minimum and record `"monotone_adjusted": true`.
  - `test_per_item_latency_nonincreasing` must pass.
- [ ] **Commit:** `feat: measured embed-small profile`.
- [ ] **Timebox: 13:45–14:25. If it is not done by G1 (14:45),** keep the synthetic `embed-small`. Record that in A8 and A9, and move on; the generator needs the profiles by 14:45.

### Task 2: Simulator (P1)

**Files:**
- Create: `capacitybench/sim.py`
- Test: `tests/test_sim.py`

**Interfaces:**
- Consumes: `TaskSpec`, `Config`, `GpuOption`, `SimResult`, `traffic.arrivals`.
- Produces: `simulate(task: TaskSpec, config: Config, arrivals: np.ndarray, *, service: Literal["table","exp"] = "table", seed: int = 0, fail_fast: bool = False) -> SimResult`.
  - `service="exp"` draws exponential service times with mean `latency(b)` from `np.random.default_rng(seed)`. It exists only for the Erlang C test.
  - `fail_fast=True` stops once the trace's failure is certain (rules in Implement) and returns `aborted=True`. Only the oracle and acceptance use it; grading never does.
- Consumes: `schema.interp_latency` (Task 1) for every batch latency.
- Produces: `p95(lat: np.ndarray) -> float`, the only p95 implementation in the codebase (nearest-rank; see Global Constraints). The grader and the `load_test` tool import it.
- Produces: `simulate_detailed(...) -> tuple[SimResult, np.ndarray]`. It takes the same arguments as `simulate` and also returns per-request queue waits in ms, for the Erlang C test.
- Produces: `meets(task: TaskSpec, r: SimResult) -> dict[str, bool]`, with keys `"p95"`, `"served"`, `"idle"`.

**Steps:**
- [ ] **Write the failing tests.** For hand-traced cases, use the `hand_gpu` fixture from `tests/conftest.py` (Task 1). A test that needs a different value, such as a 20 s cold start, overrides it with `model_copy(update=...)`.
  - `test_md1_matches_pollaczek_khinchine`: λ = 8 rps, latency(1) = 100 ms, min = max = 1, batch 1, wait 0, 20,000 s horizon → `abs(mean_latency_ms − 300)/300 < 0.05`.
  - `test_erlang_c_multi_container`:
    - Setup: `service="exp"`, mean service 1000 ms, min = max = 4, batch 1, wait 0, Poisson λ = 3.2 rps, 60,000 s horizon. At 20,000 s the test fails on about 10% of seeds by chance.
    - Assert the fraction of requests that wait is within ±0.02 of 0.596.
    - Assert the p95 of the queue waits is within 10% of 3,099 ms (`ln(0.596/0.05)/0.8` s).
    - The test reads per-request waits through a test helper `simulate_detailed(...) -> tuple[SimResult, np.ndarray]`.
  - `test_fail_fast_exact`: run 30 random grid configs on one burst trace both ways.
    - If `fail_fast` aborted, the full run fails `meets` for some target.
    - If it did not abort, the two `SimResult`s are equal.
    - Plus the boundary case, which random configs rarely hit: a hand-built trace of 110 requests, 6 of them just over a 100 ms target. Fail-fast aborts, and the full run's p95 is above 100 ms. (Interpolated p95 would be about 78 ms, a pass.)
  - `test_p95_nearest_rank`, on the p95 helper directly:
    - 110 latencies, 6 at 101 ms and the rest at 50 ms → p95 = 101.
    - The same with only 5 at 101 ms → p95 = 50.
    - 21 latencies with 2 `inf` → p95 is `inf`, not NaN.
  - `test_buffer_only_while_active`:
    - Zero arrivals, `min_containers=0`, `buffer_containers=2` → `cost_usd == 0`.
    - One burst then silence, `min_containers=0`, `buffer_containers=2`, `scaledown_window_s=10` → no container is live at max(last completion, last `CONTAINER_READY`) + 10 s. A container that finishes starting after the last completion starts its idle window then.
    - Zero arrivals with `min_containers=1` → cost is 300 s × price. This shows buffer and min differ when idle.
  - `test_batch_closes_at_max_batch`: arrivals [0, 1, 2, 3] ms, batch 4, wait 100, one warm container → all four complete at 133 ms.
  - `test_batch_closes_at_wait`: arrivals [0, 10] ms, batch 8, wait 50 → both complete at 50 + latency(2) = 160 ms.
  - `test_cold_start_from_zero`: min 0, one arrival at 1000 ms, cold start 8000 ms → p95 ≥ 8100 ms.
  - `test_warmup_excluded`: steady 20 rps, min 0, cold start 20 s, scaledown 60 s.
    - With `warmup_s=60`, no measured request waits for the initial cold start, and p95 is under 1 s.
    - With `warmup_s=0`, p95 is over 1 s. About 6.7% of requests arrive during the 20 s cold start, which is more than the 5% the p95 allows. The prototype measured about 4.5 s.
    - Billing starts at t = 0 in both runs.
  - `test_conservation`, on a random burst trace:
    - completed + `n_dropped == n_requests`;
    - `billed_s ≥ busy_s + cold_start_s − 1e-6`;
    - `cost_usd == billed_s · price` (within 1e-9).
  - `test_timeout_drops_and_fast`: 40 rps burst, `max_containers=4`, batch 1, on a GPU with latency(1) ≥ 250 ms → `n_dropped > 0` and wall time < 2 s. With `hand_gpu`'s 100 ms, queues never reach the 30 s timeout.
  - `test_scaledown_boundary_inclusive`: a container idle exactly `scaledown_window_s` is shut down at that instant.
  - `test_deterministic`: two runs give equal `SimResult`.
  - `test_runtime_budget`: a 7,500-request trace simulates in < 0.25 s.
- [ ] **Run `pytest tests/test_sim.py -v`** → expect FAIL.
- [ ] **Implement `simulate`** with the A5 semantics.
  - Use a `heapq` of `(time_ms, seq, kind, payload)` with these event kinds:
    - `ARRIVAL`
    - `BATCH_CLOSE`
    - `BATCH_DONE`
    - `CONTAINER_READY`
    - `TICK` (every 1000 ms)
    - `TIMEOUT_CHECK`
    - `IDLE_EXPIRE`, scheduled at `idle_since + scaledown_window_s · 1000` each time a container becomes idle. When it fires, shut the container down if it has stayed idle since then and live > max(`min_containers`, `desired`); otherwise ignore it. Without this event, scale-down waits for the next tick, and `test_scaledown_boundary_inclusive` cannot pass.
  - Batch latency comes from `schema.interp_latency`: linear interpolation between table sizes.
  - **Dispatch (A5):** when several warm containers are free, a new batch goes to the one that became idle most recently (LIFO). On the one calibration trace, real Modal did not route this way (thesis A6, A9).
  - **Run end (A5):** the later of the horizon and the last completion or timeout drop.
  - **Autoscaler target:** `desired = clamp(ceil(outstanding/b) + (buffer_containers if outstanding > 0 else 0), min_containers, max_containers)`.
  - **p95:** report it with `np.percentile(lat, 95, method="inverted_cdf")`, where dropped requests count as `inf`. Put this in one helper, `p95(lat)`, which the grader and the tool also use.
  - **No measured requests** (n = 0): `p95_ms = 0`, `mean_latency_ms = 0`, `served_frac = 1.0`. `mean_latency_ms` always covers served requests only.
  - **Billing is continuous:** `billed_s` is in fractional seconds, never rounded up to whole seconds.
  - **Fail-fast rules.** Abort the trace once any of these holds; each one makes failure certain:
    - drops > 0.005 · n;
    - completed or dropped requests with latency > `p95_ms` exceed 0.05 · n (exact only with the nearest-rank p95);
    - accumulated idle spend > `idle_budget_usd`.
- [ ] **Run the tests** → expect PASS.
- [ ] **Commit:** `feat: discrete-event simulator with validity tests`.
- [ ] **Gate G1 (14:45): all of `test_sim.py` passes.** If it does not, apply the A8 shrink rule, record the result in thesis A8, and continue.
- [ ] **Compute benchmark (G1).** A throwaway pre-event prototype ran 17–32 ms per 7,491-request trace, and one oracle search took 13–62 s on one core. Expect the real code to be slower, but not by more than a few times.
  1. Time 200 simulations of a 20 rps burst trace and record simulations per second.
  2. Estimate the time to the G2 freeze: (candidate tasks × ~2–3 simulations × (2 baselines + 300 screen configs)) + (24 × oracle configs evaluated × ≤ 5 seeds), divided by (simulations per second × workers).
  3. If the estimate runs past 15:45, apply the A8 G1 compute rule.
  4. Record the numbers in A8.

### Task 3: Grader and CLI (P2)

**Files:**
- Create: `capacitybench/grade.py`
- Test: `tests/test_grade.py`

**Interfaces:**
- Consumes: `simulate`, `meets`, `arrivals`, `ConfigSpace.validate_config`.
- Produces:
  - `AnswerError` and `TraceMismatchError`, both defined in `grade.py`;
  - `parse_answer(raw: str, task: TaskSpec) -> Answer` (raises `AnswerError`);
  - `evaluate(task: TaskSpec, config: Config, seeds: list[int], *, fail_fast: bool = False) -> list[SimResult]`, one result per seed.
    - Tasks 4 and 5 call it with `fail_fast=True`. Push `evaluate` first, by about 14:45, with the commit `feat: grade.evaluate`, because the oracle needs it.
    - It checks each regenerated trace against `task.trace_sha256` whenever the task has an entry for that seed. Tasks still being generated have none yet.
  - `grade(task: TaskSpec, raw_answer: str) -> GradeResult`;
  - CLI `python -m capacitybench.grade --tasks data/tasks.jsonl --answers answers.jsonl --out results.jsonl`. Answers are lines of `{"task_id","answer"}`.

**Steps:**
- [ ] **Write the failing tests.** Use a small fixture `TaskSpec` with a precomputed `oracle`.
  - Build it as `tiny_task_with_oracle` in `tests/conftest.py`, because Task 6 reuses it.
  - Hand-pick a config that passes, and fill `oracle` by evaluating that config on the held-out seeds. It need not be optimal, because grader tests only need its held-out cost, and `solve` may not exist yet.
  - Fill `trace_sha256` for its held-out seeds, as `sha256(arrivals(spec, seed).tobytes())`. Without them, `grade` raises `TraceMismatchError`.
  - `test_parse_fenced_json`: JSON inside a fenced code block, with surrounding prose, parses.
  - `test_string_numbers_coerced`.
  - `test_out_of_grid_invalid`: `wait_ms=30` → `valid=False`, `score == 0`, and `error` mentions `wait_ms`.
  - `test_max_lt_min_invalid`.
  - `test_pass_needs_4_of_5`: monkeypatch `meets` to pass on 3 of 5 traces → `passed=False`; on 4 of 5 → `True`.
  - `test_oracle_config_scores_one`: grading the oracle config gives `score == 1.0`.
  - `test_efficiency_capped`: a cheaper passing config gives `efficiency == 1.0`.
  - `test_overclaim`: `predicted_pass=True` on a failing config → `overclaim is True`.
  - `test_trace_hash_mismatch_refuses`: a task whose stored `trace_sha256` does not match the regenerated trace raises `TraceMismatchError`. It never silently grades.
- [ ] **Run `pytest tests/test_grade.py -v`** → expect FAIL.
- [ ] **Implement `parse_answer`, `evaluate`, `grade` and the CLI.**
  - Parse by taking the last outermost JSON object that contains `"config"`. Taking the last `{...}` block would pick the inner config object.
  - Use held-out seeds only. `grade` requires a `trace_sha256` entry for every held-out seed, and raises `TraceMismatchError` if one is missing or does not match the regenerated trace.
  - Fill `violations` with the per-target failure counts over the 5 traces.
- [ ] **Run the tests** → expect PASS.
- [ ] **Commit:** `feat: grader and CLI`.

### Task 4: Oracle (P1)

**Files:**
- Create: `capacitybench/oracle.py`
- Test: `tests/test_oracle.py`

**Interfaces:**
- Consumes: `evaluate`, `meets`, `ConfigSpace.enumerate`.
- Produces:
  - `lower_bound_cost(task: TaskSpec, config: Config, n_arrivals: int) -> float`
  - `solve(task: TaskSpec, workers: int | None = None, exhaustive: bool = False) -> OracleResult | None`, returning `None` when no config passes on ≥ 4 of 5 oracle seeds

**Steps:**
- [ ] **Write the failing tests.**
  - `test_pruned_equals_exhaustive`: on a reduced space (2 GPUs, 2 values per knob), `solve(...)` equals `solve(..., exhaustive=True)` in both config and cost.
  - `test_tie_break_lexicographic`.
  - `test_lower_bound_valid`: `lower_bound_cost ≤` the simulated mean cost over the oracle seeds, for configs that pass on ≥ 4 of 5 oracle seeds.
    - Use the passing configs among 300 random ones, or the first 50 found.
    - Configs that cannot pass are excluded: the bound need not hold for them, and pruning them is harmless.
  - `test_oracle_passes_heldout` on the fixture task.
  - `test_solve_none_when_infeasible`: with a p95 target of 1 ms, `solve` returns `None`.
  - `test_oracle_cost_uses_full_sims`: the `oracle_cost_usd` of a config with exactly one failing oracle trace is the mean over 5 runs, none of them aborted. Force the case with a monkeypatched `meets`.
- [ ] **Run `pytest tests/test_oracle.py -v`** → expect FAIL.
- [ ] **Implement the lower bound** exactly as in Global Constraints: `LB = price · max(min_containers · horizon_s, 0.8 · 0.995 · n_min · interp_latency(b)/b / 1000)`.
  - The earlier `n · latency(b)/b` counted dropped requests as served, so it could exceed the true cost of a passing config and prune the real optimum.
- [ ] **Implement `solve`.**
  1. Sort configs by LB.
  2. Evaluate the oracle seeds one at a time with `fail_fast=True`, abandoning a config once it has 2 failures.
     - If a config ends with exactly 1 failure and that run was aborted, re-simulate that one trace with `fail_fast=False`. An aborted run has no full cost.
     - Only then compute its mean cost.
  3. Stop when the next config's `LB > best · (1 + 1e-9)`, where `best` is the best passing mean cost so far. **Do not change this to `LB ≥ best`:** at the `min_containers` floor a config's LB can equal its cost, so `≥` prunes a config that ties the best, and the grid-order tie-break no longer matches exhaustive search (thesis A6). The tie-break test fails if this is changed back.
  4. Parallelize with `ProcessPoolExecutor(workers)` over chunks of the sorted list.
  5. Finally, evaluate the winner on the held-out seeds **with `fail_fast=False`** to fill `heldout_cost_usd` and `heldout_passes`. An aborted run would leave the held-out cost partial, and then the oracle's own answer would not score 1.0.
- [ ] **Run the tests** → expect PASS. Record the wall time per task in the thesis A8 table.
- [ ] **Commit:** `feat: chance-constrained oracle with branch-and-bound`.

### Task 5: Generator and acceptance filters → `data/tasks.jsonl` (P2)

**Files:**
- Create: `capacitybench/generate.py`, `data/tasks.jsonl`
- Test: `tests/test_generate.py`

**Interfaces:**
- Consumes: `load_profiles`, `solve`, `grade.evaluate`, `meets`.
- Produces:
  - `sample_task(rng: np.random.Generator, scenario: str, profile: str, tightness: float) -> TaskSpec`
  - `accept(task: TaskSpec) -> tuple[bool, dict]`. The dict holds the step that rejected the task (if any), the grid pass fraction, the `OracleResult` and the four baselines. The loop builds the accepted task with `task.model_copy(update={"oracle": ..., "baselines": ...})`.
  - `heuristic_config(task: TaskSpec) -> Config` and `random_configs(task: TaskSpec, rng: np.random.Generator, k: int = 20) -> list[Config]`, using the A5 definitions
  - CLI `python -m capacitybench.generate --n 24 --seed 0 --out data/tasks.jsonl`

**Steps:**
- [ ] **Write the failing tests.**
  - `test_seeds_disjoint_and_stable`: the dev, oracle, validation and held-out seeds are disjoint, and the same for the same `task_id`.
  - `test_accept_rejects_trivial`: a hand-made task with very loose targets, where naive passes at efficiency > 0.5, gives `accept → False`.
  - `test_jsonl_roundtrip`: `TaskSpec` → JSON → `TaskSpec` is equal.
  - `test_heuristic_valid_and_deterministic`: for the fixture task, `heuristic_config` passes `validate_config`, and two calls return the same config.
  - `test_generation_terminates_on_infeasible_slot`: with `solve` monkeypatched to always return no oracle, generation for one slot stops after 15 attempts. It then records a substitution to the next looser tightness, or leaves the slot empty, and never loops.
  - `test_trace_hashes_stored`: every accepted task has a `trace_sha256` entry for each oracle and held-out seed.
  - `test_baselines_stored`: every accepted task's `baselines` has the keys `naive`, `over`, `heuristic` and `random`.
- [ ] **Run `pytest tests/test_generate.py -v`** → expect FAIL.
- [ ] **Implement generation.**
  - **GPU roles** in the baseline and reference configs:
    - "cheapest" = lowest `price_per_s`;
    - "mid" = the middle `price_per_s`;
    - "fastest" = lowest `interp_latency(gpu, 32)`.

    With the current profiles these are T4, L4 and A100-40GB.
  - **Traffic draws** in `sample_task`, uniform unless stated. Log-uniform means `exp(U[ln lo, ln hi])`.
    - `steady`: `base_rps` log-uniform 4–120.
    - `diurnal`: `base_rps` log-uniform 2–40; `peak_rps` = `base_rps` × U[3, 5].
    - `burst`: `base_rps` U[0, 0.2]; `peak_rps` log-uniform 20–150; two bursts lasting 30–45 s each, starting at whole seconds in [30, 90] and [170, 230]. They never overlap, and the gap between them is at least 35 s, so the warm pool matters.
    - **Why** (thesis A5): at the first ranges (steady 5–25, diurnal base 2–6, burst peak 20–40) one L4 container served all the traffic, and every scenario had the same oracle.
    - **Fallback:** if generation's projected finish passes 16:05, the upper bounds drop to steady 80, diurnal base 25 and burst peak 100. Record which set was used; A9 reports it.
  - **Targets:** set `p95_ms` as `tightness ∈ {0.6, 0.8, 1.0, 1.5}` × the dev-trace p95 of a mid reference config (mid GPU, batch 16, wait 20, min 1, buffer 1, max 8, scaledown 60). Set `idle_budget_usd` to U[0.5, 1.5] × that reference's dev-trace idle spend, drawn independently of tightness.
  - **Hashes first:** right after sampling, store `trace_sha256` for every oracle and held-out seed, so every later `evaluate` and `grade` call checks its traces.
  - **Acceptance** (A5 criteria 1–4), cheapest step first. A task is rejected at the first step it fails:
    1. **Screen** (criterion 4): 300 random valid configs on one oracle seed, with `fail_fast=True`. Reject unless 1–40% pass. This keeps infeasible tasks, the most expensive ones for the oracle, away from `solve`.
    2. **Oracle:** `solve(task)`. Reject if it returns `None`.
    3. **Oracle robustness check** (criterion 1): evaluate the oracle on the 5 validation seeds, without fail-fast. Reject unless it passes ≥ 4. The held-out passes that `solve` recorded (Task 4) are kept for A9 but never used to reject.
    4. **Baselines** (criteria 2 and 3): with `oracle` set, `grade` the naive, over-provision and heuristic configs and 20 random configs on the held-out seeds, without fail-fast, like any answer. Reject unless naive fails or has efficiency ≤ 0.5, **and** over-provision fails or has efficiency ≤ 0.4.

    Criteria 2 and 3 need the oracle's held-out cost, so they are decided only in step 4, never on a one-seed screen. That way the verdict always matches the stored baselines (Verification 2). Grading 23 configs is about 115 simulations, which is cheap next to the oracle.
  - **Baselines stored:** `task.baselines` holds all four. `"naive"`, `"over"` and `"heuristic"` are `GradeResult.model_dump()`; `"random"` is `{"mean_score": ..., "pass_rate": ..., "n": 20}`. Task 7's baseline rows and Verification 3 read them.
  - **Heuristic details** (A5): `max_batch_size` 16. Per-container throughput is `16000 / interp_latency(gpu, 16)` requests per second.
    - The mean and peak rates come from the `TrafficSpec` parameters, not from a trace.
    - For `min_containers`, c = 0 counts as a probability of waiting of 1. If no grid value reaches ≤ 0.2, use 4.
    - If no grid value is large enough for `max_containers`, use 16. If `max_containers` < `min_containers`, raise it to the smallest grid value ≥ `min_containers`.
  - **Loop:**
    - Fill the 24 slots (scenario × profile × tightness), with at most 15 attempts per slot.
    - If a slot stays empty, try the next looser tightness for the same scenario and profile, again with at most 15 attempts per tightness, and set `substituted_from`. If none works, leave the slot empty.
    - The prototype found no feasible config at all at tightness 0.6 with a 0.5× idle budget, so expect substitutions.
    - **Append each accepted task to `data/tasks.jsonl` as soon as it is accepted,** so the pilot can start on the first 6.
  - **Reserve:** after the 24 slots, generate 8 reserve tasks (`reserve=True`): 3 `burst`, 3 `diurnal` and 2 `steady`, alternating profiles. For each, start at tightness 0.6, with at most 15 attempts per tightness, and move looser only when needed. Write them to `data/reserve.jsonl`.
  - **Calibration task** (for Task 9; as run, built in its own module `modal_calibration/calib_task.py` into `data/calibration/`, not by `generate --calibration`; thesis A8): `--calibration` writes one task to `data/calibration_task.json`, together with its oracle, the failing config and the buffer > min config. It is not scored. It uses:
    - the profile `calib-slow`: one CPU "GPU" with a price per second set to Modal's CPU and memory rate for the function's size, batch latencies of about 200–1,500 ms (500–1,500 ms as run, so the p95 target is at least 1 s; thesis A8), and cold start measured in Task 9;
    - a burst scenario at about 3–6 rps;
    - a p95 target of at least 1 s.
- [ ] **Run the tests** → expect PASS.
- [ ] **Generate `data/tasks.jsonl`.**
  - Verify with `python -m capacitybench.generate --check data/tasks.jsonl`. It prints:
    - the oracle GPU distribution (report it if a GPU is missing, rather than resampling);
    - the number of distinct oracle configs, and the most common knob values;
    - the substitutions;
    - the trace-hash check.

    It also prints the oracle's held-out pass rate across tasks, for A9. Every accepted oracle passed ≥ 4 of 5 validation traces; its held-out passes are reported, not required.
- [ ] **Write `tests/fixtures/oracle_answers.jsonl`.** It has one line per accepted task: `{"task_id": ..., "answer": ...}`. The `answer` is a string holding a full `Answer` JSON object, `{"config": {...the oracle config...}}`, because the grader reads it with `parse_answer`; a bare config would be invalid. Task 8's fresh-clone check grades the file and expects a score of 1.0 on every task whose oracle has `heldout_passes ≥ 4`.
- [ ] **Commit:** `feat: task generator and 24 accepted tasks`.

### Task 6: Prompts and Inspect task (P3)

**Files:**
- Create: `capacitybench/prompts.py`, `capacitybench/inspect_task.py`
- Test: `tests/test_inspect_task.py`

**Interfaces:**
- Consumes: `TaskSpec`, `grade.grade`, `grade.parse_answer`, `simulate`, `arrivals`.
- Produces:
  - `render(task: TaskSpec, mode: Literal["oneshot","loadtest"], budget: int) -> str`
  - `@task capacitybench(mode: str = "loadtest", budget: int = 8, tasks_path: str = "data/tasks.jsonl") -> Task`
  - `@tool load_test()`
  - `@scorer capacity_scorer()`

**Steps:**
- [ ] **Write the failing tests** using Inspect's `mockllm/model` with `custom_outputs`.
  - `test_oneshot_oracle_scores_one`: the mock submits the oracle config → `score == 1.0`.
  - `test_loadtest_budget_enforced`: the mock makes 10 valid `load_test` calls → calls 9 and 10 return text containing `"budget exhausted"`. The store counter counts calls used, and it is 8.
  - `test_invalid_loadtest_free`: an invalid config returns its reason, and the calls-used counter does not change (`calls_remaining` stays 8 on a fresh sample).
  - `test_no_submit_invalid`: the mock answers in plain text with a valid config JSON and never calls `submit()` → `valid=False`, with error `"no submission"`.
  - `test_prompt_hides_secrets`: `render(...)` contains no seed (dev, oracle, validation or held-out, as `str(seed)`), no trace hash, no oracle cost, and not `task.oracle.config.model_dump_json()`. The grid lists every allowed value, so the test cannot ban the oracle's individual values.
- [ ] **Run `pytest tests/test_inspect_task.py -v`** → expect FAIL.
- [ ] **Implement `render`.** It must contain:
  - the endpoint description;
  - the GPU table (price/s, cold start, max batch, latency table);
  - a traffic description (kind, rates, burst windows, horizon), without the trace;
  - the targets;
  - the grid;
  - the full A5 semantics paragraph;
  - the pass rule and the score formula;
  - the output schema `{"config":{...},"predicted_p95_ms":..,"predicted_cost_usd":..,"predicted_pass":..}`;
  - in `loadtest` mode, the tool description and the budget.
- [ ] **Implement the Inspect layer.**
  - **Solver:** `[init_store(), as_solver(react(tools=[load_test()] if loadtest else [], submit=AgentSubmit(answer_only=True)))]`. `init_store` puts the task and budget in `state.store`. `answer_only=True` makes `state.output.completion` exactly the `submit()` argument. Before writing the code, check the `react`, `AgentSubmit` and `as_solver` import paths with Context7 `/ukgovernmentbeis/inspect_ai`.
  - **`load_test(config_json: str)`:** simulates the **dev seed only** and returns JSON with `p95_ms`, `served_frac`, `idle_usd`, `cost_usd`, `targets_met` and `calls_remaining`.
  - **`capacity_scorer`:** grades the `submit()` argument, never free text. If `state.messages` has no `submit` call (for example, the message limit was hit), the answer is invalid with error `"no submission"`. It returns `Score(value={"score","passed","efficiency","valid","overclaim"}, metadata=GradeResult.model_dump())` with metrics `mean()` and `stderr()`.
  - **Limits:** message limit 30 (`loadtest`) or 6 (`oneshot`); `epochs=3`.
- [ ] **Run the tests** → expect PASS.
- [ ] **Smoke test with one real cheap model on 2 tasks:** `inspect eval capacitybench/inspect_task.py -T mode=oneshot --model anthropic/claude-haiku-5-5 --limit 2` → the log contains scores, and `inspect view` opens.
- [ ] **Commit:** `feat: inspect task with oneshot/loadtest modes`.
- [ ] **Gate G2 (15:45; may slip to 16:20 at the latest).** P3 runs the pilot and owns `models.txt`; P1 tags the freeze.
  - Pilot one API model and one open-weight model (if one is serving) in `oneshot` on the first 6 accepted tasks.
  - Run `loadtest` on 1 task, so the tool loop is exercised before the freeze.
  - Record the pilot task IDs for the A9 disclosure. From the pilot's token use, estimate the full run's API cost.
  - Then apply the A8 rules.
  - If a frontier model's mean efficiency among its passing answers is above 0.9, swap reserve tasks in for the loosest-tightness tasks of the same scenario. Pick them by baseline difficulty (heuristic fails), never by pilot scores. Do not regenerate. Pilot tasks are never swapped out.
  - Commit `models.txt` before tagging. It has one line per model with its generation settings, and a first line naming the H5 pair: `# H5: anthropic/claude-opus-5-5 vs anthropic/claude-haiku-5-5`.

  Then P1 freezes:
  ```bash
  git tag frozen-v1
  sha256sum data/tasks.jsonl
  ```
  Record the sha256 in the README.

### Task 7: Full runs and analysis (P3)

**Files:**
- Create: `scripts/run_all.sh`, `analysis/report.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: Inspect logs in `logs/`, via `inspect_ai.log.read_eval_log`.
- Produces: `results/summary.csv`, with columns `model, mode, n, pass_rate, pass_ci_lo, pass_ci_hi, mean_score, score_ci_lo, score_ci_hi, median_overspend_on_pass, overclaim_rate, invalid_rate, viol_p95, viol_served, viol_idle`.
- Produces figures: `results/fig_score_by_model.png` and `results/fig_score_by_scenario.png`.
- Produces: `results/paired_diffs.csv`.

**Steps:**
- [ ] **Write the failing tests.**
  - `test_bootstrap_clustered`: on synthetic records (2 models × 4 tasks × 3 epochs), the CI contains the mean, and resampling is by task rather than by record.
  - `test_summary_columns`: the output has exactly the columns above.
- [ ] **Run `pytest tests/test_report.py -v`** → expect FAIL.
- [ ] **Implement `report.py`.**
  - Bootstrap over tasks, 2000 resamples, seed 0. Average epochs within each task first.
  - Compute paired differences between models on shared tasks.
    - H5 is the paired difference for the pair named on the `# H5:` line of `models.txt` (`claude-opus-5-5` vs. `claude-haiku-5-5` by default), with a 95% CI that excludes 0. Never use "best vs. worst" chosen after the runs.
    - Report all other pairs with Holm-adjusted p-values from the paired bootstrap.
  - Add baseline rows from `task.baselines` (`model = baseline:naive|over|random|heuristic`, `mode = n/a`). For H6, compare the best model's `oneshot` mean score with `baseline:heuristic` on the same tasks, using a paired difference.
  - Plot with matplotlib (read the `dataviz` skill first).
- [ ] **Implement `run_all.sh`.**
  - Read `models.txt`: one line per model, giving the Inspect model string and its generation settings (temperature, `max_tokens`, reasoning effort). Skip lines that start with `#`. Set `max_tokens` high enough that truncation is rare, and report invalid answers by cause. Candidates:
    - **API models, on our API credits:** `anthropic/claude-opus-5-5` and `anthropic/claude-haiku-5-5` (the H5 pair), plus OpenAI and Google models if credits allow.
    - **Open-weight models on Modal:** 1–2 models we serve ourselves with vLLM, starting from Modal's vLLM example, behind an OpenAI-compatible endpoint with tool calling enabled. Inspect reaches them through its OpenAI-compatible provider; check the model-string form and the base-URL and key variables with Context7 `/ukgovernmentbeis/inspect_ai`.
      - The serving cap is $60. An H100 costs about $4.29/h at list price.
      - Run teardown after the runs.
  - Run the models in parallel, one background job per model, each running `oneshot` then `loadtest` with `inspect eval ... --epochs 3 --log-dir logs/`. If the full run launches after 16:00, use `--epochs 2`; after 16:20, `--epochs 1` in both modes (A8).
- [ ] **Run the tests** → expect PASS.
- [ ] **Launch the full run.** Expect about 24 tasks × ~5 models × 2 modes × 3 epochs ≈ 720 samples (480 with 2 epochs, 240 with 1). Then run `python analysis/report.py logs/` → `results/summary.csv` exists, with one row per model × mode.
- [ ] **Models added after the freeze** (thesis A8): they run on the frozen task set from `models_extra.txt` into `logs-extra/`, and appear only in a separate extended table labelled "post-freeze addition". The pre-registered report reads `logs/` only.
- [ ] **Commit:** `feat: run script and analysis`.

### Task 8: Write-up, README and video (P2 leads; all contribute)

**Files:**
- Modify: `docs/thesis.md`, adding A9 results, the A9 disclosures (pilot task IDs, substitutions, reserve swaps, GPU coverage, distinct oracle configs, Modal spend), and the final A8 statuses with the H1–H6 verdicts.
- Modify: `README.md`.

**Steps:**
- [ ] **Fill in A9** from `results/summary.csv`. Mark each hypothesis as supported, not supported or inconclusive, citing its CI.
- [ ] **Write the README**, covering:
  - the one-paragraph claim;
  - install;
  - one-command rerun, `bash scripts/run_all.sh && python analysis/report.py logs/`;
  - grader CLI usage;
  - the frozen-v1 sha256;
  - the results table;
  - limitations.
- [ ] **Verify from a fresh clone (P1):**
  ```bash
  git clone . /tmp/cb && cd /tmp/cb && pip install -e . && pytest -q && python -m capacitybench.grade --tasks data/tasks.jsonl --answers tests/fixtures/oracle_answers.jsonl --out /tmp/r.jsonl
  ```
  Every oracle answer should score 1.0 on tasks whose oracle has `heldout_passes ≥ 4`.
- [ ] **Record the 2–3 minute video.** Running order: the claim → one burst task where an agent over-provisions (efficiency 0.3) or misses p95 → the results chart → the grader-trust slide (M/D/1 check, oracle vs. exhaustive search, frozen hash) → the rerun command.
- [ ] **Final commit and submit (P3)** by 17:45, 15 minutes before the deadline.

### Task 9 (required-late; starts once the full run is launched): Modal calibration and free-form probe

Before writing either part, check the Modal APIs with Context7 `/websites/modal`:
- `@app.function(min_containers, buffer_containers, max_containers, scaledown_window, timeout)`;
- `@modal.batched(max_batch_size, wait_ms)`;
- deploying an app and calling it asynchronously;
- `Function.update_autoscaler`;
- the defaults that apply when a knob is not set.

Already confirmed in Modal's docs (2026-12-05):
- `scaledown_window` defaults to 60 s, with a range of 2 s to 20 min;
- `min_containers` stays warm when idle;
- `buffer_containers` applies "while the Function is active";
- containers may shut down before the window when over-provisioned.

- [ ] **Calibration (owner: P1):** `modal_calibration/calibrate.py`. Expected cost is under $2; the cap is $10.
  1. **Deploy:**
     - A **dedicated calibration task**, made by the generator (`generate --calibration`) before the freeze (as run: its own module, `modal_calibration/calib_task.py`; thesis A8):
       - a slow sleep profile `calib-slow`, with batch latencies of about 200–1,500 ms (500–1,500 ms as run; thesis A8);
       - a burst scenario at about 3–6 rps;
       - a p95 target of at least 1 s.

       The simulator computes its oracle and the failing config, as for any task. It is not part of the scored set.
     - **Do not stretch the latency table of an existing task:** stretching service times without stretching traffic changes utilization, and with it the oracle.
     - CPU functions with `timeout=` set, whose batch body sleeps `interp_latency(b)` from `calib-slow`.
     - Each config is its own app, because the batching knobs live in the decorator.
     - Each app logs container start and stop times.
  2. **Configs:** run 4 grid configs **in parallel** on one burst trace:
     - the task's oracle;
     - the over-provision baseline;
     - one config the simulator says fails;
     - one config with `buffer_containers > min_containers` (e.g. min 0, buffer 2). It tests the A5 buffer rule, which the over-provision config cannot test.
  3. **Replay:** open-loop, from a replay function running on Modal next to the apps.
     - First, measure 50 no-op round trips in the same session, and subtract their median from every measured latency.
     - Then run `scripts/modal_teardown.sh`.
  4. **Measured cold start:** put it into `calib-slow`, then simulate the same 4 configs.
  5. **Criterion, committed in A6 before running:** the pass/fail verdicts match on all 4 configs, and the cost order matches.
  6. **Report:** the relative errors of p95 and cost for each config, the round-trip median that was subtracted, and the spend, in `results/calibration.md` and A6. Do not report rank correlation; 4 configs is too few. Also record whether, after a burst, the extra containers shut down after the scaledown window (consistent with A5's LIFO dispatch) or keep getting work.
- [ ] **Free-form probe (owner: P2):** `probe/freeform.py`, on 6 tasks × every model.
  1. **Prompt:** "Write a Modal app that serves this endpoint (the GPU table and traffic description from `render`) with p95 under `p95_ms`, served fraction ≥ 0.995 and idle spend under the budget, at minimum cost." Show no grid.
  2. **Extract:** regex the knobs out of the returned code, using the rules fixed in A6:
     - unset knobs take Modal's defaults (min 0, buffer 0, scaledown 60 s, batch 1);
     - an unset `max_containers` is simulated at 64;
     - unmodelled settings (e.g. `@modal.concurrent`) go to an "unsupported" column;
     - an off-menu GPU is recorded as "off-menu" and excluded.
  3. **Score:** simulate on the held-out seeds, with off-grid values allowed. Report the pass rate and cost relative to the oracle, labelled "probe".
- [ ] **Oracle fan-out** (`modal_calibration/oracle_map.py`, `solve` chunks via `Function.map`): only if the G1 compute rule calls for it. The cap is $20.

### Task 10 (stretch; any free person): deeper analysis, a real-GPU check, harder tiers

- [ ] **Real-GPU spot check:** deploy one `embed-small` task's oracle config on its real GPU, running the measured model, and replay one held-out trace. Report the verdict and the relative errors of p95 and cost against the simulator. Cap $30, then run teardown.

- [ ] **`loadtest+python` ablation:** 8 tasks × 2 models, with Inspect's Python tool in a Docker sandbox.
  - Skip it if Docker is unavailable; it stays a limitation in A4.
  - Interpret it with the reading A4 fixed in advance.
- [ ] **Per-setting loss attribution:** for each failing or inefficient answer, swap one knob at a time to the oracle's value, re-grade, and record which knob recovers the most.
- [ ] **Search-pattern statistic:** the share of consecutive `load_test` calls that change exactly one knob.
- [ ] **`region_drain` scenario:** two pools, one drained for 60 s.
- [ ] **`policy` tier:** the agent writes `scale(queue_state) -> int`, which runs inside the simulator.
- Each must pass the Task 2 validity tests with its extension before it ships.

---

## Timeline (wall clock, 2026-12-05; submission due 18:00, we submit by 17:45)

The event had already started when the build began (about 13:30), so the original 6-hour schedule is compressed into 4.5 hours. P1's critical path, simulator plus oracle, is about 95 minutes (13:45–15:20). Coding agents do most of the typing, which is what makes that realistic; the gates are what keep it honest. P2 owns the grader.

The schedule, not compute, is the main risk: the pre-event prototype put a whole generation run at minutes on a laptop. The riskiest moment is when simulator, oracle and generator first run together. A **walking skeleton** at G1 brings that moment forward: a tiny grid, an exhaustive oracle and 2 tasks, run end to end.

**If behind, cut in this order:**
1. Task 10;
2. the free-form probe, down to 3 tasks;
3. calibration, down to 2 configs (oracle and failing);
4. epochs, from 3 to 2, and to 1 if the full run launches after 16:20 (A8);
5. the second open-weight model.

Never cut the G1 validity tests or the freeze.

| Clock | P1 | P2 | P3 |
|---|---|---|---|
| 13:30–13:45 | Kickoff questions: hosted platform format, rules on code written before the event; ask a Modal engineer for a 15-minute semantics review later | Push `schema.py` (with `interp_latency`) | Install Inspect; get one model call working; **check what InfraBench measures (10 min)**; run `modal token` setup |
| 13:45–14:45 | Task 2: simulator, with Erlang C, nearest-rank p95, the buffer rule, the warm-up and fail-fast | Task 1 (traffic, profiles) by about 14:15; then Task 3 (grader), pushing `evaluate` by 14:45 | **Task 1b: measure `embed-small` on Modal GPUs (13:45–14:25, timeboxed)**; then Task 6: prompt and Inspect skeleton with a stub grader |
| **G1 14:45** | Simulator validated? Compute benchmark → shrink or fan out. Walking skeleton end to end with P2. | Walking skeleton | GPU profile in, or fall back to synthetic |
| 14:45–15:20 | Task 4 (oracle) | Task 3 finished; Task 5 code, including baselines, slot caps, reserve tasks, hashes and the calibration task | Task 6 finished; serve 1–2 open-weight models on Modal with vLLM (timeboxed to 20 minutes); write `models.txt` |
| 15:20–15:45 | Run generation with P2; tasks are appended as they are accepted | Run generation, then the 8 reserve tasks and the calibration task; check the output | Pilot on the first 6 accepted tasks, plus a `loadtest` run on 1 task; estimate API cost |
| **G2 15:45 (slip limit 16:20)** | Freeze: check that `models.txt`, with its `# H5:` line, is committed; then tag plus sha | | Pilot result in; reserve swap if the A8 rule fires |
| 15:45–16:45 | Task 9: calibration | Task 9: free-form probe | Task 7: launch the full run; write and test the analysis code while it runs |
| 16:45–17:30 | Fresh-clone check; write up calibration in A6; teardown and spend check | Task 8: A9 results and README | `analysis/report.py` → tables and figures |
| 17:30–17:45 | Video (all) | Video | Final commit and **submit** |
| 17:45–18:00 | Buffer | | |

## Verification (end to end)

1. **Tests:** `pytest -q` passes, including:
   - the M/D/1 and Erlang C checks;
   - the fail-fast exactness test;
   - the lower-bound test on passing configs;
   - the oracle vs. exhaustive comparison;
   - the profile monotonicity test;
   - the nearest-rank p95 boundary tests (6 of 110; 2 of 21 dropped);
   - the buffer-only-while-active test;
   - the trace-hash refusal test;
   - the generation termination test;
   - the Review Focus tests.
2. **Data check:** `python -m capacitybench.generate --check data/tasks.jsonl`.
   - 24 tasks, or the smaller N allowed by G2, with substitutions listed;
   - every oracle passed ≥ 4 of 5 validation traces, and the oracle's held-out pass rate is printed and copied into A9;
   - GPU coverage and the number of distinct oracle configs are printed and copied into A9;
   - every naive baseline fails or has efficiency ≤ 0.5;
   - every trace hash matches.
3. **Grader sanity:** oracle answers score 1.0 where `heldout_passes ≥ 4`; the naive and over-provision answers score as recorded in `baselines`.
4. **Inspect smoke run:** one cheap model, 2 tasks, both modes. Logs open in `inspect view`.
5. **Full run** produces `results/summary.csv`, including the baseline rows.
   - **H5:** the paired difference for the pair named in `models.txt` before the freeze has a 95% CI that excludes 0. Never use best vs. worst chosen after the runs. Other pairs are Holm-adjusted.
   - **H6:** reported.
6. **Fresh-clone rerun** (Task 8) works with one command.
7. **Task 9 outputs:** `results/calibration.md` holds the 4 verdicts, the relative errors against the criterion committed in advance, the subtracted round-trip median, and the spend. The probe results are in A9. If either did not run, A8 says so.
8. **Modal hygiene:** `modal app list` shows no CapacityBench app still deployed at submission, and total Modal spend is recorded in A9.

## Open items to confirm at kickoff (they do not block the plan)

- The hosted platform's task format. If it is not Inspect, wrap `grade.py` and `render` in its adapter; the core does not change.
- **Models: decided.** API models on our API credits, plus open-weight models we serve on Modal (Task 7). The exact IDs and settings go in `models.txt` before the freeze.
- **Deadline: confirmed.** Submission is due at 18:00; the timeline above uses wall-clock times.
- **Modal credits: confirmed, $280.**
  - Expected use is $12–42: Task 1b under $1, calibration under $2, open-weight serving about $10–30, and the Task 10 GPU spot check $1–9.
  - Caps and teardown are in Global Constraints.
- Whether code written before the event is allowed.
- What InfraBench measures, which affects the A3 wording. P3 checks this at kickoff.
- Whether Docker is available, for the Task 10 Python ablation.
