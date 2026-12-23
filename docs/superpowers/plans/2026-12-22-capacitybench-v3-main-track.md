# CapacityBench v3, main track (NeurIPS 2027 E&D): Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ground the benchmark in real hardware so that its rankings survive the "it's only a simulator" objection, and make robustness to the service model the pre-registered headline. That means:
- measured latency profiles for several models and GPUs;
- latency jitter and per-call overhead in the simulator;
- a sim-vs-real validation on 36 configs;
- a pool of real arrival traces;
- grading that is robust across service models;
- code-execution and calculator ablations;
- probabilistic self-assessment;
- a 160-task set, at least 10 models and dataset packaging for E&D.

**Architecture:**
- This plan starts after the workshop plan's Task 8 (`frozen-v2`) and reuses its baselines, slack and v2 analysis.
- It is the first plan that edits frozen simulator files.
  - Every edit is an optional field or code path whose default reproduces v1 and v2 bit for bit.
  - The guard tests enforce this.
  - The team must agree to each edit before its PR merges (AGENTS.md rule 10).
- New data lives under `data/v3/`, results under `results/v3/`, and the freeze is `frozen-v3`.

**Tech Stack:**
- Python 3.11, numpy 2.4.6 (pinned), pydantic 2, Inspect AI with a Docker sandbox, optuna, Modal (GPU measurement and validation), mlcroissant.
- LaTeX, with the NeurIPS 2027 template.

**Spec:**
- [`docs/research/2026-12-22-paper-viability/report.md`](../../research/2026-12-22-paper-viability/report.md), priorities 7–14.
- [`docs/thesis.md`](../../thesis.md) A5–A6, for the simulator semantics this plan extends.
- `docs/v2/preregistration.md`, which comes from the workshop plan's Task 7.

## Global Constraints

- All workshop-plan Global Constraints hold, with three changes. The new frozen sets are `data/v2/*`, `models_v2.txt` and `docs/v2/preregistration.md`. Stochastic baseline seeds work as before. The load-test budget stays 8.
- **Additive edits to frozen files only.** Allowed files: `capacitybench/{schema,sim,grade,traffic,prompts,inspect_task}.py`. Allowed edits:
  - a new optional field with a default;
  - a new `Literal` value;
  - a new mode;
  - passing an existing parameter that is currently left at its default.

  Every such PR keeps `tests/test_v1_guard.py` and `tests/test_v2_guard.py` (Task 2) green, and its commit carries `Ruling: frozen-file edit (additive) — <what> — defaults reproduce v1/v2 exactly`.
- **The oracle lower bound stays valid** (AGENTS.md rule 8). Jitter and overhead may only add non-negative time. Overhead is never billed. Rerun `test_lower_bound_valid` and `test_pruned_equals_exhaustive` with jitter enabled.
- **GPUs and models.**
  - Measured GPUs: `T4`, `L4`, `A10G`, `A100-40GB`, `H100`. These are Modal GPU strings; verify each with Context7 `/websites/modal` before measuring.
  - Measured models, all batched and non-generative (continuous batching stays out of scope):

    | Model | Profile |
    |---|---|
    | `BAAI/bge-small-en-v1.5` | embed-small |
    | `BAAI/bge-large-en-v1.5` | embed-large |
    | `BAAI/bge-reranker-base` | rerank-base |
    | `google/vit-base-patch16-224` | vit-base |
    | `openai/clip-vit-base-patch32` | clip-image |

  - Measured batch sizes are 1, 2, 4, 8, 16, 32 and 64, with 5 warm-ups and 40 timed runs per size, plus 3 cold starts per GPU.
- **Prices** come from `https://modal.com/pricing`, fetched on the day of the build. Record the fetch date in `data/v3/profiles.json` `_meta`.
- **Modal spend caps.** These sit within the $5k follow-up credits, and each needs the user's go-ahead before it is spent.
  - Task 1 measurement: ≤ $25.
  - Task 3 validation: ≤ $100.
  - Task 10 open-weight serving: give an estimate and get approval.
  - Every Modal function sets `timeout=`.
  - After every session, run `scripts/modal_teardown.sh` and check `modal app list`.
- **v3 task set:** 160 tasks = 5 profiles × 4 scenarios (`steady`, `diurnal`, `burst`, `replay`) × 4 tightness levels × 2 replicates. Generator seed 2. Output goes to `data/v3/tasks.jsonl`.
- **Delivery:** as in the workshop plan. Branch names are `v3-<N>-<slug>`.

## Review Focus

1. **Jitter makes the oracle's lower bound invalid.** A sampled extra time below 0 would let the pruned search skip the true optimum. Test: `test_lower_bound_valid_with_jitter` and `test_pruned_equals_exhaustive_with_jitter` (Task 2).
2. **Replay traffic leaks trace information into the prompt** (rule 2). Window indices, seeds or per-seed statistics must not appear. Test: `test_render_replay_has_no_seed_or_window_stats` (Task 4).
3. **Defaults drift.** An "optional" field changes v1 or v2 scores. Test: `test_v1_guard.py` and `test_v2_guard.py` on every branch (Task 2).
4. **Circular validation.** Overhead or jitter fitted on the same runs used to validate. Test: `test_validation_uses_frozen_profile_hash` (Task 3). It asserts that the profile sha256 recorded in the validation plan equals the file read at analysis time.
5. **A family member makes a task infeasible.** `robust_oracle` must return None, and the task must be reported as excluded rather than silently scored. Test: `test_robust_oracle_none_when_any_member_infeasible` (Task 5).

---

### Task 1: Measured latency profiles on real GPUs

**Files:**
- Create: `modal_profiling/measure_profiles.py`, generalised from `modal_profiling/measure_gpus.py`: a `MODELS` registry and the `--model`, `--gpu` and `--out` flags.
- Create: `capacitybench/profiles_v3.py`
- Create: `tests/test_profiles_v3.py`
- Create: `data/v3/measured/<profile>/<gpu>.json` and `data/v3/profiles.json`

**Interfaces:**
- Produces:
  - `MEASURE_SIZES = (1, 2, 4, 8, 16, 32, 64)` and `N_QUANTILES = 21`.
  - `table_and_jitter(samples_ms: dict[int, list[float]]) -> tuple[dict[int, float], dict[int, list[float]]]`.
    - Table: the p05 of each size.
    - Jitter: the 21 quantiles (0%, 5%, …, 100%) of `max(0, sample - p05)`.
    - The table is then made monotone non-decreasing in b (cumulative max), and per-item non-increasing: `latency(b)/b ≤ latency(b_prev)/b_prev`, clipping `latency(b)` down where that fails.
    - Any adjustment sets the flag `monotone_adjusted`.
  - `build_profiles(measured_dir: Path, prices: dict[str, float]) -> dict`, in the same JSON shape as `data/profiles.json`, with the per-GPU extra keys `jitter_q_ms` (per batch size), `call_overhead_ms` and `provenance`.
  - `call_overhead_ms` is the median of (client round trip − in-container execution) over 50 warm no-op batched calls per GPU. It is measured in the same session; the harness from `modal_calibration/calibrate.py` (`noop`) shows how.

- [ ] **Step 1: Write the failing tests.**

```python
def test_table_is_p05_and_jitter_nonnegative():
    s = {1: [10, 11, 12, 13, 50] * 8, 2: [11, 12, 13, 14, 60] * 8}
    table, jit = P.table_and_jitter(s)
    assert table[1] == pytest.approx(np.percentile(s[1], 5, method="inverted_cdf"))
    assert all(q >= 0 for qs in jit.values() for q in qs) and len(jit[1]) == 21
    assert jit[1] == sorted(jit[1])

def test_table_monotone_and_per_item_non_increasing():
    s = {1: [10.0] * 40, 2: [9.0] * 40, 4: [50.0] * 40}
    table, _ = P.table_and_jitter(s)
    assert table[2] >= table[1]
    assert table[4] / 4 <= table[2] / 2 + 1e-12

def test_build_profiles_roundtrips_through_load_profiles(tmp_path):
    # write two fake measurement files, build, json-dump, then traffic.load_profiles() must accept it
    ...
    profs = load_profiles(tmp_path / "profiles.json")
    assert set(profs["embed-small"]) == {"T4", "L4"}
```

The `...` in the last test means: write `tmp_path/measured/embed-small/{T4,L4}.json` with `raw_samples_ms`, `cold_start_ms` and `call_overhead_ms` fields in the shape of `data/measured/embed_small.json`. Then call `build_profiles` and dump its output to `tmp_path/profiles.json`. `load_profiles` drops the unknown keys until Task 2 adds them to `GpuOption`.

- [ ] **Step 2: Run them to see them fail. Implement `capacitybench/profiles_v3.py`. Run them to pass, then `pytest`.**
- [ ] **Step 3: Get the go-ahead and measure.**
  - Estimate the cost: 5 models × 5 GPUs × about 6 minutes of GPU time each, at the day's prices. Ask the user.
  - Then run one process per (model, GPU) pair: `CB_GPU=<gpu> modal run modal_profiling/measure_profiles.py --model <profile> --gpu <gpu> --out data/v3/measured/<profile>/<gpu>.json`.
  - Then run `bash scripts/modal_teardown.sh`.
- [ ] **Step 4: Build and inspect.**
  - Build with `python -m capacitybench.profiles_v3 --measured data/v3/measured --out data/v3/profiles.json`.
  - Expected: every profile has 5 GPUs, and no table has `monotone_adjusted` on more than 2 sizes. If more are adjusted, look at the raw samples for outliers before going on.
- [ ] **Step 5: Commit.**

```bash
git add modal_profiling/measure_profiles.py capacitybench/profiles_v3.py tests/test_profiles_v3.py data/v3/measured data/v3/profiles.json
git commit -m "feat: measured latency profiles (5 models x 5 GPUs) with jitter quantiles and call overhead"
```

---

### Task 2: Simulator jitter and per-call overhead (frozen-file edit)

**Files:**
- Modify: `capacitybench/schema.py`. Add `GpuOption.jitter_q_ms: dict[int, list[float]] = {}` and `GpuOption.call_overhead_ms: float = 0.0`.
- Modify: `capacitybench/sim.py`.
  - A batch's service time becomes `interp_latency(gpu, b) + extra`. `extra` is linear interpolation of `jitter_q_ms` at `u ~ U(0, 1)`. Its quantiles come from the nearest measured size ≥ b. `u` is drawn from `np.random.default_rng([seed, 1])`, once per executed batch, in event order.
  - With an empty `jitter_q_ms`, there is no draw and `extra = 0`.
  - Each measured request's recorded latency gains `+ call_overhead_ms`. Overhead does not occupy the container, is not billed, and does not change timeouts.
  - Fail-fast p95 accounting uses the same latency, including overhead.
- Modify: `capacitybench/grade.py`. `evaluate` passes `seed=s` to `simulate`.
- Modify: `capacitybench/inspect_task.py`. `load_test` passes `seed=spec.dev_seed`.
- Create: `tests/test_v2_guard.py`
- Modify: `tests/test_sim.py` and `tests/test_oracle.py`

- [ ] **Step 1: Write the v2 guard.** It must pass before any change. It is `test_v1_guard.py` with the path `data/v2/tasks.jsonl` and `len == 96`; for `random` it checks `mean_score` against a regrade with `generate.random_configs` and the stored seed rule. Also add a fixture task with jitter and overhead in `tests/test_sim.py`: `hand_gpu` with `jitter_q_ms={b: list(np.linspace(0, 20, 21)) for b in (1,2,4,8,16,32)}` and `call_overhead_ms=40.0`.
- [ ] **Step 2: Write the failing tests.**

```python
def test_defaults_bit_identical(tiny_task):
    a = traffic.arrivals(tiny_task.traffic, tiny_task.heldout_seeds[0])
    c = Config(**HAND_PASSING_CONFIG)
    assert sim.simulate(tiny_task, c, a, seed=0) == sim.simulate(tiny_task, c, a, seed=123)

def test_overhead_shifts_latency_not_cost(tiny_task):
    a = np.array([0.0])  # one request, no queueing
    c = Config(**{**HAND_PASSING_CONFIG, "wait_ms": 0, "min_containers": 1})
    base = sim.simulate(tiny_task, c, a, warmup_s=0)
    t2 = tiny_task.model_copy(update={"gpus": {"HAND": tiny_task.gpus["HAND"].model_copy(update={"call_overhead_ms": 40.0})}})
    r = sim.simulate(t2, c, a, warmup_s=0)
    assert r.p95_ms == pytest.approx(base.p95_ms + 40.0)
    assert r.cost_usd == base.cost_usd and r.billed_s == base.billed_s

def test_jitter_deterministic_and_seed_dependent(jitter_task):
    a = traffic.arrivals(jitter_task.traffic, 1)
    c = Config(**HAND_PASSING_CONFIG)
    assert sim.simulate(jitter_task, c, a, seed=1) == sim.simulate(jitter_task, c, a, seed=1)
    assert sim.simulate(jitter_task, c, a, seed=1) != sim.simulate(jitter_task, c, a, seed=2)

def test_jitter_never_reduces_busy_time(jitter_task, tiny_task):
    a = traffic.arrivals(tiny_task.traffic, 1)
    c = Config(**HAND_PASSING_CONFIG)
    assert sim.simulate(jitter_task, c, a, seed=1).busy_s >= sim.simulate(tiny_task, c, a, seed=1).busy_s
```

In `tests/test_oracle.py`, parametrise the existing `test_lower_bound_valid` and `test_pruned_equals_exhaustive` over `[tiny_task, jitter_task]`, under the names `..._with_jitter`. Add `test_failfast_agrees_with_full_with_overhead`: for 30 configs, `fail_fast=True` aborts only on configs whose full run fails the same target.

- [ ] **Step 3: Run them to see them fail. Implement the edits listed under Files. Run `pytest`.** The whole suite must pass, including `test_v1_guard.py`, `test_v2_guard.py`, the M/D/1 and Erlang C checks, and the runtime-budget test.
- [ ] **Step 4: Check the speed.** Simulations per second on a 7,500-request trace with jitter must stay within 1.5× of the no-jitter rate (`test_runtime_budget`). If it does not, vectorise the draws per container burst rather than per batch, and keep the event-order determinism.
- [ ] **Step 5: Commit.** Include the `Ruling:` line from Global Constraints, then open the PR. Get the team's agreement before it merges.

```bash
git add capacitybench/schema.py capacitybench/sim.py capacitybench/grade.py capacitybench/inspect_task.py tests/
git commit -m "feat: service-time jitter and per-call overhead in the simulator (defaults reproduce v1/v2)"
```

---

### Task 3: Sim-vs-real validation at scale

**Files:**
- Create: `modal_calibration/v3/plan.py`, `modal_calibration/v3/replay.py` and `modal_calibration/v3/analyze.py`
- Create: `tests/test_validation_v3.py`
- Create: `data/v3/validation/plan.json`, `data/v3/validation/run.json` and `results/v3/validation.md`

**Interfaces:**
- Produces:
  - `pick_validation_configs(task: TaskSpec) -> dict[str, Config]`, 12 configs per task with these keys:
    - `oracle`;
    - `p95_pass_1`, `p95_pass_2`: passing on the sim, with sim p95 in [0.8, 1.0] × target, closest first;
    - `p95_fail_1`, `p95_fail_2`: failing only on p95, with sim p95 in (1.0, 1.2] × target;
    - `idle_pass`, `idle_fail`: closest to the idle budget on each side;
    - `over`, `naive`, `heuristic`;
    - `buffer`: the oracle with `buffer_containers` at its maximum;
    - `cold`: the oracle with `min_containers` 0, `scaledown_window_s` 10.
    - Where a slot has no candidate, the next-closest config on the grid fills it, and the substitution is recorded.
  - `write_plan(tasks: list[TaskSpec], profiles_path: Path, out: Path) -> dict`. It records the profile file's sha256, the configs, 2 held-out seeds per task, and the arrival schedules.
  - `analyze(plan: dict, run: dict, tasks) -> dict`. It returns:
    - `verdict_agreement`: the share of (config, trace, target) triples where sim and real agree;
    - `overall_agreement`: the share of (config, trace) pairs with the same pass/fail;
    - `p95_rel_err`: the median and the 90th percentile of |sim − real| / real, signed medians included;
    - `cost_rel_err`;
    - `cost_order_spearman`, per task;
    - `profile_sha256_ok`.
- **Pre-registered acceptance, written into `plan.json` before running:** `overall_agreement ≥ 0.90` and |median signed p95 error| ≤ 10%.
  - If both hold, the simulator is reported as validated within these bounds.
  - If either fails, the measured error band becomes the robust-grading family in Task 5, and the paper reports the failure as a result.

- [ ] **Step 1: Write the failing tests.**
  - `test_pick_validation_configs_twelve_distinct_and_valid` (on `tiny_task_with_oracle`).
  - `test_validation_uses_frozen_profile_hash`: `analyze` raises if `plan["profile_sha256"]` differs from the sha256 of the current profile file.
  - `test_analyze_hand_values`: 2 configs × 1 trace, with hand-written run records, giving agreement 0.5 and p95 relative error exactly 0.1.
- [ ] **Step 2: Run them to see them fail. Implement. Run them to pass, then `pytest`.**
- [ ] **Step 3: Choose the tasks** for validation from the v3 candidate set: one `embed-small` task per scenario (`steady`, `diurnal`, `burst`), the first accepted in generation order. Do not choose by model results. This gives 36 configs × 2 traces = 72 replays.
- [ ] **Step 4: Build the replay harness.** `modal_calibration/v3/replay.py` follows `modal_calibration/calibrate.py`, with three changes:
  - The container runs the real `bge-small-en-v1.5` on the task's GPU, the same image as Task 1, instead of sleeping.
  - Apps are named `capacitybench-v3val-<task>-<key>`.
  - One task's 12 apps are deployed at a time.

  Every function sets `timeout=`, and the script stops only its own apps.
- [ ] **Step 5: Get the go-ahead and run.**
  - Estimate the cost: 72 replays × about 6 minutes × the mean GPU container count. Present it; the cap is $100.
  - Run `python modal_calibration/v3/replay.py`.
  - Then run `bash scripts/modal_teardown.sh && modal app list`.
- [ ] **Step 6: Analyse and commit.** Run `python -m modal_calibration.v3.analyze --out results/v3/validation.md`. Record the acceptance verdict exactly as the pre-registered rule gives it.

```bash
git add modal_calibration/v3 tests/test_validation_v3.py data/v3/validation results/v3/validation.md
git commit -m "feat: sim-vs-real validation on 36 configs x 2 traces with pre-registered acceptance"
```

---

### Task 4: Real arrival traces (`replay` scenario)

**Files:**
- Create: `scripts/fetch_azure2021.sh`. It downloads the Azure Functions 2021 invocation trace from `github.com/Azure/AzurePublicDataset` and checks its sha256.
- Create: `capacitybench/traces.py` and `tests/test_traces.py`
- Create: `data/v3/traces/azure2021_windows.npz` (derived), `data/v3/traces/SOURCE.md` (licence, citation, derivation, sha256)
- Modify: `capacitybench/schema.py`.
  - `TrafficSpec.kind` gains `"replay"`.
  - New optional fields: `pool: str | None = None`, `rate_band: tuple[float, float] | None = None`.
- Modify: `capacitybench/traffic.py`. `arrivals` dispatches `replay` to `traces.replay_arrivals`.
- Modify: `capacitybench/prompts.py`. `_traffic` describes replay by pool statistics only.
- Modify: `capacitybench/generate.py`. `SCENARIOS_V3` adds `"replay"`, with traffic drawn as `rate_band` = log-uniform centre ×/÷ 1.25. `traffic_rates` for replay returns the pool band's mean and its p95 per-second peak.

**Interfaces:**
- Produces:
  - `BIN_MS = 100` and `WINDOW_S = 360` (60 s of warm-up plus a 300 s horizon).
  - `build_windows(invocations_csv: Path, out: Path, max_windows: int = 2000) -> None`.
    - Windows are per function, non-overlapping, and 360 s long.
    - Counts go into 100 ms bins as `uint16`.
    - Windows with a mean rate in [1, 200] rps are kept.
    - When more qualify, a deterministic subsample of `max_windows` is taken by sha256 of the window key.
    - The output is an npz with `counts[n, 3600]` and `mean_rps[n]`.
  - `load_pool(name: str) -> tuple[np.ndarray, np.ndarray]`, cached.
  - `replay_arrivals(spec: TrafficSpec, seed: int, warmup_s: int = 60) -> np.ndarray`.
    - The candidates are the windows with `mean_rps` within `rate_band`.
    - `rng = default_rng(seed)` picks one window.
    - Within each bin, arrivals are uniform, drawn from the same `rng`.
    - The result is sorted ms in [−warmup_s·1000, horizon·1000).
    - It raises if no window falls in the band.
  - `pool_stats(spec) -> dict`, computed over all candidate windows in the band, never per seed: `n_windows`, `mean_rps` p10/p50/p90, peak-to-mean p50/p90, and burst share (bins above 3× the window mean). `render` shows only these.

- [ ] **Step 1: Check the licence.** Read the dataset's licence in `AzurePublicDataset`. If it does not allow redistributing a derived extract, store only `scripts/fetch_azure2021.sh` and the derivation code, and have `load_pool` build the npz locally on first use, checked against a recorded sha256. Write the decision into `SOURCE.md`.
- [ ] **Step 2: Write the failing tests.**

```python
def test_replay_deterministic_sorted_in_range(pool_fixture):
    spec = TrafficSpec(kind="replay", base_rps=10.0, pool="fixture", rate_band=(5.0, 20.0))
    a, b = traffic.arrivals(spec, 11), traffic.arrivals(spec, 11)
    assert np.array_equal(a, b) and np.all(np.diff(a) >= 0)
    assert a.min() >= -60_000 and a.max() < 300_000

def test_replay_counts_match_window_bins(pool_fixture):
    spec = TrafficSpec(kind="replay", base_rps=10.0, pool="fixture", rate_band=(5.0, 20.0))
    a = traffic.arrivals(spec, 11)
    hist = np.histogram(a, bins=np.arange(-60_000, 300_001, traces.BIN_MS))[0]
    assert any(np.array_equal(hist, w) for w in pool_fixture.counts)  # equals one of the pool's windows

def test_replay_raises_on_empty_band(pool_fixture):
    with pytest.raises(ValueError):
        traffic.arrivals(TrafficSpec(kind="replay", base_rps=550.0, pool="fixture", rate_band=(500.0, 600.0)), 11)

def test_render_replay_has_no_seed_or_window_stats(pool_fixture, tiny_task):
    t = tiny_task.model_copy(update={"traffic": TrafficSpec(kind="replay", base_rps=10.0, pool="fixture", rate_band=(5.0, 20.0))})
    text = prompts.render(t, "loadtest", 8)
    for s in [t.dev_seed, *t.oracle_seeds, *t.heldout_seeds, *t.validation_seeds]:
        assert str(s) not in text
    para = prompts._traffic(t)
    allowed = {f"{v:g}" for v in traces.pool_stats(t.traffic).values()} | {"5", "20", "300", "100"}  # band, horizon, bin
    assert set(re.findall(r"\d+(?:\.\d+)?", para)) <= allowed
```

`pool_fixture` monkeypatches `traces.load_pool` to return 3 hand-made windows, two inside the band and one outside, with known bin counts. It exposes them as `pool_fixture.counts`. `_traffic` must format every number with `:g`, so the set comparison is exact.

- [ ] **Step 3: Run them to see them fail. Implement. Run them to pass.** The whole `pytest` must pass, including both guards: a v1 or v2 `TrafficSpec` never has `kind="replay"`, so its traces are unchanged.
- [ ] **Step 4: Build the pool.** Run `bash scripts/fetch_azure2021.sh && python -m capacitybench.traces build --out data/v3/traces/azure2021_windows.npz`, and record the sha256 in `SOURCE.md`.
- [ ] **Step 5: Commit** with the frozen-file `Ruling:` line.

```bash
git add scripts/fetch_azure2021.sh capacitybench/traces.py capacitybench/schema.py capacitybench/traffic.py capacitybench/prompts.py capacitybench/generate.py tests/test_traces.py data/v3/traces
git commit -m "feat: replay scenario from Azure Functions 2021 windows (pool statistics only in the prompt)"
```

---

### Task 5: Grading that is robust across service models

**Files:**
- Create: `capacitybench/robust.py` and `tests/test_robust.py`

**Interfaces:**
- Consumes:
  - Task 3: `results/v3/validation.md` numbers, read from `data/v3/validation/summary.json`, which `analyze` writes.
  - `analysis/sensitivity.perturb`.
  - `oracle.lower_bound_cost` and `oracle.measured_n_min`.
- Produces:
  - `family_from_validation(summary: dict) -> tuple[float, ...]`: the per-batch latency offsets in ms, which are `(0.0, e50, e90)`.
    - For each validated (config, trace) pair, `gap = (real_p95 − sim_p95) / n_b`, where `n_b = max(1, round((sim_p95 − wait_ms) / latency(b)))` is the number of batch service times in the simulated p95.
    - `e50` and `e90` are the median and the 90th percentile of `max(0, gap)`.
    - `analyze` writes the per-pair `gap` values to `summary.json` under `"per_batch_gap_ms"`.
  - `robust_oracle(task: TaskSpec, offsets: Sequence[float]) -> OracleResult | None`: the cheapest config that passes at least 4 of 5 oracle seeds under **every** offset. Its cost is the mean base-model (offset 0) cost. Configs are pruned in base LB order; the base LB is valid for every member, because offsets only add time.
  - `robust_grade(task: TaskSpec, offsets: Sequence[float], raw: str, robust: OracleResult) -> GradeResult`: pass iff at least 4 of 5 held-out traces pass under every offset; efficiency is measured against `robust.heldout_cost_usd`.

- [ ] **Step 1: Write the failing tests.**
  - `test_single_member_family_equals_standard_oracle`: `robust_oracle(t, (0.0,))` equals `oracle.solve(t)`.
  - `test_robust_oracle_cost_not_below_standard`.
  - `test_robust_pruned_equals_exhaustive`, on `tiny_task`.
  - `test_robust_oracle_none_when_any_member_infeasible`: an offset of 10,000 ms gives None.
  - `test_robust_grade_requires_every_member`.
- [ ] **Step 2: Run them to see them fail. Implement. Run them to pass, then `pytest`.**
- [ ] **Step 3: Commit.**

```bash
git add capacitybench/robust.py tests/test_robust.py
git commit -m "feat: robust reference optimum and grading across a measured service-model family"
```

---

### Task 6: Code-execution and calculator ablations

**Files:**
- Modify: `capacitybench/inspect_task.py`. `mode` gains `"loadtest+python"` and `"loadtest+calc"`.
  - `loadtest+python` adds Inspect's `python()` tool and `sandbox=("docker", "capacitybench/sandbox/compose.yaml")`.
  - `loadtest+calc` adds `queueing_calc(config_json) -> str`, which returns `analytic.predict` as JSON with keys `p95_ms`, `idle_usd` and `cost_usd`.
  - Both keep the 8-call `load_test` budget.
- Create: `capacitybench/sandbox/compose.yaml` and `capacitybench/sandbox/Dockerfile`. The image is Python 3.11 with numpy only. The capacitybench package, the task file and the traces are **not** in it.
- Modify: `capacitybench/prompts.py`. `render` accepts the new modes and adds one paragraph per tool.
- Modify: `tests/test_inspect_task.py`

- [ ] **Step 1: Check the Inspect API.** Use Context7 `/ukgovernmentbeis/inspect_ai` for the current `python()` tool, the sandbox arguments and `react` tool composition, and adapt the names in Step 2 to what it shows.
- [ ] **Step 2: Write the failing tests.**
  - `test_mode_tools`: each mode exposes exactly `[]`, `[load_test]`, `[load_test, python]` or `[load_test, queueing_calc]`.
  - `test_calc_tool_equals_analytic_predict`.
  - `test_sandbox_has_no_task_data`: parse the Dockerfile and assert there is no `COPY` of `data/` or `capacitybench/`.
  - `test_render_new_modes_no_seeds`.
  - `test_unknown_mode_raises`.
- [ ] **Step 3: Run them to see them fail. Implement. Run them to pass, then `pytest`.** Include both guards: the existing modes' prompts must be byte-identical. Add `test_render_v1_modes_byte_identical`, which compares against the text rendered at `frozen-v1` for 3 tasks, stored in `tests/fixtures/render_v1/`.
- [ ] **Step 4: Run a pilot.** This needs the user's go-ahead, and Docker running. Run `inspect eval capacitybench/inspect_task.py -T mode=loadtest+python -T tasks_path=data/v2/tasks.jsonl --model anthropic/claude-haiku-5-5 --limit 2 --epochs 1`. Expected: 2 scored samples, with no sandbox errors.
- [ ] **Step 5: Commit** with the frozen-file `Ruling:` line.

```bash
git add capacitybench/inspect_task.py capacitybench/prompts.py capacitybench/sandbox tests/
git commit -m "feat: loadtest+python and loadtest+calc ablation modes"
```

---

### Task 7: Probabilistic self-assessment

**Files:**
- Modify: `capacitybench/schema.py`.
  - Add `Answer.predicted_pass_prob: float | None = None`; a value outside [0, 1] makes the answer invalid.
  - Add `GradeResult.predicted_pass_prob: float | None = None`.
- Modify: `capacitybench/grade.py`, to pass the value through.
- Modify: `capacitybench/prompts.py`. `OUTPUT` asks for `predicted_pass_prob` only when `render(..., ask_prob=True)`. The default False keeps v1 and v2 prompts byte-identical. `inspect_task.capacitybench` gains `ask_prob: bool = False`.
- Create: `analysis/calibration_metrics.py` and `tests/test_calibration_metrics.py`

**Interfaces:**
- Produces:
  - `brier(p: Sequence[float], y: Sequence[bool]) -> float`.
  - `auroc(p, y) -> float`: rank-based, with ties counted as 0.5; `nan` if `y` is constant.
  - `ece(p, y, n_bins: int = 10) -> float`: equal-width bins, weighted by bin count.

- [ ] **Step 1: Write the failing tests.**

```python
def test_brier(): assert cm.brier([1.0, 0.0, 0.5], [True, False, True]) == pytest.approx(0.25 / 3)
def test_auroc_perfect_and_ties():
    assert cm.auroc([0.9, 0.8, 0.1], [True, True, False]) == 1.0
    assert cm.auroc([0.5, 0.5], [True, False]) == 0.5
def test_ece_perfectly_calibrated_is_zero():
    assert cm.ece([0.0] * 10 + [1.0] * 10, [False] * 10 + [True] * 10) == 0.0
def test_answer_prob_out_of_range_invalid(tiny_task_with_oracle):
    g = grade(tiny_task_with_oracle, json.dumps({"config": HAND_PASSING_CONFIG, "predicted_pass_prob": 1.5}))
    assert not g.valid
```

- [ ] **Step 2: Run them to see them fail. Implement. Run them to pass.** The whole `pytest` must pass, including both guards and `test_render_v1_modes_byte_identical`.
- [ ] **Step 3: Commit** with the frozen-file `Ruling:` line.

```bash
git add capacitybench/schema.py capacitybench/grade.py capacitybench/prompts.py capacitybench/inspect_task.py analysis/calibration_metrics.py tests/
git commit -m "feat: probabilistic predicted_pass_prob with Brier, AUROC and ECE"
```

---

### Task 8: Generate the 160-task v3 set

**Files:**
- Modify: `capacitybench/generate.py`.
  - Add `main_slots_v3(replicates: int = 2) -> list[Slot]`: 5 profiles × 4 scenarios × 4 tightness levels × 2 replicates, with `index = 400 + ...`.
  - Add the `--profiles PATH` and `--v3` flags. Profiles come from `data/v3/profiles.json`, and each task's `ConfigSpace.gpus` is all 5 measured GPUs.
- Modify: `tests/test_generate.py`
- Create: `data/v3/tasks.jsonl`, `data/v3/generation_log.jsonl`, `results/v3/search_baselines.csv`, `results/v3/oracle_structure/`, `results/v3/robust_oracles.csv`

- [ ] **Step 1: Write the failing tests.**
  - `test_v3_slots_160_disjoint_from_v1_v2`, as in workshop Task 4.
  - `test_v3_space_uses_profile_gpus`.
- [ ] **Step 2: Run them to see them fail. Implement. Run them to pass, then `pytest`.**
- [ ] **Step 3: Estimate the compute.**
  - Time one oracle solve per scenario on the widest `vit-base` task. The grid is 8,640 configs; jitter is on.
  - If 160 tasks × 1.5 attempts would take more than 12 h on the available cores, stop. Propose a Modal CPU fan-out (`.map`) with a cost estimate, and wait for the go-ahead.
- [ ] **Step 4: Generate and check.**
  - `python -m capacitybench.generate --v3 --replicates 2 --seed 2 --profiles data/v3/profiles.json --out data/v3/tasks.jsonl --log data/v3/generation_log.jsonl`.
  - Then `--check`.
  - Then the workshop baseline and structure CLIs on `data/v3/tasks.jsonl`.
  - Then `python -m capacitybench.robust --tasks data/v3/tasks.jsonl --validation data/v3/validation/summary.json --out results/v3/robust_oracles.csv` (a CLI added in this step: one row per task with the robust oracle, or `excluded`).
- [ ] **Step 5: Apply the diversity gate** from workshop Task 4, Step 5. Stop and report if it fails.
- [ ] **Step 6: Commit.**

```bash
git add capacitybench/generate.py tests/test_generate.py data/v3/tasks.jsonl data/v3/generation_log.jsonl results/v3
git commit -m "feat: 160-task v3 set on measured profiles, with baselines, structure and robust oracles"
```

---

### Task 9: Models, scaffold variant, pre-registration and freeze

**Files:**
- Create: `models_v3.txt`, `docs/v3/preregistration.md`
- Modify: `capacitybench/inspect_task.py`. Add `scaffold: Literal["react", "basic"] = "react"`; `"basic"` uses Inspect's `basic_agent` with the same tools, budget and message limit. Check it with Context7 first.
- Modify: `scripts/run_all.sh`. Add a `MODES` env (default `oneshot loadtest`) and `EXTRA_T` for extra `-T` flags.
- Modify: `tests/test_inspect_task.py`. Add `test_basic_scaffold_same_tools_and_limits`.

- [ ] **Step 1: The user picks the models.**
  - `models_v3.txt` holds the 6 v2 models plus at least 4 more, for at least 10 in total.
  - Ask the user which providers to add, and get their API keys into `.env`.
  - Write each model with the same generation-flag policy as `models.txt`.
  - Name the confirmatory pair (default Opus 5.5 vs Haiku 5.5) in the header.
- [ ] **Step 2: Implement the scaffold option** with its test. `pytest` must be green.
- [ ] **Step 3: Write `docs/v3/preregistration.md`.**
  - **Conditions:**
    - every model × `oneshot` and `loadtest` × 5 epochs, with `ask_prob=True`;
    - `loadtest+python` and `loadtest+calc` for the 3 Claude models and the 2 strongest other models by v2 `oneshot` score;
    - the `basic` scaffold for 2 models in `loadtest`.
  - **Confirmatory hypotheses,** with a Holm correction across R1–R4:
    - **R1:** the Kendall τ between the model ranking by standard score and by robust score (Task 5) is below 0.8.
    - **R2:** zero slack replicates. Spearman(efficiency, slack) is below 0, with the CI excluding 0.
    - **R3, two-sided:** `loadtest+python` minus `loadtest` per model, as a paired CI.
    - **R4, two-sided:** the best `loadtest` model minus the best budget-matched search baseline.
  - **Exploratory:**
    - Brier score, AUROC and ECE per model;
    - whether `loadtest` improves Brier;
    - the `basic` minus `react` scaffold difference;
    - replay minus synthetic score per model;
    - `ranking_stability` at k = 40 and 80.
  - **Validation status:** quote Task 3's pre-registered verdict.
  - **Deviations:** a table.
- [ ] **Step 4: Commit and open the PR.** After the merge, ask the user for the go-ahead to push the tag `frozen-v3`.

```bash
git add models_v3.txt docs/v3/preregistration.md capacitybench/inspect_task.py scripts/run_all.sh tests/test_inspect_task.py
git commit -m "docs: v3 pre-registration, models_v3.txt, basic scaffold option"
```

---

### Task 10: v3 scored runs

- [ ] **Step 1: Estimate the cost and get the go-ahead.** Base the estimate on the v2 run's token usage, scaled to 160 tasks, 5 epochs, ≥ 10 models and the ablation subset, plus Modal serving hours for the open-weight models.
- [ ] **Step 2: Run.**
  - Main conditions: `TASKS=data/v3/tasks.jsonl MODELS_FILE=models_v3.txt EPOCHS=5 EXTRA_T="-T ask_prob=true" LOG_DIR=logs-v3 bash scripts/run_all.sh`.
  - Ablations: the same command with `MODES="loadtest+python loadtest+calc"` and `MODELS_FILTER=<the 5 pre-registered models>`.
  - Scaffold variant: `EXTRA_T="-T ask_prob=true -T scaffold=basic" MODES=loadtest MODELS_FILTER=<the 2 models> LOG_DIR=logs-v3-basic`.
- [ ] **Step 3: Tear down.** `bash scripts/modal_teardown.sh && modal app list`. Expected: no running `capacitybench-*` apps.
- [ ] **Step 4: Analyse.**
  - Run `analysis/v2_report.py` on `logs-v3`. Add robust scores from `capacitybench.robust`, calibration metrics from `analysis/calibration_metrics.py`, and replay versus synthetic splits.
  - Every R1–R4 verdict and exploratory number goes into `results/v3/report_output.txt`.
  - Record every rerun or exclusion in the deviations table.
- [ ] **Step 5: Commit the results.**

```bash
git add results/v3 docs/v3/preregistration.md
git commit -m "results: v3 scored run"
```

---

### Task 11: E&D packaging

**Files:**
- Create: `LICENSE` (the user chooses the code licence), `data/v3/LICENSE` (the data licence, compatible with the Azure trace licence from Task 4), `data/v3/croissant.json`, `docs/v3/datasheet.md`
- Create: `tests/test_croissant.py`

- [ ] **Step 1: The user chooses the licences.** Suggest Apache-2.0 for the code and CC-BY-4.0 for the data, unless the trace licence forces otherwise.
- [ ] **Step 2: Write `data/v3/croissant.json`** with `mlcroissant`:
  - record sets for tasks, profiles, measured latencies, trace windows (or the build script, if the trace may not be redistributed) and results;
  - the Responsible AI fields NeurIPS 2026 made mandatory (check the 2027 E&D call for the current list).
- [ ] **Step 3: Write the test.** `test_croissant_validates` runs `mlcroissant validate --jsonld data/v3/croissant.json`. Skip it when `mlcroissant` is not installed; it is an optional `package` extra.
- [ ] **Step 4: Write `docs/v3/datasheet.md`.** It covers motivation, composition, collection (the Modal measurement dates, GPUs and prices), preprocessing, uses, distribution and maintenance.
- [ ] **Step 5: Commit.** Then ask the user for the go-ahead for each of these publishing actions:
  - uploading to Hugging Face (`leojqian/capacitybench`, private until submission);
  - creating an anonymous mirror for double-blind review.

```bash
git add LICENSE data/v3/LICENSE data/v3/croissant.json docs/v3/datasheet.md tests/test_croissant.py pyproject.toml
git commit -m "docs: E&D packaging (licences, Croissant with RAI fields, datasheet)"
```

---

### Task 12: Main-track paper

**Files:**
- Create: `paper/main/` (NeurIPS 2027 template, `main.tex`, `refs.bib`, `checklist.tex`, `Makefile`)

- [ ] **Step 1: Check the 2027 E&D call.** Read it for the page limit, the required checklist and the code and data rules. Fill the checklist from the actual repo state.
- [ ] **Step 2: Write the paper.**
  - **Contribution, in this order:**
    1. a benchmark of provisioning judgment with an exact reference optimum on held-out traffic;
    2. the finding that agent rankings depend on the service model, and the robust-grading remedy;
    3. a sim-vs-real validation with pre-registered acceptance;
    4. baselines from the constant guess up to dev-exhaustive, plus ablations.
  - **Every number** cites a `results/v3/` file in a LaTeX comment.
  - **Related work** is the positioning table from the workshop paper, updated with any new competitors found by a fresh arXiv and OpenReview search. That search is part of this step; record it in `docs/research/` as a new round.
- [ ] **Step 3: Build.** `make -C paper/main`. Expected: within the page limit and no undefined references.
- [ ] **Step 4: Commit, open the PR, and stop.** Submitting needs the user's and the team's go-ahead, and the author list.

```bash
git add paper/main docs/research
git commit -m "docs: main-track paper draft"
```
