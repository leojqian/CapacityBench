# CapacityBench v2, workshop track: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the frozen hackathon benchmark into a workshop paper. Add the baselines reviewers will demand: budget-matched search, a queueing calculator and a constant guess. Scale to 96 generated tasks, make robustness to the service model the pre-registered headline, run the models, and write it up.

**Architecture:** Every addition is new code: three new modules (`capacitybench/search.py`, `capacitybench/analytic.py`, and analysis scripts under `analysis/`) plus small extensions to non-frozen modules (`generate.py`, `oracle.py`, `scripts/run_all.sh`). Files frozen at `frozen-v1` are not edited in this plan, except one additive optional dependency in `pyproject.toml`. v2 data lives under `data/v2/`, results under `results/v2/`. v1 must keep reproducing exactly; a guard test enforces that.

**Tech Stack:** Python 3.11, numpy 2.4.6 (pinned, never upgrade), pydantic 2, Inspect AI, optuna (new, optional extra `search`), pytest, LaTeX for the paper.

**Spec:**
- [`docs/research/2026-12-22-paper-viability/report.md`](../../research/2026-12-22-paper-viability/report.md), section "Cheap CPU work first", priorities 1–6. It says what to build and why.
- [`docs/thesis.md`](../../thesis.md) A5–A6. They say how the simulator, oracle and grader behave; this plan keeps that behaviour.

## Global Constraints

- **The AGENTS.md section 6 rules hold unchanged:**
  - No LLM in grading, generation, the oracle or any baseline.
  - Never show the agent seeds, traces or the oracle.
  - p95 only through `sim.p95`.
  - Fail-fast only in the oracle and acceptance.
  - All randomness from `np.random.default_rng(seed)`, and events ordered by `(time_ms, seq)`.
  - Off-grid answers score 0 and are never rounded.
  - Run `test_lower_bound_valid` and `test_pruned_equals_exhaustive` after any oracle change.
- **Frozen v1 files.** `capacitybench/{schema,traffic,sim,grade,prompts,inspect_task}.py`, `data/tasks.jsonl`, `data/profiles.json` and `models.txt` are **not edited**. The only frozen-file edit is `pyproject.toml` (Task 1 adds an optional extra), and it needs the team's agreement before merging, as AGENTS.md rule 10 requires.
- **v1 reproduces exactly.** `tests/test_v1_guard.py` (Task 1) must stay green on every branch.
- **The grid is the thesis A5 grid** (`schema.GRID`, `DEFAULT_GPUS`). v2 uses the same grid and the same profiles, `data/profiles.json`. Real profiles are the main-track plan's job.
- **Load-test budget is 8** for agents and for every budget-matched baseline. A probe is one simulation on the task's `dev_seed` trace with `fail_fast=False`. Invalid configs do not use up the budget.
- **Seeds for baselines:** stochastic baselines use `np.random.default_rng(derive_seed(task_id, f"search:{name}", rep))` for `rep in range(10)`.
- **v2 task set:** 96 main tasks, which is 4 replicates × the 24 v1 slot combinations. There are no reserves. Generator seed `--seed 1`. Output goes to `data/v2/tasks.jsonl`.
- **v2 model set:**
  - The 4 frozen models plus Sonnet 5.5, gpt-oss-120b and DeepSeek-V4.1-Flash-1214 (7 models). Every generation flag is in `models_v2.txt`, with its source. Pre-tag fixes (2026-12-23) changed them from v1's: Claude effort at each model's documented default (medium for Opus and Haiku, high for Sonnet), Qwen3-30B-A3B-Instruct-2507-FP8 (non-thinking) at its generation_config sampling (0.7 / 0.8 / top_k 20), and 16,000 output tokens and a 65,536-token context for every open-weight model (prereg Deviations).
  - Ruling: DeepSeek-V4.1-Flash-1214 was added on 2026-12-23, before the `frozen-v2` tag and after the Claude-only pilot, as a larger open-weight model. No open-weight v2 output existed when it was committed; the Claude pilot's scores on 2 tasks were visible when the owner approved it. DeepSeek enters no confirmatory test (prereg Deviations, provenance row).
  - 3 epochs.
  - Both modes, `oneshot` and `loadtest`.
- **Spend gates.** Any API or Modal spend, any `git tag` push, any arXiv or venue submission, and any Hugging Face upload needs the user's explicit go-ahead in conversation. State a cost estimate first.
- **Delivery.**
  - One branch and one PR per task, named `v2-<N>-<slug>`, made from `main` in its own worktree (`git worktree add ../cb-v2-<N> -b v2-<N>-<slug> origin/main`).
  - Never merge; the user merges.
  - Run `pytest` (the whole suite) green before opening a PR.
  - Review each PR with `/code-review` before handing it over.
- **Check external APIs with Context7 before using them:** optuna (`/optuna/optuna`) and Inspect (`/ukgovernmentbeis/inspect_ai`).

## Review Focus

1. **A baseline peeks at held-out or oracle traffic.** Search baselines may only simulate the `dev_seed` trace. Test: `test_probe_only_uses_dev_trace` (Task 1) records every seed passed to `arrivals`.
2. **Budget accounting differs from the agent's `load_test` tool.** Invalid configs must be free, the budget never exceeded, and a repeated config charged like the tool charges it. Test: `test_budget_parity_with_tool` (Task 1).
3. **A task where nothing passes on the dev trace,** or traffic with zero arrivals. `choose` must still return a config, and the analytic predictor must not divide by zero. Tests: `test_choose_when_nothing_passes` (Task 1) and `test_predict_zero_traffic` (Task 2).
4. **v1 drift.** A new function reused from v1 code changes a v1 score. Test: `test_v1_frozen_oracles_and_baselines_regrade_identically` (Task 1).
5. **Task-ID or seed collisions between v1 and v2.** If they collided, v2 tasks would share traces with v1 tasks. Test: `test_v2_ids_and_slot_indices_disjoint_from_v1` (Task 4).

---

### Task 1: Budget-matched search baselines

**Files:**
- Create: `capacitybench/search.py`
- Create: `tests/test_search.py`
- Create: `tests/test_v1_guard.py`
- Modify: `pyproject.toml`: under `[project.optional-dependencies]`, add `search = ["optuna==<exact version from Context7/PyPI on the day>"]`.
- Modify: `requirements-lock.txt`: append optuna and its new transitive pins (from `uv pip compile`).

**Interfaces:**
- Consumes:
  - `sim.simulate(task, config, arrivals, *, fail_fast=False) -> SimResult` and `sim.meets(task, r) -> dict[str, bool]`.
  - `traffic.arrivals(spec, seed)`.
  - `grade.grade(task, raw_answer: str) -> GradeResult`.
  - `generate.random_configs(task, rng, k)` and `generate.heuristic_config(task)`.
  - `schema.KNOBS` and `schema.GRID`.
- Produces:
  - `Probe = Callable[[Config], SimResult]` and `History = list[tuple[Config, SimResult]]`.
  - `dev_probe(task: TaskSpec) -> Probe`.
  - `n_unmet(task: TaskSpec, r: SimResult) -> int`.
  - `config_rank(task: TaskSpec, c: Config) -> tuple[int, ...]`.
  - `choose(task: TaskSpec, history: History) -> Config`.
  - `random_search(task, probe, budget: int, rng: np.random.Generator) -> History`.
  - `local_search(task, probe, budget: int, rng: np.random.Generator | None = None) -> History`.
  - `tpe_search(task, probe, budget: int, rng: np.random.Generator) -> History`.
  - `dev_exhaustive(task, probe) -> History`.
  - `SEARCHERS: dict[str, Callable]`, with keys `"random"`, `"local"` and `"tpe"`.
  - `grade_config(task, c: Config) -> GradeResult`.
  - `run_task(task: TaskSpec, budget: int = 8, reps: int = 10) -> list[dict]`. Each row has keys `task_id, baseline, rep, config, n_probes, valid, passed, efficiency, score`; `config` is a JSON string of `Config.model_dump()`.

- [ ] **Step 1: Write the v1 guard test.** It must pass now, before anything else changes, and it pins rule 4 of the Review Focus.

```python
# tests/test_v1_guard.py
import json
import math
from capacitybench import generate as G
from capacitybench.grade import grade

TASKS = G.read_jsonl("data/tasks.jsonl")
BASELINES = {"naive": G.naive_config, "over": G.over_config, "heuristic": G.heuristic_config}

def _same(a, b):  # GradeResult dumps; NaN/inf-safe float compare
    return all((isinstance(a[k], float) and isinstance(b[k], float) and (a[k] == b[k] or (math.isnan(a[k]) and math.isnan(b[k]))))
               or a[k] == b[k] for k in a)

def test_v1_frozen_oracles_and_baselines_regrade_identically():
    assert len(TASKS) == 24
    for t in TASKS:
        g = grade(t, json.dumps({"config": t.oracle.config.model_dump()}))
        assert g.passed and g.score == 1.0
        for name, fn in BASELINES.items():  # tasks.jsonl stores GradeResult dumps, not configs
            got = grade(t, json.dumps({"config": fn(t).model_dump()})).model_dump()
            assert _same(got, t.baselines[name]), (t.task_id, name)
```

- [ ] **Step 2: Run it.** `pytest tests/test_v1_guard.py -v`. Expected: PASS. If it fails, stop and tell the human: v1 already does not reproduce.

- [ ] **Step 3: Write the failing search tests.**

```python
# tests/test_search.py
import json
import numpy as np
import pytest
from capacitybench import search, sim, traffic
from capacitybench.generate import heuristic_config
from capacitybench.schema import KNOBS, Config

def _rng(): return np.random.default_rng(0)

def test_probe_only_uses_dev_trace(tiny_task_with_oracle, monkeypatch):
    seen = []
    real = traffic.arrivals
    monkeypatch.setattr(search, "arrivals", lambda spec, seed, **kw: seen.append(seed) or real(spec, seed, **kw))
    probe = search.dev_probe(tiny_task_with_oracle)
    for name, fn in search.SEARCHERS.items():
        fn(tiny_task_with_oracle, probe, 8, _rng())
    assert set(seen) == {tiny_task_with_oracle.dev_seed}

def test_probe_matches_load_test_semantics(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    c = t.oracle.config
    want = sim.simulate(t, c, traffic.arrivals(t.traffic, t.dev_seed), fail_fast=False)
    assert search.dev_probe(t)(c) == want

@pytest.mark.parametrize("name", ["random", "local", "tpe"])
def test_budget_parity_with_tool(tiny_task_with_oracle, name):
    t = tiny_task_with_oracle
    h = search.SEARCHERS[name](t, search.dev_probe(t), 8, _rng())
    assert len(h) <= 8
    assert all(t.space.validate_config(c, t.gpus) is None for c, _ in h)
    if name == "random":
        assert len(h) == 8 and len({c for c, _ in h}) == 8

def test_choose_prefers_cheapest_passing(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    h = search.dev_exhaustive(t, search.dev_probe(t))
    passing = [(r.cost_usd, search.config_rank(t, c), c) for c, r in h if search.n_unmet(t, r) == 0]
    assert search.choose(t, h) == min(passing)[2]

def test_choose_when_nothing_passes(tiny_task_with_oracle):
    t = tiny_task_with_oracle.model_copy(update={"targets": tiny_task_with_oracle.targets.model_copy(update={"p95_ms": 0.001})})
    h = search.random_search(t, search.dev_probe(t), 8, _rng())
    c = search.choose(t, h)
    assert c in {x for x, _ in h}
    assert search.n_unmet(t, dict(h)[c]) == min(search.n_unmet(t, r) for _, r in h)

def test_local_search_starts_at_heuristic_and_moves_one_knob(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    h = search.local_search(t, search.dev_probe(t), 8)
    assert h[0][0] == heuristic_config(t)
    for (a, _), (b, _) in zip(h, h[1:]):
        assert sum(getattr(a, k) != getattr(b, k) for k in KNOBS) >= 1  # probes are neighbours of the current point
    # every accepted move (new current) differs from the previous current in exactly one knob:
    cur = h[0][0]
    for c, r in h[1:]:
        if search._f(t, r) < search._f(t, dict(h)[cur]):
            assert sum(getattr(c, k) != getattr(cur, k) for k in KNOBS) == 1
            cur = c

@pytest.mark.parametrize("name", ["random", "tpe"])
def test_deterministic_given_seed(tiny_task_with_oracle, name):
    t = tiny_task_with_oracle
    a = search.SEARCHERS[name](t, search.dev_probe(t), 8, np.random.default_rng(7))
    b = search.SEARCHERS[name](t, search.dev_probe(t), 8, np.random.default_rng(7))
    assert [c for c, _ in a] == [c for c, _ in b]

def test_run_task_rows(tiny_task_with_oracle):
    rows = search.run_task(tiny_task_with_oracle, budget=8, reps=2)
    names = {r["baseline"] for r in rows}
    assert names == {"random", "local", "tpe", "dev_exhaustive"}
    assert sum(r["baseline"] == "random" for r in rows) == 2
    assert sum(r["baseline"] == "local" for r in rows) == 1
    for r in rows:
        Config(**json.loads(r["config"]))
        assert 0.0 <= r["score"] <= 1.0
```

`tiny_task_with_oracle`'s grader needs `trace_sha256` for the held-out seeds, and the fixture sets them. `_f` is the private objective `(n_unmet, cost_usd)`; the test uses it on purpose to check that accepted moves are improvements.

- [ ] **Step 4: Run it to see it fail.** `pytest tests/test_search.py -v`. Expected: every test fails with `ModuleNotFoundError: capacitybench.search`.

- [ ] **Step 5: Implement `capacitybench/search.py`.**
  - **`dev_probe`:** compute `arrivals(task.traffic, task.dev_seed)` once. Import `arrivals` at module level, so the test can monkeypatch `search.arrivals`. Return a closure calling `simulate(..., fail_fast=False)`.
  - **`n_unmet`:** `3 - sum(meets(task, r).values())`.
  - **`config_rank`:** the index of each knob's value in `task.space`'s lists, in `KNOBS` order.
  - **`_f(task, r)`:** `(n_unmet(task, r), r.cost_usd)`.
  - **`choose`:** the minimum over history of `(n_unmet, cost_usd, config_rank)`.
  - **`random_search`:** `generate.random_configs(task, rng, k=budget)`, each probed once.
  - **`local_search`:**
    - Start: probe `heuristic_config(task)`. That counts as 1 probe.
    - Value order per knob: GPUs sorted by `(price_per_s, name)`; every other knob in `task.space` list order.
    - Neighbours: for each knob in `KNOBS` order, the next-lower value, then the next-higher value. Skip configs that are invalid (`validate_config` is not None) or already probed.
    - First improvement: probe neighbours in order. When `_f(neighbour) < _f(current)`, move there and restart the scan.
    - Stop when the budget is spent or a full scan has no unprobed neighbour that improves. `rng` is unused.
  - **`tpe_search`:**
    - Sampler: `optuna.samplers.TPESampler(seed=int(rng.integers(2**31 - 1)), n_startup_trials=3)`, with `optuna.logging.set_verbosity(optuna.logging.WARNING)`.
    - Asking: `study.ask()`, then `trial.suggest_categorical(knob, values)` per knob.
    - Invalid configs: `study.tell(trial, state=optuna.trial.TrialState.FAIL)`, and do not count them.
    - Repeats: an already-probed config is told its cached value and does not count.
    - Objective: `cost_usd + n_unmet * penalty`, where `penalty = max(g.price_per_s for g in task.gpus.values()) * max(task.space.max_containers) * task.traffic.horizon_s`.
    - Stop at `budget` probes or 200 asks.
  - **`dev_exhaustive`:** probe every config in `task.space.enumerate(task.gpus)`.
  - **`grade_config`:** `grade(task, json.dumps({"config": c.model_dump()}))`.
  - **`run_task`:**
    - `random` and `tpe`: `reps` reps each, seeded as in Global Constraints.
    - `local` and `dev_exhaustive`: 1 rep each.
    - Each row grades `choose(...)` on the held-out seeds.

- [ ] **Step 6: Install the extra and run the tests.** `uv pip install --python .venv/bin/python -e '.[dev,search]' && pytest tests/test_search.py tests/test_v1_guard.py -v`. Expected: PASS.

- [ ] **Step 7: Add the CLI.** `python -m capacitybench.search --tasks PATH --budget 8 --reps 10 --workers N --out results/v2/search_baselines.csv`. It runs `run_task` per task in a `ProcessPoolExecutor` and sorts rows by `(task_id, baseline, rep)` before writing the CSV, so output order does not depend on scheduling. Smoke test: `python -m capacitybench.search --tasks data/tasks.jsonl --reps 2 --workers 8 --out /tmp/sb.csv`. Expected: 24 × (2 + 2 + 1 + 1) = 144 rows.

- [ ] **Step 8: Run the full suite, then commit.** `pytest` is green.

```bash
git add capacitybench/search.py tests/test_search.py tests/test_v1_guard.py pyproject.toml requirements-lock.txt
git commit -m "feat: budget-matched search baselines (random, local, TPE, dev-exhaustive) and v1 guard"
```

The commit message must also carry this line: `Ruling: pyproject.toml gains an optional 'search' extra — a frozen file, additive only; needs team agreement (AGENTS.md rule 10) and lands in frozen-v2.`

---

### Task 2: Analytic queueing planner and constant-guess baseline

**Files:**
- Create: `capacitybench/analytic.py`
- Create: `tests/test_analytic.py`
- Modify: `capacitybench/search.py`, so that `run_task` also emits `queueing` and `constant` rows (1 rep each). `run_task` gains the parameter `others: list[TaskSpec] = ()`.

**Interfaces:**
- Consumes:
  - `generate.erlang_c(c, a)` and `generate.traffic_rates(spec)`.
  - `schema.interp_latency`.
  - `search.config_rank` and `search.grade_config`.
- Produces:
  - `Prediction(NamedTuple): p95_ms: float, idle_usd: float, cost_usd: float`.
  - `predict(task: TaskSpec, c: Config) -> Prediction`.
  - `queueing_planner(task: TaskSpec) -> Config`.
  - `constant_guess(task: TaskSpec, others: Sequence[TaskSpec]) -> Config`.

- [ ] **Step 1: Write the failing tests.**

```python
# tests/test_analytic.py
import math
from capacitybench import analytic
from capacitybench.schema import Config, TrafficSpec

def _cfg(**kw):
    base = dict(gpu="HAND", max_batch_size=16, wait_ms=20, min_containers=1, buffer_containers=0,
                max_containers=8, scaledown_window_s=60)
    return Config(**{**base, **kw})

def test_predict_hand_values(tiny_task):
    # HAND: latency(16) = 220 ms -> mu = 1000*16/220 = 72.727 rps per container; steady 5 rps.
    p = analytic.predict(tiny_task, _cfg())
    assert math.isclose(p.p95_ms, min(20, 1000 * 15 * 8 / 5) + 220.0, rel_tol=1e-9)  # C(8, 0.06875) << 0.05
    busy = 5 * 300 * 220 / (1000 * 16)
    assert math.isclose(p.cost_usd, 0.0002 * max(300, busy), rel_tol=1e-9)
    assert math.isclose(p.idle_usd, 0.0002 * (max(300, busy) - busy), rel_tol=1e-9)

def test_predict_overloaded_is_infinite(tiny_task):
    t = tiny_task.model_copy(update={"traffic": TrafficSpec(kind="steady", base_rps=10_000.0)})
    assert analytic.predict(t, _cfg(max_containers=4)).p95_ms == math.inf

def test_predict_zero_traffic(tiny_task):
    t = tiny_task.model_copy(update={"traffic": TrafficSpec(kind="steady", base_rps=0.0)})
    p = analytic.predict(t, _cfg())
    assert p.p95_ms == 220.0 and math.isfinite(p.cost_usd)

def test_queueing_planner_valid_deterministic_and_feasible_when_possible(tiny_task):
    c = analytic.queueing_planner(tiny_task)
    assert tiny_task.space.validate_config(c, tiny_task.gpus) is None
    assert analytic.queueing_planner(tiny_task) == c
    p = analytic.predict(tiny_task, c)
    assert p.p95_ms <= tiny_task.targets.p95_ms and p.idle_usd <= tiny_task.targets.idle_budget_usd

def test_constant_guess_is_leave_one_out_mode(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    o = t.oracle
    mk = lambda tid, **kw: t.model_copy(update={"task_id": tid, "oracle": o.model_copy(update={"config": o.config.model_copy(update=kw)})})
    others = [mk("a", max_batch_size=4), mk("b", max_batch_size=4), mk("c", max_batch_size=1), t]
    g = analytic.constant_guess(t, others)
    assert g.max_batch_size == 4                      # mode over a, b, c; t itself excluded
    assert t.space.validate_config(g, t.gpus) is None
```

- [ ] **Step 2: Run it to see it fail.** `pytest tests/test_analytic.py -v`. Expected: FAIL (no module).

- [ ] **Step 3: Implement `predict` exactly as below.** It is a fixed textbook approximation: M/M/c queueing at peak rate, full batches, plus cold-start and scale-down terms. It is not meant to be accurate. It is meant to be the "20-line calculator" a reviewer would write.

```python
def predict(task, c):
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
```

- [ ] **Step 4: Implement `queueing_planner` and `constant_guess`.**
  - **`queueing_planner`:**
    - Return the argmin of `(cost_usd, config_rank)` over the valid configs whose prediction has `p95_ms <= targets.p95_ms` and `idle_usd <= targets.idle_budget_usd`.
    - If none qualifies, return the argmin of `(p95_ms, cost_usd, config_rank)`.
  - **`constant_guess`:**
    - Use the oracles of `others` with a different `task_id` and a non-None `oracle`.
    - GPU: take the mode of each other oracle's GPU price rank within its own task (0 = cheapest), then pick this task's GPU at that rank, capped at the last index.
    - Every other knob: the mode of its value. Ties go to the smallest value.
    - Repair, in order: (1) `max_batch_size` becomes the largest allowed value ≤ the GPU's `max_batch`; (2) if `max_containers < min_containers`, it becomes the smallest allowed value ≥ `min_containers`.

- [ ] **Step 5: Wire into `search.run_task`.**
  - Add rows `baseline="queueing"` (`queueing_planner`) and `baseline="constant"` (`constant_guess(task, others)`), with `n_probes=0`.
  - The CLI passes all tasks from `--tasks` as `others`.
  - Extend `test_run_task_rows` to expect `{"random","local","tpe","dev_exhaustive","queueing","constant"}`, passing `others=[tiny_task_with_oracle]`. With no other task, `constant_guess` falls back to `generate.reference_config(task)`; add that sentence to the docstring.

- [ ] **Step 6: Run the tests.** `pytest tests/test_analytic.py tests/test_search.py -v`. Expected: PASS. Then `pytest` is green.

- [ ] **Step 7: Commit.**

```bash
git add capacitybench/analytic.py capacitybench/search.py tests/test_analytic.py tests/test_search.py
git commit -m "feat: analytic M/M/c queueing planner and leave-one-out constant-guess baselines"
```

---

### Task 3: Oracle structure: which knobs actually matter

The oracle's `max_containers` 4 in 23 of 24 tasks is a tie-break artifact: any cap that does not bind costs the same. This task measures, per task, which knobs are **pinned** in the near-optimal set. That is the honest answer to "a constant guess scores well".

**Files:**
- Modify: `capacitybench/oracle.py`. Add a public `config_costs`.
- Create: `analysis/oracle_structure.py`
- Create: `tests/test_oracle_structure.py`

**Interfaces:**
- Consumes: `oracle._evaluate_config`, `oracle.lower_bound_cost` and `oracle.measured_n_min`.
- Produces:
  - `oracle.config_costs(task: TaskSpec, configs: Sequence[Config]) -> list[float | None]`: the mean oracle-seed cost if the config passes at least 4 of 5, else None.
  - `near_optimal(task: TaskSpec, rtol: float = 0.01) -> list[Config]`.
  - `knob_freedom(task: TaskSpec, near: list[Config]) -> dict[str, list]`: knob → sorted distinct values seen in `near`.
  - `structure_rows(tasks) -> list[dict]`, with keys `task_id`, `n_near`, one `pinned_<knob>` (bool) per knob, `oracle_gpu_rank`, `t4_ever_near` (bool).

- [ ] **Step 1: Write the failing tests.**

```python
# tests/test_oracle_structure.py
import importlib.util, sys
from pathlib import Path
from capacitybench import oracle
spec = importlib.util.spec_from_file_location("oracle_structure", Path("analysis/oracle_structure.py"))
os_ = importlib.util.module_from_spec(spec); spec.loader.exec_module(os_)

def test_config_costs_matches_evaluate_config(tiny_task):
    cs = list(tiny_task.space.enumerate(tiny_task.gpus))[:10]
    assert oracle.config_costs(tiny_task, cs) == [oracle._evaluate_config(tiny_task, c) for c in cs]

def test_near_optimal_contains_oracle_and_only_near_costs(tiny_task):
    orc = oracle.solve(tiny_task, exhaustive=True)
    t = tiny_task.model_copy(update={"oracle": orc})
    near = os_.near_optimal(t, rtol=0.01)
    assert orc.config in near
    costs = oracle.config_costs(t, near)
    assert all(c is not None and c <= orc.oracle_cost_usd * 1.01 * (1 + 1e-9) for c in costs)

def test_near_optimal_equals_brute_force(tiny_task):
    orc = oracle.solve(tiny_task, exhaustive=True)
    t = tiny_task.model_copy(update={"oracle": orc})
    allc = list(t.space.enumerate(t.gpus))
    brute = [c for c, x in zip(allc, oracle.config_costs(t, allc)) if x is not None and x <= orc.oracle_cost_usd * 1.01 * (1 + 1e-9)]
    assert set(os_.near_optimal(t, rtol=0.01)) == set(brute)

def test_knob_freedom_pinned_when_single_value(tiny_task):
    orc = oracle.solve(tiny_task, exhaustive=True)
    near = [orc.config]
    f = os_.knob_freedom(tiny_task, near)
    assert all(len(v) == 1 for v in f.values())
```

- [ ] **Step 2: Run them to see them fail.** `pytest tests/test_oracle_structure.py -v`.

- [ ] **Step 3: Implement.**
  - **`config_costs`:** a list comprehension over `_evaluate_config`.
  - **`near_optimal`:** prune any config whose `lower_bound_cost(task, c, measured_n_min(task)) > oracle_cost_usd * (1 + rtol) * (1 + 1e-9)`, then evaluate the rest with `config_costs`.
  - **CLI:** `python analysis/oracle_structure.py --tasks PATH --workers N --out results/v2/oracle_structure`. It writes `oracle_structure.csv` and an `oracle_structure.md` summary:
    - per knob, the share of tasks where it is pinned, and the modal pinned value with its share;
    - per GPU, the share of tasks where it appears in any near-optimal config.

- [ ] **Step 4: Run the tests, then the CLI on v1.** `pytest tests/test_oracle_structure.py tests/test_oracle.py -v` passes; the existing `test_lower_bound_valid` and `test_pruned_equals_exhaustive` must stay green. Then `python analysis/oracle_structure.py --tasks data/tasks.jsonl --workers 8 --out results/v2/oracle_structure_v1`. Expected: it finishes, and `max_containers` is pinned in at most 3 of 24 tasks (thesis A8 says the cap binds in only 3).

- [ ] **Step 5: Commit.**

```bash
git add capacitybench/oracle.py analysis/oracle_structure.py tests/test_oracle_structure.py results/v2/oracle_structure_v1
git commit -m "feat: oracle structure analysis (near-optimal set, pinned knobs, dominated GPUs)"
```

---

### Task 4: Generate the 96-task v2 set

**Files:**
- Modify: `capacitybench/generate.py`: `make_task_id`, `Slot`, a new `main_slots_v2`, and the `main` CLI.
- Modify: `tests/test_generate.py`
- Create: `data/v2/tasks.jsonl`, `data/v2/generation_log.jsonl`, `results/v2/search_baselines.csv`, `results/v2/oracle_structure/`

**Interfaces:**
- Consumes: `run_slots` and `generate` as they are.
- Produces:
  - `make_task_id(scenario, profile, tightness, attempt, reserve_k=None, replicate=None) -> str`. With `replicate=k`, the ID is `f"{scenario}-{profile}-t{tightness}-k{k}-a{attempt}"`; v1 IDs are unchanged.
  - `Slot.replicate: int | None = None`. It appears in `name` as `-k{k}`, and `task_id(a)` passes it through.
  - `main_slots_v2(replicates: int = 4) -> list[Slot]`. Slot `index = 200 + k * 24 + j`, where `j` is the position in the v1 `main_slots(24)` combination order.
  - CLI: `--replicates K` (implies `--no-reserve`). The default None keeps v1 behaviour.

- [ ] **Step 1: Write the failing tests** in `tests/test_generate.py`:

```python
def test_v1_task_id_unchanged():
    assert G.make_task_id("steady", "embed-small", 0.8, 3) == "steady-embed-small-t0.8-a3"

def test_v2_task_id_format():
    assert G.make_task_id("burst", "rerank-large", 0.6, 2, replicate=1) == "burst-rerank-large-t0.6-k1-a2"

def test_v2_ids_and_slot_indices_disjoint_from_v1():
    v2 = G.main_slots_v2(4)
    assert len(v2) == 96 and len({s.index for s in v2}) == 96
    v1_idx = {s.index for s in G.main_slots(24)} | {s.index for s in G.reserve_slots()}
    assert not v1_idx & {s.index for s in v2}
    v1_ids = {s.task_id(a) for s in G.main_slots(24) for a in range(s.n_attempts)}
    assert not v1_ids & {s.task_id(a) for s in v2 for a in range(s.n_attempts)}
    combos = [(s.scenario, s.profile, s.tightness) for s in G.main_slots(24)]
    assert [(s.scenario, s.profile, s.tightness) for s in v2] == combos * 4
```

- [ ] **Step 2: Run them to see them fail,** then implement the changes listed in the Interfaces block. Run `pytest tests/test_generate.py -v` and the whole `pytest`. Expected: PASS.

- [ ] **Step 3: Generate.**
  - Run `python -m capacitybench.generate --replicates 4 --seed 1 --out data/v2/tasks.jsonl --log data/v2/generation_log.jsonl --workers $(sysctl -n hw.ncpu)`.
  - Expected: 96 accepted tasks.
  - Record the wall time in the PR description. Estimate: under 1 h on 10 cores, from the thesis A8 timings.
  - If a slot exhausts every tightness level, stop and report to the human. Do not loosen acceptance.

- [ ] **Step 4: Check and compute the baselines.**
  - `python -m capacitybench.generate --check data/v2/tasks.jsonl`. Expected: 0 errors; every trace hash verifies.
  - `python -m capacitybench.search --tasks data/v2/tasks.jsonl --budget 8 --reps 10 --workers N --out results/v2/search_baselines.csv`.
  - `python analysis/oracle_structure.py --tasks data/v2/tasks.jsonl --workers N --out results/v2/oracle_structure`.

- [ ] **Step 5: Run the diversity gate.**
  - Measure, from `results/v2/oracle_structure/oracle_structure.md`:
    - the share of tasks where `gpu`, `max_batch_size` and `min_containers` are pinned to their modal value;
    - the `constant` baseline's mean score.
  - If the `constant` baseline's mean score is ≥ 0.5, or `t4_ever_near` is false in every task, stop and report to the human before freezing. Either means the v2 task distribution needs a design change: new profiles or prices, which is main-track Task 1. That is a decision for the team, not for the executor.
  - Otherwise, record the numbers in the PR description.

- [ ] **Step 6: Commit.**

```bash
git add capacitybench/generate.py tests/test_generate.py data/v2 results/v2/search_baselines.csv results/v2/oracle_structure
git commit -m "feat: 96-task v2 set (4 replicates per v1 slot) with baselines and oracle structure"
```

---

### Task 5: Slack: how much latency headroom each answer has

**Files:**
- Create: `analysis/slack.py`
- Create: `tests/test_slack.py`

**Interfaces:**
- Consumes:
  - `analysis/sensitivity.py`: `perturb(task, overhead_ms, shift_target=False)`.
  - `grade.evaluate` and `sim.meets`.
  - `grade.parse_answer`.
- Produces:
  - `SLACK_DELTAS: tuple[float, ...] = (0.0, 15.0, 30.0, 45.0, 60.0, 90.0)`.
  - `passes_at(task: TaskSpec, c: Config, delta_ms: float) -> bool`: held-out traces with `delta_ms` added to every batch latency, targets unchanged, pass on at least 4 of 5.
  - `slack_ms(task: TaskSpec, c: Config) -> float | None`: the largest `d` in `SLACK_DELTAS` such that `passes_at` holds for every delta ≤ `d`; None if it fails at 0.
  - `slack_rows(records: list[dict], tasks: dict[str, TaskSpec]) -> list[dict]`, with keys `model, mode, task_id, epoch, efficiency, passed, slack_ms`.

- [ ] **Step 1: Write the failing tests.**

```python
# tests/test_slack.py  (load analysis/slack.py the way tests/test_sensitivity.py loads its module)
import json
from capacitybench.grade import grade
from capacitybench.schema import Config

def test_slack_zero_agrees_with_grader(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    for c in list(t.space.enumerate(t.gpus))[:20]:
        assert slack.passes_at(t, c, 0.0) == grade(t, json.dumps({"config": c.model_dump()})).passed

def test_slack_none_when_failing_at_zero(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    bad = Config(gpu="HAND", max_batch_size=1, wait_ms=0, min_containers=0, buffer_containers=0,
                 max_containers=4, scaledown_window_s=10)
    assert not slack.passes_at(t, bad, 0.0)
    assert slack.slack_ms(t, bad) is None

def test_slack_is_a_prefix_maximum(tiny_task_with_oracle):
    t = tiny_task_with_oracle
    c = t.oracle.config
    s = slack.slack_ms(t, c)
    assert s in slack.SLACK_DELTAS
    assert all(slack.passes_at(t, c, d) for d in slack.SLACK_DELTAS if d <= s)
```

If `bad` happens to pass on the tiny task, choose another config. Pick it in the test by scanning for the first enumerated config that fails `grade`, so the test does not depend on a hand-picked config.

- [ ] **Step 2: Run them to see them fail. Implement `analysis/slack.py`.** `passes_at` evaluates `perturb(task, d)` on `task.heldout_seeds` (`fail_fast=False`, through `grade.evaluate`) and counts the traces where every `meets()` value is true.

- [ ] **Step 3: Run the tests and the suite.** `pytest tests/test_slack.py -v`, then `pytest`.

- [ ] **Step 4: Rehearse on v1 (descriptive, not a result).**
  - Run `python analysis/slack.py LOGS --tasks data/tasks.jsonl --out results/v2/slack_v1_rehearsal`.
  - The output reports the Spearman correlation between `efficiency` and `slack_ms` per model, using `report.spearman`.
  - This tests the pipeline and nothing more; its numbers must not be cited as evidence for V1 in Task 7.
  - `LOGS` is the v1 scored-run log directory. The logs are not in git: they are `logs/` (frozen models) and `logs-extra/` (Sonnet, gpt-oss-120b) in the checkout that ran the scored run. Ask the human for the path.

- [ ] **Step 5: Commit.**

```bash
git add analysis/slack.py tests/test_slack.py results/v2/slack_v1_rehearsal
git commit -m "feat: per-answer latency slack analysis"
```

---

### Task 6: v2 analysis: headroom gain, ranking stability, dev-trace position

**Files:**
- Create: `analysis/v2_report.py`
- Create: `tests/test_v2_report.py`

**Interfaces:**
- Consumes:
  - From `analysis/report.py`: `read_logs`, `task_means`, `bootstrap_ci`, `paired_diffs`, `holm` and `spearman`.
  - `analysis/slack.py`.
  - `results/v2/search_baselines.csv`.
- Produces:
  - `headroom_gain(oneshot: float, loadtest: float) -> float`: `(loadtest - oneshot) / (1 - oneshot)`; `nan` when `oneshot == 1`.
  - `ranking_stability(task_scores: dict[str, dict[str, float]], ks: Sequence[int], n_draws: int = 1000, seed: int = 0) -> dict[int, float]`. `task_scores` maps model → task_id → mean score. For each `k`, it returns the share of draws (k tasks without replacement, `default_rng(seed)`) in which every model pair keeps its full-set order of mean scores.
  - `dev_percentile(task: TaskSpec, c: Config) -> float`: the share of the 5 held-out traces whose p95 under `c` is ≤ the dev-trace p95 under `c`.
  - `baseline_summary(rows: list[dict]) -> list[dict]`: per baseline, a bootstrap CI over tasks of the mean score, with reps averaged within each task first.
  - CLI: `python analysis/v2_report.py LOGS --tasks data/v2/tasks.jsonl --baselines results/v2/search_baselines.csv --out results/v2`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_headroom_gain():
    assert v2.headroom_gain(0.5, 0.75) == 0.5
    assert v2.headroom_gain(0.9, 0.88) == pytest.approx(-0.2)
    assert math.isnan(v2.headroom_gain(1.0, 1.0))

def test_ranking_stability_perfect_separation_is_one():
    ts = {"A": {str(i): 1.0 for i in range(20)}, "B": {str(i): 0.0 for i in range(20)}}
    assert v2.ranking_stability(ts, [2, 10, 20]) == {2: 1.0, 10: 1.0, 20: 1.0}

def test_ranking_stability_full_set_is_one_and_noisy_small_k_below_one():
    rng = np.random.default_rng(0)
    ts = {m: {str(i): float(rng.uniform()) + 0.02 * j for i in range(40)} for j, m in enumerate("ABC")}
    out = v2.ranking_stability(ts, [4, 40], n_draws=200)
    assert out[40] == 1.0 and out[4] < 1.0

def test_baseline_summary_averages_reps_within_task():
    rows = [dict(task_id="t1", baseline="random", score=s) for s in (0.0, 1.0)] + [dict(task_id="t2", baseline="random", score=1.0)]
    (r,) = v2.baseline_summary(rows)
    assert r["baseline"] == "random" and r["mean_score"] == pytest.approx(0.75)
```

- [ ] **Step 2: Run them to see them fail. Implement. Run them to pass, then `pytest`.**

- [ ] **Step 3: Have the CLI write `results/v2/`:**
  - `summary.csv`, the same columns as v1 `results/summary.csv`, with baselines added;
  - `paired_diffs.csv`;
  - `baselines.csv`;
  - `headroom.csv`;
  - `stability.csv` (ks = 6, 12, 24, 48, 96);
  - `dev_percentile.csv`;
  - `slack.csv`;
  - `report_output.txt`, which carries the Task 7 hypothesis verdicts.

- [ ] **Step 4: Commit.**

```bash
git add analysis/v2_report.py tests/test_v2_report.py
git commit -m "feat: v2 analysis (headroom gain, ranking stability, dev-trace position, baseline ladder)"
```

---

### Task 7: Pre-register and freeze v2

**Files:**
- Create: `docs/v2/preregistration.md`
- Create: `models_v2.txt`
- Modify: `scripts/run_all.sh`, so that `TASKS` (default `data/tasks.jsonl`) is passed as `-T tasks_path=$TASKS`.
- Modify: `AGENTS.md`, to add the v2 frozen-file list under rule 10, and `docs/thesis.md` A8 or A9, to fix the scaledown count (22 vs 23).

- [ ] **Step 1: Write `docs/v2/preregistration.md`.** It must contain the following.
  - **Scope:**
    - `data/v2/tasks.jsonl` (sha256 recorded);
    - the 7 models in `models_v2.txt`;
    - 3 epochs;
    - both modes;
    - the grader at the commit to be tagged;
    - and `results/v2/search_baselines.csv`, computed before any model ran.
  - **Confirmatory hypotheses,** with a Holm correction across V1, V3, V4 and V5:
    - **V1, zero slack:** over all valid passing LLM answers, Spearman(efficiency, `slack_ms`) is below 0, and the task-cluster bootstrap 95% CI excludes 0.
    - **V3, search baselines (two-sided):** the best `loadtest` model's mean score minus the best budget-matched search baseline's (the max over `random`, `local` and `tpe`). Report the paired CI over tasks. No direction is predicted.
    - **V4, queueing planner (two-sided):** the best `oneshot` model minus `queueing`, as a paired CI.
    - **V5, H5 replication:** Opus 5.5 − Haiku 5.5 in `oneshot`, with a 95% CI excluding 0 above 0.
  - **Exploratory, reported either way:**
    - **V2:** the Opus − Haiku difference at +45 ms with shifted targets, using `analysis/sensitivity.py` on v2. The prediction is that the CI includes 0, a confirmatory replication of the v1 post-hoc result.
    - **V6:** Spearman across models between `oneshot` score and headroom-normalised gain is below 0.
    - **V7:** `ranking_stability` at k = 24.
    - **V8:** the `dev_exhaustive` pass rate.
  - **Exclusions:** none beyond v1's rules (errored samples score 0).
  - **Deviations:** a table, empty at registration, filled in later in A9-style.

- [ ] **Step 2: Write `models_v2.txt`.** Copy the 4 lines of `models.txt`, plus the Sonnet 5.5 and gpt-oss-120b lines from `models_extra.txt`, with identical flags. The header must contain `# frozen with data/v2/tasks.jsonl at tag frozen-v2` and the line `# H5: anthropic/claude-opus-5-5 vs anthropic/claude-haiku-5-5`, in the format `report.read_h5_pair` parses.

- [ ] **Step 3: Rehearse the dry run.**
  - `TASK_FILE=capacitybench/inspect_task_v2.py TASKS=data/v2/tasks.jsonl LIMIT=2 EPOCHS=1 MODELS_FILE=models_v2.txt MODELS_FILTER=haiku LOG_DIR=/tmp/v2-pilot bash scripts/run_all.sh`.
  - Then `python analysis/v2_report.py /tmp/v2-pilot --tasks data/v2/tasks.jsonl --baselines results/v2/search_baselines.csv --slots data/v2/generation_log.jsonl --out /tmp/v2-pilot-out`. A 2-task pilot cannot pass admission, which judges variant-0 logs on the full 96 tasks × 3 epochs (prereg section 7), so every model is excluded and listed in `admission.csv`; the rehearsal checks that the command runs, the log checks (harness, generate config, duplicate logs) and the admission listing, not the numbers.
  - **This spends API credit** (2 tasks × 2 modes × Haiku, cents). Ask the user for the go-ahead first.
  - Expected: both commands exit 0, and `report_output.txt` lists V1–V8 with values or "n/a (pilot)".

- [ ] **Step 4: Commit, open the PR, and stop.**

```bash
git add docs/v2/preregistration.md models_v2.txt scripts/run_all.sh AGENTS.md docs/thesis.md
git commit -m "docs: v2 pre-registration, models_v2.txt, run_all TASKS"
```

After the user merges, ask for the go-ahead to create and push the tag: `git tag -a frozen-v2 -m "CapacityBench v2 frozen: data/v2/tasks.jsonl <sha256>" && git push origin frozen-v2`.

---

### Task 8: v2 scored runs

**Files:**
- Create: `results/v2/*` (the outputs of Task 6's CLI)
- Modify: `docs/v2/preregistration.md`, deviations table only.

- [ ] **Step 1: Get a cost estimate and the go-ahead.**
  - Read token usage from the v1 logs (`inspect log` / `read_logs`). Scale by 96 ÷ 24 tasks and by 6 ÷ 4 models.
  - Add Modal vLLM serving: 3 open-weight models × H100 hours, from the v1 run's duration × 4.
  - Present the estimate to the user and wait for an explicit go-ahead.
- [ ] **Step 2: Deploy the open-weight servers** as in `modal_serving/README.md`, with `timeout=` set.
- [ ] **Step 3: Run.** `TASK_FILE=capacitybench/inspect_task_v2.py TASKS=data/v2/tasks.jsonl MODELS_FILE=models_v2.txt EPOCHS=3 LOG_DIR=logs-v2 bash scripts/run_all.sh` (the command in prereg section 1). Expected: `[run_all] done (fail=0)`. Rerun a failed (model, mode) alone with `MODELS_FILTER=<model> MODES=<mode>`, only as prereg section 7 allows, name the new log with `--allow-extra-log` in the analysis, and record the rerun in the deviations table.
- [ ] **Step 4: Tear down.** `bash scripts/modal_teardown.sh && modal app list`. Expected: no `capacitybench-*` app with containers running.
- [ ] **Step 5: Analyse.**
  - Run the commands of prereg section 8 exactly, in its order: `sensitivity.py ... --deltas 0 45 --shift-target` first (V2's input; the Δ = 0 control must reproduce every score exactly, and the CLI stops otherwise), then `v2_report.py ... --slots data/v2/generation_log.jsonl --sens-pertask results/v2/sensitivity/pertask_shifted.csv --prices data/v2/prices.json --out results/v2/report`, then `robust_regrade.py`, then the prompt-variant runs and `variant_compare.py`.
  - `sensitivity.py` hard-codes the v1 model order (`ORDER`) and `EXTRA_MODEL`. Before running, add `--models-file PATH`: its model strings, in file order, replace `ORDER`, and the H5 pair is read from the file's `# H5:` header, as `report.read_h5_pair` already does. Add one test, `test_models_file_sets_order_and_h5`, to `tests/test_sensitivity.py`. Without the flag, the CLI behaves as today.
- [ ] **Step 6: Commit the results** (not the logs, which are gitignored).

```bash
git add results/v2 docs/v2/preregistration.md
git commit -m "results: v2 scored run (96 tasks x 7 models x 2 modes x 3 epochs)"
```

---

### Task 9: Workshop paper and preprint

**Files:**
- Create: `paper/workshop/main.tex`, `paper/workshop/refs.bib`, `paper/workshop/figures/`
- Create: `paper/workshop/Makefile`, which builds with `latexmk -pdf main.tex`.

- [ ] **Step 1: Pick the venue and check its CFP.** The choice is the user's: ICLR 2027 workshops (suggested deadline about 1 Feb 2027) or EuroMLSys 2027 (projected late Feb). Read the CFP for the page limit, anonymisation and archival status. If the venue is archival and a NeurIPS E&D submission is planned, opt out of archival where the venue allows it.
- [ ] **Step 2: Write the paper in this structure:**
  1. The problem: provisioning, not functionality.
  2. The benchmark: the reference optimum, a chance-constrained pass, held-out traces and the two modes.
  3. Baselines, from the constant guess up to dev-exhaustive.
  4. Results: the V1–V8 verdicts, exactly as `results/v2/report_output.txt` states them.
  5. Robustness to the service model: slack and sensitivity.
  6. Related work: a positioning table against ServerBench, NoeVera, InferenceBench, BatchBench, ConstraintBench, inference-fleet-sim and Vidur, taken from `docs/research/2026-12-22-paper-viability/report.md`.
  7. Limitations: synthetic latency, one calibration run, the dominated T4 if it still applies, and Modal-specific knobs.

  In the paper, call the oracle the "reference optimum", and define it once, so that it is not read as a test oracle (arXiv 2610.16067). Every number in the paper must come from a file in `results/v2/` or `results/`; cite the file in a LaTeX comment next to it.
- [ ] **Step 3: Verify every reference** in `refs.bib` against arXiv or DBLP. The research round flagged several venue attributions as unverified; drop any venue you cannot confirm, and cite the arXiv ID instead.
- [ ] **Step 4: Build.** `make -C paper/workshop`. Expected: a PDF within the page limit, with no undefined references (check `main.log` for "undefined").
- [ ] **Step 5: Commit, open the PR, and stop.**

```bash
git add paper/workshop
git commit -m "docs: workshop paper draft"
```

  Posting to arXiv and submitting to the venue are publishing actions. Ask the user and the team for the go-ahead, and for the author list, before doing either.
