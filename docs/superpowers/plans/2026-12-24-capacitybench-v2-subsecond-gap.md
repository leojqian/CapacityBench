# Sub-second steady traffic and per-container gap: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make v2 steady traffic at 10–100 req/s realistically bursty, and have the simulator draw a lasting per-batch blocking gap, plus an optional handler-speed factor, for each container. Keep v1 and v2b byte-identical when none of this is configured.

**Architecture:**
- **Optional fields only.** Every feature is an additive field that defaults to off; with the field absent, the existing path runs unchanged.
- **Traffic:** a slow lognormal-OU time change, plus a sub-second layer whose mode is `"poisson"`, `"tick"` or `"gamma"`. Tick release is a batch Markovian arrival process. Which mode is the default is decided by a pre-registered rule (Tasks 2b and 3), not assumed.
- **Seeded draws:** traffic layers, gaps and handler factors each draw from their own `SeedSequence(trace_seed, spawn_key=(k,))` stream. They are keyed by the trace seed and the container's creation ordinal, never by event order (common random numbers).
- **Lower bound:** the oracle's bound uses the support floors.

**Tech Stack:** Python 3.11, numpy 2.4.6 (pinned, never upgrade), pydantic v2, pytest. Use the stdlib `statistics.NormalDist`, plus numpy for Student-t draws; add no new dependency.

**Spec:**
- `docs/v2/redesign-spec.md`, as amended by Task 1.
- The research round "CapacityBench subsecond traffic and gap variance": its report, its three notes, and `review_literature_check.md`, the adversarial literature check that revised it. Task 1 copies them into `docs/research/2026-12-24-subsecond-gap/`. When the report and the review disagree, the review wins.

## Global Constraints

- **AGENTS.md section 6, rules 1–14, all hold.** For rule 8, re-run `test_lower_bound_valid` and `test_pruned_equals_exhaustive` after any oracle or simulator change, with and without the new models.
- **Byte-identical when off.** With `TrafficSpec.subsecond is None`, `TaskSpec.gap_model is None` and `TaskSpec.handler_model is None`:
  - `arrivals`, `simulate`, `lower_bound_cost` and grading match the BASE commit byte for byte;
  - `data/tasks.jsonl` and `data/v2/tasks.jsonl` re-serialise to identical bytes, and every stored `trace_sha256` verifies.
  - Old kinds keep `default_rng(seed)`.
- **Seed keying, exactly:** `np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(k,)))`, with:
  - k = 0 for the sub-second input (Poisson or Gamma);
  - k = 1 for ticks and release offsets;
  - k = 2 for the OU path;
  - k = 3 for the gap table;
  - k = 4 for the handler-factor table.
- **Tables:** 4096 entries each. Container k uses entry k.
- **Slow layer:**
  - OU on a 50 ms grid, starting from the stationary distribution, with τ = 20 s and σ = √(s/λ̄), s = 0.30;
  - m(t) = exp(σX − σ²/2);
  - applied as a time change via `np.interp`, never by thinning.
- **Sub-second modes:**
  - `"poisson"`: plain Poisson input in operational time.
  - `"tick"`: Poisson input released at the first tick at or after each arrival. Tick gaps are Gamma with mean P and CV c (start at P = 20 ms, c = 1.0), and each release gets an exponential offset with mean 0.3 ms.
  - `"gamma"`: renewal gaps with shape 0.36 and mean 1/λ̄. This is a stress arm only, never the graded default.
- **Scope:** `kind == "steady"` and 10 ≤ base_rps ≤ 100. Below 10 req/s, steady stays plain Poisson.
- **Gap model:**
  - g = clip(exp(ln median + scale·T), lo_ms, cap_ms), where T is Student-t with df degrees of freedom; stragglers multiply after the clip (Ruling R3);
  - graded defaults: family `"log_t"`, median 134.0 ms, scale 0.072, df 8, lo 111.0 ms, cap 201.0 ms (1.5 × median).
  - `"lognormal"` is the same with T standard normal (the lognormal arm), used for the σ sensitivity arms (scale 0.046 and 0.131);
  - an optional straggler mixture: with probability p the gap is multiplied by (1 + boost). Sensitivity arm only, p ∈ {0.05, 0.10}, boost 0.30.
- **Handler model** (optional, sensitivity arm): a per-container multiplier m on h(b), lognormal with median 1.0 and σ_log 0.05, clipped to [0.85, 1.15]. With either model set, service time on container k is h(b)·m_k + g_k.
- **Lower bound with either model:** per-item ms = min over b' in 1..B of (h(b')·m_lo + g_lo)/b', where:
  - g_lo = `lo_ms`, or 0 when there is no gap model;
  - m_lo = the clip floor, or 1 when there is no handler model;
  - with a gap model set, `latency_ms` holds handler time h(b).
- **Fit (pre-registered by Task 1 before Task 3 runs):**
  - Grid for tick mode: P ∈ {15, 18, 20, 25} ms; c ∈ {0.5, 0.75, 1.0}; s ∈ {0.20, 0.25, 0.30, 0.35}; τ ∈ {15, 20, 30} s. For poisson mode: the same s and τ.
  - Rates: 20, 30 and 60 req/s.
  - Real windows (Azure LLM 2024) are split by day blocks into fit and check halves.
  - Synthetic draws use the seed role `"realism"`.
  - The objective is the sum of |log(sim median / real median)| over: CV; IDC at 10 ms, 100 ms, 1 s, 10 s and 60 s; gap lag-1; count lag-1; and the share of gaps under 1 ms.
- **Default-mode rule (pre-registered).** Tick release becomes the graded default only if all three hold:
  1. Task 2b's artifact tests do not flag it: P stays within ±15% across days and rate bands, and the code and conversation streams show no shared tick phase.
  2. The Modal input-plane probe (Task 6) does not contradict it.
  3. It beats poisson mode on oracle agreement with the bootstrap reference (Task 3).
  Otherwise poisson mode is the default and tick is a labelled sensitivity arm.
- **Repo hygiene:** the repo is public, so no absolute local paths in committed files. Commits end with the session's `Claude-Session:` line.
- **No Modal spend in any task.** Task 6 writes code only. Its runs need the owner's go-ahead: about $0.2 for the probes, $2–3 for validation, and optionally about $4 for 20 more containers.

## Review Focus

1. **A task with `gap_model` or `handler_model`, simulated without a trace seed.** Expected: `ValueError`, never a silent seed 0. Test in Task 4.
2. **A trace that creates more than 4096 containers.** Expected: a clear `ValueError` naming the limit, not an `IndexError`. Test in Task 4.
3. **A `SubsecondSpec` on a non-steady kind, or with base_rps outside [10, 100].** Expected: a validation error. Test in Task 2.
4. **A `GapModel` with lo ≥ median, cap ≤ median, scale ≤ 0 or df ≤ 2; a `HandlerModel` with clip bounds not around 1.** Expected: a validation error. Test in Task 4.
5. **Old task files after the schema gains optional fields.** `generate --check data/tasks.jsonl` stays green, and both files round-trip byte-identically. Test in Task 2, re-asserted in Task 4.

---

### Task 1: Research round, spec amendment, pre-registration (docs only)

**Files:**
- Create: `docs/research/2026-12-24-subsecond-gap/{README.md,report.md,notes/*.md,notes/scripts/*.py}`
- Modify: `docs/research/README.md` (row 8), `docs/v2/redesign-spec.md` (R6 and the "must NOT change" line), `docs/v2/preregistration.md` (new section 3.2 "Amendment B1", and a Deviations row)

- [ ] **Step 1: Copy the round into the repo.** It is the report plus four notes (including `review_literature_check.md`) from the `dridteam` checkout's `reports/` and `research_notes/CapacityBench subsecond traffic and gap variance/`.
  - Copy the arrival note's four analysis scripts into `notes/scripts/`, with the trace path made a CLI argument.
  - Replace every absolute local path with a repo-relative path or a plain description.
  - In `report.md`, add a short "Revised by the literature check" box at the top that lists where the review overrides the report:
    - the BMAP framing;
    - the conditional tick default;
    - the gap distribution (log-t, no 159 cap, location 134.0, 1.1% truncation);
    - the handler and straggler arms;
    - the validation statistics;
    - the reliability audit.
  - The README covers the question, method, findings, verdict, the open questions, and the literature check.
  - Check: a `grep -rn` for absolute local paths (home directories, the system temp folder) in `docs/research/2026-12-24-subsecond-gap` prints nothing.
- [ ] **Step 2: Add row 8 to `docs/research/README.md`.** It qualifies round 7's CV target of 1.68: real CV rises with rate.
- [ ] **Step 3: Amend spec R6** (owner approval, 2026-12-24). All changes are additive and off by default:
  - `schema.py`: `SubsecondSpec`, `GapModel`, `HandlerModel`, `TaskSpec.gap_model`, `.handler_model`, `.gap_sha256`;
  - `traffic.py`: the sub-second modes;
  - `sim.py`: per-container gap and handler factor, and a `trace_seed` keyword;
  - `grade.py`, `oracle.py` and `search.py`: pass the seed, check the hash, and the lower-bound floor term;
  - one rendering block in `prompts_v2.py`.
  - They are disclosed in thesis A9 at the tag.
- [ ] **Step 4: Write preregistration section 3.2, "Amendment B1".** Commit it before Task 3 runs. It states:
  - everything in the Global Constraints above: the modes, the fit, the default-mode rule, the gap and handler models, and the bound;
  - the sensitivity arms:
    - Gamma 0.36 stress and the non-default sub-second mode;
    - σ at 0.046 and 0.131;
    - the straggler mixture;
    - the handler multiplier;
    - routing to the most-recently-idle container versus random routing.
  - the validation rules, which replace the point check for future runs:
    - mechanism checks conditional on each host's measured gap, as TOST or a Sargent interval test with a ±10% margin and block-bootstrap measurement variance;
    - one predictive-percentile (PIT) value per condition, from at least 200 draws with the measured jitter included, pooled under a single family-wise rule;
    - the consequence if either fails: the gap model is not used for grading, and the failure is disclosed;
    - the expected rate of newly measured gaps outside [111, 159]: about 20% (n = 9). One miss widens the bounds and is not a falsification.
  - report-only diagnostics, all on `"stability"` seeds:
    - the reliability audit;
    - 10 re-solves;
    - a chance-constrained oracle arm: the cheapest config whose Clopper–Pearson 95% lower bound on its per-trace pass probability is at least 0.8, over 30 stability seeds;
    - seed-set bootstrap intervals on scores.
  - the `wait_ms` = 20 ms coincidence;
  - that the evidence comes from one provider, with a possible artifact;
  - that model rankings may reorder.
  - Add a matching Deviations row.
- [ ] **Step 5: Commit.** Message: `docs(v2): research round 8 with literature check, spec R6 owner amendment, prereg Amendment B1`.

### Task 2: Schema and sub-second arrival modes

**Files:**
- Modify: `capacitybench/schema.py`, `capacitybench/traffic.py`
- Test: `tests/test_traffic.py`, `tests/test_schema.py`

**Interfaces:**
- Produces:
  - `SubsecondSpec(BaseModel, frozen)` with fields:
    - `mode: Literal["poisson", "tick", "gamma"]`;
    - `tick_mean_ms: float = 20.0`, `tick_cv: float = 1.0`, `spread_ms: float = 0.3`;
    - `ou_s: float = 0.30`, `ou_tau_s: float = 20.0`, `gamma_shape: float = 0.36`.
  - `TrafficSpec.subsecond: SubsecondSpec | None = None`, validated: the kind must be `"steady"` and 10 ≤ base_rps ≤ 100.
  - `arrivals(spec, seed, warmup_s=60)` keeps its signature.
- **Serialisation:** a `@model_serializer(mode="wrap")` on `TrafficSpec` (and in Task 4 on `TaskSpec`) drops each new key when it is None or empty.

- [ ] **Step 1: Write the failing tests.**
  - `test_subsecond_none_is_byte_identical`: for every task in `data/tasks.jsonl` and `data/v2/tasks.jsonl`, every `trace_sha256` verifies, and `model_dump_json()` reproduces the file line exactly.
  - `test_subsecond_validation`: a spec on `kind="burst"`, or with base_rps of 5 or 150, raises `ValidationError`.
  - `test_modes_deterministic`: for each mode, the same seed gives equal arrays and seed + 1 a different one.
  - `test_mode_rate_and_order`: for each mode at 50 req/s over 3600 s, the count in [0, 3600 s) is within 5% of 180,000. The output is sorted and lies in [−60,000, 3,600,000) ms.
  - `test_tick_statistics`: one tick-mode trace at 50 req/s over 3600 s:
    - CV ≥ 1.2;
    - IDC at 1 s ≤ 2.0;
    - IDC at 10 s in [2, 9];
    - IDC at 60 s in [4, 20].
  - `test_poisson_ou_statistics`: poisson mode at 50 req/s:
    - CV in [0.95, 1.15];
    - IDC at 10 s in [2, 9];
    - IDC at 60 s in [4, 20].
  - `test_time_change_not_thinning`: with `ou_s = 0`, poisson mode keeps every input arrival, and tick mode is a non-decreasing map of its inputs (before the offset) with the count unchanged.
  - `test_gamma_mode_cv`: CV at 50 req/s in [1.5, 1.9].
  - `test_ou_layer_shared_across_modes`: the m(t) path (stream 2) is identical across modes for the same seed. Expose it as `_ou_multiplier(spec, seed, t0, t1) -> (grid, m)`.
- [ ] **Step 2: Run** `pytest tests/test_traffic.py tests/test_schema.py -q -o addopts=""`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** The new path runs first in `arrivals`, and only when `spec.subsecond is not None`. Steps:
  1. Build the OU multiplier on the grid.
  2. Compute Λ.
  3. Draw operational-time arrivals (unit-rate exponential gaps from stream 0, or Gamma gaps for mode `"gamma"`).
  4. Map them to clock time with `np.interp`.
  5. For tick mode, apply the tick release and offsets from stream 1, then sort.
  6. Clip to [−warmup, horizon) and return milliseconds as float64.
- [ ] **Step 4: Run** the tests, then the full suite (`pytest -q -o addopts=""`). Expected: PASS.
- [ ] **Step 5: Commit.** Message: `feat(traffic): optional sub-second steady modes (poisson/tick/gamma on an OU time change), off by default`.

### Task 2b: Artifact tests and the real-window bootstrap reference (CPU only, $0)

**Files:**
- Create: `analysis/subsecond_real.py`, `data/v2/subsecond_artifact.json`
- Test: `tests/test_subsecond_real.py`

**Interfaces:**
- Produces:
  - `load_azure_llm(csv_path) -> np.ndarray`: arrival times in ms, sorted.
  - `real_windows(times, window_s=600, rate_lo=10, rate_hi=100) -> list[dict]`. Each dict has `day`, `start_ms`, `rate`, the statistics listed for the Task 3 objective, and `tick_ms`. `tick_ms` is the median spacing of release-group heads: heads are arrivals more than 1 ms after their predecessor, and only head spacings in [5, 60] ms count.
  - `split_by_day(rows) -> (fit, check)`, alternating whole days.
  - `artifact_tests(code_times, conv_times) -> dict`, with:
    - `tick_ms` by day and by rate band;
    - `tick_stable`: every value within ±15% of the pooled median;
    - `cross_phase_ratio`: the 0–1 ms cross pair-correlation between the two streams, relative to Poisson;
    - `shared_phase`: true if that ratio exceeds 2.
  - `bootstrap_window(rows_pool, times, target_rate, seed, horizon_s, warmup_s) -> np.ndarray`: picks a window whose native rate is within ±10% of the target, time-scales it to the exact rate, and tiles blocks of 120 s (stationary bootstrap, mean block 120 s) from `np.random.default_rng(seed)` to cover the horizon. It raises if no window is within ±10%.
  - The Chutes check is optional: if a per-request Chutes file is given (`--chutes`), report lag-1 of gaps and IDC at 10 ms, 1 s and 10 s per model. Otherwise record "not run".
- `data/v2/subsecond_artifact.json` holds derived numbers only, the source names and sha256 values, and the fit/check day lists.

- [ ] **Step 1: Write the failing tests** (synthetic inputs only).
  - `test_split_by_day_disjoint`.
  - `test_tick_estimate_recovers_P`: tick-mode arrivals with P = 25 ms give a `tick_ms` within 10% of 25.
  - `test_cross_phase_detects_shared_ticks`: two streams released on the same ticks give `shared_phase` true; independent tick streams give false.
  - `test_bootstrap_rate_and_determinism`: the output rate is within 2% of the target, and the same seed gives the same output.
  - `test_bootstrap_raises_without_match`.
- [ ] **Step 2: Run** `pytest tests/test_subsecond_real.py -q -o addopts=""`. Expected: FAIL.
- [ ] **Step 3: Implement.** CLI: `python -m analysis.subsecond_real --code <csv> --conv <csv> [--chutes <file>] --out data/v2/subsecond_artifact.json`.
- [ ] **Step 4: Run** the tests (expected PASS). Then run the CLI on the Azure LLM 2024 code and conversation CSVs, downloaded from the public dataset to a scratch folder that is never committed. Record `tick_stable`, `shared_phase` and the Chutes result as they come out.
- [ ] **Step 5: Commit.** Message: `feat(analysis): sub-second artifact tests and rate-matched real-window bootstrap reference`.

### Task 3: Fit and oracle-agreement check (CPU only, $0)

**Files:**
- Create: `analysis/fit_subsecond.py`, `data/v2/subsecond_fit.json`
- Test: `tests/test_fit_subsecond.py`

**Interfaces:**
- Consumes:
  - `real_windows`, `split_by_day` and `bootstrap_window` (Task 2b);
  - `SubsecondSpec` and `arrivals` (Task 2);
  - `derive_seed(task_id, "realism", i)`;
  - `oracle.solve`.
- Produces:
  - `objective(sim_rows, real_rows) -> float`.
  - `fit(real_fit_rows, mode, grid) -> dict` (the best grid point per band).
  - `oracle_agreement(tasks, arrivals_fn_a, arrivals_fn_b, n_seeds=5) -> dict`. It re-solves each task's oracle with traffic from each source, using realism-role seeds, and reports:
    - `same_oracle_frac`;
    - the median |log cost ratio|;
    - `passfail_agreement`, over the first 200 grid configs.
- `data/v2/subsecond_fit.json` holds, per mode and band:
  - the chosen parameters;
  - the fit and check objectives;
  - the real and simulated medians;
  - oracle agreement against the bootstrap for the poisson and tick modes;
  - the default-mode decision, with each of the three conditions shown.

- [ ] **Step 1: Write the failing tests.**
  - `test_objective_zero_on_identical`.
  - `test_objective_symmetric_log`: doubling one median adds log 2.
  - `test_fit_picks_generating_params`: real rows made from a known tick grid point are fit back to it.
  - `test_oracle_agreement_identity`: the same source on both sides gives `same_oracle_frac` 1.0 and agreement 1.0 (tiny task fixture).
  - `test_default_rule`: the decision function returns `"poisson"` if any of the three conditions fails, and `"tick"` only if all hold.
- [ ] **Step 2: Run** `pytest tests/test_fit_subsecond.py -q -o addopts=""`. Expected: FAIL.
- [ ] **Step 3: Implement.** CLI: `python -m analysis.fit_subsecond --artifact data/v2/subsecond_artifact.json --code <csv> --conv <csv> --tasks data/v2/tasks.jsonl --n-tasks 12 --out data/v2/subsecond_fit.json`.
  - Condition 2 (the Modal probe) reads `--modal-probe <json>` if given. Until then it is "pending", which counts as not met.
- [ ] **Step 4: Run** the tests (expected PASS). Then run the CLI. Record the check-half objectives and the decision as they come out, and never re-fit on the check half.
- [ ] **Step 5: Commit.** Message: `feat(analysis): pre-registered sub-second fit, oracle agreement vs real-window bootstrap, default-mode decision`.

### Task 4: Per-container gap and handler factor in the simulator, grader and oracle

**Files:**
- Modify: `capacitybench/schema.py`, `capacitybench/sim.py`, `capacitybench/grade.py`, `capacitybench/oracle.py`, `capacitybench/search.py`, `capacitybench/inspect_task_v2.py`
- Test: `tests/test_sim.py`, `tests/test_oracle.py`, `tests/test_grade.py`, `tests/test_v1_golden.py` (new)

**Interfaces:**
- Produces:
  - **`GapModel(BaseModel, frozen)`:** `family: Literal["log_t", "lognormal"] = "log_t"`, `median_ms = 134.0`, `scale = 0.072`, `df = 8.0`, `lo_ms = 111.0`, `cap_ms = 201.0`, `straggler_p = 0.0`, `straggler_boost = 0.30`. Validated: 0 < lo < median < cap, scale > 0, df > 2, 0 ≤ p < 1.
  - **`HandlerModel(BaseModel, frozen)`:** `sigma_log = 0.05`, `lo = 0.85`, `hi = 1.15`. Validated: lo < 1 < hi.
  - **`TaskSpec` fields:** `gap_model: GapModel | None = None`; `handler_model: HandlerModel | None = None`; `gap_sha256: dict[int, str] = {}`, the sha256 of the concatenated float64 gap and handler tables for each seed.
  - **`sim.gap_table(gm, trace_seed) -> np.ndarray`** (stream 3; the straggler uniforms are a second block of 4096 from the same stream) and **`sim.handler_table(hm, trace_seed) -> np.ndarray`** (stream 4).
  - **`simulate(..., trace_seed: int | None = None)`**, and the same keyword on `simulate_detailed`. Container k's batch time is `lat_tab[b]·m_k + g_k`, where an absent model contributes m = 1 or g = 0.
  - **`grade.evaluate`** passes `trace_seed=s` and checks `gap_sha256`. `search.py` and the v2 `load_test` pass `dev_seed`.
  - **`oracle.lower_bound_cost`** applies the floor rule from the Global Constraints.

- [ ] **Step 1: Record the golden before any code change.**
  - `tests/test_v1_golden.py` hashes `json.dumps` of the `SimResult.model_dump()` values for the first 3 tasks of `data/tasks.jsonl` and of `data/v2/tasks.jsonl`. Each task runs under its oracle config (or the first grid config if none) on its held-out seeds.
  - It also hashes `lower_bound_cost` over the first 50 grid configs.
  - Store the constants from a run on BASE. Commit them first, with the message `test: v1/v2b golden for sim, grade and lower bound`.
- [ ] **Step 2: Write the failing tests.**
  - `test_models_none_match_golden`: the Step 1 test, unchanged.
  - `test_gap_and_handler_validation` (Review Focus 4).
  - `test_models_require_trace_seed` (Review Focus 1).
  - `test_gap_table_keyed`: the same seed gives an identical table; every value lies in [lo, cap]; the median of 4096 draws is within 2% of `median_ms`; it does not depend on the config.
  - `test_gap_straggler_share`: with p = 0.10, the share of boosted entries is within 0.02 of 0.10.
  - `test_container_limit` (Review Focus 2).
  - `test_service_time_exact`: one container, one request, b = 1, so latency = h(1)·m_0 + g_0. A later second container uses entry 1.
  - `test_crn_across_configs`: two configs that differ only in `max_batch_size` see the same g and m for ordinal 0.
  - `test_lower_bound_valid` and `test_pruned_equals_exhaustive` on tiny tasks, parametrised over: no model; gap; gap plus handler; and gap with stragglers.
  - `test_gap_hash_mismatch`: a tampered hash raises `TraceMismatchError`.
- [ ] **Step 3: Run** `pytest tests/test_sim.py tests/test_oracle.py tests/test_grade.py -q -o addopts=""`. Expected: the new tests FAIL.
- [ ] **Step 4: Implement.**
  - Assign g and m where `_Container` is created (new slots), and apply them where a batch's service time is read.
  - The `"exp"` service mode combined with either model raises.
  - Add the wrap serializer on `TaskSpec`.
- [ ] **Step 5: Run** the full suite (`pytest -q -o addopts=""`) and `python -m capacitybench.generate --check data/tasks.jsonl`. Expected: everything passes, and the check output matches BASE.
- [ ] **Step 6: Commit.** Message: `feat(sim): optional per-container gap and handler factor (keyed draws, floor lower bound), off by default`.

### Task 5: Generator, realism label, prompt, report-only diagnostics

**Files:**
- Modify:
  - `capacitybench/generate_v2.py`, `capacitybench/realism.py`, `capacitybench/prompts_v2.py`, `capacitybench/set_diagnostics.py`;
  - `capacitybench/sim.py` (routing option, below);
  - `capacitybench/schema.py` (the `derive_seed` docstring lists the roles `"realism"` and `"stability"`).
- Test: `tests/test_generate_v2.py`, `tests/test_realism.py`, `tests/test_prompts_v2.py`, `tests/test_set_diagnostics.py`, `tests/test_sim.py`

**Interfaces:**
- Consumes: `data/v2/subsecond_fit.json` (Task 3); a profile's optional `gap_model` and `handler_model` in `data/v2/profiles.json`, written later by lane D's `build_profiles` together with handler-only tables.
- Produces:
  - **`V2Params.subsecond: bool = False`.**
    - When it is True, a steady draw with 10 ≤ top ≤ 100 returns `TrafficSpec(kind="steady", base_rps=top, subsecond=<the decided default mode with that band's fitted params>)`. Bands: [10, 25), [25, 50) and [50, 100].
    - The tasks copy the profile's models and store `gap_sha256` for every seed.
  - **`V2Params.subsecond_mode: Literal["poisson","tick","gamma"] | None = None`** (Ruling R7). `None` means the fit's `default_mode.decision`.
  - **`realism`:** the `"10-100": ("iat_cv",)` exemption no longer applies to tasks with `subsecond` set.
  - **`prompts_v2`:**
    - For a steady task with `subsecond`, the render shows the mean rate and a plain sentence for the mode: tick is "arrivals come in sub-second clumps; the rate drifts slowly by about ±X%" with X = round(100·sqrt(ou_s/rate)), the computed drift (Ruling R8); poisson gives only the drift.
    - It shows the expected CV and IDC at 1, 10 and 60 s, computed from `derive_seed(task_id, "realism", 0..4)` draws, never a grading trace.
    - With a gap model, it states the gap's median and its 5–95% range.
  - **`set_diagnostics.reliability_audit(task, m=100) -> dict`.** For the oracle and every passing config within 10% of its cost, it gives the per-trace pass p̂ with a Clopper–Pearson 95% interval, P(≥ 4 of 5) = Σ_{k≥4} C(5,k) p̂^k (1−p̂)^{5−k}, and the expected-score ceiling (the maximum over those configs of P(≥4/5) × min(1, oracle cost / cost)). Seeds: `derive_seed(task_id, "stability", i)`.
  - **`set_diagnostics.resolve_spread(task, n=10) -> dict`:** the oracle re-solved on stability seed sets 100 + 5j + i. Reports the oracle-cost quantiles, `changed_frac`, and the score of each alternative oracle under the held-out rule computed on stability seeds (the oracle-versus-oracle noise floor).
  - **`set_diagnostics.chance_constrained_oracle(task, n=30, p_min=0.8) -> dict`:** the cheapest grid config whose Clopper–Pearson 95% lower bound on its pass probability is at least p_min, over 30 stability seeds. It does a full scan with the existing lower bound as pruning, and reports the config and its cost relative to the registered oracle.
  - **`set_diagnostics.score_intervals(results, tasks, n_boot=2000, seed=0) -> dict`:** a two-way bootstrap over tasks and five alternative held-out-sized stability seed sets.
  - **`sim._simulate_run(..., routing: Literal["mru", "random"] = "mru")`.** `"random"` picks a free container uniformly, from stream k = 5, for the routing diagnostic only. Grading always uses `"mru"`.
  - Every diagnostic is report-only and never touches held-out seeds (rule 14).

- [ ] **Step 1: Write the failing tests.**
  - `test_subsecond_off_unchanged`: `subsecond=False` reproduces the current dev draw byte for byte.
  - `test_subsecond_steady_branch`.
  - `test_realism_exemption_scoped`.
  - `test_prompt_no_seed_and_stats`.
  - `test_reliability_audit_math`: a config passing 80 of 100 gives p̂ 0.8 and P(≥4/5) = 0.73728.
  - `test_diagnostics_use_stability_seeds`: monkeypatch `derive_seed` and assert the role.
  - `test_chance_constrained_tiny`: on the tiny fixture, the result passes its own Clopper–Pearson bound and is not cheaper than any config that also passes it.
  - `test_routing_default_is_mru`: the golden from Task 4 still holds.
- [ ] **Step 2: Run** the listed test files with `-q -o addopts=""`. Expected: FAIL.
- [ ] **Step 3: Implement** the Interfaces above.
- [ ] **Step 4: Run** the full suite (expected PASS). Then run a dev-arm reading, on development seeds only:
  - `python -m capacitybench.tune_v2` with `subsecond=True`, using the current profiles and no gap model.
  - Log to the tuning log: the R5 lines, the Γ family maximum, the oracle's `wait_ms` = 20 share under each sub-second mode against plain Poisson, and `reliability_audit` plus `resolve_spread` on 6 tasks.
  - This is a reading, not a re-tune. The real tuning waits for the measured profiles.
- [ ] **Step 5: Commit.** Message: `feat(v2): sub-second steady draw, realism scope, render, reliability audit, re-solves, chance-constrained arm, score intervals, routing diagnostic`.

### Task 6 (start only after the full Modal sweep has finished): Lane D validation code

**Files:**
- Modify: `modal_profiling/profile_modal.py`, `modal_profiling/plan.py`, `modal_profiling/run_plan.py`, `modal_profiling/validate.py` (worktree `v2-redesign-profiles`)
- Test: that lane's validation tests

**Interfaces:**
- Produces:
  - **Mechanism checks.** `validate` computes, per host and load:
    - the simulated p95 conditional on that host's measured in-run gap;
    - a block-bootstrap interval for the measured p95 (blocks of 10 s, 2000 resamples);
    - a TOST verdict with a ±10% margin (both one-sided tests at α = 0.05).
  - **Distribution check.** One PIT value per condition: the share of at least 200 simulated p95 draws below the measured p95. Draws come from `derive_seed("validate", "stability", i)` and add the measured within-run jitter. The PIT values are pooled, with a family-wise rule: a Kolmogorov–Smirnov test against uniform at α = 0.05 over all conditions.
  - **`probe_inputplane` entrypoint:**
    - One CPU container, a Poisson client at 50 req/s for 60 s, logging the arrival time of each input inside the container.
    - Reports IDC at 10 ms and at 1 s, the share of gaps under 1 ms, and `clumped`: IDC-10 ms above 1.5 and the sub-1 ms share above 0.15.
    - Writes JSON for `fit_subsecond --modal-probe`. Estimate $0.10.
  - **`waitprobe` entrypoint:** one CPU container alternating `wait_ms` 10 and 100 in blocks, reporting the per-block median gap. Estimate $0.10.
  - **Out-of-sample gap report:** the share of newly measured us-west gaps outside [111, 159], against the pre-registered ~20%.

- [ ] **Step 1: Write the failing tests** (offline, stubbed Modal):
  - `test_tost_pass_and_fail`;
  - `test_pit_pooling_uniform_pass`;
  - `test_pit_uses_stability_seeds`;
  - `test_probe_costs` (each estimate ≤ $0.15);
  - `test_inputplane_clumped_flag`.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.** No Modal run.
- [ ] **Step 4: Run** the lane's full suite. Expected: PASS.
- [ ] **Step 5: Commit.** Message: `feat(profiling): TOST + pooled-PIT validation, input-plane and wait_ms probes, out-of-sample gap report (code only; runs need owner go-ahead)`.
