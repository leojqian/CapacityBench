# Graded profile rebuild: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal.** Implement design revision 3.1 of the rerank-std graded profile rebuild:
- the re-arm extra R in the grader and the validation simulators;
- the prompt and baseline wording;
- the generator wiring;
- the in-run build;
- the v2b tier accounting;
- the tier (a)/(b) script.

**Architecture.**
- **One optional field.** `TaskSpec.rearm_ms` carries R. `sim.open_batch` closes a non-full batch at t + W + R. `validate.simulate` and `simulate_many` mirror it on one container.
- **The build.** `build_profiles.py --inrun` estimates h′, γ, g and nb from the stored B1.8a file per the design's definitions, and writes rerank-std into `data/v2/profiles_measured.json`.
- **The tiers.** `analysis/rebuild_tiers.py` replays every phase under the v2b accounting, report-only.

**Tech stack.** Python 3.11, numpy (pinned), pydantic, pytest. No Modal in Tasks 1–6.

**Spec.** [`2026-12-28-capacitybench-v2-profile-rebuild.md`](2026-12-28-capacitybench-v2-profile-rebuild.md), revision 3.1. Its final section, "Revision 3.1", governs wherever it differs from D1–D7. Read the spec's D1, D2, D7 and the Revision 3.1 section before any task.

## Global constraints

- **R = 61.3 ms.** Constant `V2_REARM_MS = 61.3` in `capacitybench/generate_v2.py`; provenance `data/measured/rearm_probe_design4.json`.
- **`TaskSpec.rearm_ms: float | None = None`.** It is dropped from the JSON when None (as `nonblocking_overhead_ms`). When None, nothing changes:
  - every existing test, golden value and trace hash must pass untouched;
  - `python -m capacitybench.generate --check data/tasks.jsonl` stays green.
- **The rule.** With `rearm_ms` set and `wait_ms` > 0, every batch that opens below `max_batch_size` closes at open + `wait_ms` + `rearm_ms`. A batch that reaches `max_batch_size` executes at once. `wait_ms` = 0 executes at once. Arrivals joining a forming batch never re-arm it.
- **AGENTS.md §6 still holds.** nearest-rank `sim.p95`; determinism; no LLM in grading. Never regenerate hashes. The numpy pin is untouched.
- **Repo hygiene.** No absolute local paths (`/Users/`, `/private/tmp`) in committed files; the repo is public.
- **Commits.**
  - Environment: `GIT_AUTHOR_EMAIL=113803000+leojqian@users.noreply.github.com GIT_COMMITTER_EMAIL=113803000+leojqian@users.noreply.github.com`.
  - Message trailer, on its own last line: `Claude-Session: https://claude.ai/code/session_015aWRaByQgLxcxCoHX1EFFc`.
- **Tests.** `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD /Users/leoqian/projects/cb-v2/.venv/bin/python -m pytest -q -o addopts="" -p no:cacheprovider <files>`. `-n` is not available. The full suite takes about 6 minutes.
- **No end-to-end ratio r on the real B1.8a file in Tasks 1–6.** The real file may be read for input-level statistics only. Tier code is tested on synthetic entries. Running the build and the tiers on the real file is the controller's job, after Addendum 4.

## Review focus

1. **None is a no-op.** A task with `rearm_ms` None must simulate byte-identically to today, including through `simulate_many` (`rearm=False` default) and the existing B1.8a functions. Pin this with tests in Task 1.
2. **Forming batch across a container's next free.** A batch opened at an idle container that is still forming must not be re-armed by later arrivals. Test it in Task 1.
3. **W = 0 with `rearm_ms` set adds nothing.** Test it in Task 1.
4. **h′ ≤ 0 or a missing key.** The build must raise with a clear message, never write. Test it in Task 4.
5. **B1.8a verdicts must not change meaning.** `equivalence_over_runs`' existing `verdict` key stays pass/fail as registered; the three-way outcome is a new key. Test it in Task 5.

---

### Task 1: The grader and validation simulators carry R

**Files.**
- Modify: `capacitybench/schema.py` (TaskSpec), `capacitybench/sim.py` (open_batch, about line 316), `modal_profiling/validate.py` (`simulate`, `simulate_many`).
- Test: `tests/test_sim_rearm.py` (new) and `tests/test_b18a_grader_check.py`.

**Interfaces.**
- **Produces:**
  - `TaskSpec.rearm_ms: float | None`;
  - `validate.simulate(arrivals_s, table_ms, max_batch, wait_ms, nonblocking_ms=0.0, jitter_ms=None, rearm=False, rearm_ms=None) -> list[float]`;
  - `validate.simulate_many(arrivals, table_ms, max_batch, wait_ms, nonblocking_ms=0.0, jitter_ms=None, rearm=False, rearm_ms=None) -> list[np.ndarray]`.
- **Semantics of `rearm_ms` in `simulate`/`simulate_many`:**
  - Its effective wait is w = `wait_ms` + `rearm_ms` when `wait_ms` > 0 and `rearm_ms` is set, else `wait_ms`.
  - It applies on the idle path (oldest arrival after free) and on the re-armed busy path (needs `rearm=True`).
  - `rearm_ms` without `rearm=True` is a ValueError.

- [ ] **Step 1: Write the failing tests** in `tests/test_sim_rearm.py`.
  - `test_rearm_none_is_byte_identical`: for 3 seeds, `sim._simulate_run` on `tiny_task` with `rearm_ms` None equals the run with the field absent. The existing golden tests cover the rest.
  - `test_idle_arrival_closes_at_w_plus_r`: one container, B = 16, W = 20, R = 61.3, one arrival at 0 ms. The latency equals 20 + 61.3 + table[1] (no gap model).
  - `test_busy_partial_closes_at_free_plus_w_plus_r`: arrivals at 0 and at 10 ms with B = 16, W = 20, R = 61.3. The second request's batch starts at end1 + 20 + 61.3.
  - `test_fill_executes_at_once`: B = 2, an arrival at 0 and another at 30 ms (inside W + R). The batch starts at 30 ms.
  - `test_w0_adds_nothing`: W = 0, `rearm_ms` = 61.3, a single arrival. The latency equals table[1].
  - `test_joiners_do_not_rearm`: B = 16, W = 20, R = 61.3, arrivals at 0, 50 and 70 ms. All three share one batch starting at 81.3 ms.
- [ ] **Step 2: Extend `tests/test_b18a_grader_check.py`:**
  - `test_three_way_equivalence_with_rearm_ms`: for loads 0.5, 0.8 and 0.95, W ∈ {0, 10, 20} and R ∈ {None, 61.3}, check `simulate_many([arr], ...)[0]` == `simulate(arr, ...)` == the grader's one-container latencies (`_grader_lat` with `rearm_ms` on the task), with atol 1e-6.
    - For R None, the comparison is with `simulate(rearm=True)` (the grader re-arms W).
  - `test_simulate_many_default_unchanged`: `simulate_many` without the new arguments equals its output before the change, against `simulate(rearm=False)`.
- [ ] **Step 3: Run them and see them fail.**
- [ ] **Step 4: Implement.**
  - **`schema.py`:** add the field after `nonblocking_overhead_ms`, with a docstring line. Drop it when None in the same serializer.
  - **`sim.py`:** in `open_batch`, push BATCH_CLOSE at `t + W + R`, with R = `task.rearm_ms` or 0.0. Nothing else in `sim.py` changes, because every non-full batch opens through `open_batch`.
  - **`validate.py`:** in both functions, compute w as above. `simulate_many` gains the re-arm branch, vectorised exactly as `simulate`'s: where `rearm` and free > win[:, 0], start = free if win[:, -1] <= free else min(win[:, -1], free + w); otherwise the existing formula with w.
- [ ] **Step 5: Run the new tests, plus `tests/test_sim*.py`, `tests/test_oracle*.py` and `tests/test_b18a_grader_check.py`.** Add a `rearm_ms` = 61.3 case to `test_lower_bound_valid` and `test_pruned_equals_exhaustive` by parametrising the task fixture. All must pass.
- [ ] **Step 6: Commit** with the message `feat(v2): TaskSpec.rearm_ms: a non-full batch closes at open + W + R (grader and validate simulators)`.

### Task 2: The prompt and the analytic baseline state R

**Files.**
- Modify: `capacitybench/prompts_v2.py`, `capacitybench/analytic.py`.
- Test: `tests/test_prompts_v2.py`, and the analytic tests (`tests/test_analytic*.py`).

**Interfaces.**
- **Consumes:** `TaskSpec.rearm_ms` (Task 1).

- [ ] **Step 1: Failing tests.**
  - `test_rearm_sentence_only_when_set`: `render(task)` contains the sentence below, with `61.3` rendered, iff `task.rearm_ms` is set. With None, `render` is byte-identical to before.

    > A batch that opens below `max_batch_size` (at an idle container, or with fewer queued requests than `max_batch_size` when a container frees) executes when it is full or `wait_ms` + 61.3 ms after it opened, whichever comes first. The extra 61.3 ms is Modal's measured scheduling delay. With `wait_ms = 0` it executes immediately.

  - `test_analytic_uses_wait_plus_rearm`: for a task with `rearm_ms` = 61.3 and a config with `wait_ms` = 20, `predict_v2` equals `predict_v2` on the same task with `rearm_ms` None and `wait_ms` replaced by 81.3, everywhere `analytic.py` reads `c.wait_ms`. With `wait_ms` = 0 the two are equal.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
  - **`prompts_v2.render`:** insert the sentence directly after the batching bullet of `SEMANTICS_V2` when `rearm_ms` is set. `v1.SEMANTICS` is untouched.
  - **`analytic.py`:** one helper `_eff_wait(task, c) -> float`, used at every `c.wait_ms` read in the v2 path.
- [ ] **Step 4: Run the prompt and analytic tests.**
- [ ] **Step 5: Commit** with the message `feat(v2): the prompt and the analytic baseline state the re-arm extra`.

### Task 3: The generator sets R and pins rerank-std's rate anchors

**Files.**
- Modify: `capacitybench/generate_v2.py`.
- Test: `tests/test_generate_v2.py`.

**Interfaces.**
- **Consumes:** `TaskSpec.rearm_ms`.
- **Produces:**
  - `V2_REARM_MS = 61.3`;
  - `RATE_ANCHORS: dict[str, tuple[float, float]] = {"rerank-std": (14.78, 5.17)}`, holding (`unit_rps`, `batch1_rps`).

- [ ] **Step 1: Failing tests.**
  - `test_sampled_task_carries_rearm_ms`: `sample_task_v2(...)` returns `rearm_ms == 61.3`.
  - `test_reference_is_evaluated_with_rearm`: monkeypatch `gen._evaluate` to record its task argument. That task has `rearm_ms == 61.3`.
  - `test_rerank_std_anchors_are_pinned`: the rate draw for rerank-std uses 14.78 and 5.17 whatever the profile file's tables. Other profiles still use `unit_rps`/`batch1_rps` from their tables.
  - `test_anchor_values_match_the_pre_rebuild_file`: computing `unit_rps` and `batch1_rps` from the current (pre-rebuild) `data/v2/profiles_measured.json` rerank-std entry gives 14.78 and 5.17 to 2 decimals. This test is deleted or pinned to the file's sha once the rebuild overwrites the file; the controller handles that.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
  - Set `rearm_ms` on `provisional` in `sample_task_v2`, before line 612's `_evaluate`, and on the returned task.
  - Route the rate draws (`peak_scale`, the low-rate tops at about lines 447–506) through a helper `_anchors(profile, gpus)` that returns `RATE_ANCHORS[profile]` when present.
- [ ] **Step 4: Run `tests/test_generate_v2.py` and `tests/test_prompts_v2.py`.**
- [ ] **Step 5: Commit** with the message `feat(v2): v2b tasks carry rearm_ms = 61.3; rerank-std rate anchors pinned at pre-rebuild values`.

### Task 4: `build_profiles.py --inrun`

**Files.**
- Create: `modal_profiling/inrun_rebuild.py` (estimators).
- Modify: `modal_profiling/build_profiles.py` (CLI flag and the write).
- Test: `tests/test_inrun_rebuild.py`.

**Interfaces.**
- **Consumes:** `validate._b18a_pairs`, `is_exact`, `clock_line`, `run_trace`, `_fifo`, `_requests`, `_inrun` and `WARMUP_S` (existing).
  - The scratch script the third reviewer used to extract per-batch rows is a reference for the row extraction, not a dependency. Its full path is `/private/tmp/claude-501/s/415068704331/scratchpad/rev3/rows3.py`.
- **Produces:**
  - `batch_rows(doc, select=None) -> list[dict]`: one row per post-warm-up back-to-back batch of the usable B1.8a phases.
    - Row keys: `gpu, container, host, load, session, b, gap_ms, handler_ms, first_ms, last_ms, start_minus_first_ms, kind`, where `kind` ∈ {"full_queued", "partial_queued", "idle", "other"}, per the spec's Definitions.
    - `select(gpu, container, load, session) -> bool` restricts the phases; tier (b) uses it for folds.
  - `rebuild(doc, rearm_ms=61.3, wait_ms=10.0, select=None, key_floor=3) -> dict`: per GPU, `gamma`, `g16`, `g1`, `offset`, `o1`, `latency_ms` (keys 1..16 meeting the floor, plus 32), `overhead_blocking_ms`; at profile level, `g_common`, `nonblocking_overhead_ms` (rounded to 0.1 ms), and `gap_model` (`GapModel` fields: log_t, df 8, median, scale, `lo_ms`, `cap_ms`). Also `checks`: check 1, check 2 and check 2b per GPU, and `host_sd`.
  - `build_profiles.py --inrun MEASURED_JSON [--sweep PROFILES_JSON]` writes rerank-std's rebuilt `gpus[*].latency_ms`, `overhead_blocking_ms`, `gap_model`, `nonblocking_overhead_ms` and a `provenance.inrun` block into `--out`. The block holds the rule's name, the sha256 of the measured file and the probe file, R, and the lookup values. Every other profile is byte-identical.

**Estimators.** These follow the spec's D2, D3 and Revision 3.1 exactly:
- **h(b):** the host-effect fit log h_jb = a_b + u_j by least squares, with the median of u_j fixed at 0, over cells of at least 5 batches; keys need at least `key_floor` containers; then PAVA (`build_profiles.pav`), weighted.
- **γ:** per container, OLS through the per-size medians of the partial-queued gap (sizes with at least 5 batches); then the median over containers.
- **g_c(16):** the median over partial-queued batches of (gap − R − W + γ·(16 − b)).
- **g_c(1)** = g_c(16) − 15γ.
- **Offset and h′:** g_common is the median of the per-GPU medians g_gpu(1). h′(b) = h(b) + (g_gpu(1) − g_common) + γ(b − 1), then PAVA. h′(32) follows the spec's formula from the sweep's h(32) and h(16).
- **Gap model:** scale = SD of log g_c(1), GPU-centred, over all containers; `lo_ms` = the log-t(8) 0.001 quantile; `cap_ms` = 1.5 × median. With no scipy, use the t quantile by bisection on `validate.t_cdf`, or reuse `validate.t_ppf` if it exists.
- **nb:** the median over GPUs of (o1_gpu − g_gpu(1)), with o1_gpu the median of `overheads.o1_driver_ms` over the GPU's phases.

- [ ] **Step 1: Failing tests** on a synthetic doc, built by a fixture `synthetic_b18a_doc()` from known parameters (2 GPUs, 3 containers each, known h, γ, g, R and o1):
  - `test_rows_classify_kinds`;
  - `test_gamma_is_the_robust_slope`: one container carries a heavy right tail, and γ still recovers the true slope within 0.1;
  - `test_g16_and_g_common_recover_truth`;
  - `test_host_effect_table_and_pava`;
  - `test_h_prime_positive_or_raise`;
  - `test_key_floor_drops_and_interpolates`;
  - `test_nb_rounded_to_0p1`;
  - `test_build_is_deterministic`: two `--inrun` writes are byte-identical;
  - `test_other_profiles_untouched`;
  - `test_select_restricts_phases`.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement** `inrun_rebuild.py` and the CLI flag.
- [ ] **Step 4: Run `tests/test_inrun_rebuild.py` and `tests/test_build_profiles*.py`.** Do not run the build on the real file; the controller does that after Addendum 4.
- [ ] **Step 5: Commit** with the message `feat(v2): build_profiles --inrun (graded rerank-std rebuild from the B1.8a in-run data)`.

### Task 5: v2b tier accounting and the three-way outcome

**Files.**
- Modify: `modal_profiling/validate.py` (`end_to_end_check`, `equivalence_over_runs`).
- Test: `tests/test_validate_v2b.py` (new).

**Interfaces.**
- **Consumes:** `simulate_many(..., rearm=True, rearm_ms=...)` (Task 1).
- **Produces:**
  - `end_to_end_check(..., accounting="b18a" | "v2b", max_batch=S.VALIDATION_BATCH, wait_ms=S.VALIDATION_WAIT_MS, rearm_ms=None, nonblocking_ms=None)`.
    - With "v2b": h = `profile_table` as is (no `blocking_ms` subtraction); every replication's g = `gap_model.median_ms`; nb = `nonblocking_ms` (required); batching = `simulate_many(rearm=True, rearm_ms=rearm_ms)` with the given B and W.
    - "b18a" is the default and is byte-identical to today.
  - `equivalence_over_runs(...)` gains a key `outcome3` ∈ {"pass", "fail", "inconclusive", "not_testable"}, where fail means the interval lies entirely outside the margin. `verdict` is unchanged.

- [ ] **Step 1: Failing tests.**
  - `test_v2b_accounting_matches_hand_calculation`: a synthetic B1.8a entry with one container and known arrivals. The sim p95 equals a hand-computed p95 from h′ + g_median + nb under W + R.
  - `test_b18a_default_unchanged`: the existing end-to-end tests pass, and the default output equals the output before the change.
  - `test_outcome3`: the four cases (inside → pass; entirely above or below → fail; straddling → inconclusive; k < 3 → not_testable).
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the new tests, plus every test file that imports `end_to_end_check` or `equivalence_over_runs` (find them with grep).**
- [ ] **Step 5: Commit** with the message `feat(v2): end_to_end_check v2b accounting; three-way TOST outcome`.

### Task 6: `analysis/rebuild_tiers.py` (tiers (a) and (b), report-only)

**Files.**
- Create: `analysis/rebuild_tiers.py`.
- Test: `tests/test_rebuild_tiers.py`.

**Interfaces.**
- **Consumes:** `inrun_rebuild.rebuild(doc, select=...)` (Task 4); `end_to_end_check(accounting="v2b", ...)` and `equivalence_over_runs` (Task 5); `validate._b18a_pairs`.
- **Produces:**
  - `tiers(doc, rearm_ms=61.3, wait_ms=10.0) -> dict` with:
    - `"a"`: per condition, the mean log r, the TOST and `outcome3`, using the full-data rebuild on every phase, plus `stop_a`: True if any condition's mean log r lies outside [log 0.9, log 1.1];
    - `"b"`: `loco`, `cross_load` and `loso`, per condition, with each held-out phase predicted by the rebuild without it. The fold key floor is min(3, k − 1). LOSO marks a GPU "not_testable" when its containers span fewer than 2 sessions. `go_no_go`: True if any LOCO or cross-load point estimate lies outside ±5%.
  - CLI: `python -m analysis.rebuild_tiers MEASURED_JSON --out data/v2/rebuild_tiers.json`.
  - The output records the sha256 of the measured file and of `data/v2/profiles_measured.json`.

- [ ] **Step 1: Failing tests** on `synthetic_b18a_doc()` (import the fixture from Task 4's test module, or move it to a shared helper in the test file).
  - `test_tier_a_on_perfect_synthetic_is_near_zero`: the synthetic truth is the model, so |mean log r| < 0.02.
  - `test_loco_refits_without_the_held_out_container`: spy on `rebuild` and assert the held-out container is not in `select`.
  - `test_fold_floor_min_3_k_minus_1`.
  - `test_loso_not_testable_with_one_session`.
  - `test_stop_flags`.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** Do not run on the real file.
- [ ] **Step 5: Commit** with the message `feat(v2): rebuild tiers (a) and (b), report-only`.

---

## Controller steps after Task 6 (not delegated)

1. **Full suite;** `generate --check data/tasks.jsonl`; path scan.
2. **Addendum 4** in `docs/v2/preregistration.md`:
   - design revision 3.1;
   - sha256 of the code files `inrun_rebuild.py`, `build_profiles.py`, `sim.py`, `schema.py`, `validate.py`, `generate_v2.py`, `prompts.py`, `prompts_v2.py`, `analytic.py` and `analysis/rebuild_tiers.py`;
   - sha256 of the current `data/v2/profiles_measured.json`.

   Commit it before running anything on the real file.
3. **Run the build** on the real file.
   - Compare it with the registered cross-check values (±0.5 ms, ±0.005 in scale); a mismatch is a bug to find.
   - Record the output sha256 and checks 1, 2 and 2b in a row, and apply the 15 ms stop rule.
   - Re-pin Task 3's anchor test to the pre-rebuild sha.
4. **Run the tiers.** Append (a) and (b) as they come out, apply the stop rules, and report to the owner.
5. **Task 7, later and separately planned:** the tier (c) Modal classes (B = 16 at W = 20, and B = 4 at W = 20), the parameterised driver, the `plan` pricing, `TOTAL_CAP_USD` = 180 and the dry-run cost.
