# CapacityBench v2 validation prerequisites: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** build, size and register everything that B1.8a and its addendum require before the first Modal validation run can start. Separately, replace the noisy per-GPU non-blocking overhead with one estimate that holds up.

**Architecture:**
- **Statistics:** pure numpy functions in `modal_profiling/validate.py`. These cover the interim states, the FIFO rule and the PIT design.
- **Run machinery:** `modal_profiling/plan.py`, `runner.py` and `abort.py`. These cover the k-container plan, resume, replacement, the 10-minute phases and the per-run seeds.
- **Offline sizing:** studies in `analysis/`, each writing a byte-reproducible JSON under `data/v2/`. The thresholds registered in Task 8 are read from those files.

The overhead work lives in `modal_profiling/build_profiles.py` and `capacitybench/generate_v2.py`, plus its prompt and inspect readers. Nothing here spends money. `B18A_READY` stays `False`: flipping it is the owner's call, after the final review.

**Tech stack:** Python 3.11; numpy 2.4.6, pinned (scipy is not installed and is not to be added); pytest.

**Spec:**
- `docs/v2/preregistration.md` B1.8a and its "B1.8a addendum (2026-12-25, after the final review, before any data)".
- Research round 10, `docs/research/2026-12-25-validation-run-prerequisites/report.md` (written outside the repo and copied in by Task 8). Its last section, "Rules to register before the first run", is binding for Tasks 1–7.
- Owner decisions of 2026-12-25, in the ledger of the previous plan.

## Global Constraints

- AGENTS.md section 6, rules 1–14, hold. Rule 3: p95 is nearest-rank, via the project's helper. Rule 6: all randomness comes from `default_rng`, `SeedSequence` or `derive_seed`; no set order and no wall clock in results. Rule 10: no frozen v1 file (`capacitybench/{schema,traffic,sim,grade,prompts,inspect_task}.py`, `data/tasks.jsonl`, `data/profiles.json`, `pyproject.toml`, `models.txt`) changes.
- **No Modal calls.** Tests stub Modal. Probes are written but never run in this plan. `specs.B18A_READY` stays `False`.
- **The repo is public.** No absolute local paths or personal data in committed files. Raw logs stay gitignored.
- **Margin:** [ln 0.90, ln 1.10] on the mean log ratio r = ln(sim p95 ÷ measured p95).
- **Equivalence level:** Potvin Method B, α = 0.0294 per side at both looks (94.12% interval). Interim abort happens only on NONEQUIV, meaning the 90% interval lies wholly outside the margin, at k ≥ 3.
- **Power target:** 0.80^(1/10) per condition at true r = 0, so the family of 10 conditions has power of at least 0.80 (ruling P1). The target covers the TOST only.
- **Scope:** 5 GPUs (T4, L4, A10, L40S, A100-40GB) × loads (0.5, 0.8), in us-west. Each container runs both loads.
- **Budget:** a $40 cap on the whole design, planned runs plus any top-up. A top-up is capped at min(budget, 3 × planned k).
  (2026-12-25: the owner raised this cap to $60, `specs.B18A_BUDGET_USD`; see `docs/v2/preregistration.md` B1.8a addendum 2.)
- **Warm-up:** the first 60 s of every load phase is excluded. A B1.8a phase is 60 s of warm-up plus 600 s scored (L = 10).
- **Owner decisions of 2026-12-25:**
  - (2) An analysis-error stop makes every condition short of its planned k "not passed", and errors on replacement runs count toward the limit of 2.
  - (3) A10 runs last in each round, with a schedule timeout; if no A10 ever arrives, A10 is "not testable".
  - (1) This plan includes per-GPU overhead. Task 7 follows the research finding instead: it ships one pooled constant, plus a probe to test whether per-GPU values separate. The owner must confirm this change. See Task 7.
- Commits end with a blank line and then `Claude-Session: https://claude.ai/code/session_015aWRaByQgLxcxCoHX1EFFc`.
- Work in worktree `cb-v2-integrate` (branch `v2-integrate`). Never push.
- **Test command:** `PYTHONPATH=$PWD .venv/bin/python -m pytest -q -o addopts=""` (the project venv). The suite is at 795 passed at the base.

## Review Focus

1. **Legacy records**, meaning the seed-7 entries and the 120 s runs without `protocol`, must never enter a B1.8a condition. They must still be readable by `b18_report`. This is covered in Task 3 (`test_legacy_entries_never_pool`).
2. **A container landing outside us-west** is excluded with reason `"region"` and replaced once. It must not create a separate condition. This is covered in Task 2 (`test_non_uswest_is_excluded_not_a_condition`).
3. **Resume after a crash mid-plan** must not skip containers that have not run, and must not re-run finished ones. This is covered in Task 3 (`test_resume_counts_containers`).
4. **An exact simulator** must not trip the session abort at interim k. This is covered in Task 1 (the simulated false-abort rate) and in Task 2 (`test_pending_never_aborts`).
5. **A task drawn from a non-default profiles file**, if served to an agent, must not show a target that is silently missing its overhead. This is covered in Task 7 (`test_prompt_refuses_unknown_profile_overhead`).

---

### Task 1: Two-look power, cost and procedure simulation

**Files:**
- Modify: `analysis/validation_power.py` (an `alpha` parameter and a new variant)
- Create: `analysis/two_stage_sim.py`, `data/v2/two_stage_sim.json`
- Test: `tests/test_validation_power.py`, `tests/test_two_stage_sim.py`

**Interfaces:**
- Consumes `tost_power(se_mean, df, mu=0.0, margin=V.EQ_MARGIN_LOG, alpha=...)`, `plan(...)` and `build(...)`, which already exist.
- Produces:
  - The variant `L10_potvinB` in `data/v2/validation_power.json`: L = 10, α = 0.0294, the m10 family. It carries a per-GPU `k`, `usd` and `power`, plus `summary.total_usd` and `summary.total_with_extrapolation_usd`.
  - `two_stage_sim.simulate(k_planned: dict[str,int], sd: dict[str,float], mu: float, n_draws: int, seed: int, budget_usd: float, prices: dict) -> dict`. It returns per-condition rates of `pass`, `nonequiv`, `fail` and `pending_at_abort`, plus `family_pass`, `false_abort` and `mean_extra_k`.

- [ ] **Step 1: Write the failing tests.**
  - `test_l10_potvinB_variant_uses_alpha_0294`: the variant's `alpha` is 0.0294. Each GPU's k is at least its `L10` k. The JSON still regenerates byte for byte (the existing regeneration test).
  - `test_two_stage_false_pass_at_margin`: at mu = ln 1.10 and at ln 0.90, with SD 0.05, the per-condition PASS rate is ≤ 0.05 within 3 Monte Carlo SEs. Use n_draws = 20,000 and the fixed seed 0.
  - `test_two_stage_exact_sim_no_abort`: at mu = 0, the false-abort rate (≥ 2 GPUs NONEQUIV) is below 0.01.
  - `test_two_stage_deterministic`: the same seed gives the identical dict.
- [ ] **Step 2: Run them and watch them fail.**
- [ ] **Step 3: Implement.**
  - **The variant:** thread `alpha` through `plan`, then add the `L10_potvinB` variant to `_variants`.
  - **The procedure:** `simulate` draws r ~ N(mu, sd² + within_se²) per container. At each container count from 3 up to the planned k, it marks a condition NONEQUIV when the 90% interval lies wholly outside the margin. At the planned k it tests at α = 0.0294 and stops on PASS. Otherwise it re-estimates the SD and computes the smallest top-up that reaches the registered power: at least 2 containers, at most min(budget, 3 × planned k), applied all or none against the cap. Then it tests once more.
  - **The study:** the module's `main()` writes `data/v2/two_stage_sim.json`. It runs the registered k from `L10_potvinB`, with SD ∈ {0.02, 0.05, 0.08, 0.10, 0.15} and mu ∈ {ln 0.90, 0, ln 1.10}, at n_draws = 100,000 and seed `derive_seed("two_stage_sim", 0)`.
  - **If the false-PASS rate exceeds 0.05** for a GPU, report it in the JSON and the commit message as a `Ruling:`. Do not lower α on your own; Task 8 registers that decision.
- [ ] **Step 4: Run the tests and see them pass.** Then run the full suite.
- [ ] **Step 5: Commit** with message `feat(analysis): Potvin-B two-look power and cost, and the simulated two-stage procedure (false pass, false abort, joint power)`. Put `L10_potvinB`'s total cost and whether it fits the $40 cap in the message body.

### Task 2: Condition states, session abort and the error stop

**Files:**
- Modify: `modal_profiling/validate.py` (`equivalence_over_runs`, `condition_verdicts`, `gpu_verdicts`, new `condition_state`), `modal_profiling/abort.py` (`check_validation`, `check_validation_analysis`), `modal_profiling/runner.py` (`post_checks`), `modal_profiling/specs.py` (constants)
- Test: `tests/test_validation_b18.py`, `tests/test_modal_profiling.py`

**Interfaces:**
- Produces:
  - `specs.B18A_ALPHA = 0.0294` and `specs.B18A_REGION = "us-west"`.
  - `specs.B18A_REASONS = ("did_not_start", "wrong_gpu", "loadgen_error", "incomplete_trace", "fifo", "region", "schedule_timeout")`, plus `"count_mismatch"` added during the run (preregistration Deviations row of 2026-12-26), and `"clock"` and `"container_change"` from B1.8a addendum 3 (exact attribution). These are the only exclusion causes, and each is decided before r is computed.
  - `validate.condition_state(ratios: list[dict], planned_k: int, topped_up: bool) -> dict`. The result has `state` ∈ {"NONEQUIV", "PENDING", "PASS", "FAIL"} plus the fields of `equivalence_over_runs` at α = 0.0294, and `noneq_interval` (the 90% interval).
  - `condition_verdicts(doc, planned_k: dict[str,int] | None = None)`. It is keyed `"<GPU> load=<load>"`; a non-us-west host becomes an excluded run with reason `"region"`; only entries whose `protocol == "B1.8a"` are counted.
  - `gpu_verdicts`: False if any condition is NONEQUIV or FAIL, True if all are PASS, otherwise None.
  - `abort.check_validation(noneq_gpus)`: aborts when 2 or more GPUs are NONEQUIV.
  - `abort.check_analysis_errors(session_entries) -> None`: aborts on the second analysis error in a session, replacements included.
  - The planned k is read from `data/v2/validation_power.json` variant `L10_potvinB` (Task 1).

- [ ] **Step 1: Write the failing tests.**
  - `test_pending_never_aborts`: four GPUs with 3 containers each and r drawn at mu = 0, SD 0.08; the GPUs' TOST does not pass yet. The states are PENDING, and `post_checks` does not raise.
  - `test_nonequiv_two_gpus_aborts`: two GPUs whose 90% interval lies wholly above ln 1.10 at k = 3 trigger an AbortRule.
  - `test_pass_at_planned_k_uses_0294`: the interval width matches `t_ppf(1 - 0.0294, k - 1)`.
  - `test_fail_after_topup`: after a top-up, a condition neither PASS nor NONEQUIV is FAIL ("equivalence not demonstrated").
  - `test_non_uswest_is_excluded_not_a_condition`: one host in ap-southeast gives no separate key; it appears in `excluded_reasons` as `"region"`.
  - `test_second_analysis_error_stops`: one error, then a replacement with an error, raises.
  - `test_error_stop_marks_short_conditions_not_passed`: after the stop, conditions below their planned k report `gpu_verdicts` False for their GPU, following owner decision (2).
- [ ] **Step 2: Run them and watch them fail.**
- [ ] **Step 3: Implement.** Keep `equivalence_over_runs`'s signature and add the `alpha` argument where it is called. `b18_report` and the legacy point-rule paths stay byte for byte.
- [ ] **Step 4: Run the tests and see them pass.** Then run the full suite.
- [ ] **Step 5: Commit** with message `feat(validate): B1.8a condition states (PENDING/NONEQUIV/PASS/FAIL), abort on NONEQUIV only, region as exclusion, error stop`.

### Task 3: B1.8a plan, resume, replacement, 10-minute phases and seeds

**Files:**
- Modify: `modal_profiling/plan.py` (new `b18a_plan`), `modal_profiling/runner.py` (`item_done`, `run_plan`), `modal_profiling/specs.py` (`B18A_PHASE_S`), `modal_profiling/profile_modal.py` (the validate body: phase length, `protocol`, `duration_s`, seed, timeouts), `modal_profiling/validate.py` (`next_run` → per-(GPU, load) seeds)
- Test: `tests/test_modal_profiling.py`, `tests/test_validation_b18.py`

**Interfaces:**
- Produces:
  - `specs.B18A_PHASE_S = 660`, which is 60 s of warm-up plus 600 s scored. `VALIDATION_S = 120` stays, for legacy records.
  - `plan.b18a_plan(power_json: str = "data/v2/validation_power.json") -> Plan`. Items carry `kind="validate"`, `pin="us-west"`, a `container_index`, and `protocol="B1.8a"`.
    - The order is round-robin by container index over T4, L4, L40S and A100-40GB, then A10 last in each round.
    - The schedule timeout uses `specs.SCHEDULE_TIMEOUT_S`. A timeout records an excluded run with reason `"schedule_timeout"`. A GPU with fewer than 3 usable containers reports "not testable".
  - `runner.item_done(it)` for B1.8a items: true when an entry with the same `(gpu, container_index, protocol)` exists for both loads.
  - Replacement: an excluded container is replaced once, by an item with `container_index = planned_k + j` in a pre-declared order. A replacement that is excluded is not replaced again.
  - Seeds: `validate.next_run(...)` returns the arrival seed `derive_seed("validate", gpu, load, run_index)` and the PIT seed base `derive_seed("validate", gpu, load, run_index, "stability")`.
  - Every B1.8a entry stores `protocol`, `duration_s` and `container_index`.
  - **Modal timeouts:** every function body that runs a B1.8a phase pair sets a `timeout=` of at least 2 × 660 s plus calibration and boot, and below the BudgetGuard wall limit. The final review flagged an 1800 s driver timeout against a body of about 1400 s or more. Check the numbers and fix them. Check the current Modal timeout API in Context7 first (`/websites/modal`).
  - `plan.VALIDATE_BILLED_S` is computed for B1.8a phases through a new `b18a_billed_s()`. The `container_seconds` in `analysis/validation_power.py` must equal it; add a test for that.

- [ ] **Step 1: Write the failing tests.**
  - `test_b18a_plan_k_from_json`: the item counts per GPU equal the k of `L10_potvinB`.
  - `test_b18a_plan_order_a10_last`: within each round, A10 comes last.
  - `test_resume_counts_containers`: with containers 0–2 of T4 recorded, resume starts at index 3, and runs nothing twice.
  - `test_replace_once`: an excluded container yields exactly one replacement item, and an excluded replacement yields none.
  - `test_legacy_entries_never_pool`: seed-7 and 120 s entries without `protocol` are absent from `condition_verdicts`, and `b18_report` is unchanged on them.
  - `test_seeds_distinct_by_gpu_and_load`: no two (gpu, load, run_index) combinations share an arrival seed.
  - `test_billed_seconds_match_power_model`.
  - `test_b18a_timeouts_cover_body`.
- [ ] **Step 2: Run them and watch them fail.**
- [ ] **Step 3: Implement.** `B18A_READY` stays False, and the guard still refuses to run. Tests use the existing `b18a_ready` monkeypatch fixture.
- [ ] **Step 4: Run the tests and see them pass.** Then run the full suite.
- [ ] **Step 5: Commit** with message `feat(profiling): B1.8a k-container us-west plan, per-container resume, replace-once, 10-minute phases, per-(GPU, load) seeds`.

### Task 4: FIFO consistency rule fitted with skew, and its sizing

**Files:**
- Modify: `modal_profiling/validate.py` (new `fifo_consistency`; `paired_log_ratio`'s exclusion uses it for `protocol == "B1.8a"` entries, and `fifo_slack_ms` stays a diagnostic)
- Create: `analysis/fifo_rule_sizing.py`, `data/v2/fifo_rule_sizing.json`
- Test: `tests/test_validation_b18.py`, `tests/test_fifo_rule_sizing.py`

**Interfaces:**
- Produces `validate.fifo_consistency(arrivals_s, batches, max_batch=S.VALIDATION_BATCH, tau_ms: float, p_max: float, delta_max_ppm: float = 100.0) -> dict`. The result has:
  - `theta0_ms` and `delta_ppm`: the fit minimising Σ max(0, Lᵢ − θ(tᵢ), θ(tᵢ) − Uᵢ) with |δ| ≤ delta_max_ppm;
  - `share`: the share of batches violating by more than τ;
  - `cp_lower_99`: the one-sided 99% lower Clopper–Pearson bound on that share;
  - `excluded`: cp_lower_99 > p_max;
  - `review_flags`, a subset of {"skew_gt_50ppm", "window_step", "clustered"};
  - `min_max_slack_detrended_ms`, as a diagnostic.
- **The fit without scipy:** the objective is convex in (θ₀, δ). For a fixed δ, the optimal θ₀ lies at a breakpoint, so evaluate the sorted breakpoint candidates exactly. Search δ by ternary search to 0.01 ppm. The Clopper–Pearson bound uses the existing `_betainc` through bisection.

- [ ] **Step 1: Write the failing tests.**
  - `test_fifo_fit_recovers_skew`: synthetic batches with δ = 20 ppm give a δ̂ within 1 ppm, and `share` is 0.
  - `test_fifo_reorders_flagged`: with 2% of adjacent batches swapped, the run is excluded at τ = 2 ms and p_max = 0.01.
  - `test_fifo_rate_flat_with_length`: the same per-batch glitch rate at 120 s and at 600 s gives exclusion probability within ±0.02 over 500 synthetic runs (seeded).
  - `test_existing_runs_pass`: the four stored 120 s runs in `data/measured/bge-reranker-v2-m3.json` are not excluded at the sized τ and p_max.
- [ ] **Step 2: Run them and watch them fail.**
- [ ] **Step 3: Implement the rule, then the sizing study.** The study follows checks 2(a)–(f) of the research report, applied to the four runs:
  - **(a) Reconcile the halves:** the fitted δ of runs 3 and 4 reconciles their two halves, and the binding batches of runs 1 and 2 are listed.
  - **(b) Windows:** compute the statistic at 30, 60 and 120 s, and show it does not trend with window length.
  - **(c) Thresholds:** compute the pooled per-batch violation share and its 95% upper bound, and set p_max to at least 3 times that bound.
  - **(d) Bootstrap:** run a block bootstrap out to 600 s over δ ∈ {0, 10, 20, 30} ppm.
  - **(e) Power:** inject reorders and size τ and p_max so that a run with at least 1% reorders is flagged with probability ≥ 0.9.
  - **(f) Confirm:** all four runs pass.

  If a run fails (f), report it and stop; do not retune. Write the chosen τ and p_max to the JSON. `specs.B18A_FIFO_TAU_MS` and `specs.B18A_FIFO_PMAX` read them from it.
- [ ] **Step 4: Run the tests and see them pass.** Then run the full suite.
- [ ] **Step 5: Commit** with message `feat(validate): skew-fitted share-of-violations FIFO rule (run-length independent) and its offline sizing on the 120 s runs`.

### Task 5: PIT redesign and its synthetic null

> **Superseded in part (2026-12-25):** the PIT as built and registered is B1.8a addendum 2, item 3 (`docs/v2/preregistration.md` section 3.2; research round 10b). The p95 TOST is the sole pass/fail criterion, the gatekept dispersion test T is the registered secondary, AD and KS are report-only, and start-up timings get an additive or affine fit by leave-one-size-out error, not one factor. The AD-primary decision and the load-0.5-only fallback below are not registered.

**Files:**
- Modify: `modal_profiling/validate.py` (`pit_value`, `pooled_pit`, `paired_log_ratio`'s jitter, a new `anderson_darling_uniform`)
- Create: `analysis/pit_null.py`, `data/v2/pit_null.json`
- Test: `tests/test_validation_b18.py`, `tests/test_pit_null.py`

**Interfaces:**
- Produces:
  - `pit_value(entry, n_draws=200, warmup_s=60, calibration="crossfit", seed_base=None) -> dict`. It returns a randomised PIT u = (r + V)/(M + 1). The seeds come from the entry's PIT seed base (Task 3). Jitter is resampled with a moving-block bootstrap, with block length = the first lag where the residual ACF falls below 2/√n, capped at 50.
    - Cross-fit: calibrate on the other load of the same container, and score this one. If that load is missing, the entry is excluded with reason "incomplete_trace".
    - Legacy calls with `calibration="inrun"` or `"startup"` stay unchanged.
  - `anderson_darling_uniform(u) -> float`, computed with numpy.
  - `pooled_pit(pits, critical=None)`: AD is the primary statistic and KS the secondary one. The decision uses `critical` from `data/v2/pit_null.json` when it is given. The two u values of one container are never averaged. The fallback pooling uses load 0.5 only, as registered in Task 8.
  - `pit_null.study(n_studies: int, rho: float, scenario: str, seed: int) -> dict`. It returns the false-fail rate at the textbook KS and AD critical values, and the synthetic 95th percentile of AD.

- [ ] **Step 1: Write the failing tests.**
  - `test_randomised_pit_uniform_on_null`: on 2,000 simulator-generated runs, the PIT passes a 99% binomial-band check.
  - `test_ad_matches_reference_values`: AD on two fixed samples equals hand-computed values to 1e-9.
  - `test_crossfit_uses_other_load`.
  - `test_never_average_container_pits`.
  - `test_pit_null_deterministic`: a small study (n_studies = 20) gives an identical dict for the same seed.
- [ ] **Step 2: Run them and watch them fail.**
- [ ] **Step 3: Implement.**
  - **The null:** the study generates pseudo-measured container pairs from the lane's simulator, with a shared host effect at ρ ∈ {0, ρ̂, 0.8}, where ρ̂ is estimated from the existing paired runs and written to the JSON. It re-runs the calibration and 200 fresh-seed replications, then the registered statistic. Use n_studies = 1,000 per ρ.
  - **Power scenarios:** 500 studies each for a service table off by ±10%, a jitter SD ×0.75 and ×1.25, and a gap off by ±20%.
  - **Run time:** the study is CPU-heavy, estimated at about 10⁷ simulator runs. Use `multiprocessing` with seeded per-study `SeedSequence` spawn keys, so the result does not depend on worker count. Run it in the background and commit the JSON.
  - **If the textbook KS false-fail rate exceeds 7.5%,** the JSON records `use_synthetic_critical: true`.
- [ ] **Step 4: Run the tests and see them pass.** Then run the full suite.
- [ ] **Step 5: Commit** with message `feat(validate): randomised cross-fitted PIT with block-bootstrap jitter and AD primary; synthetic null and power study`.

### Task 6: End-to-end check and the top-up re-estimate

**Files:**
- Modify: `modal_profiling/validate.py` (new `end_to_end_check`, `topup_plan`), `modal_profiling/plan.py` (`b18a_topup_plan`)
- Test: `tests/test_validation_b18.py`, `tests/test_modal_profiling.py`

**Interfaces:**
- Produces:
  - `end_to_end_check(entry, profile_table: dict[int,float], blocking_ms: float, gap_model) -> dict`. It returns the paired log ratio with the graded rerank-std profile in place of in-run calibration (the definition in B1.8a). It is reported, and never decides.
  - `topup_plan(doc, power_json, budget_usd, spent_usd) -> dict`. It returns the extra k per GPU, or the label "underpowered" for a GPU needing k > 20 or more than 3 × planned k. The top-up is all or none against the cap, and the replacement and region rules carry through. The SD is re-estimated per GPU as the larger over its two loads.
  - `plan.b18a_topup_plan(topup: dict) -> Plan`.

- [ ] **Step 1: Write the failing tests.**
  - `test_topup_all_or_none`: if the total exceeds $40, no item is planned.
    (2026-12-25: the owner raised this cap to $60, `specs.B18A_BUDGET_USD`; see `docs/v2/preregistration.md` B1.8a addendum 2.)
  - `test_topup_drops_k_gt_20`.
  - `test_topup_min_two`.
  - `test_end_to_end_uses_profile_not_inrun`.
- [ ] **Step 2: Run them and watch them fail.**
- [ ] **Step 3: Implement.** The top-up's power uses `tost_power` at α = 0.0294 with the per-condition target 0.80^(1/10), exactly as Task 1 does.
- [ ] **Step 4: Run the tests and see them pass.** Then run the full suite.
- [ ] **Step 5: Commit** with message `feat(validate): end-to-end check and the one-stage top-up re-estimate (all-or-none under the cap)`.

### Task 7: Non-blocking overhead as one pooled estimate, an echo probe, and the reader fix

**Owner check (state it in the handoff).** Owner decision (1) asked for per-GPU overhead. The research found that the five per-GPU values (−11.7 to +16.1 ms unclipped) are within container noise, about 9 ms. This task therefore ships one pooled unclipped constant through the existing profile-level mechanism, and does not build per-GPU grading. The shipped value is exact for a constant overhead under nearest-rank p95. If the echo probe later separates the GPUs, per-GPU values become a follow-up task.

**Files:**
- Modify: `modal_profiling/build_profiles.py` (keep the unclipped difference and add the pooled value), `capacitybench/generate_v2.py` (`_measured_nonblocking_ms` uses the pooled unclipped mean, clipped at 0 only for the final pooled value), `capacitybench/prompts_v2.py`, `capacitybench/inspect_task_v2.py`, `modal_profiling/plan.py` and `profile_modal.py` (the `echo` probe kind, code only), `results/v2/tuning/tuning_log.md` (the sensitivity), `docs/v2/redesign-spec.md` (disclosure)
- Create: `analysis/overhead_sensitivity.py`, `data/v2/overhead_estimate.json`
- Test: `tests/test_generate_v2.py`, `tests/test_modal_profiling.py`, `tests/test_overhead_sensitivity.py`

**Interfaces:**
- Produces:
  - `build_profiles.nonblocking_estimate(gpus: dict) -> dict`, which returns:
    - `per_gpu_unclipped_ms`;
    - `pooled_ms`: the mean of the unclipped values;
    - `ci95_ms`: a bootstrap over the per-container O1 and O3 values already stored, with seed `derive_seed("overhead", 0)`;
    - `separable`: whether all per-GPU intervals are pairwise disjoint.
  - The profile-level `nonblocking_overhead_ms` in `data/v2/profiles_measured.json` becomes `pooled_ms`, clipped at 0. The default `data/v2/profiles.json` is untouched.
  - `prompts_v2` and `inspect_task_v2` raise `ValueError` when `task.profile` is missing from the profiles file they read, instead of returning 0.
  - `plan.probe_plan("echo")`: a no-op handler on each of the 5 GPUs, with ≥ 3 fresh containers and timestamps at client send, handler entry, handler exit and client receive. It is code and stubbed tests only, and never runs here. Its cost estimate is given by `plan.probe_cost_usd("echo")`.

- [ ] **Step 1: Write the failing tests.**
  - `test_pooled_overhead_unclipped_mean`: from the stored rerank-std values, the pooled value is the mean of +12.3, +16.1, +9.5, −11.7 and −5.6 ms, within 0.1 ms.
  - `test_not_separable_on_current_data`.
  - `test_prompt_refuses_unknown_profile_overhead`.
  - `test_echo_probe_cost_estimate`.
  - The default-profile prompts and inspect output stay byte for byte.
- [ ] **Step 2: Run them and watch them fail.**
- [ ] **Step 3: Implement.** Then run `analysis/overhead_sensitivity.py` on the dev8 draws (`results/v2/tuning/dev8/tasks.jsonl`). It re-solves the oracle at c ∈ {0, pooled, CI low, CI high, 16.1} and lists every task whose oracle GPU changes. It must stay within about 60 CPU-minutes, using the existing `--workers`. Write the result to `data/v2/overhead_estimate.json`.
- [ ] **Step 4: Reconcile and disclose.**
  - **Reconcile:** in `docs/v2/redesign-spec.md`, reconcile the 75–105 ms per-call overhead in `docs/thesis.md` lines 666–668 (CPU sleep containers, v1) with O1's roughly 124–146 ms and with the pooled non-blocking term. State what each quantity measures.
  - **Disclose** the clipping history and the sensitivity.
- [ ] **Step 5: Run the tests and see them pass.** Then run the full suite.
- [ ] **Step 6: Commit** with message `fix(v2): pooled unclipped non-blocking overhead, readers refuse unknown profiles, echo probe (code only), overhead sensitivity`.

### Task 8: Pre-registration addendum 2 and research round 10

**Files:**
- Modify: `docs/v2/preregistration.md` (a new "B1.8a addendum 2 (2026-12-25, before any data)" after the first addendum, plus a Deviations row), `docs/v2/redesign-spec.md` (a pointer), `docs/research/README.md` (the round 10 row)
- Create: `docs/research/2026-12-25-validation-run-prerequisites/` (README, the report, and the four notes), with no absolute paths

**What the addendum registers.** It reads every number from the committed JSON files, never from memory:
1. **The interim and top-up rule from Tasks 1, 2 and 6:**
   - the states, and α = 0.0294 at both looks;
   - the planned k and cost from `L10_potvinB`, and whether they fit the $40 cap;
     (2026-12-25: the owner raised this cap to $60, `specs.B18A_BUDGET_USD`; see `docs/v2/preregistration.md` B1.8a addendum 2.)
   - the simulated false-PASS, false-abort and joint-power rates from `two_stage_sim.json`, and any GPU where the false-PASS rate exceeds 0.05, with the registered response;
   - the exclusion causes and replace-once;
   - the analysis-error stop with owner decision (2);
   - the run order with owner decision (3).
2. **The FIFO rule from Task 4,** with τ, p_max, the skew bound and the review flags, read from `fifo_rule_sizing.json`.
3. **The PIT design from Task 5:**
   - the randomised PIT, cross-fit calibration, block-bootstrap jitter, AD as primary, and the pooling unit with its fallback;
   - the critical value and its source, read from `pit_null.json`;
   - the power-scenario results.
4. **The end-to-end check and the top-up definitions from Task 6.**
5. **The overhead from Task 7:** the shipped pooled value with its CI, and that per-GPU values are not separable on the current data. The echo probe's cost is stated as needing the owner's go-ahead.
6. **The run-machinery items from Task 3:** phase length, seeds, protocol stamping and timeouts.
7. **B18A_READY stays False.** The owner flips it after the final review, and spending still needs a separate go-ahead at the exact cost.

**Literature:** cite the sources the research round relied on (Xu et al. 2016; Potvin 2008 through Xu; Glimm, Yau & Woehling 2019; Fuglsang 2014; Paxson 1998; Moon, Skelly & Towsley 1999; RFC 5905; Rossi & Sekhposyan; Knüppel; Bröcker 2018; Talts et al. 2018; Ferson, Oberkampf & Ginzburg 2008; Clipper NSDI 2017; MLPerf Inference rules). Mark the items not verified against the primary source as such.

- [ ] **Step 1: Write the docs.** Re-read each file right before editing it, and edit surgically. Copy the research round (its report and notes folder, kept outside the repo) into `docs/research/`, stripping every absolute path and the scratchpad script paths.
- [ ] **Step 2: Verify.**
  - A `git grep` for absolute local paths (home directories, the system temp folder, the owner's user name) shows nothing new.
  - Every figure in the addendum matches its JSON; check with one-liners.
  - Run the full suite.
- [ ] **Step 3: Commit** with message `docs(v2): B1.8a addendum 2 (sized rules: Potvin-B interim/top-up, skew-fitted FIFO, synthetic-null PIT, pooled overhead) and research round 10`.
