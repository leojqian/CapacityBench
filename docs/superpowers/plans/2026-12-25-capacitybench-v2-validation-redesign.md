# Validation redesign, measured profiles and re-tune reading: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the simulator-validation step able to pass or fail on the model rather than on noise, register that design before any new Modal run, and take a first $0 reading of the task set on the measured profiles.

**Architecture:** Validation splits into three registered checks:
1. a **profile check**: the sweep's handler tables against in-run handler times;
2. a **mechanism check**: the queueing simulator against measured p95, conditional on the run's in-run handler times and gap, paired on the measured arrival trace;
3. an **end-to-end check**: the graded profile against measured p95, reported.

Equivalence is tested over k independent runs per GPU, so between-host variance enters the interval. Run length and k come from an offline power analysis on data we already have. Everything in this plan is CPU-only ($0). The validation runs it sizes need the owner's go-ahead and a stated cost.

**Tech Stack:** Python 3.11, numpy (pinned), pytest; the existing `modal_profiling` lane (no Modal calls here).

**Spec:**
- `docs/v2/preregistration.md` B1.8 (to be amended here) and `docs/v2/redesign-spec.md`.
- Literature: `reports/CapacityBench validation run length.md` and its notes in the dridteam research folder. Task 4 copies them into the repo.
- Evidence:
  - the Task 6 offline B1.8 report (TOST fails all 4 conditions; family PIT passes);
  - the Task 6 review's paired bootstrap (T4 [−1.8, +16.1]% and [−7.0, +1.8]%; L4 [+1.2, +19.2]% and [+8.0, +22.1]%);
  - the start-up vs in-run handler gap: L4 b=1 87.7 vs 73.8 ms, T4 141.7 vs 133.6 ms.

## Global Constraints

- AGENTS.md section 6, rules 1–14, hold. Rule 3: p95 is nearest-rank, via the project's helper. Rule 6: all randomness comes from `default_rng`/`SeedSequence`/`derive_seed`.
- **No Modal calls.** Tests stub Modal. Nothing in this plan spends money.
- **The repo is public:** no absolute local paths or personal data in committed files. Raw run logs stay gitignored.
- **Pre-registration discipline.** The amendment (Task 4) is dated and committed before any new validation run. It states that it was written after the 120 s runs failed and why. The original B1.8 failure stays reported, and nothing registered is silently rewritten.
- **Margin stays ±10% relative**, on the log scale: |log(sim/measured)| ≤ log(1.10) for the upper bound and log(1/0.90) for the lower. The equivalence test is TOST at α = 0.05 per side, that is, a 90% interval inside the margin.
- **Power target:** for an exact simulator (true ratio 1), the chance that every condition passes is at least 0.80 at the chosen k and run length, family-wise over the m conditions (GPUs × loads) that must all pass, so each condition is sized for power ≥ 0.80^(1/m) (Ruling P1, which superseded the earlier "0.80 per GPU"). The target covers the mechanism TOST only, not the PIT gate (B1.8a addendum, 2026-12-25).
- **Warm-up exclusion:** the first 60 s of every validation run are excluded from in-run calibration and from the measured p95 (literature: AIPerf excludes warm-up, and start-up clocks and JIT differ).
- Commits end with a blank line and `Claude-Session: https://claude.ai/code/session_015aWRaByQgLxcxCoHX1EFFc`.
- Work in worktree `cb-v2-integrate` (branch `v2-integrate`; v2-redesign with both lanes merged). Never push.

## Review Focus

1. **A run whose arrival trace and batch records disagree.** For example, a FIFO reconstruction that is infeasible beyond the 2 ms bracket. Expected: the run is flagged and excluded from the paired test, with a reason, never silently forced.
2. **k = 1 or k = 2 runs for a GPU.** Expected: the across-run interval is reported as "not testable" (too few runs), never as pass or fail.
3. **A run under 60 s after warm-up exclusion.** Expected: it is rejected with a clear error.
4. **A validation record written before this plan,** without `requests`. Expected: it is analysed via FIFO reconstruction and labelled so.
5. **The power analysis producing k > 20 or run length > 60 min.** Expected: it reports "infeasible at budget" and the cost, and does not silently cap.

---

### Task 1: Profile check and in-run calibration

**Files:**
- Modify: `modal_profiling/validate.py`, `modal_profiling/build_profiles.py` (only if the check finds a bias; see Step 3)
- Test: `tests/test_validation_b18.py`

**Interfaces:**
- Produces:
  - `validate.inrun_handler_table(entry, warmup_s=60) -> dict[int, float]`: the median handler ms per batch size from back-to-back batches after warm-up. It omits sizes with fewer than 5 batches.
  - `validate.profile_check(entry, profile_table: dict[int, float]) -> dict`: per batch size, the ratio of the profile (sweep) table, without blocking overhead, to the in-run handler median, plus the size-weighted mean log ratio.
  - `validate.mechanism_check(entry, ...)`: gains `calibration: Literal["inrun", "startup"] = "inrun"`. "inrun" simulates with `inrun_handler_table`, with the startup table as the fallback for omitted sizes. "startup" is today's behaviour, kept for the record.

- [ ] **Step 1: Write the failing tests.**
  - `test_inrun_table_excludes_warmup`: batches before 60 s do not enter the table.
  - `test_inrun_table_min_count`: a size with 4 batches is omitted.
  - `test_profile_check_ratio`: a synthetic profile at 1.1× in-run gives a log ratio of log(1.1).
  - `test_mechanism_inrun_default`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Then run `profile_check` offline on the 4 us-west validation conditions (T4 and L4, bge-reranker-v2-m3, using `data/v2/profiles_measured.json`'s rerank-std tables without overhead) and on the sweep containers. Report, per GPU, the in-run vs sweep-table ratio and the in-run vs start-up ratio.
  - If the sweep tables are within ±5% of in-run (size-weighted), change nothing in `build_profiles`.
  - Otherwise, add no correction. Report the bias as a finding for Task 4's amendment to disclose; the owner decides any correction later.
- [ ] **Step 4: Run** the full suite. Expected: PASS, apart from the 2 known ledger-dependent dry-run tests, which Task 2 fixes.
- [ ] **Step 5: Commit.** Message: `feat(profiling): in-run handler calibration (60 s warm-up excluded) and profile check against the sweep tables`.

### Task 2: Paired, multi-run equivalence test

**Files:**
- Modify: `modal_profiling/validate.py`, `modal_profiling/README.md`
- Test: `tests/test_validation_b18.py`, `tests/test_modal_profiling.py`

**Interfaces:**
- Produces:
  - `validate.paired_log_ratio(entry, n_sim=200) -> dict`: drives the simulator with the run's own measured arrival trace (the FIFO-reconstructed trace when `requests` is absent, labelled `"reconstructed"`). It uses in-run calibration and the in-run gap.
    - Reports `log_ratio = log(mean over n_sim sim p95 / measured p95)`, computed over the post-warm-up window, where the sim replications vary only the jitter draw (seeds `derive_seed("validate", "stability", i)`).
    - Reports its within-run standard error from a paired block bootstrap: 10 s blocks applied to the sim and measured latencies together, 2000 resamples, seed 0.
  - `validate.equivalence_over_runs(ratios: list[dict], alpha=0.05) -> dict`: the mean log ratio over k runs with a t interval on k − 1 degrees of freedom, using between-run variance.
    - TOST verdict against the margin.
    - `"not_testable"` when k < 3.
    - The between-run SD.
    - The Sargent-style operating-characteristic points: P(pass) at true ratios 0.85, 0.90, 0.95, 1.00, 1.05, 1.10 and 1.15, by normal approximation at the observed SE.
  - `validate.apply_b18` keeps R13 (`ok` is the registered verdict, `ok_point` is the old point check). From this task on, `ok` on a single run is `None` (not decided per run). The family verdict comes from `equivalence_over_runs`. `abort.check_validation` reads it through a new `validate.gpu_verdicts(doc) -> dict[str, bool | None]`, where `None` never aborts.
  - Fix the Task 6 review minors:
    - `b18_report` reads `e.get("ok_point", e["ok"])`;
    - rename the shadowed `k` in `validate.simulate`;
    - the dry-run tests (`test_run_plan_cli_dry_run_runs_nothing`, `test_resume_cli_dry_run_prints_remaining_estimate`, `test_probe_cli_dry_run_and_commands`) use a temporary ledger, via a `ledger_total` path read at call time and not bound as a default;
    - the README documents `--probe` and `--b18`.

- [ ] **Step 1: Write the failing tests.**
  - `test_paired_ratio_exact_sim_near_zero`: a run generated by the simulator itself gives |log_ratio| < 0.02.
  - `test_paired_se_smaller_than_unpaired` on that run.
  - `test_equivalence_not_testable_k2`.
  - `test_equivalence_pass_and_fail`: synthetic ratios with mean 0 and SD 0.03 at k = 6 pass; mean 0.15 fails.
  - `test_oc_monotone`.
  - `test_gpu_verdict_none_never_aborts`.
  - `test_dry_runs_use_temp_ledger`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the full suite. Expected: PASS, with no known failures left.
- [ ] **Step 5: Commit.** Message: `feat(profiling): paired trace-driven log-ratio test over k runs, OC curve, verdict per GPU; dry-run tests isolated from the live ledger`.

### Task 3: Offline power analysis and cost

**Files:**
- Create: `analysis/validation_power.py`, `data/v2/validation_power.json`
- Test: `tests/test_validation_power.py`

**Interfaces:**
- Consumes: Task 2's `paired_log_ratio` on the 4 existing us-west conditions, which gives the within-run SE at 120 s. It also reads the sweep containers in `data/measured/*.json`: per GPU, the spread across containers of the size-weighted handler level, the between-host SD on the log scale.
- Produces: `validation_power.plan(within_se_120s: dict, between_sd: dict, rates: dict, prices) -> dict`. For each GPU it searches run length L ∈ {5, 10, 15, 20, 30} min and k ∈ {3, …, 20}. It uses within-run SE scaled by sqrt(60/(60·L)), from the existing runs' 60 s scored window (120 s minus the 60 s warm-up) to L scored minutes after a separate 60 s warm-up, and total SE² = (within² + between²)/k.
  - Ruling (2026-12-25, final review M5): the code's sqrt(window_s/(60·L)) with window_s = 60 (`analysis/validation_power.within_se`) is correct, and this line originally read sqrt(120/(L·60 − 60)), which wrongly took the 120 s run, warm-up included, as the scored window and counted the warm-up inside L — why: B1.8a registers L as measured minutes after the warm-up, and the existing runs scored 60 s.
  - It finds the cheapest (L, k) giving power ≥ 0.80^(1/m) per condition (Ruling P1) at true ratio 1 with the ±10% log margin, using a t-based TOST power formula (Lakens 2017; noncentral t, or normal with a df correction).
  - Cost comes from `modal_profiling.plan` prices: GPU at the us-west multiplier, the CPU driver, and the cold start per run.
  - It writes, per GPU and in total, L, k, power, cost and an `infeasible` flag (Review Focus 5).
  - Between-host SD for a GPU with fewer than 3 sweep containers falls back to the largest SD across GPUs, labelled.

- [ ] **Step 1: Write the failing tests.**
  - `test_power_monotone_in_k`.
  - `test_power_exact_value`: at SE 0.033 and k → ∞, power ≈ 0.80 within 0.02, per the normal approximation.
  - `test_infeasible_flag`.
  - `test_cost_uses_plan_prices`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement,** then run it on the real data and commit the JSON.
- [ ] **Step 4: Run** the full suite. Expected: PASS.
- [ ] **Step 5: Commit.** Message: `feat(analysis): offline power analysis for validation run length and replications, with Modal cost`.

### Task 4: Pre-registration amendment and research round

**Files:**
- Modify: `docs/v2/preregistration.md` (new B1.8a after B1.8, plus a Deviations row), `docs/v2/redesign-spec.md` (one line pointing to B1.8a), `docs/research/README.md` (the new round row)
- Create: `docs/research/2026-12-25-validation-run-length/` (README, the report, notes and the two toy scripts, all with no absolute paths)

**What to write (B1.8a, dated 2026-12-25):**
1. **What happened.** The 120 s runs on T4 and L4, and both verdicts:
   - the old point rule aborted;
   - B1.8 failed on TOST in all 4 conditions;
   - the PIT family passed.
   - Why the TOST could not pass: zero power, since q95/q05 > 1.222 in every condition.
   - The paired-bootstrap reading.
   - The consequence, under B1.8 as registered: the gap model is not used for grading from those runs. That stays reported.
2. **The replacement design for future runs**, from Tasks 1–3:
   - the profile check, reported, with Task 1's finding;
   - the mechanism check: paired, in-run calibrated, TOST over k runs at ±10% log margin, α = 0.05 per side; "not testable" when k < 3;
   - the end-to-end check, reported;
   - the PIT family, kept with its dependence and power caveats;
   - the 60 s warm-up exclusion;
   - L and k per GPU from `data/v2/validation_power.json`, and the power target of 0.80;
   - the consequence of failure, unchanged: the gap model is not used for grading, and the failure is disclosed.
3. **The stopping rule for spend:** runs proceed only with the owner's go-ahead at the stated cost.
4. **The literature basis,** cited:
   - Sargent, Goldsman & Yaacoub 2015;
   - Kleijnen, Cheng & Bettonvil 2001;
   - Law 2019;
   - Lakens 2017;
   - FQUEST 2023;
   - MLPerf Inference rules;
   - Maricq et al. OSDI 2018.

- [ ] **Step 1: Write the docs.** Re-read each file right before editing, and edit surgically.
- [ ] **Step 2: Verify.** A `git grep` for absolute local paths (home directories, the system temp folder) shows nothing except grep patterns inside verification commands. The figures in B1.8a match `data/v2/validation_power.json` and the Task 6 offline report output (re-run `python -m modal_profiling.validate --b18 data/measured/bge-reranker-v2-m3.json`).
- [ ] **Step 3: Commit.** Message: `docs(v2): prereg B1.8a (validation redesign after the 120 s failure: paired, in-run, k-run TOST, power-sized) and research round 9`.

### Task 5: Dev reading on the measured profiles

**Files:**
- Modify: `results/v2/tuning/tuning_log.md`
- Create: `results/v2/tuning/dev8/…` (round output)
- Create (if needed): `results/v2/tuning/probes/measured_profiles_reading.py`

**Interfaces:**
- Consumes: `data/v2/profiles_measured.json` (5 profiles: rerank-std, rerank-deep, rerank-qwen3-std, rerank-qwen3-deep, embed-bge-m3). `data/v2/profiles.json` is not replaced (a profile swap is the owner's call). The reading points the generator at the measured file through an explicit, non-default argument or environment override, which Step 1 adds and tests.

- [ ] **Step 1: Add the override and a test.**
  - Add `generate_v2.load_v2_profiles(path=...)`, or the existing loader's path parameter, plus `tune_v2 --profiles PATH`.
  - The default stays `data/v2/profiles.json`.
  - The fingerprint includes the profiles file actually used.
  - Test: the default fingerprint is unchanged, and an override changes it.
- [ ] **Step 2: Run a development-seed reading.** Run `python -m capacitybench.tune_v2 --profiles data/v2/profiles_measured.json` with the current parameters, sub-second off, on development seeds only. Log to the tuning log:
  - the R5 lines;
  - the Γ family maximum;
  - effective GPUs;
  - the realism labels;
  - `reliability_audit` and `resolve_spread` on 6 tasks;
  - one paragraph comparing against dev7 on the synthetic profiles.

  This is a reading, not a re-tune: change no tuned parameter.
- [ ] **Step 3: Run** the full suite. Expected: PASS.
- [ ] **Step 4: Commit.** Message: `docs(v2): dev reading on measured profiles (round 8; no re-tune)`.
