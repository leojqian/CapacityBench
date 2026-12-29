# Graded profile rebuild (rerank-std): design, revision 3

**Status.** Revision 3, 2026-12-28, for a third independent review. Not executed.
- Revision 1 (`34e50f3`) and revision 2 (`aa9a244`) were both judged not ready. Their findings are answered under "Review findings and answers" below.
- Nothing here has been computed on rebuilt tables. No end-to-end ratio r of any candidate table has been computed on any container.
- Every number quoted below is an input-level statistic: gaps, handler times, start delays and counts on the stored files.

**Spec.**
- The research round [`docs/research/2026-12-28-graded-profile-rebuild/`](../../research/2026-12-28-graded-profile-rebuild/).
- The preregistration Deviations rows of 2026-12-28: the B1.8a outcome, the grader check, the correction to the re-arm reading, and re-arm probe designs 1–4. Design 4 is the one adopted (`data/measured/rearm_probe_design4.json`).

## Why

- **The mechanism passed.** B1.8a passed in all 10 GPU × load conditions with each host's own in-run table and gap.
- **The graded tables failed.** With the graded rerank-std tables in their place (sweep handler plus O3 gap), 6 of 10 conditions fell outside ±10% end to end. That row stays as the primary record.
- **The rebuild is calibration.** It is built on the same 31 containers, so only a fresh run confirms it.
- **What changed since revision 1.** Design 4 and the stored B1.8a inputs now pin down how Modal starts a batch.

## The accounting identity (registered)

A request's real latency is:

> pre-handler wait + h(b) + tail(b), with tail(b) ≈ o1 + 0.85 (b − 1) ms.

Here o1 is the host's sequential no-op round trip at W = 0. The tail slope is the per-container median: 0.77–0.96 ms per request across GPUs (review rev2, S2).

A container's occupancy from one batch's start to the next is:

> h(b_k) + g(b_{k+1}), with g(b) = g(1) + γ (b − 1),

where b_{k+1} is the size of the batch about to start.

The grader computes the same two quantities:
- **Occupancy:** d = `latency_ms`[b]·m + g_k, where m is the handler multiplier (1 without a handler model) and g_k the container's gap draw.
- **Latency:** wait + d + nb, with nb the profile's `nonblocking_overhead_ms`.

D2 maps one onto the other. The two cannot both be exact, and D2 says which one is kept exact.

## Decisions

### D1. The batching rule (grader change)

**Measured facts.**
- **Design 4, busy path.** It ran on CPU containers in us-west, through `.remote`, with 4 containers per level.
  - A batch already full when its container freed started g(b) after the previous handler end: 67, 74 and 100 ms at b = 1, 4 and 16.
  - A partial batch started at g(b) + W + R. Δ(W) − Δ(0) − W comes to 60.3, 61.8, 62.1 and 60.8 ms at W = 10, 20, 50 and 100. The B = 4, W = 20 control gives 60.8 ms at a second size.
  - **R = 61.3 ms**, the median of the four values. At W = 0 there is no extra wait.
- **B1.8a, idle path** (review rev2, B1).
  - A b = 1 batch at a container idle for at least 250 ms started 70–79 ms after arrival at W = 10, which is W + 60–69. This is the per-GPU median on the clock line.
  - The clock-free version agrees: idle requests exceed each host's o1 by W + 57–73 ms.
  - So R applies there too. B1.8a's mechanism pass did not test this path, because its p95 comes from busy periods.
- **B1.8a, busy path.** With a robust γ (D2), the partial-queued gap minus (g_gpu(b) + R + 10) has a per-GPU median residual within about ±11 ms.

**Grader change** (`capacitybench/sim.py`).
- With W > 0 and R set, every batch that opens below B closes at open + W + R. That covers an arrival at an idle container, BATCH_DONE and CONTAINER_READY.
- A batch that reaches B executes at once, as now.
- W = 0 executes at once, as now.

**Where R lives.**
- R lives in a new optional field, `TaskSpec.rearm_ms: float | None = None`. It is dropped from the JSON when None, as `nonblocking_overhead_ms` is, and announced under AGENTS.md §5.
- When None, the sim behaves exactly as now. Every v1 and existing v2 task, and every golden test and trace hash, is unchanged.
- The field is independent of `gap_model`, because R is a property of the batcher.
- The v2b generator sets `rearm_ms` = `V2_REARM_MS` = 61.3 on every v2b task, whatever the profile. It is a registered constant in `generate_v2.py`, with design 4's file as its provenance.

**Form.** W + R, not a per-W lookup: the four lookup values lie within 1 ms of it, and the form was chosen from the probe alone. The lookup values are kept in the provenance.

**Disclosed simplifications, with their measured sizes.**
- **R is a constant.** Across hosts it moves with the host's gap: one container in four in design 4 had R ≈ 50 ms. So the sim understates the host spread of the partial-batch delay. That is the direction of B1.8a's PIT finding.
- **A batch that fills during W + R executes at once in the sim.** In B1.8a, such batches started 40–54 ms after the filling arrival (per-GPU median). Tier (c)'s B = 4 condition reports this fill-start delay descriptively.

**Deviation record.**
- **What it changes:** the design-2 row registered "the grader's rule stands"; this replaces that rule.
- **Trigger:** the within-container contrasts in the B1.8a inputs, then design 4. No end-to-end ratio was involved.
- **Timing:** before any rebuilt table exists.
- **Expected impact:** every non-full batch at W > 0 waits about 61 ms more. Low-load latency rises most; at A100 and W = 20, the idle-path latency rises by about a third.
- **Precedent:** `sim.py` and `schema.py` are frozen-v1 files (AGENTS.md §6 rule 10). As with B1.4, B1.5 and `nonblocking_overhead_ms`, the change is optional and off by default. The v1 golden tests are unchanged, and it is disclosed in A9.
- It gets its own Deviations row when the code lands.

**`validate`.** Both `simulate` and `simulate_many` gain `rearm_ms` with the same idle-path rule, and B and W become explicit arguments, so `end_to_end_check` replays the grader. Three-way equivalence tests (`simulate_many` = `simulate` = `sim.py`, on one container) cover `rearm_ms` = None and 61.3, at W = 0, 10 and 20.

**The oracle bound.** An extra wait never lowers cost, so `lower_bound_cost` stays valid while h′ > 0 (D2 asserts this). `test_lower_bound_valid` and `test_pruned_equals_exhaustive` are rerun with `rearm_ms` set.

### D2. Gap model and the fold into each GPU's table

There is one `GapModel` per task (`schema.py:232`). The per-GPU location and the size term are therefore folded into each GPU's `latency_ms`. The fold keeps **occupancy** exact, since capacity is what the oracle's cost turns on.

**Estimators.** All are per GPU, from the stored B1.8a file, on the registered `_inrun` back-to-back rule after warm-up.

- **γ_gpu.**
  - Per container: the OLS slope through the per-size medians of the partial-queued gap, over sizes with at least 5 batches.
  - Per GPU: the median over containers. This is robust to the heavy tails that gave A100 an OLS slope of 3.2–3.9 against about 1.75 through the medians (review rev2, B3).
- **g_c(16), per container, from all its busy batches:** the median over its partial-queued batches of (gap − R − W + γ_gpu·(16 − b)).
  - Every container enters, so the T4 fast pool is no longer excluded (review rev2, S3).
- **g_gpu(16):** the median of g_c(16) over the GPU's containers.
  - g_gpu(1) = g_gpu(16) − 15 γ_gpu.
  - g_common = the median of g_gpu(1) over the 5 GPUs.
- **Table:**

  > `latency_ms`[b] = h′_gpu(b) = h_gpu(b) + (g_gpu(1) − g_common) + γ_gpu·(b − 1)

  with h from D3, then PAVA to keep it non-decreasing.
  - Build assertion: h′ > 0 at every key.
- **Size 32:** h′(32) = sweep h(32) × (rebuilt h(16) / sweep h(16)) + (g_gpu(1) − g_common) + 31 γ_gpu. It is labelled unvalidated: the validation ran B = 16, and γ is extrapolated from b ≤ 16.
- **`GapModel`:** family log-t, df 8, median g_common.
  - Scale: the SD of log g_c(1) over all 31 containers after removing each GPU's mean.
  - `lo_ms`: the 0.1% quantile of the fitted law.
  - `cap_ms`: 1.5 × median.
  - The scale heterogeneity found by the review is disclosed: L4 about 0.008, T4 about 0.06 and bimodal (a host-pool mixture).
- **`overhead_blocking_ms`** of each GPU option = g_gpu(1) (provenance only, not read by `sim.py`).
- **Profile `nonblocking_overhead_ms`** nb = the median over GPUs of (o1_gpu − g_gpu(1)), where o1_gpu is the median of the in-run hosts' o1.
  - Every tier uses this nb, not each host's own o1, so that tier (c) tests the graded artifact.
  - The per-GPU spread of (o1_gpu − g_gpu(1)) is reported.

**What the fold gets wrong, disclosed with measured sizes.**
- **Member latency is overstated by about (γ − 0.85)(b − 1).** Physically the gap precedes the next batch, while the sim charges it to the batch that just ran. That is about 10–17 ms at b = 16 and 20–35 ms at b = 32.
- **Occupancy differs from the physical value by γ(b_k − b_{k+1}) per batch.** Over a busy period this telescopes to at most γ(B − 1), about 26 ms at B = 16.

**Internal checks.** These are report-only stop rules. Both are input-level, with no r.

1. **Busy-path transport of R.** For each GPU, compare g_gpu(16) with the direct full-queued median, over containers with at least 3 full-queued batches.
   - This is the non-circular part. The residual check of revision 2 was near-circular, because γ is fitted on the same gaps.
2. **Idle-path transport of R.** For each GPU, take the median start delay of b = 1 batches at containers idle for at least 250 ms, minus (10 + R).
   - **Stop rule:** if either check exceeds 15 ms in absolute value on any GPU, stop before tier (a) and ask the owner.

**Handler model.** rerank-std gets none. The host-effect SDs from D3 are reported (0.6–2.7% across GPUs: T4 0.014, L4 0.027, A10 0.017, L40S 0.012, A100 0.006) and disclosed as host spread the grader does not draw.

### D3. Handler table h(b), per GPU

- **Source.** Every usable B1.8a phase (62 phases, 31 containers, both loads), on the registered `_inrun` back-to-back rule.
- **Keys.** Every b = 1..16 that at least 3 containers of the GPU reach, each with at least 5 batches. A key failing the rule is interpolated by `interp_latency`.
  - Keys outside 1, 2, 4, 8, 16, 32 and 64 are an announced data change, and the `schema.py:39` comment is updated.
- **Estimator.**
  - A multiplicative host-effect fit, log h_jb = a_b + u_j, by least squares over all (container, size) cells meeting the floor.
  - Normalisation: median u_j = 0, and h(b) = exp(a_b).
  - Then PAVA, weighted by containers per key.
  - Every b where h(b)/b rises is reported, not forced.
- **Load.** No load term; both loads are pooled per container.
  - Sensitivity arm: T4 and A10 h × 1.012, with oracle and pass flips reported.

### D4. Other profiles

- rerank-deep, qwen3 and embed keep their tables unchanged. Their `latency_ms` holds the sweep handler plus the O3 full-queued gap at b = 32, and they keep `gap_model` None.
- Their v2b tasks get `rearm_ms` = 61.3 like every v2b task, so the grader runs one batching rule on every profile.
- **Disclosure.** Their constant gap is the O3 value at b = 32, so small batches are overcharged by up to 31 γ against a size-dependent gap. This is recomputed from the final robust γ in the build's provenance: about 46–62 ms at γ = 1.5–2.0.
- **Cost if wrong:** biased oracles on those profiles, visible in their reliability audit.

### D5. Validation tiers

All tiers replay the grader: `simulate_many` with `rearm_ms` = 61.3 and the explicit B and W, the rebuilt h′ and gap model, the profile nb, and no per-batch jitter.

**Tier (a): apparent fit on the 62 phases.** Calibration, report-only.
- **Stop rule:** if any condition's mean log r lies outside [log 0.9, log 1.1], stop. It is in-sample, so this stop is weak by design.

**Tier (b): internal cross-validation.** Report-only. TOST at ±10% per condition; inconclusive results are reported as such.
- **Folds:**
  - **Leave-one-container-out:** the whole D2–D3 pipeline is refit without the held-out container, which it then predicts at both loads.
    - The key floor in a fold is min(3, k − 1) containers, so A100's folds use 2.
  - **Cross-load:** built from the load-0.5 phases, predicting load 0.8.
    - A key below the floor at 0.5 is interpolated.
    - h(32) takes the ratio at the largest shipped key.
    - γ and g_c are re-estimated from load-0.5 batches. A container with no load-0.5 size of at least 5 partial batches falls back to all phases, and that is recorded.
  - **Leave-one-session-out** (r1–r4): a GPU with containers in fewer than 2 sessions is "not testable" for this fold.
- **Owner go/no-go:** if any leave-one-container-out or cross-load point estimate lies outside ±5%, the owner decides before any fresh-run spend.

**Tier (c): confirmatory fresh run, the only decision.**
- **Schedule and seeds.** A later day, at least 2 sessions, us-west, load order counterbalanced per GPU. Seeds `derive_seed(f"validate:r3:{gpu}:{load}", "run", idx)`.
- **Conditions.** `max_batch_size` 16, `wait_ms` 20 (both on the grid).
  - This needs a new `@modal.batched(max_batch_size=16, wait_ms=20)` validation class and a driver parameterised by B and W, listed in D6.
  - **Report-only extra:** B = 4, W = 20 at load 0.8 on A100 and L40S, as a third phase in their containers. It needs its own class. It reports the fill-start delay (D1).
- **Load.** Arrival rate = load × 16 / (h′_gpu(16) + g_common) per GPU, from the rebuilt graded table, fixed before the run.
  - B1.8a's host-based capacity formula is not used, so the conditions do not depend on which host is drawn.
  - At W = 20, partial batches also wait 81 ms, so the effective utilisation is higher than nominal. The measured utilisation is reported.
- **Test.** TOST at ±10%, single-stage, α = 0.05 per side (90% interval). "Every condition passes" is an intersection–union test, so it needs no multiplicity adjustment. B1.8a's exclusion and replacement rules are inherited verbatim.
- **Outcomes per condition:**
  - **pass:** the interval lies inside the margin;
  - **fail:** the interval lies entirely outside;
  - **inconclusive:** otherwise.

  `equivalence_over_runs` gains this three-way outcome, with a test.
- **Size, power and cost.** Power is simulated at the end-to-end SDs back-calculated from the registered B1.8a intervals (row 845), not the mechanism intervals. The conditions are treated as independent, which is conservative at bias 0 because the two loads share a container. The SDs come from W = 10 and may be somewhat larger at W = 20.

| Option | k (T4, L4, A10 / L40S, A100) | P(all pass) at bias 0 / 0.02 / ±0.04–0.05 | Cost, +15% replacements |
|---|---|---|---|
| A (recommended) | 12 / 6 | 0.99 / 0.92 / 0.55 | about $67 |
| B | 10 / 4 | 0.96 / 0.79 / 0.31 | about $51 |
| C | 6 / 6 | 0.60 / 0.37 / 0.08 | about $47 |

  The B = 4 phase adds about $4 (k = 4) or $8 (k = 6). The owner chooses. Every option needs a go-ahead and a project cap above $150, and the power at the chosen k is reported before the run.

**Claim consequences (registered).**
- **All pass:** the graded rerank-std tables reproduce absolute p95 within ±10% in us-west at B = 16, W = 20, loads 0.5 and 0.8.
- **A condition fails:** absolute-p95 fidelity is not established on that GPU. Claims about that GPU are limited to the mechanism, with host-calibrated tables, and to relative comparisons between configs.
  - **The score claim:** scores on tasks whose oracle uses that GPU are reported with the measured bias, and the headline claim excludes them or is labelled as resting on an unvalidated table.
  - The table is kept and the bias disclosed. No second rebuild is made before `frozen-v2`.
- **Inconclusive:** reported as inconclusive, with no fidelity claim for that condition.

### D6. Freeze order

1. **Addendum 4** registers:
   - this design;
   - sha256 of `build_profiles.py` (with `--inrun`), `sim.py`, `schema.py`, `validate.py` and `generate_v2.py`, after the code lands and is reviewed, and before the build runs;
   - sha256 of the current `data/v2/profiles_measured.json`.
2. **The probe** is done (design 4, recorded).
3. **Run the build.** A follow-up row records the output sha256 and both D2 internal checks, with the stop rule applied.
4. **Tiers (a) and (b),** appended as they come out and never refit. Apply the tier (a) stop rule and the tier (b) go/no-go.
5. **Tier (c) code,** recorded by hash before the run: the W = 20 and B = 4 validation classes and the parameterised driver.
6. **The fresh run,** with the owner's go-ahead on k and cost.

### D7. Wiring into generation

- `build_profiles.py --inrun MEASURED_JSON` writes rerank-std's h′ tables, `gap_model`, `overhead_blocking_ms`, profile nb and provenance into `data/v2/profiles_measured.json`. The other profiles are untouched.
- **Rate scaling.** `generate_v2.unit_rps` and `batch1_rps` take one container's rate from `latency_ms`. For a profile with a gap model they now use `latency_ms[b]` + `gap_model.median_ms`, so the drawn rates do not shift because the gap moved out of the table. Profiles without one are unchanged.
- **R.** `generate_v2` sets `rearm_ms` (D1) on every v2b task.
- **Generator input.** The generator reads `data/v2/profiles.json`, which has no rerank-std entry. The v2b set is generated with the explicit profiles path (`load_v2_profiles(path)`, `profile_models(profile, path)`).
- That generation belongs to the `frozen-v2` step, which is not approved and is out of scope here.
- **Hashes.** `rearm_ms` sits in the task JSON, so the task file's sha256 covers it. `gap_sha256` covers only the gap draws.

## Checks that prove it done

- **Build.**
  - `build_profiles --inrun` is deterministic: two runs give byte-identical output.
  - A unit test on a synthetic file reproduces hand-computed:
    - the host-effect fit, PAVA and keys;
    - the robust γ and g_c(16) from partial gaps;
    - g_common, the scale, `lo_ms` and nb;
    - h′ and h′(32).
  - It also asserts h′ > 0.
- **Sim.**
  - With `rearm_ms` None, every existing golden test and trace hash is unchanged.
  - With `rearm_ms` = R and W > 0:
    - an idle arrival closes at arrival + W + R;
    - a partial queue at BATCH_DONE and CONTAINER_READY closes at t + W + R;
    - a full queue, or W = 0, executes at once.
  - A lone b = 1 request at W = 0 on an idle container simulates to h′(1) + g + nb.
- **Equivalence.** `simulate_many` = `simulate` = `sim.py` on one container, with and without `rearm_ms`.
- **Oracle.** `test_lower_bound_valid` and `test_pruned_equals_exhaustive` pass with `rearm_ms` set.
- **Outcome code.** The three-way TOST outcome has a test.
- **Regression.**
  - `python -m capacitybench.generate --check data/tasks.jsonl` is unchanged (v1).
  - The full suite passes.
  - `grep -rn "/Users/\|/private/tmp"` over the changed files prints nothing.

## Review findings and answers

### Revision 1 review

| # | Finding | Answer |
|---|---|---|
| 1 | The in-run gap holds the wait. | One definition of g; R measured; R on both paths (D1). |
| 2 | Options (a), (b) and (c) don't fit. | Design 4; W + R (D1). |
| 3 | Fresh run underpowered; empty consequence. | Power table, owner's k, three-way outcome, registered claims (D5). |
| 4 | Per-GPU gap not representable. | Fold into h′ (D2). |
| 5 | Gap size term. | γ folded into h′ (D2). |
| 6 | lo_ms atom; pooled scale. | lo_ms at the 0.1% quantile; heterogeneity disclosed (D2). |
| 7 | Changing sim.py is a deviation. | Deviation record (D1). |
| 8 | Off-grid validation. | W = 20, plus B = 4 report-only (D5). |
| 9 | Keys data-chosen. | Every b meeting the rule; host-effect fit (D3). |
| 10 | D4 compares different quantities. | Rewritten (D4). |
| 11 | Freeze order; stop rule. | D6; stop rules (D2, D5). |
| 12 | Folds under-specified. | Specified in D5(b). |
| 13 | Nits. | `_inrun` named; schema comment; α; pre-rebuild sha; wiring (D7). |

### Revision 2 review

| # | Finding | Answer |
|---|---|---|
| B1 | The idle path has R too. | R wherever a non-full batch opens at W > 0; idle-path stop check (D1, D2). |
| B2 | Latency accounting unspecified. | Accounting identity; `latency_ms` = h′; `overhead_blocking_ms`; profile nb; nb used in all tiers; lone-call test. |
| B3 | γ not robust (A100). | OLS through per-size medians; h′ > 0 assertion (D2). |
| B4 | `GapModel.rearm_ms` can't reach other profiles. | `TaskSpec.rearm_ms`, independent of the gap model (D1, D4). |
| S1 | Tiers replay the wrong rule. | `simulate_many` gains it; B and W explicit; three-way equivalence (D1). |
| S2 | Fold misattributes the size term. | Occupancy kept exact; latency overstatement disclosed with sizes (D2). |
| S3 | T4 g(16) from slow hosts only. | g_c(16) from all busy batches of every container (D2). |
| S4 | A100 leave-one-container-out undefined. | Fold floor min(3, k − 1) (D5). |
| S5 | Load rule, bias power, outcome code missing. | Pinned rate formula; bias ±0.04–0.05 column; three-way code; inherited rules (D5). |
| S6 | R varies with the host. | Disclosed with numbers (D1). |
| S7 | Fill-start delay. | Disclosed; B = 4 reports it (D1, D5). |
| S8 | Handler model unspecified. | None; host SDs disclosed (D2). |
| N1–N6 | Nits. | frozen-v1 precedent (D1); B = 4 support for R and the near-circular check (D1, D2); tier (b) go/no-go (D5); score claim (D5); disclosure range from the final γ (D4); `rearm_ms` in the task JSON (D7). |

## Open for the reviewer

1. D2: is keeping occupancy exact, rather than member latency, the right choice for the fold?
2. D2: is g_c(16) derived from partial batches with the CPU-probe R acceptable, given the non-circular check against direct full-queued gaps?
3. D5: the arrival rate is now set from the graded table (load × 16 / (h′(16) + g_common)), not from B1.8a's host-based formula. Is that right for a test of the graded artifact?
