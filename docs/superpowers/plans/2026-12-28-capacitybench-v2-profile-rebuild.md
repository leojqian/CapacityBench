# Graded profile rebuild (rerank-std): design, revision 2

**Status.** Revision 2, 2026-12-28, for a second independent review. It is not executed. Revision 1, the reviewed draft, was judged not ready (commit `34e50f3`; its findings are answered point by point under "Review findings and answers" below). Nothing here has been computed on rebuilt tables. No end-to-end ratio r of any candidate table has been computed on any container.

**Spec.**
- The research round [`docs/research/2026-12-28-graded-profile-rebuild/`](../../research/2026-12-28-graded-profile-rebuild/).
- The preregistration Deviations rows of 2026-12-28:
  - the B1.8a outcome and the report-only results;
  - the grader check;
  - the correction to the re-arm reading;
  - re-arm probe designs 1–4. Design 4 (`data/measured/rearm_probe_design4.json`) is the one adopted.

## Why

- **The mechanism passed.** B1.8a passed in all 10 GPU × load conditions with each host's own in-run table and gap.
- **The graded tables failed.** With the graded rerank-std tables in their place (the sweep handler plus the O3 blocking gap), 6 of 10 conditions fell outside ±10% end to end. That row stays as the primary record.
- **The rebuild is calibration.** It is built on the same 31 containers, so only a fresh run confirms it.
- **The batching rule is now measured.**
  - Design 4 settles how Modal starts a batch that queued while its container was busy.
  - In-run, under 1% of the B1.8a batches were full when their container freed.
  - So the gap measured in-run is mostly a partial-batch gap. It already includes a wait, and it is not the blocking gap.

## Decisions

### D1. One definition of the gap, and the batching rule (grader change)

**Definition.** The blocking gap g(b) is the in-container time from one batch's handler end to the start of the next batch, when that next batch has b requests and was full (b = max_batch_size) or the wait was 0 when the container freed. The O3 gap (full-to-full at b = 32) is the same kind of quantity.

**Measured facts.** Design 4: CPU containers, us-west, `.remote`, 4 containers per level.
- **The gap rises with the size of the batch about to start.** It is 67, 74 and 100 ms at b = 1, 4 and 16, about 2.1 ms per request.
  - In-run, among partial-queued batches, the slope is 1.65–2.77 ms per request per GPU (review finding 5).
- **A partial batch waits W + R past its own size's gap.**
  - Δ(W) is partial (8 queued) minus full (16 queued), and Δ(0) = g(8) − g(16) = −15.6 ms.
  - Δ(W) − Δ(0) − W comes to 60.3, 61.8, 62.1 and 60.8 ms at W = 10, 20, 50 and 100.
  - So R = 61.3 ms, the median of the four; each lies within 1 ms of it. At W = 0 there is no extra wait.
- **Transport.** The probe's Δ(10) = 54.7 ms lies in the in-run per-container range of 42–71 ms. Its full gap at b = 16 is 99.9 ms, against 88–104 ms in-run.

**Grader change** (`capacitybench/sim.py`).
- At BATCH_DONE (and at CONTAINER_READY), a queue shorter than B with W > 0 closes at t + W + R, not t + W.
- A queue of at least B, or W = 0, executes at once, as now.
- The idle-container path (a request arriving at an idle container opens a batch that closes at arrival + W) is unchanged. It is what B1.8a validated, and design 4 did not measure it.
- R lives in a new optional field, `GapModel.rearm_ms: float = 0.0`. This is announced under AGENTS.md §5. The default 0 leaves every existing task and the v1 set unchanged.
- The rebuild sets `rearm_ms` = 61.3 on every v2 profile that has a gap model. R is a property of Modal's batcher, not of the model: it was measured on CPU containers and transports to GPU containers by the Δ(10) check.

**The form W + R, not a per-W lookup.** Both rest on the registered lookup. W + R needs no table and covers every W, and the four lookup values sit within 1 ms of it. This was chosen from the probe alone, with no r involved. The lookup values are kept in the provenance.

**Deviation record.** The design-2 row registered "the grader's rule stands". This changes it.
- **Trigger:** the within-container contrast in the B1.8a inputs (finding 1), then design 4. Neither involves an end-to-end ratio.
- **Timing:** decided before any rebuilt table exists.
- **Expected impact:** partial batches get about 61 ms more wait, full batches unchanged. The effect is largest at small W and low-to-moderate load, where partial batches are common. Every oracle is recomputed when the v2b set is generated.
- The change gets its own Deviations row with this content, written when the code lands.

**The oracle bound.** An extra wait only lengthens latency and never lowers cost, so `lower_bound_cost` stays valid. `test_lower_bound_valid` and `test_pruned_equals_exhaustive` are rerun with `rearm_ms` > 0.

**`validate.simulate`** gains the same rule (`rearm_ms`), so the tiers replay the grader exactly. The existing grader-equivalence test is extended to `rearm_ms` > 0.

### D2. Gap model and per-GPU gap (no schema change beyond `rearm_ms`)

The task has one `GapModel` (`schema.py:232`), drawn per container whatever the GPU, and the per-batch time is `h(b)·mult + g`. Per-GPU location and the size term are therefore folded into each GPU's table:

h′_gpu(b) = h_gpu(b) + (g_gpu(1) − g_common) + γ_gpu · (b − 1)

**Estimators.** All are per GPU, from the stored B1.8a file, on the registered `_inrun` busy-pair rule (back-to-back batches, post-warm-up).
- **γ_gpu:** in each container, the OLS slope of the partial-queued gap on b, over the sizes with at least 5 batches. γ_gpu is the median over containers.
  - The constant R + 10 cancels within container, so the slope is the pure size term.
- **g_gpu(16):** the median over containers of the per-container median full-queued gap.
  - A full-queued batch has b = 16, and its last member arrived before the previous end (finding 1's class A, n = 13–88 per GPU). A container counts only with at least 3 such batches.
- **g_gpu(1)** = g_gpu(16) − 15 γ_gpu.
- **g_common:** the median of g_gpu(1) over the 5 GPUs. It is the `GapModel` median.

**Scale.**
- Per container, the log of its g(1): its full-queued median minus 15 γ_gpu. Remove its GPU's mean, then take the SD over all containers.
- The heterogeneity is disclosed as found by the review: L4 about 0.008, T4 about 0.06, with T4 bimodal (5 containers near 132–134 ms and 8 near 143–160 ms on the partial gap). A T4 host-pool mixture is the likely reading. It is reported, not modelled.
- df stays 8.

**Floors and caps.**
- `lo_ms` is the 0.1% quantile of the fitted log-t, not the minimum over containers. This answers finding 6: the atom drops from 30–43% to 0.1%.
- `cap_ms` stays 1.5× the median.

**Sizes above 16.**
- h′(32) = sweep h(32) × (rebuilt h(16) / sweep h(16)) + (g_gpu(1) − g_common) + 31 γ_gpu.
- It is labelled unvalidated: the validation ran B = 16, and the size term is extrapolated from b ≤ 16. O3's full-to-full gap at b = 32 (126–141 ms) is reported against g_gpu(32) as a check, not used.

**Internal check, report-only, no r.**
- The model predicts each in-run partial-queued gap as g_gpu(b) + R + 10.
- Report, per GPU, the median residual over containers and sizes.
- **Stop rule:** if any GPU's median residual exceeds 15 ms in absolute value, stop before tier (a) and ask the owner.

### D3. Handler table h(b), per GPU

- **Source:** every usable B1.8a phase (62 phases, 31 containers, both loads), on the registered `_inrun` back-to-back rule. That rule is named here; the review measured its difference from "all post-warm-up batches" at 0.3% or less.
- **Keys:** every b = 1..16 that at least 3 containers of the GPU reach, each with at least 5 batches. This is a rule, not a choice, so revision 1's hand-picked keys 3, 6 and 12 are gone. A key that fails the rule is interpolated by `interp_latency`.
  - Keys other than 1, 2, 4, 8, 16, 32 and 64 are an announced data change (AGENTS.md §5). The `schema.py:39` comment is updated.
- **Estimator:** a multiplicative host-effect fit per GPU, log h_jb = a_b + u_j by least squares over all (container, size) cells that meet the 5-batch floor, with the median of u_j fixed at 0 (h(b) = exp(a_b)).
  - A key's value then does not depend on which hosts reached it (finding 9).
  - Then PAVA, non-decreasing in b, weighted by the number of containers per key.
  - Every b where h(b)/b rises is reported, not forced.
- **Load:** no load term; both loads are pooled per container.
  - Sensitivity arm: T4 and A10 h × 1.012, with oracle and pass flips reported.

### D4. Other profiles

- rerank-deep, qwen3 and embed keep their sweep handler tables and their O3 gap. That gap is a full-queued gap at b = 32, so it has the same definition as D1.
- They get `rearm_ms` = 61.3, which is platform-level.
- They get no size term. γ is not transported to them, because it is plausibly payload-dependent.
- **Disclosure, rewritten** (finding 10): their constant g equals the O3 full gap at b = 32. If their γ resembles rerank-std's, small batches are overcharged by up to about 31 γ, about 50–85 ms at b = 1. The disclosure uses the measured γ range.
- **Cost if wrong:** biased oracles on those profiles, visible in their reliability audit.

### D5. Validation tiers

All tiers replay the grader's rule: `validate.simulate` with re-arm and `rearm_ms`, the rebuilt h′ and gap model, and no per-batch jitter.

**Tier (a): apparent fit on the 62 phases.** Labelled calibration; report-only.
- **Stop rule:** if any condition's mean log r lies outside [log 0.9, log 1.1], stop. Report to the owner; no fresh run is bought on that design.

**Tier (b): internal cross-validation.** Report-only; TOST at ±10% per condition, with inconclusive results reported as such.
- **Leave-one-container-out:** the whole D1–D3 pipeline is refit without the held-out container, then predicts its r at both loads.
- **Cross-load:** built from the load-0.5 phases, predicting load 0.8.
  - A key below the 3-container floor at load 0.5 is interpolated by `interp_latency`.
  - h(32) takes the ratio at the largest shipped key.
  - γ and g are re-estimated from the load-0.5 phases alone, falling back to all phases for a GPU with fewer than 3 full-queued containers at load 0.5. Each fallback is recorded.
- **Leave-one-session-out** (r1–r4): a GPU with containers in fewer than 2 sessions is marked "not testable" for this fold.

**Tier (c): confirmatory fresh run.** This is the only decision.
- **When and where:** a later day, at least 2 sessions, us-west, load order counterbalanced per GPU. New seeds: `derive_seed(f"validate:r3:{gpu}:{load}", "run", idx)`.
- **Grid settings** (finding 8): `max_batch_size` 16 and `wait_ms` 20, both on the grid. W = 20 exercises the re-arm path, since most batches at these loads are partial.
- **Small-batch condition,** report-only: B = 4, W = 20 at load 0.8 on A100 and L40S, as a third phase in their containers. This is where the full-queued gap matters most.
- **Test:** TOST at ±10%, single-stage, α = 0.05 per side (90% interval). The family claim "every condition passes" is an intersection–union test and needs no multiplicity adjustment. The 0.0294 of revision 1 was the Potvin two-stage value and does not apply to a single stage.
- **Size, power and cost.** Power was simulated at the between-container SDs back-calculated from the registered B1.8a intervals, treating the conditions as independent:

| Option | k (T4, L4, A10 / L40S, A100) | P(all pass), bias 0 | P(all pass), bias 0.02 | Cost, +15% replacements |
|---|---|---|---|---|
| A (recommended) | 12 / 6 | 0.99 | 0.92 | about $67 |
| B | 10 / 4 | 0.96 | 0.78 | about $51 |
| C | 6 / 6 | 0.60 | 0.37 | about $47 |

  The costs cover the two primary phases. The report-only B = 4 phase adds about a third to the A100 and L40S container time: about $4 at k = 4 and $8 at k = 6. The owner chooses. Each option needs a go-ahead and a cap above $150. The power at the chosen k is reported before the run.

**Outcomes per condition:**
- **pass:** the 90% interval lies inside the margin;
- **fail:** it lies entirely outside;
- **inconclusive:** otherwise.

**Claim consequences, registered:**
- **All pass:** the graded rerank-std tables reproduce absolute p95 within ±10% in us-west at B = 16, W = 20, loads 0.5 and 0.8.
- **A condition fails:** absolute-p95 fidelity is not established on that GPU. Claims there are limited to the mechanism, with host-calibrated tables, and to relative comparisons between configs. The table is kept and its measured bias disclosed. No second rebuild is made before `frozen-v2`.
- **Inconclusive:** reported as inconclusive. No fidelity claim is made for that condition.

### D6. Freeze order

1. Addendum 4 registers:
   - this design;
   - the sha256 of the build code (`build_profiles.py --inrun`), of `sim.py` and of `validate.py`;
   - the sha256 of the current `data/v2/profiles_measured.json`, so the failed primary row stays reproducible from a named artifact.
2. The probe is done (design 4, recorded).
3. Run the build. A follow-up row records the output sha256 and the D2 internal check.
4. Compute tiers (a) and (b) and append them as they come out, never re-fit. Apply the tier (a) stop rule.
5. Run the fresh run, with the owner's go-ahead on k and cost.

### D7. Wiring into generation

- `build_profiles.py --inrun MEASURED_JSON` writes rerank-std's rebuilt h′ tables, `gap_model` (with `rearm_ms`) and provenance into `data/v2/profiles_measured.json`. It also sets `rearm_ms` on the other profiles there.
- The generator reads `data/v2/profiles.json`, which has no rerank-std entry. So the v2b set is generated with the explicit profiles path, via `load_v2_profiles(path)` and `profile_models(profile, path)`.
- That generation belongs to the `frozen-v2` step, which is not approved and is out of scope here. This design only makes the file correct.

## Checks that prove it done

- `build_profiles --inrun` is deterministic: two runs give byte-identical output.
- A unit test on a synthetic measurement file reproduces:
  - hand-computed host-effect estimates, PAVA, γ, g(16), g_common and the scale;
  - `lo_ms` as the 0.1% quantile;
  - the h′ fold and h′(32).
- sim tests:
  - with `rearm_ms` = 0, every existing golden test and trace hash is unchanged;
  - with `rearm_ms` > 0, a partial queue at BATCH_DONE closes at t + W + R, and a full one or W = 0 executes at once;
  - `validate.simulate(rearm=True, rearm_ms=R)` matches the grader on one container.
- `test_lower_bound_valid` and `test_pruned_equals_exhaustive` pass with `rearm_ms` > 0.
- `python -m capacitybench.generate --check data/tasks.jsonl` is unchanged (v1).
- The full suite passes.
- `grep -rn "/Users/\|/private/tmp"` over the changed files prints nothing.

## Review findings and answers

| # | Finding (revision 1 review) | Answer |
|---|---|---|
| 1 | The in-run gap includes the wait, so W = 10 adds about 50 ms. | D1: one definition, g = the full-queued gap. The re-arm extra is measured (design 4). |
| 2 | Options (a), (b) and (c) don't fit, and the probe couldn't choose between them. | D1: design 4, with 5 levels, 4 containers each and a full control within each container. The form W + R comes from it, within 1 ms. |
| 3 | D5(c) is underpowered, and its consequence is empty. | D5: power table, the owner's choice of k, pass/fail/inconclusive, and registered claim consequences. |
| 4 | The per-GPU gap can't be represented. | D2: folded into h′; one GapModel; only `rearm_ms` is added. |
| 5 | The gap has a size term. | D2: γ_gpu, folded into h′. |
| 6 | The lo_ms atom; the scale pooling. | D2: lo_ms at the 0.1% quantile; heterogeneity disclosed; T4 mixture reported. |
| 7 | The sim.py change is a deviation. | D1: deviation record with trigger, timing and expected impact; its own row. |
| 8 | The validation is off-grid. | D5(c): W = 20, B = 16, plus a report-only B = 4 condition. |
| 9 | The keys were data-chosen. | D3: every b meeting the rule; host-effect fit. |
| 10 | D4 compares different quantities. | D4: rewritten under the single definition. |
| 11 | The freeze order; no stop rule. | D6 order; tier (a) stop rule; D2 internal-check stop rule. |
| 12 | The folds are under-specified. | D5(b): the missing-key, h(32), γ fallback and LOSO testability rules. |
| 13 | Nits. | D3 names the `_inrun` rule; the `schema.py:39` comment; α justified (D5); the pre-rebuild sha (D6); wiring (D7). |

## Open for the reviewer

1. D1: is W + R with R = 61.3 ms from CPU containers acceptable for GPU containers, given the one-point transport check at W = 10 and the D2 internal check?
2. D1: should the idle-container path also get R? Design 4 did not measure it, and B1.8a validated it without R.
3. D2: is folding γ and the per-GPU offset into h′ sound, given that the grader charges the gap after a batch while Modal incurs it before the next one?
4. D5(c): is W = 20 at loads 0.5 and 0.8 a good primary condition, and is the B = 4 condition worth its cost as report-only?
