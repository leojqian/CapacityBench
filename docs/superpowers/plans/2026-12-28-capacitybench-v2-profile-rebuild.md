# Graded profile rebuild (rerank-std): design

**Status.** Reviewed 2026-12-28: not ready, not executed. The review (full-batch vs partial-batch gaps in the stored runs) contradicts D2's reading, and D5(c) is underpowered at k 4-6 (T4, L4 and A10 need about 10-12). A revised design follows the revised batching probe; see the preregistration Deviations row of this date. The draft below is kept as reviewed.

Previously: draft for independent review, 2026-12-28. Nothing here has been computed on the rebuilt tables. The dated addendum (preregistration B1.8a addendum 4) is written from this design after review, and it freezes the build script by hash *before* any end-to-end ratio of the rebuilt tables is computed on any container.

**Spec.** The research round [`docs/research/2026-12-28-graded-profile-rebuild/`](../../research/2026-12-28-graded-profile-rebuild/) (report and notes), and the preregistration Deviations rows of 2026-12-28 (B1.8a outcome, report-only results, grader check, re-arm probe designs 1 and 2).

## Why

- **The mechanism passed.** B1.8a passed in all 10 GPU × load conditions with each host's own in-run table and gap.
- **The graded tables failed.** With the graded rerank-std tables (sweep handler plus O3 blocking gap) in their place, 6 of 10 conditions fell outside ±10% end to end.
- **The failure stays on record.** That row stays as the primary record. The rebuild is calibration on the same 31 containers, and only a fresh run confirms it.

The re-arm probe (`data/measured/rearm_probe.json`) showed that Modal re-arms `wait_ms` for a batch that queued while the container was busy, as the grader (`capacitybench/sim.py`) does. The size of the extra is the open question below (D2).

## Decisions

### D1. Handler table h(b), per GPU

- **Source:** every usable B1.8a phase, 62 phases from 31 containers at both loads, read on its clock line (the clock-line rule as registered, with exclusions as registered).
- **Per container:** for each batch size b, the median in-container duration (`end − start`) of the batches after the 60 s warm-up. A size needs at least 5 batches.
- **Pooling:** per GPU, the median over containers of those per-container medians. Both loads are pooled per container: the per-container median takes the batches of both phases.
- **Keys:**
  - 1, 2, 3, 4, 6, 8, 12 and 16. A key is shipped only if at least 3 containers of that GPU have it; otherwise it is dropped and interpolated.
  - 3, 6 and 12 are new keys. That is an announced data change (AGENTS.md section 5); `interp_latency` already takes any keys.
- **Shape:** non-decreasing in b by PAVA, weighted by the number of containers. Report every b where per-request time h(b)/b rises with b (Nexus's assumption), but don't force it.
- **Sizes above 16:** h(32) = sweep h(32) × (rebuilt h(16) / sweep h(16)). It is labelled unvalidated in the provenance, because the validation ran `max_batch_size` 16.
- **Ruling:** the report suggests the per-container affine start-up fit (`validate.startup_fit`) for sizes 17–32. One ratio at b = 16 is simpler, and it is honest about having no data above 16. The cost if wrong: an error at b = 32 that no check covers either way.

### D2. Blocking gap and re-arm

The grader takes a batch's time as h(b) + g, where g is the per-container gap from the registered B1.4 log-t gap model. On top of that, a re-armed batch waits W more.

- **Probe facts.**
  - The gap before a queued batch (median, in-container) was 158.4 ms at W = 10 and 226.8 ms at W = 100. Both were measured on one container per level.
  - Full-batch gaps on us-west were 113–143 ms in the earlier gap probe.
- **Reading.**
  - The extra is 68.3 ms plus whatever is added at W = 10, so 68–78 ms at W = 100, not 100.
  - One model fits both points: the timer starts about c ≈ 127 ms after the batch ends, so start = end + max(g, c + W).
  - Under that model, W = 10 adds nothing beyond g. That would explain why the registered (no re-arm) rule fit B1.8a slightly better: it was nearer 0 in 8 of 10 conditions, and the grader rule ran +0.023 to +0.041.
  - Two points cannot tell this model from start = end + g + max(0, W − c′) with c′ ≈ 32 ms.
- **Grid.** The grid's W values are 0, 20, 50 and 100. The grader adds the full W.
- **Options:**
  - **(a)** Keep the grader's rule (re-arm adds the full W). Fit g to the B1.8a in-run gaps as measured. Disclose that the grader overstates the re-armed wait at W = 100 by about 22–32 ms.
  - **(b)** Change `sim.py` so a re-armed batch starts at end + max(g, c + W). Estimate c from a probe extension at W = 20 and W = 50 (about $0.055, same design 2), and fit g as in (a). The B1.8a check under (b) at W = 10 is then the registered rule wherever c + 10 < g, which is everywhere measured.
  - **(c)** Change `sim.py` to end + g + max(0, W − c′), with the same extension probe.
- **Recommendation: (b), conditional on the extension probe.**
  - Its rule: fit both forms to the four W levels by least squares on the per-level medians. Pick (b) unless (c)'s residual is lower by more than 5 ms RMS; if neither fits within 10 ms RMS, fall back to (a).
  - (b) and (c) change grader semantics before `frozen-v2`. Every oracle is recomputed anyway when the v2b set is generated from the rebuilt tables.
- **Gap fit (all options):**
  - Per container, the median in-run gap over its two phases.
  - Per GPU, the log-t location is the median over containers. The scale is the log SD over containers, pooled across GPUs, because the A100 has k = 3. df stays 8. `lo_ms` is the minimum over containers. `cap_ms` stays 1.5× the median.
  - This replaces the O3 gap for rerank-std.

### D3. Load

No load term. Both loads are pooled in D1. Sensitivity arm: T4 and A10 h(b) × 1.012, reporting oracle and pass flips. The fresh run counterbalances phase order: load 0.8 first in half the containers of each GPU.

### D4. Other profiles

rerank-deep, qwen3 and embed were not validated end to end. Their tables keep the sweep handler.

- **Ruling:** their O3 gap is not replaced by the rerank-std in-run gap. The gap offset is plausibly payload-dependent, and transporting it would be an unvalidated guess either way.
- **Disclosure:** only rerank-std's tables are calibrated in-run; the others carry the O3 gap and a known −2 to −22 ms gap bias on rerank-std's evidence.
- **Cost if wrong:** biased oracles on those profiles, visible in their reliability audit.

### D5. Validation tiers

All tiers use the grader's batching rule, whichever of D2 is chosen: `validate.simulate(rearm=True)`, extended for (b)/(c). They use the rebuilt table and gap model with no per-batch jitter, as the grader, so `end_to_end_check` gains the rule.

- **(a) Apparent fit** on the 62 phases, labelled calibration. Report-only.
- **(b) Internal cross-validation**, report-only:
  - leave-one-container-out (the whole D1 and D2 pipeline refit without the held-out container, predicting its r at both loads);
  - cross-load (built from load 0.5 phases, predicting 0.8);
  - leave-one-session-out (r1–r4).
  - TOST at ±10% per condition. Inconclusive results are reported as such.
- **(c) Confirmatory**, the only decision:
  - a fresh run on a later day, in at least 2 sessions, us-west, with counterbalanced load order;
  - k per GPU from `analysis/validation_power.py` at the observed between-container SDs of the end-to-end log r (registered intervals), with a cap of 6 and a floor of 4;
  - new seeds `derive_seed(f"validate:r3:{gpu}:{load}", "run", idx)`;
  - TOST at ±10%, α = 0.0294 per side, and the registered exclusion and replacement rules.
  - The claim is scoped to us-west.
  - Budget: the cost from `run_plan --dry-run`, at most $40 (owner go-ahead of 2026-12-28).
  - **Consequence of failure:** a GPU whose condition fails keeps the rebuilt table, with that failure disclosed as a known end-to-end bias of the measured size. No second rebuild is made before `frozen-v2`.

### D6. Freeze

- `modal_profiling/build_profiles.py` gains `--inrun MEASURED_JSON` (rerank-std only), which writes the rebuilt GPUs into `data/v2/profiles_measured.json` with a provenance block naming the rule and the source file's sha256.
- Addendum 4 records the script's and the output's sha256 before tier (a) is computed.
- Tier results are appended to the Deviations table as they come out, and never re-fit.

## Checks that prove it done

- `build_profiles --inrun` is deterministic: two runs give byte-identical output.
- A unit test on a synthetic measurement file reproduces hand-computed medians, PAVA and the h(32) ratio.
- `test_lower_bound_valid` and `test_pruned_equals_exhaustive` pass with the rebuilt tables, under the D2 rule if it changes `sim.py`.
- The full suite passes.
- `grep -rn "/Users/\|/private/tmp"` over the changed files prints nothing.
- Tier results are committed, with their commands, before the fresh run.

## Open for the reviewer

1. D2: (a) versus (b) versus (c). Is two-point evidence plus a four-level extension probe enough to change grader semantics before the tag?
2. D1: are 3 containers enough to ship a key? Is the 5-batch floor right?
3. D4: keep the O3 gap for unvalidated profiles, or transport the rerank-std offset?
4. D5(c): is the fresh-run k rule (4–6) defensible, and is "keep and disclose" the right consequence of failure?
