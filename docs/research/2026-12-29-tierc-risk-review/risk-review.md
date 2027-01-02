# Tier (c) risk review: should the $67 confirmatory run go ahead?

Independent reviewer, 2026-12-29. Repo read-only at HEAD f8acc50 (working tree clean before and after). Every number marked "(this review)" comes from read-only scripts run on the stored files; they are in `scripts/` next to this file (`diag2.py` to `diag6.py`, `mc.py`, `mc2.py`, `mc3.py`; the controller's own checks are `load_effect.py`, `table_compare.py`, `tierc_power.py` and `alloc.py`). No Modal calls, no spending, no repo writes.

## Verdict: proceed with changes

The go/no-go that fired is not evidence against the graded table. A10's cross-load 0.945 comes entirely from ruling R5's extrapolation above key 7. The graded table measures every A10 key up to 16 directly (5 containers per key). If only the extrapolated keys are swapped into the full table, the whole miss comes back: −0.056 against −0.057.

The real risk is one the tiers cannot see, and the registered power table hides it. At load 0.8, simulated p95 moves 2.8–3.9× as fast as service time on T4, L4 and A10. So the ±10% p95 margin allows only about ±2.7–3.6% error in the service-time table on a fresh day. The registered "0.99 at bias 0" assumes the true bias is exactly zero. A predictive calculation adds two things:
- the calibration's own uncertainty (the LOCO standard errors);
- a modest drift between days.

With them, **P(all 10 conditions pass) is about 0.4–0.65 for option A** (about 0.17 if service time drifts 2% between days). Most of the non-passing outcomes are *inconclusive*, on L4, A10 and T4 at load 0.8, not outright fails. P(any fail) is ≤ 0.03 at zero to 1% drift and about 0.25 at 2%.

Every claim is made per GPU, so the money is not all-or-nothing. L40S and A100 are near-certain passes, and they are about half the cost.

I would run tier (c), but only after registering, at $0 and before any data:
1. honest predictive power;
2. the claim and fallback mapping, including what *inconclusive* does to the headline;
3. how containers that land on the same physical GPU are counted;
4. drift and re-arm diagnostics, so that a miss can be attributed.

A small k shift toward L4 and A10 is optional. An A10-only pilot is not worth it.

---

## 1. How risky is tier (c) as planned?

### 1a. What drives the risk: p95 amplifies service-time error at load 0.8

I perturbed the service-time table by ±2% (this review, `diag4.py`, `diag5.py`).
- **The B1.8a replay:** `end_to_end_check`, v2b, W = 10, on the stored traces.
- **The tier (c) regime:** the graded-table rate, W = 20, rearm 61.3, 12 Poisson traces × 660 s.

| Condition | Elasticity, d log p95 / d log h (tier (c) regime; B1.8a replay) | ±10% p95 margin as a service-time error |
|---|---|---|
| T4 0.8 | 3.6–3.9 (3.74) | ±2.6% |
| L4 0.8 | 3.6 (3.59) | ±2.7% |
| A10 0.8 | 2.7–2.8 (3.00) | ±3.5% |
| L40S 0.8 | 1.5–1.6 (1.67) | ±6% |
| A100 0.8 | 1.2 (1.25) | ±8% |
| All at load 0.5 | 0.9–1.7 | ±6–10% |

T4, L4 and A10 have nearly linear h(b), and the gap (about 71 ms) is a small share of their cycle. So batching cannot absorb extra load, and queueing amplifies any service-time error.

The registered bias columns are in log p95. On these three conditions, "|bias| 0.04 → power 0.55" corresponds to a service-time error of only about 1.1–1.5%.

### 1b. What a fresh day can plausibly shift

**What the files bound:**
- **Host-to-host spread:** host-effect SD of 0.014 / 0.027 / 0.017 / 0.012 / 0.006 (T4 / L4 / A10 / L40S / A100; build row 886). The TOST SD already contains this.
- **Uncertainty in the table's level** (the calibration used only 13 / 6 / 5 / 4 / 3 containers). The LOCO SEs at load 0.8 are 0.021 / 0.036 / 0.037 / 0.018 / 0.010. The design's power ignores this term. A fresh pool's true mean log r is uncertain by about that much before tier (c) adds its own noise.
- **Day effect inside B1.8a:** containers ran on 2026-12-27 and 2026-12-28 (decoded from the container-ID ULIDs; descriptive only, not a registered grouping). I see no day effect: for example, A10 at 0.8 has a mean log r of −0.014 on 12-27 against −0.009 on 12-28. But a 1–2% service-time drift, which would move T4, L4 and A10 p95 by 0.04–0.07, is below what these data can detect.
- **Epoch-to-epoch precedent:** the earlier sweep's h(16) differs from the in-run h(16) by +2.9% (A10), −0.6% (T4), −2.9% (L4), +1.7% (L40S) and +3.7% (A100). The protocols differ, so this is only an upper-scale hint. Still, the graded-table failure of B1.8a (6 of 10 outside ±10%, with A10 +10.7% at 0.8) is about what a 3% handler offset × elasticity 3 would give.

### 1c. Estimated outcome (this review, `mc.py`, `mc2.py`, `mc3.py`; 40–60k draws)

The model, per condition: the true bias is drawn from N(LOCO mean, LOCO se²), plus elasticity × a per-GPU day drift. Tier (c) then draws a mean and an SD at option A's k, using the tier (a) between-run SDs. L40S and A100 at 0.8 get −0.03 for the unmodelled fill-start delay (see 2b).

As a check, the model reproduces the registered 0.99 when the bias is fixed at 0 and the table uncertainty is dropped.

| Day drift in service time (SD) | P(all 10 pass) | Per GPU, P(both loads pass): T4 / L4 / A10 / L40S / A100 | P(fail) at 0.8: T4 / L4 / A10 |
|---|---|---|---|
| 0% | 0.64 | 0.95 / 0.81 / 0.88 / 0.94 / 1.00 | 0.00 / 0.00 / 0.00 |
| 1% | 0.42 | 0.80 / 0.71 / 0.81 / 0.92 / 1.00 | 0.00 / 0.02 / 0.01 |
| 2% | 0.17 | 0.56 / 0.54 / 0.66 / 0.85 / 0.99 | 0.09 / 0.11 / 0.05 |

**My estimate:** about a 40–55% chance that tier (c) does not pass every condition. The conditions most likely to miss, in order:
1. **L4 at 0.8:** the largest host SD (0.027), key 16 carried by only 3 containers, and LOCO resting on 3 folds.
2. **A10 at 0.8** and **T4 at 0.8:** high elasticity and SDs of 0.067 and 0.073.
3. **L40S at 0.5** and **L4 at 0.5**, well behind.

A100 is essentially certain to pass.

My A10 figure may be slightly pessimistic. A table-level error built from host SD / √k × elasticity gives 0.021 for A10 at 0.8, against the LOCO se of 0.037 that I used.

### 1d. A10's cross-load −5.5%: an extrapolation artifact

**The evidence** (this review, `diag3.py`, `diag6.py`):
- **The tables.** Up to the top key, 7, the load-0.5 fit and the full graded table agree to within −0.0 to −1.2%. Above it, R5's sweep-shaped extrapolation sits 3.0% lower at key 8, 2.9% at key 14 and 4.9% at key 16. The cause: R5 anchors at K = 7, where the sweep value is itself a linear interpolation between sweep keys 4 and 8. The real A10 curve is not linear there (in-run h(7)/h(8) = 0.858; interpolated sweep 0.873).
- **The replay decomposition** (A10 load-0.8 phases, mean log r):

  | Table used in the replay | Mean log r |
  |---|---|
  | Full table | −0.011 |
  | Cross-load table | −0.057 |
  | Full table with only keys > 7 from cross-load | −0.056 |
  | Full table with only keys ≤ 7 from cross-load | −0.007 |

  The same pattern holds on every GPU. The part above the top key is +0.046 on T4, −0.014 on L4, −0.031 on L40S and −0.024 on A100. That matches the sign and size of each cross-load result (+3.4, −0.6, −3.0, −2.1%).
- **It is not small-k noise.** Every A10 container moves the same way from tier (a) to cross-load: −0.055, −0.052, −0.050, −0.025, −0.046.
- **It is not mainly load-dependent service time.** There is a genuine load effect: the same container at the same batch size has a median handler 1.28% slower at 0.8 than at 0.5 on A10 (all 5 containers positive), and 1.15% on T4. On L4, L40S and A100 it is about 0. Within each 660 s phase, the handler drifts by only 0.0–0.4% on T4 and A10, so the effect follows the duty cycle, not elapsed time. The A10 fingerprints show SM clocks falling from about 1100 to 1000–1065 MHz under a 150 W cap. But this effect contributes only +0.004 to A10's cross-load miss, because A10's load-0.8 p95 is dominated by large batches. The graded table already fits those keys on load-0.8 data, since key 16 reaches the floor only at load 0.8. The registered D3 sensitivity arm (× 1.012 on T4 and A10) already covers the effect.

**So:** the go/no-go fired on a property of the sweep's shape, which R5 discloses, not on the graded table. LOCO is the tier-(b) evidence that bears on tier (c), and all its point estimates are inside ±3%.

## 2. Does wait 10 → 20 add risk the tiers cannot see?

Yes, but it is small next to 1a.

### 2a. R at W = 20

Design 4 (`data/measured/rearm_probe_design4.json`, CPU, us-west, busy path):
- Δ(20) − Δ(0) − 20 = 61.8 ms, against 60.3 at W = 10.
- Per-level minimum: 54.7 against a median of 66.2. One host in four sits about 11 ms lower, as at W = 10.
- The B = 4, W = 20 control gives 60.8.

The idle path is measured on GPUs only at W = 10 (checks 2 and 2b, +1.4 to +7.8 ms), as revision 3.1 states.

Sensitivity (this review): moving W from 10 to 20 raises simulated p95 by 1.7–4.5%, so p95 moves about 0.2–0.45% per ms of wait. A ±5 ms error in R at W = 20 would therefore move p95 by about ±1–2%. Not negligible on T4, L4 and A10, but below the calibration uncertainty.

### 2b. A regime shift that no tier sees

- **More batches fill during the longer W + R window.** The sim starts a filled batch at once; physically it starts 12–27 ms later (revision 3.1, S5). The graded-rate rule also puts A100 at 1.105× the B1.8a rate (this review confirms: L40S 1.035×, L4 1.025×, A10 1.015×, T4 1.009×). Revision 3.1 S5 puts the full-batch share at 0.28 on A100 and 0.19 on L40S, against about 0.07 in B1.8a.
- **The size of the bias:** an upper bound (+20 ms on every b = 16 batch) gives simulated p95 +5.5% on A100 at 0.8 and +4.0% on L40S at 0.8. So r is biased low by up to about that much there, and by ≤ 1% on T4, L4 and A10. With A100's and L40S's tight SDs, this still passes unless another bias of more than 5% stacks on top.
- **Load order.** Tier (c) also counterbalances load order. In B1.8a, load 0.5 always ran first, in every container (this review, from the batch clocks). Since the handler effect follows the duty cycle (1d), this matters little.

### 2c. Should tier (c) run at W = 10 instead?

W = 10 would make tier (c) a pure replication of the fresh-day effect. It removes 2a and most of 2b at the same cost, but W = 10 is off the grid (review finding 8).

I would keep W = 20, and add in-run diagnostics so a miss can be attributed (section 3).

## 3. Cheaper or more informative steps before the full $67

Approximate cost per container, scaled so that option A comes to $67 including +15%: T4 $0.61, L4 $0.83, A10 $1.11, L40S $2.23, A100 $2.45.

| Step | Cost | What it buys | Recommendation |
|---|---|---|---|
| Register honest predictive power (1c) and the elasticity table | $0 | Sets the owner's expectation correctly (about 0.4–0.65, not 0.99) | **Do** |
| Register the in-run diagnostics for tier (c) at W = 20: checks 1, 2 and 2b on the fresh data (busy- and idle-path R, g_gpu(16)); the per-GPU drift of cal_ms(16) against B1.8a's spread (A10 961–987, T4 2358–2519, L4 1447–1602, L40S 426–440, A100 335–338 ms); the full-batch share; and the fill-start delay | $0, since the data are recorded anyway | Lets a miss be attributed: drift in host service, R at W = 20, or fill-start. Report-only, never a refit | **Do** |
| A drift sentinel as a stop-for-owner rule: if the first 2–3 containers of a GPU have a median cal_ms(16) more than 3% from the B1.8a median, stop and ask | Saves about $3–30 in a bad case | Catches a platform or host-pool shift early. **Caveat:** if it is used to pick a "good day", it selects days that favour passing. If adopted, register that a postponed run is disclosed, and that the condition outcome stands when the owner chooses to continue | Optional, with that caveat |
| Shift k toward L4 and A10 (12/16/16/6/6 ≈ $76; 12/14/14/5/5 ≈ $67) | +$0 to +$9 | P(all) +0.02 to +0.07. k reduces noise, not bias, which dominates. Keep L40S at 6 at least: its calibration is effectively 2 physical GPUs (section 5) | Optional; worth it only if the cap allows |
| A10-only pilot at 0.8, k = 3–4 | about $3–5 | The SE of about 0.034 cannot separate a bias of 0.05 from 0; only a gross failure would show. It cannot be pooled unless registered as stage 1, and an ad hoc look adds forking paths | **Don't** |
| A registered two-stage design (B1.8a's Potvin-B machinery) | Saves up to about 50% of the T4, L4 and A10 cost on futility | Costs width: the one-sided critical t at α = 0.0294 is about 2.1 against 1.8, so more inconclusives when bias is about 0.04 | Not worth it here; the risk is bias, not noise |
| Run at W = 10 | Same cost | A cleaner test of the table; loses on-grid relevance | No (see 2c) |
| Run the cheap, high-risk GPUs first (T4, L4, A10 ≈ $35), then L40S and A100 (≈ $32) | $0 | Claims are per GPU, so this gives no futility saving. It only lets the owner stop early if the platform clearly changed | Neutral |

None of these refits anything on tier results. Under D6, all must be registered in the tier (c) code row before the run.

## 4. If A10 fails (or is inconclusive): consequences and fallbacks

**What is registered** (D5):
- **On a fail:** the GPU is limited to mechanism and relative claims. Scores on tasks whose oracle uses it are reported with the measured bias, and the headline excludes them or labels them. No second rebuild is made before `frozen-v2`.
- **On an inconclusive:** "no fidelity claim for that condition", with no headline rule.

**Practical consequence.** The table ships unchanged either way, so tier (c) changes claims and labels only, never the benchmark. The $67 buys per-GPU absolute-fidelity claims.

**Relevance caveat.** The validation conditions run at p95 levels far above the graded rerank-std targets:
- the targets are 200, 350 and 500 ms (`generate_v2.py:57`);
- the validation p95s are 540–1210 ms at load 0.5 and 870–2950 ms at load 0.8 (this review).

For example, on A10 at W = 20 a lone request already costs about 264 ms (W + R + h′(1) + g + nb), so a 500 ms target allows only b ≲ 4. The high-elasticity load-0.8 conditions most likely to miss are therefore the *least* representative of graded T4, L4 and A10 tasks. Those tasks rest on the small keys, which have the most data and which the cross-load fit predicted within −1.6% to +1.2%.

**Register before the run:**
1. **What inconclusive does to the headline.** I suggest: treated like fail for the headline label, reported separately.
2. **Two headline variants:** all tasks, and tasks excluding those whose oracle GPU failed or was inconclusive. State which is primary.
3. **A bias-propagation sensitivity arm**, like D3's × 1.012: regrade with the miss-GPU's table scaled by log r divided by the elasticity that the registered sim computes for that condition (a computed constant, not a fit). Report oracle and pass flips.
4. **A one-line map from condition to regime**, so a load-0.8 miss is read correctly.

**Not recommended:**
- **A load-dependent term.** The evidence says the A10 miss is extrapolation, and the true load effect is about 1.3% and already bracketed by D3's arm. Adding a term now would be fitting to tier (b). At most, register a contingent *report-only* variant.
- **Dropping A10 from the GPU options.** It changes the task set, so it is only possible if tier (c) runs before `frozen-v2` generation. Register it only if the owner really wants it, and state the order of steps.

## 5. What looks wrong or overstated

1. **The go/no-go is presented as evidence about A10's table.** It is evidence about R5's sweep-shape extrapolation, anchored at an interpolated key (1d). The tiers row should say so when it reaches the owner.
2. **"P(all pass) 0.99 / 0.92 / 0.55" is conditional on a known bias.** It omits the calibration's uncertainty (LOCO se up to 0.037) and the elasticity of 2.8–3.9. The predictive figure is about 0.4–0.65.
3. **L40S is not k = 4 independent hosts.** Containers 0, 2 and 3 ran on the same physical GPU (UUID `GPU-4e9943b6-…-ab59360be498`, on 12-27 05:15, 12-27 09:54 and 12-28 05:50). So L40S's table, its between-container SD (0.018 at 0.8) and its LOCO effectively rest on 2 GPUs. Tier (c) should record GPU UUIDs and register how repeats are counted (cluster by UUID, or count distinct GPUs toward k). B1.8a's rules do not say.
4. **L4's LOCO "within ±5%" rests on a non-random half.** The 3 failed folds (containers 0, 2 and 5) are exactly the containers that carry key 16, including the outlying fast host c5 (log r +0.13 and +0.14 in tier (a)). LOCO L4 (−0.024 and −0.027) uses only containers 1, 3 and 4.
5. **"Load dependence" in B1.8a is confounded with run order** (0.5 always first). The within-phase check points to duty cycle rather than order, but the confound should be disclosed. Tier (c)'s counterbalancing is a regime change the tiers did not see.
6. **A100's SD comes from k = 3 (df 2), so it is very imprecise.** Its low elasticity makes this mostly harmless.
7. **Tier (a) "10/10 pass"** is correctly labelled weak. Nothing to add.
8. **Ops risk.** In B1.8a, A100 lost 2 of 4 containers: one when the host Mac slept, and one placed on an 80 GB host (wrong_gpu). At k = 6 with replace-once and +15% budget, run from a machine that cannot sleep, and expect possible wrong_gpu events. B1.8a ran between 04:00 and 12:40 UTC, so keep tier (c) in a similar window to avoid adding a time-of-day host-pool variable.

**Spend.** $96.26 so far + about $67 = about $163, so this needs the cap raised to about $180, as planned. The k shift in section 3 would add up to about $9.
