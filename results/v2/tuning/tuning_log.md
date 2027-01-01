# v2b generator tuning log

Plan: `docs/superpowers/plans/2026-12-23-capacitybench-v2-redesign.md`, Task 6. Spec: `docs/v2/redesign-spec.md`, R5.

Each round draws all 96 slots (48 cells × 2 replicates) in its own development namespace `dev<N>`, with rng seed 1000 + N, through `python -m capacitybench.tune_v2`. It then computes every R5 metric with non-LLM code (`capacitybench.set_diagnostics`). Rows are appended to `rounds.jsonl`, and each round's files are in `dev<N>/`.

The following rules hold in every round:
- Only distribution parameters change (`V2Params`, the reference family, the synthetic profiles, the price multipliers).
- `accept`, the screen bounds, sim, oracle and grade never change.
- No task is kept or dropped because of a score.
- No scored namespace is drawn.

Probes (`probes/probe_cells.py`, namespaces `devx<K>`) are throwaway development draws. They check a mechanism or the compute cost before a round. They never replace a round.

R5 thresholds (fixed): template_probe mean ≤ 0.60; fixed template mean ≤ 0.30; off-template share ≥ 0.25 for each of wait_ms ≠ 0, buffer_containers ≠ 0, max_containers ≠ 4 and scaledown_window_s ≠ 10; each GPU's oracle share ≥ 0.15; distinct oracle configs ≥ 40; `generate --check` 0 problems.

## Before round 1: measurements on the Task 3 starting values

These measurements were made on throwaway development IDs (`devT-…`, `devx-wait-…`, `devx-w2-…`). The scripts were not committed; this section records only what they showed.

- **Compute.** A burst task at the 1200 rps cap (embed-small) took 15 s to screen and 294.8 s for the oracle solve (1,836 configs). A full simulation of ~116k requests takes ~0.21 s. At these rates a 96-slot round would take many hours on 14 workers.
- **Review findings on the Task 3 sampler.**
  - Diurnal base clamped to 0 on 87–95% of high-branch draws, because the trough level θ was the batch-1 rate, far below the peak.
  - The 1200 rps cap clipped embed-small on every draw, embed-large on 58% and rerank-large on 29%.
  - Both are fixed in commit `fix(v2b): review findings …`:
    - θ is now one scaled container's throughput, and the trough width is drawn up to the widest trough that keeps base ≥ 0.
    - Where the cap binds, the multiple range is scaled, not clipped.
- **When `wait_ms > 0` wins.** This simulator bills container time, so waiting pays only when it lets the cheapest container count meet p95. That happens when the rate is near a container's batch-1 throughput and the p95 target is about 1.5–4× its batch-1 latency.
  - Steady traffic with explicit targets (rerank-large, embed-large; rate 0.5–8× the L4 batch-1 rate; p95 1.5/2.5/4× the L4 batch-1 latency): wait > 0 was the oracle in 6 of 15 rerank-large cases (rates 0.5–2× batch-1) and 1 of 15 embed-large cases.
  - Steady traffic at 0.3–1.5× the cheapest GPU's batch-1 rate, targets from the waiting reference: 0 of 16 oracles waited.
  - The plan's absolute low-rate range (0.5–5 rps) is below this band for embed-small and rerank-large, so the plan's low-rate mechanism cannot work as written.

## Round 1

**Deviation from plan step 5.1.** The plan says round 1 uses the Task 3 starting values unchanged. Round 1 instead uses the reviewed code plus the controller's levers (a)–(c). The reason: the starting values are compute-infeasible (above) and their low-rate band misses the wait mechanism. Every other Task 3 value is unchanged.

**Hypothesis.**
- With a lower cap and slower synthetic profiles, max_containers pressure comes from embed-large and rerank-xl at true 3–12× multiples, at bounded compute.
- Sizing each reference member's max_containers to the peak makes tightness-1.0 targets reflect service rather than queueing.
- A low-rate branch near the batch-1 rate gives some wait ≠ 0 oracles.

**Changes, old → new.**

| Mechanism | Old | New |
|---|---|---|
| `rate_cap_rps` | 1200 (clips) | 400, scaling the multiple range where it binds (`peak_scale`) |
| `embed-large` latency factors | T4 3.0, L4 2.5, A100 1.8 | T4 21.0, L4 17.5, A100 12.6 (one L4 container 32.5 rps; 12× = 390 rps) |
| `rerank-xl` latency factors | T4 1.4, L4 1.6, A100 1.3 | T4 4.06, L4 4.64, A100 3.77 (one L4 container 32.4 rps) |
| reference family `max_containers` | fixed 8 / 16 / 16 / 8 | smallest grid value ≥ max(min, peak / (0.7 μ)), as `heuristic_config` |
| low-rate branch | top log-uniform 0.5–5 rps | top = log-uniform 0.5–2 × batch1_rps (`low_rate_mult`) |

The cold-start factors are unchanged (embed-large 1.5, rerank-xl 1.25). `low_rate_frac` 0.25, `peak_mult` 3–12, gaps, troughs, spot prices and idle multipliers keep their Task 3 values.

**Pre-round probe `devx1`** (`probes/probe_cells.py --ns devx1 --seed 901 --tightness 0.8 1.0`, output in `probes/devx1.jsonl`). One attempt per (scenario, profile) cell at tightness 0.8 and 1.0, 24 attempts, real acceptance path.
- **Accepted: 18 of 24.** The rejects were 5 at the screen (3 of them rerank-xl, with grid pass fraction 0) and 1 at baselines.
- **Oracles off the template.** `max_containers` ≠ 4 on 3/18, `wait_ms` ≠ 0 on 4/18 (all bursts), `buffer_containers` ≠ 0 on 5/18, `scaledown_window_s` ≠ 10 on 3/18.
- **Oracle GPUs.** A100 4, L4 10, T4 4.
- **Compute.** Attempts that reached the oracle took 20–635 s of wall time each, ~280 s on average. The longest oracle solves were steady tasks at 200–380 rps (~530 s). Projected round time is about 1 h on 14 workers, under the 3 h rule.
- **Observation.** Burst p95 targets are 7–13 s on the slow profiles. With burst peaks of 3–12 container units, every reference config waits out a cold start, so the target reflects cold-start time. Round 1 will show (in `by_stratum`) whether this makes bursts easy for the template.

**Result.** `dev1` (seed 1001, fingerprint `ce3b76052e5a`, head `af93f7b`). Wall 1177 s on 14 workers, 156 attempts: 42 rejected at the screen, 5 at validation and 2 at the reference step. 96/96 slots were filled, with 0 substitutions and 0 empty slots.

| R5 metric | value | threshold | verdict |
|---|---|---|---|
| template_probe mean | 0.869 (pass 0.948) | ≤ 0.60 | FAIL |
| fixed template mean | 0.454 | ≤ 0.30 | FAIL |
| wait_ms ≠ 0 | 0.250 | ≥ 0.25 | PASS |
| buffer_containers ≠ 0 | 0.125 | ≥ 0.25 | FAIL |
| max_containers ≠ 4 | 0.146 | ≥ 0.25 | FAIL |
| scaledown_window_s ≠ 10 | 0.0625 | ≥ 0.25 | FAIL |
| GPU T4 / L4 / A100 | 0.146 / 0.531 / 0.323 | ≥ 0.15 each | FAIL (T4) |
| distinct oracle configs | 46 | ≥ 40 | PASS |
| generate --check | 0 | 0 | PASS |

template_probe mean by stratum:
- scenario: burst 0.763, diurnal 0.932, steady 0.912;
- profile: embed-large 0.832, embed-small 0.892, rerank-large 0.950, rerank-xl 0.804;
- tightness: 0.6 0.920, 0.8 0.876, 1.0 0.856, 1.5 0.825.

Low-rate-branch tasks (19) score 0.942; high-branch tasks (77) score 0.851.

**Reading.**
1. Most oracles are template configs (A100 or L4, batch 32, wait 0, buffer 0, max 4, scaledown 10), so the template finds them.
2. Many slow-profile targets are loose: steady rerank-xl has p95 targets of 7.8–24.6 s, and bursts have 4–47 s. The cause is reference members that cannot serve the peak even at 16 containers. The b4 "fastest" member and the T4 waiting member at 300+ rps saturate, because max sizing stops at the grid maximum. A saturated reference gives a loose target, and then four A100 containers at batch 32 (about 350 rps on the slow profiles) pass. That keeps `max_containers` at 4.
3. Burst targets are dominated by the first burst's cold start (the trace starts with only min_containers warm). Scaledown and buffer therefore rarely decide a burst.

**Decision.** Not frozen; continue. Round 2 changes the two mechanisms behind max_containers and the loose targets.

## Round 2

**Hypothesis.** With references that never saturate, high-load targets reflect service at about 0.7 utilisation. Four template containers then fail on peaks above about 4 × 0.7 of a container. Raising the top multiple puts a real share of slow-profile peaks above four A100 containers. Both effects should raise max_containers ≠ 4 and lower template_probe.

**Changes, old → new (2 mechanisms).**

| Mechanism | Old | New |
|---|---|---|
| M1 reference family (completes lever b) | a member keeps its GPU and batch even when 16 containers cannot serve the peak | if `peak / (0.7 μ) > 16` at the member's batch, the member moves to batch 32; if still > 16, to the fastest GPU at batch 32 |
| M2 max_containers (plan table: raise the upper `peak_mult`; slow the synthetic profiles instead of raising the cap) | `peak_mult` (3, 12); embed-large latency T4 21.0, L4 17.5, A100 12.6; rerank-xl T4 4.06, L4 4.64, A100 3.77 | `peak_mult` (3, 15); synthetic latency factors × 1.25 (embed-large T4 26.25, L4 21.875, A100 15.75; rerank-xl T4 5.075, L4 5.8, A100 4.7125). One L4 container is then ~26 rps, and 15× stays under the 400 rps cap. |

**Result.** `dev2` (seed 1002, fingerprint `6af7582dfa3e`, head `0ed106b`). Wall 774 s, 196 attempts: 89 rejected at the screen, most with grid pass fraction 0; 3 at validation; 2 at baselines. 96/96 slots were filled, with 1 substitution.

| R5 metric | value | threshold | verdict |
|---|---|---|---|
| template_probe mean | 0.830 (pass 0.896) | ≤ 0.60 | FAIL |
| fixed template mean | 0.376 | ≤ 0.30 | FAIL |
| wait_ms ≠ 0 | 0.260 | ≥ 0.25 | PASS |
| buffer_containers ≠ 0 | 0.198 | ≥ 0.25 | FAIL |
| max_containers ≠ 4 | 0.135 | ≥ 0.25 | FAIL |
| scaledown_window_s ≠ 10 | 0.115 | ≥ 0.25 | FAIL |
| GPU T4 / L4 / A100 | 0.135 / 0.604 / 0.260 | ≥ 0.15 each | FAIL (T4) |
| distinct oracle configs | 51 | ≥ 40 | PASS |
| generate --check | 0 | 0 | PASS |

template_probe mean by stratum:
- scenario: burst 0.765, diurnal 0.865, steady 0.861;
- profile: embed-large 0.860, embed-small 0.860, rerank-large 0.891, rerank-xl 0.711;
- tightness: 0.6 0.832, 0.8 0.936, 1.0 0.840, 1.5 0.709.

**Reading.**
- M1 worked as intended. Targets tightened (steady slow-profile targets are now 0.8–3.6 s instead of up to 25 s), and the screen rejects many more tight draws (grid pass fraction 0).
- max_containers ≠ 4 moved the wrong way (0.146 → 0.135). The explanation: on the slow profiles, one A100 container at batch 32 is ~2.9 L4 containers (75 / 68 rps). Four A100 containers therefore cover peaks up to ~300 rps, and the oracle takes A100 with max 4 (11 of 48 slow-profile oracles).
- The fast profiles score 0.86–0.89 for the template, and their oracles are mostly L4 or T4 at batch 32, wait 0, max 4, scaledown 10. Half the set sits near 0.9 whatever the slow profiles do, so the slow profiles alone cannot bring the mean to 0.60.
- On embed-small, the two waiting reference members (wait 20 and 50) add 20–50 ms to latencies of 12–90 ms, which loosens the targets.

**Decision.** Not frozen; continue.

## Round 3

**Hypothesis.**
- If A100 is only ~2× an L4 container on the synthetic profiles, then four A100 containers cover ~8 L4 units, so peaks above ~200 rps need more than 4 containers on every GPU. A100 also costs ~1.5× L4 per unit of throughput, so L4 oracles with max > 4 become common. The template, capped at max 4, has to fall back to four A100 containers or fail.
- If high-branch targets come only from wait-0 members, targets tighten on the fast profiles. Batch-32 template configs at high load then fail p95 more often.

**Changes, old → new (2 mechanisms).**

| Mechanism | Old | New |
|---|---|---|
| M-A GPU speed of the synthetic profiles (plan table "GPU share" lever, in the L4 direction) | A100 latency factor: embed-large 15.75, rerank-xl 4.7125 (A100 ≈ 2.9× L4 throughput) | embed-large 22.8, rerank-xl 6.38 (A100 ≈ 2.0× L4 throughput at batch 32) |
| M-B reference draw | high branch: uniform over 4 members (two with wait > 0) | the family is the 3 plan members (mid,16,0,1,0); (cheapest,32,50,0,1) waiting; (fastest,4,0,2,1). High-branch tasks draw from the two wait-0 members; low-rate tasks use the waiting member. The (mid,32,20,1,1) member is dropped. |

**Ruling on the step size.** The plan table's A100 step is ±0.1 on the latency factor. Round 2's measurement showed that a 0.1 step cannot move the four-A100 coverage (~300 rps) below the peak range, so this round sets the ratio directly to 2.0. Recorded as a deviation from the table's step size.

**Result.** `dev3` (seed 1003, fingerprint `793faadb94a0`, head `1280afb`). Wall 717 s, 323 attempts: 207 rejected at the screen, 7 at validation, 4 at baselines. 96/96 slots were filled, with 1 substitution.

| R5 metric | value | threshold | verdict |
|---|---|---|---|
| template_probe mean | 0.756 (pass 0.833) | ≤ 0.60 | FAIL |
| fixed template mean | 0.340 | ≤ 0.30 | FAIL |
| wait_ms ≠ 0 | 0.208 | ≥ 0.25 | FAIL |
| buffer_containers ≠ 0 | 0.135 | ≥ 0.25 | FAIL |
| max_containers ≠ 4 | 0.208 | ≥ 0.25 | FAIL |
| scaledown_window_s ≠ 10 | 0.073 | ≥ 0.25 | FAIL |
| GPU T4 / L4 / A100 | 0.135 / 0.521 / 0.344 | ≥ 0.15 each | FAIL (T4) |
| distinct oracle configs | 56 | ≥ 40 | PASS |
| generate --check | 0 | 0 | PASS |

template_probe mean by stratum:
- scenario: burst 0.792, diurnal 0.792, steady 0.683;
- profile: embed-large 0.680, embed-small 0.951, rerank-large 0.845, rerank-xl 0.547;
- tightness: 0.6 0.747, 0.8 0.946, 1.0 0.763, 1.5 0.559.

Off-template counts by scenario (of 32 each):

| scenario | wait | buffer | max | scaledown |
|---|---|---|---|---|
| steady | 4 | 9 | 7 | 0 |
| diurnal | 4 | 2 | 3 | 1 |
| burst | 12 | 2 | 10 | 6 |

**Reading.**
- M-A worked: max_containers ≠ 4 rose from 0.135 to 0.208, and the slow profiles' template means fell to 0.68 and 0.55.
- M-B tightened high-branch targets, but it also exposed a selection effect. The traffic branch is redrawn on every attempt, and the screen rejects most tight high-rate draws (207 screen rejects, mostly at grid pass fraction 0). A slot therefore tends to end on a low-rate draw: 6 of 8 steady rerank-large tasks are low-rate, against a design share of 0.25.
- Low-rate tasks are single-container tasks. Their oracle is one L4 or T4 container, which the template matches or nearly matches (template mean ≈ 0.85–1.0).
- wait (0.26 → 0.21) and buffer (0.20 → 0.14) fell with M-B.

**Decision.** Not frozen; continue.

## Round 4

**Hypothesis.**
- If the branch is fixed per slot, the accepted set keeps the design's low-rate share, and high-rate slots must find a feasible high-rate task (or substitute to a looser tightness). That lowers template_probe.
- Shorter gaps and troughs plus one more burst let a 60 s or 180 s window keep containers warm across the gaps more often, so scaledown ≠ 10 rises.

**Changes, old → new (2 mechanisms).**

| Mechanism | Old | New |
|---|---|---|
| M-C branch assignment | low-rate vs high drawn from the attempt's rng (the screen can select the branch) | decided per slot: `low` iff a uniform hashed from the slot ID (the task ID without `-a<attempt>`, via `schema.derive_seed(…, "branch", 0)`) is below `low_rate_frac`; the attempt rng still consumes one uniform, so the draw order is unchanged |
| M-D scaledown (plan table: gaps and troughs shorter, one more burst) | `gap_s` (10, 200), `trough_s` (10, 200), `burst_n` (2, 4) | `gap_s` (5, 140), `trough_s` (5, 140), `burst_n` (3, 5) |

**Result.** `dev4` (seed 1004, fingerprint `e14f3ffb8d92`, head `f54acf1`). Wall 1094 s, 401 attempts: 390 rejected at the screen, 7 at validation, 2 at oracle, 2 at baselines. 96/96 slots were filled, with 9 substitutions. No tightness level is degenerate.

| R5 metric | value | threshold | verdict |
|---|---|---|---|
| template_probe mean | 0.747 (pass 0.823) | ≤ 0.60 | FAIL |
| fixed template mean | 0.325 | ≤ 0.30 | FAIL |
| wait_ms ≠ 0 | 0.260 | ≥ 0.25 | PASS |
| buffer_containers ≠ 0 | 0.240 | ≥ 0.25 | FAIL |
| max_containers ≠ 4 | 0.198 | ≥ 0.25 | FAIL |
| scaledown_window_s ≠ 10 | 0.0625 | ≥ 0.25 | FAIL |
| GPU T4 / L4 / A100 | 0.094 / 0.531 / 0.375 | ≥ 0.15 each | FAIL (T4) |
| distinct oracle configs | 53 | ≥ 40 | PASS |
| generate --check | 0 | 0 | PASS |

template_probe mean by stratum:
- scenario: burst 0.721, diurnal 0.766, steady 0.754;
- profile: embed-large 0.633, embed-small 0.839, rerank-large 0.794, rerank-xl 0.723;
- tightness: 0.6 0.677, 0.8 0.959, 1.0 0.568, 1.5 0.808.

Off-template counts by scenario (of 32 each):

| scenario | wait | buffer | max | scaledown |
|---|---|---|---|---|
| steady | 4 | 13 | 7 | 0 |
| diurnal | 5 | 9 | 4 | 1 |
| burst | 16 | 1 | 8 | 5 |

**Reading.**
- M-C held the low-rate share at 20/96 (design 0.25 of the 64 steady and diurnal slots = 16). Buffer rose (0.135 → 0.240) and wait recovered (0.208 → 0.260).
- M-D was targeted at scaledown, and scaledown moved the wrong way (0.073 → 0.0625).
- The burst p95 targets are 4–30 s on most tasks. Cold starts are 12–27 s on every profile, so whichever reference sets a target, its first cold burst sets the target near the cold-start time.
- At such targets a config with scaledown 10, where every burst starts cold, passes. Waiting for the scaledown window costs idle money and buys nothing.
- For a long window to be necessary, the cold part of the first burst would need to be under 5% of the measured requests: cold start / (bursts × burst duration) < 0.05. With cold starts of 12–27 s, that needs 240–540 s of burst time inside a 300 s horizon.
- This is the structural reason scaledown ≠ 10 stays at 0.06–0.11 in all four rounds.

**Decision.** Not frozen. Round 5 applies the remaining plan-table scaledown lever, plus the T4 lever. If scaledown does not move again, the stop rule "two consecutive rounds where a targeted metric moves the wrong way" fires.

## Round 5

**Hypothesis.**
- Shorter gaps and troughs, plus a sixth burst where it fits, raise the share of tasks where a 60 s or 180 s window bridges every gap.
- A higher spot share makes T4 the cheapest per request more often, so T4's oracle share rises above 0.15.

**Changes, old → new (2 mechanisms).**

| Mechanism | Old | New |
|---|---|---|
| M-E scaledown (plan table: gap/trough upper × 0.7, one more burst) | `gap_s` (5, 140), `trough_s` (5, 140), `burst_n` (3, 5) | `gap_s` (5, 98), `trough_s` (5, 98), `burst_n` (3, 6) |
| M-F T4 share (plan table: spot_frac +0.15) | `spot_frac` 0.5 | 0.65 |

**Result.** `dev5` (seed 1005, fingerprint `31b5ad1de9a0`, head `9770475`). Wall 1240 s, 432 attempts: 417 rejected at the screen, 8 at validation, 1 at oracle, 6 at baselines. 96/96 slots were filled, with 10 substitutions.

| R5 metric | value | threshold | verdict |
|---|---|---|---|
| template_probe mean | 0.735 (pass 0.802) | ≤ 0.60 | FAIL |
| fixed template mean | 0.324 | ≤ 0.30 | FAIL |
| wait_ms ≠ 0 | 0.260 | ≥ 0.25 | PASS |
| buffer_containers ≠ 0 | 0.125 | ≥ 0.25 | FAIL |
| max_containers ≠ 4 | 0.229 | ≥ 0.25 | FAIL |
| scaledown_window_s ≠ 10 | 0.0625 | ≥ 0.25 | FAIL |
| GPU T4 / L4 / A100 | 0.125 / 0.531 / 0.344 | ≥ 0.15 each | FAIL (T4) |
| distinct oracle configs | 49 | ≥ 40 | PASS |
| generate --check | 0 | 0 | PASS |

template_probe mean by stratum:
- scenario: burst 0.657, diurnal 0.789, steady 0.758;
- profile: embed-large 0.520, embed-small 0.853, rerank-large 0.865, rerank-xl 0.701;
- tightness: 0.6 0.744, 0.8 0.781, 1.0 0.763, 1.5 0.652.

Off-template counts by scenario (of 32 each):

| scenario | wait | buffer | max | scaledown | T4 |
|---|---|---|---|---|---|
| steady | 5 | 7 | 8 | 0 | 3 |
| diurnal | 3 | 3 | 6 | 1 | 4 |
| burst | 17 | 2 | 8 | 5 | 5 |

**Reading.**
- Scaledown ≠ 10 was the targeted metric in rounds 4 and 5. It went 0.073 → 0.0625 → 0.0625: down, then flat.
- All plan-table scaledown levers are now used up: gaps and troughs shortened twice (10–200 → 5–140 → 5–98), the lower bound at 5, and two extra bursts.
- T4 rose (0.094 → 0.125) but stays below 0.15.
- Buffer fell back to 0.125. It swings between 0.125 and 0.240 from round to round, which suggests the draw noise on a 96-task set is about ±0.05 to ±0.1 on these shares.

## Stopped: BLOCKED after round 5

No round reached all_pass. Tuning stops here, without a sixth round, for two reasons:

1. **Stop rule: a fix needs more than the generator's levers.** Scaledown ≠ 10 has stayed at 0.06–0.11 through every lever the plan lists. The cause is structural (round 4 reading):
   - cold starts are 12–27 s on every profile (embed-small's are measured);
   - the horizon is 300 s;
   - p95 is pooled over every request of a task.
   
   So a cold first burst makes the p95 target at least the cold-start time, and at that target, cold-starting every burst (scaledown 10) passes more cheaply than a long window. A long window is necessary only when the first burst's cold part is under 5% of the requests, which needs 240–540 s of burst time.

   Each remaining fix is a design change, not a tuning lever:
   - a longer horizon per v2 task (`TrafficSpec.horizon_s`; roughly doubles simulation time);
   - shorter synthetic cold starts;
   - measuring p95 after the first burst;
   - lowering the R5 scaledown threshold.
   
   None of these is a Task 6 tuning lever, and R5 may not be loosened here.
2. **Stop rule, in substance: the targeted metric moved wrong or not at all in 2 consecutive rounds.** Round 4 moved it the wrong way. Round 5 left it unchanged with the last table lever, and the reason is the one above.

Best round by template_probe: `dev5` (0.735, 3 of 11 metrics passing: wait, distinct, check). Best by passing metrics: `dev1` (wait and distinct pass, 4 of 11 with check; template_probe 0.869). The table of every round is in `rounds.jsonl` and in the lane report.

Not frozen: `V2B_SEED` is not set, and Tasks 7 (scored draw) and 8 (baselines and oracle verification) are not started, since both need a frozen generator.

## Unblocked (owner rulings, 2026-12-23) and round 6 setup

The owner chose a longer horizon plus a higher rate cap for the fast profiles. The structural block above stands as the reason for these changes.

- **Ruling: v2b tasks use `TrafficSpec.horizon_s = 600` (was 300)** — the scaledown block is structural, since 12–27 s cold starts in a 300 s horizon keep a cold first burst above 5% of requests — *cost if wrong:* simulation and oracle time roughly double, and agents see a 600 s horizon. Unchanged: schema.py's default (300), sim, oracle, grade, traffic semantics, the 60 s warm-up and every v1 file.
- **Ruling: per-profile rate cap = min(`peak_mult[1]` × unit_rps(profile), `rate_cap_rps` = 1200 rps)** — at 400 rps a fast profile's top peak was under one L4 container, so the template was right. At 1200, rerank-large's top peak needs ~8 L4 (~10 T4) containers at batch 32 and embed-small's ~2 L4 (~3.4 T4). The slow profiles' range is unchanged (scale 1, top ~390 rps) — *cost if wrong:* oracle solve time rises with rate × horizon. The round-5 worst case was 705 s at ≤ 400 rps × 300 s, so up to ~6× that is possible on fast-profile tasks. The probe measures it before any round.
- **Ruling: burst durations scale with the horizon, (15, 45) → (30, 90)** — the time to serve a burst should grow with the horizon so that the cold part of the first burst can fall under 5% — *cost if wrong:* longer burst tasks cost more to simulate; gaps (5–98 s) and troughs (5–98 s) stay as in round 5, so the 60 and 180 s windows still bridge them.
- Probe before round 6: `devx2` (tightness 1.0, the 4 profiles × 3 shapes, 12 attempts) through generate's real per-attempt path. The result goes below.

### Probe arms (literature-review adjustment, coordinator 2026-12-23)

The arms run on the same `devx2` slots and seeds. Steady and diurnal draws are identical in every arm; only burst traffic, and the burst reference, change.

- **Arm A:** 600 s horizon + per-profile cap (the rulings above).
- **Arm B:** A + warm start + warm reference.
  - **Ruling: the first burst starts at −U[30, 55] s and lasts until ≥ 15 s after t = 0** — a forced cold first burst sets the reference p95 at or above the cold-start time, so cold restarts pass and long windows only cost idle. The 30 s lead exceeds every cold start (≤ 27 s), and 55 s fits inside the 60 s warm-up, which stays unmeasured and unbilled (rule 12 unchanged) — *cost if wrong:* the first measured burst is warm on every burst task, a new regularity an agent can learn.
  - **Ruling: burst targets and idle budgets come from the drawn reference with `scaledown_window_s` = 180** (the grid maximum) — the calibration trap: a 10 s or 60 s reference restarts cold after gaps, so its p95 and its idle spend price cold restarts in — *cost if wrong:* idle budgets on burst tasks grow by up to the 180 s keep-alive, which can loosen the idle constraint.
- **Arm C:** B + designed gaps + sized bursts.
  - **Ruling: gaps come from a 40/30/30 mix of the bands [10, 10 + C] (a 60 s window bridges, 10 s doesn't), [60, 60 + C] (only 180 s bridges) and [180 + C, 260] (nothing bridges, so 10 s wins).** C is the median GPU's cold start in seconds — the review's ski-rental break-even; the long band keeps 180 from becoming a new constant — *cost if wrong:* gap lengths cluster on cold-start multiples, which is synthetic and disclosed.
  - **Ruling: every later burst has one sized duration, dur = C / (s × n) with s ~ log-U[1%, 8%], clipped to [20, 150] s** — the band where n_cold(10 s) × s > 5% ≥ n_cold(longer) × s, so the window decides — *cost if wrong:* bursts that bridge the horizon are cut and s rises above 8% on those tasks.

### Probe result (`devx2`, seed 902; files `probes/devx2*.jsonl`)

One attempt per cell, no retries, so each arm's accepted set is a different subset and n is small.
- Arm A: all 12 cells at tightness 1.0 and 0.8, plus the 4 burst cells at 0.6 and 1.5.
- Arms B and C: the same 16 burst slots and seeds. They reuse arm A's steady and diurnal results, which are identical by construction.

| arm | accepted / attempts | template_probe (all / burst) | fixed (all / burst) | sd ≠ 10 (all / burst) | buffer ≠ 0 | max ≠ 4 | distinct |
|---|---|---|---|---|---|---|---|
| A | 16 / 32 | 0.622 / 0.495 | 0.297 / 0.272 | 0.125 / **0.20** (2/10) | 0.000 | 0.438 | 16 |
| B | 11 / 32 | 0.691 / 0.521 | 0.275 / 0.200 | 0.273 / **0.60** (3/5) | 0.000 | 0.364 | 11 |
| C | 14 / 32 | 0.785 / 0.749 | 0.258 / 0.198 | 0.214 / **0.375** (3/8) | 0.000 | 0.357 | 12 |

template_probe by profile, A / B / C:

| profile | A | B | C |
|---|---|---|---|
| embed-small | 1.000 (n 5) | 1.000 (4) | 0.990 (4) |
| rerank-large | 0.461 (5) | 0.754 (2) | 0.851 (4) |
| embed-large | 0.161 (4) | 0.247 (3) | 0.333 (3) |
| rerank-xl | 1.000 (2) | 0.679 (2) | 0.877 (3) |

Oracle scaledown and min_containers, all accepted tasks:

| arm | scaledown 10 / 60 / 180 | min 0 / 1 / 2 / 4 |
|---|---|---|
| A | 14 / 2 / 0 | 4 / 5 / 3 / 4 |
| B | 8 / 2 / 1 | 4 / 5 / 2 / 0 |
| C | 11 / 1 / 2 | 2 / 6 / 4 / 2 |

Burst tasks only:

| arm | scaledown 10 / 60 / 180 |
|---|---|
| A | 8 / 2 / 0 |
| B | 2 / 2 / 1 |
| C | 5 / 1 / 2 |

No new constant appears: 180 is chosen on 1 of 5 burst oracles in B and 2 of 8 in C.

**Oracle wall time** (single-thread solve at 1200 rps × 600 s): the worst is 778 s (arm B, burst rerank-large t1.5) and the longest attempt took 855 s. A: 667 s, B: 778 s, C: 630 s. This is about 1.1× round 5's 705 s worst case, not the ~6× feared.

**Reading.**
- The 600 s horizon plus the cap (arm A) moves max ≠ 4 (0.44) and the slow-profile template scores. It barely moves scaledown (burst 0.20), as the review predicted.
- The warm start with a warm reference (arm B) moves burst scaledown ≠ 10 from 0.20 to 0.60. It also tightens burst targets sharply (rerank-large 77–600 ms against 4–22 s in A), and the screen rejects 11 of 16 burst attempts.
- The gap bands plus sizing (arm C) accept more burst tasks (8/16) but move scaledown less (0.375) and raise the burst template_probe score (0.75).
- embed-small stays at template_probe 1.0 in every arm. The 1200 rps top peak is only ~2 L4 containers, so its oracles are 1–2 containers with max 4.
- Buffer ≠ 0 is 0 in every arm, down from 0.13–0.24 at 300 s.
- Set level: steady and diurnal give scaledown ≈ 0, so bursts would need ≥ 0.75 for the 96-task share to reach 0.25. Arm B's 0.60 (n = 5) projects to about 0.20.

**Decision: run round 6, the last under the round cap, with arm B.** B moves scaledown ≠ 10 the most. A full 96-task round is the only way to measure it beyond n = 5.
- **Ruling: round 6 uses arm B (PARAMS = V2Params(warm_start=True))** — the largest scaledown move in the probe — *cost if wrong:* B has the highest screen-reject rate, so more substitutions; with n = 5 its 0.60 may be noise.

## Round 6

**Hypothesis.** Arm B at full scale gives burst scaledown ≠ 10 ≥ 0.5 and max ≠ 4 ≥ 0.25. The set-level scaledown share is projected at ~0.2 (below 0.25), and embed-small keeps template_probe near 1.0. So round 6 measures the arm; it is not expected to reach all_pass.

**Changes vs round 5:** horizon 600, cap 1200, burst durations (30, 90), warm start, warm reference (all recorded above as Rulings).

**Result.** `dev6` (seed 1006, fingerprint `9eb61d2432a4`, head `37c4d05`). Wall 5476 s, 398 attempts: 382 rejected at the screen, 3 at validation, 2 at oracle, 11 at baselines. 96/96 slots were filled, with 6 substitutions. The worst oracle solve was 3356 s (steady embed-small t1.5, at 1200 rps × 600 s), and the longest attempt took 3585 s.

| R5 metric | value | threshold | verdict |
|---|---|---|---|
| template_probe mean | 0.696 (pass 0.802) | ≤ 0.60 | FAIL |
| fixed template mean | 0.360 | ≤ 0.30 | FAIL |
| wait_ms ≠ 0 | 0.354 | ≥ 0.25 | PASS |
| buffer_containers ≠ 0 | 0.198 | ≥ 0.25 | FAIL |
| max_containers ≠ 4 | 0.281 | ≥ 0.25 | PASS |
| scaledown_window_s ≠ 10 | 0.229 | ≥ 0.25 | FAIL |
| GPU T4 / L4 / A100 | 0.031 / 0.542 / 0.427 | ≥ 0.15 each | FAIL (T4) |
| distinct oracle configs | 62 | ≥ 40 | PASS |
| generate --check | 0 | 0 | PASS |

template_probe mean by stratum:
- scenario: burst 0.467, diurnal 0.789, steady 0.832;
- profile: embed-large 0.563, embed-small 0.824, rerank-large 0.759, rerank-xl 0.638;
- tightness: 0.6 0.651, 0.8 0.776, 1.0 0.719, 1.5 0.616.

Off-template counts by scenario (of 32 each):

| scenario | wait | buffer | max | scaledown | scaledown 10/60/180 |
|---|---|---|---|---|---|
| steady | 4 | 12 | 6 | 0 | 32/0/0 |
| diurnal | 5 | 2 | 4 | 0 | 32/0/0 |
| burst | 25 | 5 | 17 | 22 | 10/14/8 |

**By peak rate.** The realism review's rate classes:

| peak rate | tasks | scaledown ≠ 10 | max ≠ 4 |
|---|---|---|---|
| < 10 rps | 10 | 0 | 0 |
| 10–90 rps | 14 | 1 | 2 |
| > 90 rps | 72 | 21 | 25 |

21 of the 22 off-10 windows and 25 of the 27 off-4 maxima come from tasks peaking above 90 rps. The realism review finds no real window above 87 req/s.

**Reading.**
- Arm B at full scale moves burst scaledown ≠ 10 to 22/32 (0.69), and the set share to 0.229, which is the best of all rounds.
- Burst template_probe falls to 0.467.
- Almost all of the gain sits in high-rate tasks with long gaps, a combination the realism review shows no public trace contains.
- Round 6 was launched (16:50) before the coordinator's hold; it ran to completion on local CPU only.

**Decision.** This is the last round under the cap; no further full rounds. The owner chose realism option 2 (generator fix) on 2026-12-23, so the round-6 generator becomes the labelled stress stratum (see the realism section below).

## Realism fix (owner option 2, 2026-12-23)

Source: `docs/research/2026-12-23-traffic-realism-validation/report.md`. No tuning rounds are run here: the latency profiles will be re-based on measured Modal curves (lane D), and targets are calibrated from them. Sim, grade, oracle, schema and traffic.py are unchanged; every change below is in the generator (`V2Params(realistic=True)`, the new `PARAMS`) or the v2 task text.

- **Ruling 1: idle gaps ≥ 12 s only on low-rate on/off traffic** — realistic bursts are on/off traffic with peak log-U[1, 9] req/s; no real window at ≥ 10 req/s has a gap ≥ 12 s (0 of 293). The first burst starts in the warm-up and the reference is warm (arm B, kept because round 6 supported it). Gaps come from the keep-alive bands weighted 60/30/10 ([10, 10+C], [60, 60+C], [180+C, 260]), so gaps ≥ 12 s have a median of ~20–25 s (real 1–10 req/s: 25 s) — *cost if wrong:* every burst task becomes a single-container keep-alive task, which helps `template_probe`.
- **Ruling 2: steady traffic at ≥ 10 req/s is a two-level modulated Poisson process** — the level sojourn is exponential with a 10 s mean, the contrast a = √(k/λ) with k ~ U[0.5, 0.9] (cap 0.6), and the peak equals the drawn top rate. TrafficSpec has no renewal or Cox kind and traffic.py and schema are frozen, so the process is encoded as `kind="burst"` windows (about 30 per trace) and rendered honestly as rate windows. Below 10 req/s steady stays Poisson (inside the real 1–10 envelope) — *cost if wrong:* inter-arrival CV stays ~1.0, below the real p5 of 1.11, because sub-second clustering cannot be expressed with integer-second windows; IDC at 1, 10 and 60 s, peak and min ratios and lag-1 are inside. The scenario is still named "steady" while the rendered traffic kind is "burst".
- **Ruling 3: diurnal keeps its cosine form, with the within-window swing limited** (option "limit the swing", not "rename to ramp") — at ≥ 10 req/s the amplitude is A = min(0.2, √(2(I − 1)/(60 × mean))) with a target IDC-60 of I ~ U[6, 16], so peak-60s/mean ≤ ~1.2 (real p95 1.21). Below 10 req/s the low-rate swing is unchanged. The rendered formula and the base and peak are exact — *cost if wrong:* the trough and scale-down mechanism of diurnal tasks is gone at realistic rates.
- **Ruling 4: realistic peaks ≤ 90 req/s (`rate_cap_rps` 90); the round-6 generator is the labelled stress stratum (`STRESS`)** — size 0 in the confirmatory 96. An optional separate stress set (suggested namespace `v2s`, 12 tasks, one per scenario × profile at tightness 1.0) is reported separately and is not confirmatory. The label is the namespace in the task ID, so schema is untouched — *cost if wrong:* the stress results that show the high-rate decisions are not in the confirmatory set.
- **Ruling 5: the v2 task text states "Cold-start times are for a deployment that uses no GPU memory snapshots."** under the GPU table. The v1 semantics text's "300 s horizon" now renders the task's own horizon (600 s for v2b) — *cost if wrong:* none known; v1 rendering is byte-identical (snapshot test).
- **Ruling 6: Modal list prices; no spot multipliers** (`spot_frac` 0) — *cost if wrong:* GPU choice varies less, so T4's oracle share (already 0.03 in round 6) may stay below 0.15.
- **Ruling 7: `capacitybench/realism.py` computes layers 1 and 5 on dev traces** against `data/v2/realism_reference.json`. That file holds the pooled real p5/median/p95 per rate class, parsed from the notes (600-s windows), with the notes' sha256 pinned by a test; derived numbers only. Layers 3 and 4 stay as documented scripts that need the downloaded traces, and are not in pytest — *cost if wrong:* the reference numbers are rounded to 2–3 significant figures, so a window on the band edge can flip.

### Smoke draw (realism envelopes only; `devr1`, seed 903, 96 tasks = 48 cells × 2, no oracle)

Rate classes: < 1: 14, 1–10: 30, 10–100: 52, > 100: 0. Layer 5 alone found all 96 plausible; this is *not* the spec's label, which also needs Layer 1 (superseded by fix round 1 below).

| class / shape | n | statistics with ≥ 0.80 of windows inside the real p5–p95 | below 0.80 |
|---|---|---|---|
| 10–100 steady | 28 | 13/14 | iat_cv 0.00 (the integer-second limit above) |
| 10–100 diurnal | 24 | 13/14 | iat_cv 0.00 |
| 1–10 burst | 20 | 11/14 | share_ge12 0.20, n_ge12 0.50, idle_ge12_frac 0.70 |
| 1–10 diurnal | 6 | 14/14 | – |
| 1–10 steady | 4 | 11/14 | peak1, peak60, trough60 0.75 |
| < 1 burst | 12 | 9/14 | iat_cv 0.58, idc_10 0.33, idc_60 0.00, peak1 0.25, lag1 0.25 |
| < 1 diurnal | 2 | 11/14 | peak1, peak10 0.00; trough60 0.50 |

The stress generator for comparison (`devr2`, `STRESS`, 48 tasks; superseded by `devs1` in fix round 1): 28 extrapolated (> 87 req/s), 6 stress (gaps at ≥ 10 req/s), 2 time-compressed, 12 realistic. Its 10–100 bursts are inside on 0/14 statistics.

**Reading.**
- At 10–100 req/s, where all three shapes were outside, steady and diurnal are now inside on every statistic except inter-arrival CV.
- The remaining misses are in the low-rate on/off bursts: they carry more long gaps than real 1–10 req/s windows, and their IDC at < 1 req/s is lower than real.
- Both are calibration of the on/off gap and duration mix. Left for the profile re-base, since the targets depend on it.

### Profile design hooks (owner-approved design, 2026-12-23)

This is generator plumbing only. The measured profiles (rerank-std, rerank-deep, six GPUs) come from lane D, so `PROFILES_V2` and `data/v2/profiles.json` keep the four current profiles until then. Tests use stub six-GPU profiles.

- **max_containers grid** `V2_MAX_CONTAINERS = (4, 8, 16, 32)`. It is set per task via `ConfigSpace(max_containers=...)`; schema is untouched.
- **GPU menu**: whatever GPUs the profile lists. The sampler, reference family and render code have no hard-coded GPU names.
- **Spot multipliers removed entirely**: `price_multipliers`, `apply_price_multipliers` and `V2Params.spot_frac`, plus the `_meta` entries in `data/v2/profiles.json`. The sampler draws no price numbers any more, so its RNG stream differs from the one rounds 1–6 used. Those rounds' outputs stay committed with their git heads.
- **`PROFILE_SETTINGS`**:
  - embed-small: `label: easy`.
  - rerank-std: rates 5–40 req/s; p95 menu 200/350/500 ms.
  - rerank-deep: rates 2–10 req/s; p95 menu 500/750/1000 ms.
  - `nonblocking_overhead_ms` is 0 until measured.
- **Ruling: the rate range bounds the top (peak) rate of every draw.** The high branch is log-uniform on [lo, hi]. The low-rate branch is clipped into [lo, hi]. Burst peaks are log-uniform on the overlap with the on/off range [1, 9] — *why:* traffic stays inside the stated qps — *cost if wrong:* if the range was meant as the mean rate, steady and diurnal means sit up to ~20% below it.
- **Ruling: the p95 target is the menu value nearest the reference-calibrated end-to-end target** (tightness × reference p95, plus the non-blocking overhead), with ties going to the looser value. The stored (simulated) target is that value minus the overhead; render() shows the end-to-end value — *why:* tightness keeps its order while the agent sees round, realistic SLOs — *cost if wrong:* 4 tightness levels fall onto 3 menu values, and a calibrated target that snaps down can be infeasible. Acceptance rejects those, which costs substitutions.

The `devr1` smoke draw was re-run after the multiplier removal (new RNG stream; `probes/devr1_realism.json` replaced).
- Rate classes: < 1: 12, 1–10: 32, 10–100: 52. Layer 5 alone found all 96 plausible (not the spec's combined label; see fix round 1).
- 10–100 steady and diurnal: inside on 13/14 statistics (CV the exception), as before.
- 1–10 burst: 10/14 (share_ge12 0.23, share_ge30 0.77, n_ge12 0.68, idle_ge12_frac 0.68).
- < 1 burst: 9/14.
- The reading is unchanged.


### Fix round 1 (review of the option 2 commits: 0 Critical, 4 Important, 12 Minor; controller rulings in the ledger)

- **I1, target menu.** The target now snaps **up**: it is the smallest menu value ≥ the calibrated end-to-end target. This supersedes the nearest-value ruling above. A calibrated target above the menu maximum gives p95 = inf. The attempt is then rejected at the "reference" step and the slot re-draws. Tests cover N2 (at tightness ≥ 1, target ≥ the reference p95, at five mid-range reference p95 values) and monotonicity across tightness.
- **I2, realism label.** `realism.final_labels` combines Layer 5 with Layer 1, per the spec. A Layer-5-realistic task becomes stress if any of the following holds:
  - its shape × class cell has < 0.80 of windows inside on one of the 10 core statistics;
  - its class is not represented (≥ 100 real windows from ≥ 2 streams; stream counts are now in the reference JSON);
  - it is in a stress namespace (`v2s`, `devs<N>`).
- **I2, CV search, first.** What the searches covered:
  - My search: two-level MMPP with rate contrast a ∈ [0.2, 0.95], mean sojourn m ∈ {1, 2, 4, 10, 30} s and high-level time share q ∈ {0.5, 0.2, 0.05}, at 10, 15, 25, 40 and 80 req/s, plus a fine grid at 10–12 req/s (a 0.25–0.60, m 1–5, q 0.2–0.5). Within that family, every setting that brings inter-arrival CV inside (≥ 1.11 on ≥ 80% of windows) pushes IDC-1 out of its band. For example, at 15 req/s, a = 0.4 and m = 2 gives CV 1.17 but IDC-1 3.4, against the real p95 of 1.99.
  - The re-review's search, outside that family: rare, deep one-second dips at about 11 req/s give CV 1.38 with IDC-1 1.50–1.74. Both are inside, but IDC-60 is outside. At 20–80 req/s, nothing came closer than 2–5 failing core statistics.
  
  The result is that **no setting found passes every core statistic**. Rare-dip modulation fits CV and IDC-1 near 10–12 req/s but misses IDC-60. It also models traffic as one-second near-outages, which is a doubtful traffic model. My earlier statement, that no integer-second modulation can lift CV without pushing IDC-1 out of band, was too strong: the dip family is a counterexample on those two statistics.
- **Disclosure: the CV exemption.** Inter-arrival CV at 10–100 req/s is exempt from the label (`realism.LABEL_EXEMPT`), for the reasons above. It is still reported in every envelope table and is outside the real band (CV ≈ 1.0 against p5 1.11). This affects `wait_ms` and batch fill at sub-second scale.
- **Disclosure: 10–100 representation.** The 10–100 class counts as represented (≥ 100 windows from ≥ 2 streams) only through 4 Azure Functions 2021 windows as its second stream. The other 289 of its 293 windows are Azure LLM 2024.
- **I3, overhead.** `nonblocking_overhead_ms` is read per profile from `data/v2/profiles.json` (0.0 for all four current profiles, at 0.1 ms resolution). When it is non-zero, the prompt states it under the GPU table and shows end-to-end targets. The v2 `load_test` (`inspect_task_v2.load_test_v2`, tool name `load_test`) reports p95_ms plus the overhead, and `targets_met` is unchanged.
- **I4, GPU gate.** No GPU may exceed 0.5 of oracle picks, and the effective oracle GPU count 1/Σp² must be ≥ 3. The change is recorded in the spec and the prereg Deviations. With today's three-GPU profiles this needs near-equal shares (it is meant for the six-GPU menu).
- **Minors done:**
  - M1: the diurnal scenario is named "ramp" (task IDs now say `ramp`).
  - M2: rate-modulated steady renders as "Traffic (steady, rate-modulated)".
  - M3, M6: represented rule and stream counts; the truncated families string is fixed.
  - M5: the time-compressed threshold is read per class, for ramp and diurnal at any rate.
  - M8: a rate range starting above 9 req/s raises for bursts.
  - M9: the 32 docstring; spec and prereg grid records; a pruned == exhaustive test with 32.
  - M10: `replicates=2` in the set_diagnostics and search CLIs.
  - M12: render reads the overhead from data.
  - M13: stratum label by namespace.
  - Stress smoke draws use `devs<N>`.

**devr1 re-run** (seed 903, 96 tasks; the scenario rename changes task IDs and so seeds):
- Rate classes: < 1: 10, 1–10: 29, 10–100: 57.
- Final labels: 60 realistic, 36 stress. Layer 5 alone: 96 plausible.

| cell | n | core statistics failing Layer 1 | label |
|---|---|---|---|
| 10–100 steady | 28 | – (iat_cv exempt) | realistic |
| 10–100 ramp | 29 | – (iat_cv exempt) | realistic |
| 1–10 ramp | 3 | – | realistic |
| 1–10 burst | 22 | n_ge12, idle_ge12_frac | stress |
| 1–10 steady | 4 | peak10, peak60, trough60 | stress |
| < 1 burst | 10 | iat_cv, idc_10, idc_60, lag1 | stress |

**Every burst task is now labelled stress.** The on/off generator has too many long gaps at 1–10 req/s, and too little clustering below 1 req/s. Recalibrating the on/off gap, duration and rate mix is design work, left for after the profile re-base.

The stress comparison (`devs1`, `STRESS`, 48 tasks) labels all 48 as stress by namespace. Layer 5 alone gives 32 extrapolated, 6 time-compressed, 5 stress and 5 plausible.


## Sub-second dev-arm reading (plan 2026-12-24 Task 5, Step 4; a reading, not a re-tune)

No tuned parameter changed. Current profiles (no gap or handler model). Development seeds only.

- **Round 7** (`dev7`, seed 1007, git `0f5afa3`): `python -m capacitybench.tune_v2 --round 7 --subsecond default`, so `V2Params(subsecond=True)` with the decided mode (poisson + OU, from `data/v2/subsecond_fit.json`). 96 tasks, 42 substitutions, 0 empty slots, wall 1168 s on 14 workers. 17 of the 32 steady tasks are sub-second (10–25: 7, 25–50: 6, 50–100: 4); the rest are below 10 req/s and stay plain Poisson.
- **Same-top-rate arms** (`probes/subsecond_reading.py`, files in `dev7/arms/`): the 32 steady slots re-drawn with the same namespace and seed under `tick`, `gamma` and `off` (PARAMS, the current rate-modulated steady). Slot rngs depend only on (seed, slot, attempt), so the arms share task IDs, seeds and top rates; acceptance can still settle on a different attempt, so 21 of 32 task IDs are common to all four arms. The sub-second path skips the MMPP draw, so the reference index, idle multiplier and targets also differ between arms.

R5 lines (round 7):

| metric | value | threshold | verdict |
|---|---|---|---|
| Γ = max family mean (F* = template_probe) | 0.678 | ≤ 0.60 | FAIL |
| fixed template mean | 0.130 | ≤ 0.30 | PASS |
| off-template wait_ms ≠ 0 | 0.156 | ≥ 0.25 | FAIL |
| off-template buffer_containers ≠ 0 | 0.188 | ≥ 0.25 | FAIL |
| off-template max_containers ≠ 4 | 0.031 | ≥ 0.25 | FAIL |
| off-template scaledown_window_s ≠ 10 | 0.198 | ≥ 0.25 | FAIL |
| largest oracle GPU share (A100-40GB) | 0.458 | ≤ 0.50 | PASS |
| effective oracle GPUs 1/Σp² | 2.47 | ≥ 3 | FAIL |
| distinct oracle configs | 46 | ≥ 40 | PASS |
| generate --check | 0 | == 0 | PASS |

Family means: template_probe 0.678, template_probe_long 0.661, fixed_template 0.130, constant_loco 0.129, heuristic 0.082, reference_rule 0.082, random_uniform 0.032, naive 0, over_provision 0. Template_probe by scenario: steady 0.81, ramp 0.79, burst 0.43.

No plain-Poisson reference arm was run: the "off" arm is the MMPP steady (mean rate top/(1+a)), and the wait_ms = 20 comparison is against Poisson+OU and the off arm.

Oracle wait_ms = 20 share on the steady tasks, by arm:

| arm | all steady (n = 32) | steady at 10–100 req/s |
|---|---|---|
| poisson + OU (graded default) | 5/32 = 0.16 | 2/17 = 0.12 |
| tick | 8/32 = 0.25 | 5/18 = 0.28 |
| gamma (stress) | 7/32 = 0.22 | 5/19 = 0.26 |
| off (current rate-modulated steady) | 4/32 = 0.13 | 1/17 = 0.06 |

On the 21 common task IDs the oracle config equals the default arm's on 17 (tick), 14 (gamma) and 18 (off). Tick and gamma raise the wait_ms = 20 share at 10–100 req/s from about 0.1 to about 0.27: the `wait_ms` = 20 coincidence (preregistration B1) is visible, on small counts.

Realism label at 10–100 req/s steady (the iat_cv exemption no longer covers sub-second tasks): every sub-second task in every arm is stress. Core statistics below 0.80 inside: poisson iat_cv 0.00 and peak60 0.77; tick iat_cv 0.61; gamma idc_1 0.00. The off arm is realistic (iat_cv 0.00 but exempt).

Report-only diagnostics on 6 sub-second tasks of `dev7` (the first 2 per band in slot order; `reliability_audit` m = 100, `resolve_spread` n = 10, stability seeds; `dev7/arms/reading.json`):

| task | rate | oracle p̂ (95% CI) | P(≥4/5) | near-oracle configs | ceiling | re-solves changed | alt-oracle score mean / min |
|---|---|---|---|---|---|---|---|
| steady-embed-small-t1.0-k0-a28 | 20.16 | 1.00 (0.96–1.00) | 1.000 | 104 | 1.000 | 0.0 | 1.000 / 1.000 |
| steady-embed-small-t1.0-k0-a1 | 18.88 | 1.00 (0.96–1.00) | 1.000 | 104 | 1.000 | 0.1 | 0.999 / 0.994 |
| steady-rerank-xl-t1.0-k0-a19 | 28.24 | 0.91 (0.84–0.96) | 0.933 | 27 | 0.946 | 0.2 | 0.800 / 0 |
| steady-embed-small-t1.5-k0-a2 | 48.20 | 1.00 (0.96–1.00) | 1.000 | 96 | 1.000 | 0.1 | 1.000 / 1.000 |
| steady-rerank-large-t1.0-k0-a12 | 64.50 | 0.84 (0.75–0.91) | 0.817 | 42 | 0.817 | 0.3 | 0.800 / 0 |
| steady-rerank-large-t1.5-k0-a0 | 50.74 | 0.91 (0.84–0.96) | 0.933 | 108 | 0.991 | 0.5 | 0.788 / 0 |

On the three rerank tasks the oracle passes a new 5-trace set at ≥ 4 of 5 with probability 0.82–0.93, and on each of them 2 of 10 alternative oracles score 0 on the stability evaluation set. Of those 6 zeros, 2 are no-oracle re-solves (on `rerank-large-t1.0`, 2 of 10 re-solves found no passing config, scored 0) and 4 are found oracles that fail the stability set. The oracle-versus-oracle noise floor is a mean score of about 0.8 on `rerank-xl-t1.0` and `rerank-large-t1.5` (0.800 and 0.788, all re-solves found an oracle) and 0.8 on `rerank-large-t1.0` counting the no-oracle re-solves, but 1.0 over the 8 re-solves that found an oracle there; it is 1.0 on the embed-small tasks. Oracle-cost quantiles of the re-solves are within 4% of the registered oracle's cost.

## Measured-profile reading (plan 2026-12-25 Task 5; a reading, not a re-tune)

**Reading only.** No tuned parameter changed (`PARAMS` as in round 7, sub-second off). Development seeds only. The profile set {rerank-std, rerank-deep} comes from controller ruling P8. The real re-tune's profile set is an open owner decision. `data/v2/profiles.json` is not replaced. qwen3 and bge-m3 are not drawn.

- **Round 8** (`dev8`, seed 1008, git `1ec0f98`, fingerprint `b298ccee426c`): `python -m capacitybench.tune_v2 --round 8 --profiles data/v2/profiles_measured.json --profile-set rerank-std,rerank-deep`. Wall time 1336 s on 14 workers.
- **Profiles as read.** Five measured GPUs (T4, L4, A10, L40S, A100-40GB; prices include 2 CPU cores and 8 GiB). The latency tables already include the blocking overhead.
- **Non-blocking overhead.** The measured file has a non-blocking overhead per GPU but no value per profile (0–16.05 ms). The override takes the largest, rounded up to 16.1 ms (ruling in `1ec0f98`). Simulated targets are therefore the menu values minus 16.1 ms: 183.9, 333.9, 483.9 (std) and 483.9, 733.9, 983.9 (deep).
  - **This is a bias (fix round 1).** The per-GPU values are A100 16.05, T4 12.29, A10 9.49, L4 0 and L40S 0 ms. One value per profile models only A100 exactly. L4 and L40S get simulated targets 16.1 ms tighter than their real end-to-end ones: 8% of the 200 ms std target. A10 gets targets 6.6 ms tighter and T4 3.8 ms tighter.
  - The oracle GPU mix, and every R5 line computed from oracle configs, carry this bias. That is the largest GPU share, effective GPUs, distinct configs and the four off-template shares.
  - Γ and the family means are graded against the same biased targets.
  - The sensitivity below sizes the bias in part.
- **Slot structure.** Kept as designed: 2 profiles give 24 cells × 2 = 48 slots, and the cell map uses 24 cells.
- **Counts.**
  - 45 of 48 slots filled. 4 of the 45 are substitutions, all from a tighter slot to a looser tightness.
  - 3 slots are EMPTY after 15 attempts, all at t = 1.5 (steady-deep, ramp-deep, ramp-std).
  - Every "reference" rejection (168 of 251 rejected attempts) has an infinite target: tightness × the reference p95, plus the overhead, lands above the menu maximum (500 or 1000 ms). Most are at t = 1.5 (74) and deep t = 0.6 (28).
  - Adding the overhead before snapping pushes a few draws over the top. At overhead 0, 138 of 301 attempts have a finite target, against 133 at 16.1 ms. The same 3 slots stay without any finite-target attempt, so the empty slots are not caused by the overhead (sensitivity below).
  - Per (profile, scenario): std 8 steady, 7 ramp, 8 burst; deep 7 steady, 7 ramp, 8 burst.
  - R5 lines that depend on the number of tasks are read against 45 tasks, not 96. This applies most to `distinct ≥ 40`.

R5 lines (round 8):

| metric | value | threshold | verdict |
|---|---|---|---|
| Γ = max family mean (F* = template_probe) | 0.626 | ≤ 0.60 | FAIL |
| fixed template mean | 0.125 | ≤ 0.30 | PASS |
| off-template wait_ms ≠ 0 | 0.044 | ≥ 0.25 | FAIL |
| off-template buffer_containers ≠ 0 | 0.222 | ≥ 0.25 | FAIL |
| off-template max_containers ≠ 4 | 0.089 | ≥ 0.25 | FAIL |
| off-template scaledown_window_s ≠ 10 | 0.289 | ≥ 0.25 | PASS |
| largest oracle GPU share (A100-40GB) | 0.489 | ≤ 0.50 | PASS |
| effective oracle GPUs 1/Σp² | 2.76 | ≥ 3 | FAIL |
| distinct oracle configs | 33 (of 45) | ≥ 40 | FAIL |
| generate --check | 0 | == 0 | PASS |

**Family means.**

| member | mean |
|---|---|
| template_probe | 0.626 |
| template_probe_long | 0.585 |
| heuristic | 0.318 |
| constant_loco | 0.191 |
| fixed_template | 0.125 |
| random_uniform | 0.047 |
| reference_rule | 0.039 |
| naive | 0 |
| over_provision | 0 |

Template_probe passes 0.69 of tasks. Its mean by profile is std 0.58 and deep 0.67. By scenario it is steady 0.59, ramp 0.72 and burst 0.57.

**Oracle GPUs and configs.**
- Oracle GPUs: A100-40GB 22, L40S 15, L4 4, A10 3, T4 1.
- By profile:
  - std: L40S 10, A100 8, L4 4, T4 1.
  - deep: A100 14, L40S 5, A10 3.
- Oracle batch sizes: 4 (16), 16 (15), 1 (9), 32 (5).
- Oracle wait_ms is 0 on 43 of 45 tasks, and max_containers is 4 on 41.

**Sensitivity: the overhead set to 0** (fix round 1; a sensitivity, not a re-tune; `probes/measured_overhead_sensitivity.py`, `dev8/overhead_sensitivity.json`).

Method:
- The same dev8 draws are re-drawn with the overhead at 0: every attempt in the generation log, at its own seed 1008, slot index, attempt and tightness. Re-drawing at 16.1 ms reproduces the logged targets (120 of 120 checked).
- Traffic, reference and idle multiplier do not depend on the overhead; only the snapped target moves.
- Overhead 0 bounds the bias from the other side.

Results:
- **Targets.** 41 of the 45 accepted draws keep their menu step, so their simulated target is 16.1 ms looser. 4 snap one step down (350 → 200 and 750 → 500, twice each), so their target is tighter.
- **Slots.** 45 slots have a finite-target attempt at 0 ms, the same 45 as at 16.1 ms. Acceptance was not re-run, so this is an upper bound on the slots that could fill.
- **Oracles: a subset only.** Re-solving all 45 oracles would cost about 40 CPU-minutes or more (56 CPU-s per task in this run; the generation log shows 50–180 s per oracle), which is over the 20-minute budget. So the oracle mix of the full set at overhead 0 is not sized.
- Instead, the 6 accepted std draws at the 200 ms menu step at both overheads were re-solved (oracle only; 335 CPU-s). This is where the overhead is the largest share of the target.
- **Every one of the 6 oracles changes GPU:** at 16.1 ms they are L40S 5 and A100 1; at 0 ms they are A10 6.
- So on this subset the ruling does not move oracles from L40S to A100. It moves them off A10, whose real overhead is 9.49 ms, onto the faster L40S and A100.
- **What this means.** The oracle GPU mix is not robust to the overhead within its measured range. The dev8 GPU-share, effective-GPU and distinct-config lines are therefore not a reading of the measured profiles alone. A correct reading needs a per-GPU overhead (per-GPU targets), which is an owner decision.

**Oracle held-out passes (reported, never used to reject; rule 14).** 40 of 45 oracles pass at ≥ 4 of 5, mean 4.47 of 5. Histogram: 2 passes: 2, 3: 3, 4: 12, 5: 28. Round 7: 87 of 96, mean 4.71.

**Realism labels** (`capacitybench.realism`, dev traces; `dev8/reading.json`):
- **dev8:** 14 realistic, 31 stress, and Layer 5 alone calls all 45 realistic. By rate class: 1 below 1 req/s, 34 at 1–10, 10 at 10–100.
- **Cells failing Layer 1:**
  - 1–10 burst: n_ge12, idle_ge12_frac.
  - 1–10 steady: trough60.
  - 10–100 ramp: idc_1.
  - below 1 req/s burst: iat_cv, idc_10, idc_60, lag1.
- **dev7, for comparison** (sub-second on): 29 of 96 realistic. By rate class: 18 below 1 req/s, 37 at 1–10, 41 at 10–100.

Report-only diagnostics on 6 tasks of `dev8`: the first task with an oracle per (profile, scenario), in slot order. `reliability_audit` uses m = 100 and `resolve_spread` n = 10, both on stability seeds (`probes/measured_profiles_reading.py`, `dev8/reading.json`).

| task | peak rps | sim target ms | oracle GPU | oracle p̂ (95% CI) | P(≥4/5) | near-oracle configs | ceiling | re-solves changed | alt-oracle score mean / min |
|---|---|---|---|---|---|---|---|---|---|
| steady-rerank-std-t0.8-k0-a0 | 13.78 | 483.9 | A100-40GB | 1.00 (0.96–1.00) | 1.000 | 24 | 1.000 | 0.0 | 1.000 / 1.000 |
| steady-rerank-deep-t0.8-k0-a3 | 8.09 | 483.9 | L40S | 1.00 (0.96–1.00) | 1.000 | 336 | 1.000 | 0.0 | 1.000 / 1.000 |
| ramp-rerank-std-t0.8-k0-a0 | 19.97 | 483.9 | L40S | 1.00 (0.96–1.00) | 1.000 | 522 | 1.000 | 0.1 | 0.998 / 0.977 |
| ramp-rerank-deep-t0.8-k0-a7 | 2.72 | 483.9 | A100-40GB | 0.91 (0.84–0.96) | 0.933 | 8 | 0.933 | 0.7 | 0.881 / 0 |
| burst-rerank-std-t1.0-k0-a16 | 8.19 | 333.9 | A100-40GB | 1.00 (0.96–1.00) | 1.000 | 48 | 1.000 | 0.5 | 0.500 / 0 |
| burst-rerank-deep-t0.8-k0-a4 | 3.72 | 483.9 | A100-40GB | 0.67 (0.57–0.76) | 0.468 | 176 | 0.853 | 0.8 | 0.978 / 0.838 |

Every re-solve found a passing config, so no zero here comes from a re-solve without an oracle.

- **burst-rerank-std-t1.0:** the registered oracle is robust (p̂ 1.00). But 5 of 10 re-solves pick cheaper configs, at 0.475–0.527 against a registered cost of 0.548. Those configs pass only 2–3 of 5 on the evaluation set, so they score 0. The noise floor there is 0.5.
- **burst-rerank-deep-t0.8:** the registered oracle passes a new 5-trace set at ≥ 4 of 5 with probability 0.47 only. Its ceiling is 0.853.
- **The other two failures:** the 0 on ramp-rerank-deep is one re-solve that passes 0 of 5. The 0.838 is a dearer alternative that passes 5 of 5.
- **Oracle costs:** the re-solves' oracle costs are within 3% of the registered cost on the steady tasks and ramp-std. They range from −3% to +20% on ramp-deep, from −13% to −1% on burst-std (all cheaper) and from 0% to +21% on burst-deep.

**Comparison with round 7** (synthetic profiles, 4 profiles × 3 GPUs, 96 tasks, sub-second on).
- **Γ** falls from 0.678 to 0.626. It still fails 0.60, and F* is still template_probe.
- **fixed_template** stays low (0.130 to 0.125).
- **Effective oracle GPUs** rise from 2.47 to 2.76. There are 5 GPUs now and L40S takes a third of the oracles, but A100 still holds 49%. It is still below 3.
  - These numbers carry the overhead bias above. On the 200 ms subset, overhead 0 turns 6 L40S/A100 oracles into A10.
  - So neither the A100 share nor the effective-GPU FAIL can be attributed to the measured latency curves alone.
- **Off-template shares:** wait_ms falls from 0.156 to 0.044, because no task is sub-second here. buffer_containers rises from 0.188 to 0.222, max_containers from 0.031 to 0.089, and scaledown_window_s from 0.198 to 0.289, which now passes.
- **Distinct oracle configs:** 33 of 45 against 46 of 96. The share is higher, but the absolute count fails a threshold sized for 96 tasks.
- **Filling slots is harder:**
  - The menus (std 200/350/500 ms, deep 500/750/1000 ms) leave no target for many t = 1.5 and deep t = 0.6 draws.
  - The overhead adds to this only at the margin: 5 more finite-target attempts at 0 ms, and the same 3 empty slots.
  - The measured T4 and L4 are slow at the targets: deep T4 is 918 ms at batch 1.
  - 3 slots are empty and 4 are substituted. Round 7 had no empty slot and 42 substitutions.
- **Robustness:** two of the six audited tasks (both burst) show the fragility seen on the rerank tasks in round 7, more strongly. A noise floor of 0.5 from cheaper fragile re-solves, and an oracle with P(≥4/5) = 0.47.
- **Realism:** the share labelled realistic is similar (0.31 against 0.30). Almost all tasks are at 1–10 req/s, because both profiles' rate ranges are low (std 5–40, deep 2–10).
- **Caveat:** whether any of this carries over to the real re-tune depends on the profile set, which the owner has not chosen.

**Note (fix round 1, Minor 1; no code change).** `prompts_v2.py:176-178` and `inspect_task_v2.py:95` call `nonblocking_overhead_ms(task.profile)` without a profiles path. For a profile that is not in `data/v2/profiles.json`, which includes every measured profile, they silently get 0.0. A measured-profile task served to an agent would then show an end-to-end target and latencies off by the overhead, with no error. This must be fixed (the path, or a per-GPU overhead, carried to the prompt and Inspect paths) before measured tasks reach an agent.

**Sensitivity: the pooled overhead** (validation prerequisites Task 7, 2026-12-26; a sensitivity, not a re-tune; `analysis/overhead_sensitivity.py`, `data/v2/overhead_estimate.json`). It supersedes the subset run above, which re-solved 6 oracles at 0 ms only.

Method:
- The shipped overhead is now one pooled, unclipped constant: the mean of the five per-GPU differences O1 − O3 gap, 4.10 ms, shipped as 4.2 ms (clipped at 0, rounded up to 0.1 ms) in `data/v2/profiles_measured.json`. Its 95% t interval over the 5 GPU values is −10.9 to +19.1 ms. Each GPU has 1 O1 and 1 O3 container, so per-GPU intervals cannot be estimated.
- All 45 accepted dev8 draws were re-drawn at c = 0, 4.2, −10.9 and 19.1 ms (same seed 1008, slot index, attempt and tightness; only the snapped target moves), and every oracle was re-solved (oracle only, no acceptance): 180 solves. c = 16.1 ms uses the stored dev8 oracles; the redraw at 16.1 ms reproduced all 45 stored targets.
- Run: 8 workers, 69.4 min wall, 396 CPU-minutes (`/usr/bin/time`: 23,466 s user, 310 s sys). The load average was 20–52 on 14 cores from other work, which inflated CPU time per solve about 4× over a quiet single-task check (28 CPU-s per solve). The CPU caps were raised by the controller (60 → 150 → 400 CPU-min, $0).

Results:
- **The oracle GPU changes on 26 of 45 tasks somewhere on the grid.** Against the shipped 4.2 ms: 3 tasks at 0 ms, 14 at 16.1 ms, 15 at 19.1 ms and 14 at −10.9 ms.
- **Oracle GPU mix** (null = no config passes ≥ 4 of 5 oracle seeds at a finite target; such a draw would be rejected and re-drawn):
  | c (ms) | A100-40GB | L40S | A10 | L4 | T4 | null |
  |---|---|---|---|---|---|---|
  | −10.9 | 18 | 16 | 8 | 0 | 0 | 3 |
  | 0 | 20 | 12 | 8 | 2 | 0 | 3 |
  | 4.2 (shipped) | 21 | 12 | 9 | 2 | 0 | 1 |
  | 16.1 (dev8 as drawn) | 22 | 15 | 3 | 4 | 1 | 0 |
  | 19.1 | 21 | 16 | 3 | 4 | 1 | 0 |
- The 16.1 ms column has 0 null draws by selection: it holds the stored oracles of accepted draws, while the other columns are re-solved without acceptance.
- The effective lower bound is 0 ms, since the shipped rule clips at 0: the −10.9 ms column describes a draw the pipeline cannot produce, and the conclusion holds from the upper side alone (14 changes at 16.1 ms, 15 at 19.1 ms).
- The 200 ms std tasks move between A10 (c ≤ 4.2) and L40S or A100 (c ≥ 16.1), as in the subset run. A smaller c snaps some draws down a menu step (350 → 200 and 750 → 500 ms); 3 of them have no oracle at c ≤ 0 and 1 (steady-std-t0.8-k1-a0, 200 ms) at 4.2 ms.
- **What this means.** The dev8 GPU-share and effective-GPU readings depend on an overhead known only to about ±15 ms. A point value cannot fix that; the echo probe (`plan.probe_plan("echo")`, about $1.31 per session, owner go-ahead needed) is what would narrow it or separate the GPUs.

**Resolved (Task 7):** the reader note above. `prompts_v2.render` and `inspect_task_v2.load_test_v2` now raise `ValueError` for a profile that is not in `data/v2/profiles.json`, instead of returning 0.

## Frozen (spec 10 step 4, 2027-01-01)

The generator is frozen at the `dev10` configuration. Nothing in the code or settings changed after `dev10` (`results/v2/tuning/rounds.jsonl`, last row).

- **Configuration:** fingerprint `aa80664afab82eb3da7d43692ed8765930409a592fb0127e07352a14287f6f5a`. Profiles `data/v2/profiles_v2b.json`, profile set rerank-std, rerank-deep, rerank-qwen3-std, embed-bge-m3-k8, sub-second traffic `default`. It was read at git head `6af657a`.
- **The `dev10` reading** (seed 1010, 4 replicates, 192 slots):
  - 162 tasks were accepted and no cell is empty. 0 error attempts, so there is no `dev10b`. `generate --check` exits 0.
  - Γ = 0.5435 (F* = template_probe), within the 0.60 bound, so F4 does not apply. The fixed template scores 0.1964.
  - R5 is reported only. Two lines fail: the off-template share for wait_ms is 0.0000 and for max_containers is 0.1173 (bound ≥ 0.25). The other lines pass. Under the preregistration there is no re-tune.
- **Replicates** (`data/v2/replicates.json`):
  - cell fill is 26 cells at 1.0, 15 at 0.75, 6 at 0.5 and 1 at 0.25;
  - Σ_c (1 − max(f̂_c, 1/8))² = 3.0 > 2, so **R = 3** (`profile_settings.choose_replicates`);
  - expected empty cells are 3.0 at R = 2 and 1.41 at R = 3;
  - the MDE, reported only (`v2_report.mde(0.44, 48, R·0.844, 0.25, 0.05/3)`), is 0.176 at R = 2 and 0.156 at R = 3.
  - The scored draw has 144 slots.
- **Arms rehearsal** (`dev10/rehearsal/`, all 10 arms on the 162 oracle answers, exit 0):
  - identity keeps 162 of 162;
  - the ±10% latency arms on L40S and A100-40GB keep 138–153;
  - the arrival arms keep 147–157, with 20 sub-second tasks changed;
  - the +45/+90 ms arms of `sensitivity.py` read model logs only, so they first run at the scored-run analysis.
- **Scored seed:** the drand round is named in the freeze commit (spec 10, "The scored seed").
