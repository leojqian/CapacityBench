# Task 07 review: planner gap check (3a87e83 → 6c39f4b)

Reviewer: independent, clean context. Changed nothing in the repo. My scratch scripts are `<scratchpad>/rv07_*.py`, and their outputs are `rv07_b2.json` and `rv07_b3.json` in the same folder. Every number below comes from a command run in this session with `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<worktree cb-t07> <venv python> <script>`. I did not re-run the full suite.

**Spec: ✅** The variants, data, measures and rule match `docs/tasks/07-planner-gap-check.md`. The five rulings are sound.

**Quality: Approved.** I found no code defect. The two Important findings are about how to read the decision and what to disclose about it. Neither asks for a code change.

## Spec compliance, point by point

| Item | Verdict | Evidence |
| --- | --- | --- |
| F_g quantile: clipped log-t, `t_crit(df, alpha=2(1-q))`, `min(n,19)` | ✅ | `analysis/planner_gap_check.py:55-70`. `t_crit` is the two-sided critical value (`v2_report.py:253`), so `alpha=2(1-q)` gives the q-quantile for q > 0.5. Clipping is monotone, so clipping the raw quantile is correct. Independent check: 2×10^7 Monte Carlo draws on the task's own gap model agree within 0.011 ms: 82.040 vs 82.044 at p90, then 75.011/78.891/82.643/90.284/91.272 against 75.013/78.896/82.646/90.291/91.283 at n = 1/2/4/16/19. All 41 tasks share one gap model. |
| V0 identical to `analytic.queueing_planner_v2` | ✅ | `choose` (`:89-98`) mirrors `ranked_v2` (cheapest feasible first, by cost then rank; otherwise by p95, cost, rank). I checked it on all 41 real tasks, not only the fixtures: V0's choice in `summary.json` equals `queueing_planner_v2(task, 1.1)` on 41 of 41. |
| Fallback by the variant's own p95_v | ✅ | `:97`. V0 finds a feasible config on 40 tasks, V1 on 35, V2 on 38. |
| n = `_containers_needed`, with the median gap | ✅ | `:76`. `_gpu` adds the median, so capacity, fill and n all use it. |
| Scoring: `grade.evaluate` on `derive_seed(task_id,"gapcheck",i)` | ✅ | `:142-143, 162`. |
| Oracle re-simulated on the same traces | ✅ | `:184`. |
| Controls: `model_copy(update={"gap_model": None, "gap_sha256": {}})` | ✅ | `:199`. |
| Bootstrap: cells, 10,000 resamples, `default_rng(0)`, sorted, 10th percentile, linear | ✅ | `:109-124`. The resampled statistic is the pooled task mean (sum of the drawn cells' sums ÷ their counts), as the spec asks. Independent check: my vectorised version with the same rng gives the same 0.00168. Bounds over 200 other rng seeds run from 0.0006 to 0.0033 and are all > 0, so the bootstrap's Monte Carlo noise does not decide the outcome. |
| Tie "within 0.01" inclusive, V0 → V1 → V2 | ✅ | `:131`. |
| No held-out seed simulated in the measures | ✅ | AC-4 test plus a code read. `measure` reads only `validation_seeds` and the gapcheck seeds. |
| Scope stop (handler_model, straggler_p > 0) | ✅ | `:146-150`, called in both `main` and `measure`. |
| Outputs: JSON fields, `--limit` written to `smoke/`, no absolute paths | ✅ | `git_head` 7b8af2a, `limit` None, profiles sha256 matches. |
| Registered files and `analytic.py` unchanged; one appended Deviations row | ✅ | The diff touches only the script, the test, `results/v2/planner_gap_check/*` and one `+|` line in the preregistration. |

### Rulings in 7b8af2a
1. **Commit order (code, then results, then row).** Sound: `git_head` names the code that produced the results.
2. **The control false-pass set is V0's own top 20 on the control.** Defensible, because it is the same measure applied to the control. The cost: 0.818 and 0.456 compare different sets of configs (see Minor 1).
3. **Only cells with tasks are bootstrapped.** Sound, and it made no difference here: all 12 cells have tasks.
4. **The tie margin is inclusive.** Sound, and it leans toward the simpler variant, as the rule intends.
5. **A log-normal gap uses the normal quantile.** Sound (it matches `sim.gap_table`'s other family). The path is unused here.

### Deviations row (`docs/v2/preregistration.md:1000`)
I checked every number in the row against `summary.json`, and all match:
- S: 0.0811 / 0.1261 / 0.0612; bound 0.0017.
- Choices that differ from V0's: 23 and 8.
- n over the top-20 sets: 541/203/46/8.
- False-pass rates: 653/798, 308/324, 575/665; top 5: 0.885/0.940/0.920; controls: 365/800 and 0.375.
- Validation sensitivity: 0.1148/0.1768/0.0984, bound 0.0161.

The devg1 exposure sentence matches the spec review (`spec07-review.md:112`). The one inference is labelled ("Inference, not tested here").

## Findings

### Critical
None.

### Important

**I1. The V1 decision depends on the draw of the 5 scoring traces. On two other independent sets of 5 fresh seeds, the same rule keeps V0.**
- Where: the outcome recorded in `docs/v2/preregistration.md:1000` and `summary.json` `decision`.
- What I ran (`rv07_alt.py`): the stored choices of V0, V1 and V2, and the oracle, on `derive_seed(task_id, "rvcheck", i)` for i = 0–4 and for i = 5–9. Both runs went through `grade.evaluate`, with the rule unchanged.

| Seed set | S_V0 | S_V1 | S_V2 | v* | bound | decision |
| --- | --- | --- | --- | --- | --- | --- |
| gapcheck (the registered set) | 0.0811 | 0.1261 | 0.0612 | V1 | +0.0017 | V1 |
| alternative set 1 (rvcheck 0–4) | 0.130 | 0.152 | 0.062 | V1 | −0.0036 | V0 |
| alternative set 2 (rvcheck 5–9) | 0.128 | 0.153 | 0.088 | V1 | −0.0163 | V0 |

- Why: only 9 of 41 tasks have a nonzero paired difference (6 positive, 3 negative). They sit in 5 cells: steady-t0.6 +0.263, ramp-t0.6 +0.183, steady-t1.0 +0.164, steady-t1.5 −0.108, ramp-t1.0 −0.081. Several of those tasks pass at exactly 4 of 5.
- What still holds: V1 has the highest S on all three seed sets. Only the bootstrap step flips.
- Scope: this is not a compliance issue. The rule fixes the seeds and says nothing else changes the decision, so the logged decision is V1.
- Failure scenario: the follow-up that puts V1 into `analytic.py` is read as a robust improvement when it is a coin-flip-level adoption. Each later re-run (the decision is provisional while `profiles_rebuilt.json` can change) could flip it.
- Recommendation: tell the owner. If the row or the follow-up row gets a sentence, label it a post-hoc sensitivity, as was done for the validation seeds.

**I2. V1 helps as a generic extra margin, not by modelling the slow-container tail. The planner's main error on gap tasks is elsewhere.**
- Facts (`rv07_const.py`): I re-simulated V0's choice on the gapcheck traces after replacing the log-t gap with a constant gap at the median (scale 1e-9).
  - V0's pass rate rises only from 0.098 to 0.171.
  - The median ratio of simulated to predicted p95 is 1.76 with the log-t gap and 1.79 with the constant gap.
  - So the gap's spread, which is all that V1 and V2 model, accounts for a small part of the miss. Simulated p95 is about 1.8 × the planner's prediction even with no spread at all.
- Inference: V1's fixed +10.7 ms makes some underpredicted cheap configs infeasible and pushes choices to pricier ones. That works like a margin increase, and changing the margin is the owner's call under the spec. V2's terms are smaller at the observed n (1–4), so it removes fewer of them, and it scores worse than V0.
- The row's headline "gains a slow-container term" is accurate as a description of the variant. But the row's labelled inference ("the slow-container term is one source of planner error … not the whole of it") can now be stated more strongly, with evidence: most of the error comes from the median-gap queueing path. The mechanism is under B1/B4 below.
- Recommendation: give this to the owner before the `analytic.py` follow-up. Whether queueing_v2 is a fit comparator for gap tasks is the real open question; see B3.

### Minor

**M1. The control comparison uses a different config set.** `analysis/planner_gap_check.py:199-202`. Under ruling 2, the control's false-pass rate (0.456) is measured on the control's own V0-feasible top 20, which are cheaper configs than the gap task's top 20. So "0.818 vs 0.456" mixes two effects: the gap's effect on outcomes and a different config set. The row's parenthetical ("each task with `gap_model` removed, same traffic, seeds and targets") does not say the configs differ. A clause would fix it. A direct number for comparison: V0's own choice on the control passes 4 of 5 on 0.585 of tasks (`rv07_ctl.py`), against 0.098 on the gap tasks.

**M2. The row quotes V2's spec range (+3.7 to +19.0 ms), but the realised n is 1–4.** So the terms actually applied were at most +11.3 ms (n = 4). That deserves a clause, since it bounds what V2 could do.

**M3. The row is dated 2026-12-31, but the commit is 2026-12-30 19:51 −0500.** That is 00:51 UTC on 12-31. Check which convention the preregistration uses. The neighbouring rows are dated 2026-12-30.

**M4. The slot table's rejection counts include speculative attempts, and `summary.md` doesn't say so.** The implementer's report flags this. `summary.md`'s slot table has no note, so a reader may misread "rejections" for accepted slots.

## Plausibility: bug or real?

**Real. The scoring path is sound, and I reproduced the low scores independently.** The low scores are a true weakness of queueing_v2 that the median gap makes much worse. The script did not cause them.

### B1. Independent recomputation on 3 tasks
`rv07_b1.py` uses `analytic.queueing_planner_v2`, `traffic.arrivals`, `sim.simulate(..., trace_seed=s)` and `sim.meets` directly, not `grade.evaluate`. It matches the script's rows exactly on all three tasks (config, passes, mean cost to 4 decimals):

| Task | V0 choice (pred p95 / target) | V0 simulated p95 on the 5 traces | Fails | V0 cost | Oracle passes, cost |
| --- | --- | --- | --- | --- | --- |
| steady-t0.6-k2-a0 (steady, 5 rps) | L4 b16 w0 min1 buf0 max4 (286.5 / 436.1) | 665, 649, 588, 616, 569 | p95 on 5/5 (served 1.000; idle 0.04–0.05 ≤ 0.52) | 0.1500 | 5/5, 0.1914 (p95 320–370) |
| ramp-t1.5-k2-a2 (diurnal 22–27 rps) | A10 b16 min2 max8 (232.0 / 286.1) | 648, 607, 447, 668, 535 | p95 on 5/5 | 0.5339 | 5/5, 0.7825 (p95 192–227) |
| burst-t1.5-k1-a2 (burst 0.02→6.9 rps) | A10 b16 min1 buf0 max4 (230.6 / 286.1) | 411, 426, 433, 384, 423 | p95 on 5/5 | 0.1914 | 5/5, 0.3620 (p95 213–248) |

Across all 41 tasks, V0's failing traces fail on p95 152 times and on idle 12 times. Served fraction never fails. The oracle's failures on the scoring traces are all p95 (39 traces).

**Mechanism** (`rv07_mech.py`): the same configs, run as the control (no gap), give p95 254–306, 147–266 and 139–161. With the gap fixed at its median, they give 590–626, 445–632 and 398–438, almost the same as the log-t gap. On steady-t0.6, one container serves the whole run:
- The autoscaler's target is ceil(outstanding / 16), so with B = 16 it never starts a second container.
- The median gap adds 71 ms to every batch. L4's batch-1 time goes from 77 to 148 ms, so utilisation rises from about 0.39 to about 0.74.
- The p95 wait goes from about 75 to about 240 ms.

The planner's p95 is fill + s + max(q95, resid):
- q95 comes from Erlang C over k = max_containers = 4 servers. With 4 servers it is negligible.
- resid ≈ s·(1 − 0.05/ρ) ≈ 138 ms.
- That gives 286 ms. The simulator's single loaded server gives about 600.

The planner has this flaw without the gap too, but there it passes more often: its predicted 144 ms against a simulated 270 ms still meets the 436 ms target. That last point is an inference from the control numbers; I did not test the flaw separately. Whatever its cause, it lives in a registered file and is outside spec 07's scope.

### B2. Is the scoring path sound for fresh seeds, and is the oracle's 68% a selection effect?
- **Code path.** `grade.evaluate` → `_trace` (no stored `trace_sha256` for a fresh seed, so no hash check and no fallback; the arrivals are still `arrivals(traffic, seed)`) → `_check_tables` (no `gap_sha256` entry, so it skips) → `simulate(..., trace_seed=s)` → `gap_table(gm, s)`, keyed by the same seed, with warm-up at the 60 s default. That is the same path the validation seeds take, minus the hash checks. My direct `sim.simulate` path reproduces the script's numbers exactly. No silent fallback exists: `sim` raises if a gap task arrives without `trace_seed` (`sim.py:191-192`).
- **Oracle pass rates by seed set** (`rv07_b2.py`):

| Seed set | per-trace pass | ≥ 4 of 5 |
| --- | --- | --- |
| oracle seeds | 0.912 | 1.000 |
| validation seeds | 0.932 | 1.000 |
| gapcheck seeds | 0.810 | 0.683 |
| 10 more fresh seeds | 0.834 | 0.780 (first 5), 0.707 (second 5) |

- **Selection effect.** The oracle is the cheapest config that passes 4 of 5 on its own seeds, and acceptance then requires 4 of 5 on validation. So it sits at the border by construction, and both of its selection sets read high. The gapcheck seeds are typical fresh seeds: 0.683 falls within the 0.71–0.78 of the other fresh sets (standard error about 0.07 at n = 41).
- **Not gap-specific.** The same drop appears without a gap: on dev8 rerank-std (no gap model), the oracle passes 4 of 5 on fresh seeds on 0.739 of tasks.

### B3. Comparator baseline on gap-free rerank-std
`results/v2/tuning/rounds.jsonl` and the dev8 `diagnostics.json` report no queueing_v2 score (they report the template families). So I computed it with `rv07_b3.py`: `queueing_planner_v2(task, 1.1)` at HEAD, on the 23 dev8 rerank-std tasks (no gap model; `profiles_measured.json`; this includes the rerank-std tasks), scored pass × min(1, oracle cost / choice cost) with the oracle re-simulated on the same seeds.

| Task set (seeds) | S_queueing_v2 | pass | burst | ramp | steady |
| --- | --- | --- | --- | --- | --- |
| dev8 rerank-std, no gap (validation seeds) | 0.275 | 0.304 | 0.125 | 0.260 | 0.440 |
| dev8 rerank-std, no gap (fresh gapcheck seeds) | 0.268 | 0.304 | 0.125 | 0.256 | 0.420 |
| spec 07 gap tasks, V0 (gapcheck seeds) | 0.081 | 0.098 | 0.000 | 0.071 | 0.182 |
| spec 07 gap tasks, V0 (validation seeds) | 0.115 | 0.146 | – | – | – |

- On dev8, failures are p95 49 times and idle 31 times.
- Answer: **both**. The planner is already weak on gap-free rerank-std: about 0.27, and 0.125 on burst. The gap cuts it by about 3×, to 0.08–0.12.
- A direct same-task contrast: V0's choice passes on 0.585 of the controls against 0.098 of the gap tasks. That sharp extra drop is the median-gap queueing effect in B1, not the tail.
- Caveats: dev8 uses the measured profile, not the rebuilt one, and its tasks were drawn under older generator code. The analytic code is HEAD's.

### B4. Why every variant scores 0 on burst
The failing target is **p95** on all 16 burst tasks (served is always 1.000). V0's burst choices fall into three groups, all with max 4:
- **B = 4, min 0, buf 1** (6 tasks): p95 of 1.7–7.3 s, a cold-start mechanism.
  - Example: `burst-t0.8-k3-a4`, A10 (cold start 8,636 ms), base 0.036 rps, peak 6.68 rps, bursts at −39, 28 and 100 s. Predicted p95 is 121.6 against a 136.1 target, with n = 1.
  - The pool falls to 0 between bursts. The buffer counts only while a request is outstanding (AGENTS rule 4), and scaledown is 10 s.
  - So each burst begins with containers cold-starting (started at 28.1 s, ready at 36.7 s). 13–16% of requests wait more than 1 s, and the p95 wait is 5.9–6.7 s.
  - The planner adds no cold term, because its condition `min + buf < n` reads 1 < 1, which is false. The gap plays no part: the control gives the same 6.06–6.90 s.
- **B = 16, min 1, buf 0** (5 tasks): p95 of 323–827 ms. This is the single-container mechanism of B1.
  - Example: `burst-t1.5-k3-a3`. One container serves the whole run, because ceil(outstanding/16) = 1.
  - The gap raises A10's batch-1 time from 48 to 119 ms, so ρ at a 5.3 rps peak goes from about 0.25 to about 0.63. The p95 wait rises from about 40 to 121–134 ms.
  - Simulated p95 is 334–374 against a 286.1 target; the control gives 124–131.
- **B = 1** (5 tasks): p95 of 129–930 ms, varying by trace. This is my inference, not checked per trace: ρ ≈ 0.8 on one warm A10 at peak, plus scale-up cold starts from buf 0 or 1.

V1 and V2 cannot fix any of the three groups. A +4 to +11 ms term does not reach a miss of 1.5–50×, and V1 and V2 only remove configs from V0's feasible set. The burst cells therefore contribute zero difference to the rule.
