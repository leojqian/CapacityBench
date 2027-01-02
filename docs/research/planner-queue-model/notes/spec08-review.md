# Review: spec 08, planner fixes (`docs/tasks/08-planner-fixes.md`, untracked on `task-08-planner-fixes` at 6c39f4b)

Reviewer: independent, clean context. I changed nothing in the repo, spawned no agents and spent nothing on Modal or the network. I did not draw or simulate anything in namespace `devg3` or with rng seed 3003.

**How I ran things.** Each number below comes from a command run in this session as `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<worktree cb-t08> <venv python> <script>`. The scripts are in `<scratchpad>/`:

| File | What it is |
| --- | --- |
| `rv08_analytic_fixed.py` | Prototype of the spec's F1 and F2, written literally from the spec text. Flags let me switch each fix on or off. |
| `rv08_analytic_f1b.py` | An alternative to F1 that I tried; see C1. |
| `rv08_hand.py` | The conftest HAND GPU at steady loads, predicted p95 against simulated p95. |
| `rv08_p1.py` | Planner choice before and after the fixes on the 41 devg2 gap tasks (spec 07's gapcheck seeds) and the 23 dev8 rerank-std tasks (validation seeds). Output: `rv08_p1.json`. |
| `rv08_p2.py v1` and `rv08_p2.py deep` | The same on the 24 v1 tasks and the 22 dev8 rerank-deep tasks, on **validation** seeds. I never touched held-out seeds. Outputs: `rv08_p2_v1.json` and `rv08_p2_deep.json`. |
| `rv08_p3.py` | Statistics over every config of every task: where k_q lands, how often the fallback fires, and in which direction predictions move. |
| `rv08_p4.py` | Whether the cold term that F2 adds is warranted, checked on the 4 cheapest base-feasible configs it changes per task. Output: `rv08_p4.json`. |
| `rv08_f1b_pts.py` | Prediction error at the base planner's own choice. |
| `rv08_repo/` | A scratch copy of the repo with the prototype `analytic.py` swapped in, used to run the existing tests. |

**Exposure disclosure (read before relying on the "adopt whatever scores do" rule).** This review computed the fixed planner's scores on devg2, on dev8 rerank-std and rerank-deep, and on the v1 validation seeds. They are in this file. Anyone who reads it is no longer blind to the fixes' effect on those sets. Only `devg3` is still clean.

**Verdict: Revise.** F2 is well diagnosed and, as specified, faithful. F1 is not: it swaps an under-prediction for a larger over-prediction on the profiles where batching pays. It pushes the planner toward B = 1, where the planner has no model of the simulator at all. And it breaks three existing tests that encode accurate predictions. The adoption guard as written cannot catch any of this.

## Headline numbers (reviewer probes, descriptive)

Scores are pass × min(1, oracle cost ÷ choice cost), with the oracle re-simulated on the same seeds. "Ratio" is the median simulated p95 ÷ the predicted p95 at the planner's choice.

| Set (seeds) | base S | F1 only | F2 only | F1+F2 (spec) | ratio p10–p90, base → F1+F2 |
| --- | --- | --- | --- | --- | --- |
| devg2 gap tasks, 41 (gapcheck) | 0.081 | 0.211 | 0.098 | 0.247 | 1.07–33.7 → 0.85–1.98 |
| dev8 rerank-std, 23 (validation) | 0.275 | 0.329 | 0.275 | 0.295 | 1.00–13.3 → 1.00–3.26 |
| dev8 rerank-deep, 22 (validation) | 0.380 | **0.278** | 0.416 | **0.313** | 0.93–3.82 → 0.81–2.55 |
| v1, 24 (validation, not held-out) | 0.484 | **0.414** | 0.589 | 0.519 | 1.00–2.43 → 0.94–1.69 |

How to read the table:
- F2 helps or is neutral on all four sets.
- F1 helps on the gap tasks. It hurts on rerank-deep and v1, which are the sets whose latency curves are sublinear in batch size.

Per-scenario scores and ratios for devg2 and dev8 are in `rv08_p1.py`'s printed output.

On the devg2 burst tasks, F1 alone moves the ratio median from 2.84 to 15.5: it pushes choices into cold-start configs. F2 then removes them, giving 1.68.

## Critical

### C1. F1 does not match the simulator: it models a batched container as a request-level M/M/k_q queue

- **Where.** Spec lines 9 and 29–33; `analytic.predict_v2` (`capacitybench/analytic.py:252-255`).
- **What the simulator does.** A free container takes `min(queue, B)` requests at once (`sim.py`, BATCH_DONE and CONTAINER_READY: `take = B if len(q) >= B else len(q)`). So a backlog drains in batches.
- **Why the model fails.** The queue term drains at `k_q · mu`, where `mu = be/s(be)` is the rate at the *mean* effective batch. That holds only where s(b) is close to linear in b, as with rerank-std plus its 71 ms gap. Where s(b) is sublinear (v1, rerank-deep, A100/L40S, the HAND fixture), a single container absorbs its queue into the next batch, and the M/M/1 tail at the mean batch overstates the wait several-fold.
- **Why the old planner was close there.** The residual term, which already uses `round(L_peak)`, carried the queue wait. F1 replaces it with a term that is too large.

**Evidence 1: the HAND fixture (`rv08_hand.py`).** Config B16 at wait 0 (and wait 20), min 1, buf 0, max 8; simulated on 5 fresh seeds:

| rps | base pred | F1 pred | simulated p95 |
| --- | --- | --- | --- |
| 5 | 190.0 | 560.5 | 193–197 |
| 8 | 193.8 | 1486.3 | 201–205 |
| 15 (wait 20) | 214.7 | 1167.2 | 249–253 |

The base planner was accurate here. F1 is 3–7× high.

**Evidence 2: the spec's own examples** (base choice; base prediction / F1+F2 prediction / simulated p95):
- steady-t0.6-k2-a0: 286.5 / **1692.0** / 568–665. F1 overshoots by 2.5–3×.
- burst-t1.5-k3-a3: 228.4 / **922.0** / 323–374.

**Evidence 3: existing tests fail with the prototype** (`rv08_repo/`, `pytest tests/test_analytic.py`):
- `test_predict_v2_wait0_low_load_batch_near_one`: 560.5 against an expected 190.
- `test_residual_service_grows_with_load_and_fades_with_wait`: 525.6 against 310.
- `test_queueing_planner_v2_deterministic_no_oracle_no_simulator`: on `tiny_task` (5 rps, target 600 ms) no config is predicted feasible at margins 1.5 and 2.0, so the planner falls back to B = 1 with idle 0.147 against a 0.05 budget.

These tests encode predictions that match the simulator (see Evidence 1).

**Evidence 4: B = 1 bias.**
- At B = 1, `L_peak` counts the many containers being started (cold-starting ones included), so k_q is large and q95 ≈ 0. F1 penalises B > 1 and leaves B = 1 untouched.
- B = 1 choices:

| Set | base: choices (failing) | F1+F2: choices (failing) |
| --- | --- | --- |
| dev8 rerank-std | 8 (8) | 10 (10) |
| devg2 | 8 (7) | 11 (9) |

- Examples:
  - devg2-burst-t0.8-k3-a4: F1+F2 picks A10 B1 min1 buf0. It predicts 119.0; simulated 232–590 against a 136.1 target.
  - v1 burst-embed-small-t1.0-a0: base passes with L4 B4 min1 (score 1.0). F1 picks T4 B1 and fails, with p95 1.4–6.9 s.
  - v1 steady-embed-small-t1.0-a1: base passes (0.678). F1 picks A100 B1 min0 and fails the idle budget on 5 of 5.

**Evidence 5: direction of change.** Over every config (`rv08_p3.py`), the fixes never lower a prediction. They raise one on 146,744 of 466,416 configs (devg2), 73,231 of 254,556 (dev8) and 21,588 of 114,840 (v1). So the feasible set only shrinks, and on sublinear profiles it shrinks onto exactly the blind spots: B = 1 and idle.

**Fix.**
- Do not adopt F1 as written.
- Option (a): adopt F2 alone in this spec and move F1 to its own spec with a fidelity gate (see I1).
- Option (b): redesign F1 so it is faithful to bulk service. One candidate I tried (`rv08_analytic_f1b.py`) keeps C = Erlang C(k_q, peak/mu) but drains at the full-batch rate: denominator `k_q · 1000·B/s(B) − peak`. Results:
  - It reproduces the base prediction exactly on every HAND case above.
  - It gives 717 and 385 on the spec's two examples (simulated 568–665 and 323–374).
  - It under-predicts ramp-t1.5-k2-a2: 232 against 446–668.
  - At the base choice, median |log(sim/pred)| for devg2 burst / ramp / steady is 0.47 / 0.50 / 0.19 for F1b, 1.03 / 0.64 / 0.23 for F1 and 1.04 / 0.68 / 0.19 for base.
  - It is one candidate, not a finished fix. Whatever form is chosen must pass the fidelity gate before adoption.

## Important

### I1. "Adopted on mechanism grounds, whatever scores do" guards against the wrong risk and removes the only check that would catch C1

- **Where.** Spec line 16.
- **The risk it guards against.** No v2 scored task or model output exists, so model results cannot steer the comparator. The real risk is a fix that is mechanistically wrong in some regime, as F1 is. Under the rule, no measurement can reject it.

**What is needed:**
1. **Freeze the code before any measurement.** Write the exact diff into the spec, as a code block, and record its sha256. Forbid any change to the fix after the first diagnostic is computed; another change means a new spec. As written, the k_q formula is prose, and the implementer will see the diagnostics while writing it.
2. **Pre-register a fidelity criterion, not a score criterion.** It is decided on prediction against simulation, before any score is computed. For example:
   - (i) HAND-fixture steady cases (the `rv08_hand.py` grid) within ±15% of the simulated median;
   - (ii) on a fixed config sample (say, the 20 cheapest base-feasible configs per dev8 task, rerank-std and rerank-deep, validation seeds), the median |log(sim/pred)| per scenario must not get worse.

   A fix that fails stays out, whatever it does to scores. This is the "mechanism" test the spec intends, made checkable.
3. **Disclose the exposure.**
   - The spec author saw spec 07's numbers and the per-task failure analysis (`task-07-review.md` B1/B4) that motivated both fixes.
   - This review computed post-fix scores on devg2, dev8 and v1 validation (above).
   - The row should say so. The only blind evaluation left is `devg3`.
4. **Use the clean set descriptively.** On the devg3 re-run, also report V0-before against V0-after: the base planner against the fixed one, on the same traces. It is the only unexposed estimate of the fixes' effect. It stays descriptive and is never decisive.

### I2. The spec misses that `plan_probe`, a V3 comparator candidate, changes too, and that `DELTA_STAR` was tuned on the unfixed planner

- **Where.**
  - `search.plan_probe_search` walks `analytic.ranked_v2` (`capacitybench/search.py:246`).
  - Preregistration l.71: B* is the stronger of `template_probe` and `plan_probe`.
  - l.701: `DELTA_STAR = 0.0`, chosen at margin 1.1 on v1.
  - Spec 03's row (l.999) named "`plan_probe`'s ranking" for the same reason.
- **Effect.** F1 and F2 change `ranked_v2` on every task, not only gap tasks (Evidence 5), so they change `plan_probe` and possibly which arm `v3_comparator` picks.
- **Fix.**
  - Say this in "Why it matters" and in the Deviations row.
  - Add `plan_probe` at δ* before and after to diagnostic 3 (`calibrate_v1._task_rows` already grades it).
  - State that δ* was tuned on the unfixed planner, as the spec already does for the margin.

### I3. Two flaws of the same size are not named: the B = 1 group and idle prediction

- **B = 1.** It was flagged as an inference in `task-07-review.md` B4. With F1+F2, B = 1 is 10 of 23 dev8 choices (all failing) and 11 of 41 devg2 choices (9 failing). F1 makes it more common (C1, Evidence 4).
- **Idle.** Failing traces by target:

| Set | base: idle, p95 | F1+F2: idle, p95 |
| --- | --- | --- |
| dev8 | 32, 48 | 35, 44 |
| devg2 | 12, 152 | 21, 97 |

  The new choices often pass p95 and fail idle:
  - devg2-ramp-t1.5-k2-a2: F1+F2 picks A10 B4 min2 buf2 max8. Simulated p95 is 124–144 against a 286 target, but it passes 0 of 5.
  - dev8-steady-t0.8-k1-a0: base passes (0.606); F1+F2 picks A100 B1 min4 and fails idle on 5 of 5.
- **Fix.**
  - At minimum, name both in the spec and the row as known remaining flaws, with these counts.
  - Make diagnostic 4 also report the failure reason (p95 against idle) and the share of B = 1 choices.
  - Bring B = 1 into scope, or make it the next spec, because any p95 fix that raises B > 1 predictions shifts choices onto it.

### I4. F1's fallback is dead in one branch and optimistic in the other

- **Where.** Spec line 31.
- **The "return inf" branch can never run.** The infeasibility check before it guarantees `peak < k·mu`, so a k' ≤ k always exists.
- **The k' branch assumes the autoscaler adds a warm container instantly.** In the simulator it must cold-start one. The result is non-monotone in load. On HAND at 15 rps:
  - wait 0: ρ ≥ 1 on one container, so the fallback goes to k' = 2 and predicts 236.5;
  - wait 20: ρ = 0.85 on one container, no fallback, predicts 1167.2.
- **How often.** It fires on 9,351 of 466,416 configs (devg2), 9,118 of 254,556 (dev8) and 813 of 114,840 (v1) (`rv08_p3.py`).
- **Fix.** If `peak ≥ k_q·mu`, either return `inf` for p95, or add the cold start that the scale-up needs. Delete the unreachable branch, or state that it is unreachable.

### I5. `L_peak` is a billing-live count, not a serving count

- **Where.** `_on_demand` (`analytic.py:157-168, 194-206`). `_live_fraction`'s up-time includes the cold start, and buffer slots `j ≤ buf+1` trigger on every arrival.
- **Effect.**
  - `round(L_peak) > n` on 406,022 of 466,416 devg2 configs, 219,264 of 254,556 dev8 and 106,038 of 114,840 v1. `round(L_peak) < n` on under 2%.
  - So the spec's premise ("one container often carries the whole load") holds only for the min-pinned, buffer-free configs in its examples. Elsewhere k_q counts containers that are cold-starting or that the buffer is about to stop.
- **Rounding.** Python's `round` is banker's rounding (`round(2.5) == 2`). `L_peak` falls within ±0.05 of a half on about 1.5% of configs. This matches `p_busy`, which is acceptable, but say so.
- **Fix.**
  - Record in the ruling that k_q counts billed containers, cold-starting ones included, and that it is a proxy.
  - Better, use the serving share: exclude the cold fraction, `L − starts·cs/dur`, which `live()` already computes.

### I6. Existing tests contradict F1, and the spec does not say they change

- **Where.** AC-3 (spec l.85) asserts "unchanged elsewhere". The three tests in C1, Evidence 3, will fail.
- **Constraint.** AC-5 allows editing `tests/test_analytic.py`, but the implementer would be rewriting assertions that match the simulator so that they agree with a less accurate formula.
- **Fix.** If F1 survives C1, list each existing test whose expected value changes, with the simulated value that justifies the new expectation. No existing assertion may change without simulator evidence.

### I7. The diagnostics have no committed code, and "before" is under-specified

- **No script.** AC-5 (l.87) allows no script for `results/v2/planner_fixes/diagnostics.{json,md}`, so the committed results would have no code that reproduces them. Add, for example, `analysis/planner_fixes_diagnostics.py` and its test to AC-5.
- **"Before" is under-specified.** Spec l.57 offers two routes; neither is fully pinned down.
  - Side-by-side loading works for `predict_v2` and `queueing_planner_v2`; I did it with `importlib.util.spec_from_file_location` on a copy of `analytic.py`.
  - It does not reach `plan_probe`, because `search.plan_probe_search` late-imports the package `capacitybench.analytic`. That arm needs a temporary worktree at 6c39f4b or a `sys.modules` swap.
  - After `v2-integrate` is merged in, the other modules (`generate`, `search`, `schema`) may differ from 6c39f4b.
- **Fix.**
  - Define "before" as "`analytic.py` from `git show 6c39f4b:capacitybench/analytic.py` (sha256 c3e69cc…), run against HEAD's other modules".
  - Record both hashes in `diagnostics.json`.
  - Give `plan_probe` a temporary worktree.

### I8. The re-run's order, provenance and consequence are not pinned down

1. **Order.**
   - Spec 07's row (preregistration l.1000) makes the decision provisional until the tier (c) results commit has settled `data/v2/profiles_rebuilt.json`.
   - Spec 08 gates only the PR on AC-0. It does not require that the re-run happen after `v2-integrate`, with the tier (c) commit, is merged into the branch.
   - Fix: require that merge before the re-run. AC-4's sha check then pins the right file.
2. **Provenance.** AC-4 does not show that the re-run used the *fixed* planner. Add a check, for example:

   ```bash
   git show "$(jq -r .git_head results/v2/planner_gap_check_r2/summary.json):capacitybench/analytic.py" | shasum -a 256
   ```

   It must equal the new hash in the row.
3. **Consequence.** The spec says the re-run's decision "replaces spec 07's provisional V1" but not what follows. If it picks V1 or V2, is the term added to `analytic.py` in this spec (adding code after seeing the decision) or in a later one? State which.
4. **Stability.** `task-07-review.md` I1 found the same rule giving V0 on 2 of 3 seed sets (bound +0.0017 against −0.0036 and −0.0163). Report the rule on a second, pre-named fresh seed family as a descriptive sensitivity, never decisive, so a coin-flip decision is visible.
5. **Labels.** The script hard-codes `"spec": "docs/tasks/07-planner-gap-check.md"` (`analysis/planner_gap_check.py:371`) and the markdown title "spec 07", and `--limit` writes to `OUT/"smoke"` (l.358). With `--out`, they should follow the run (`<out>/smoke` and the spec 08 path).

**Is the re-run still meaningful?** Yes. "With the fixed V0, does a slow-container term help?" remains a fair question, and devg3/3003 is a sound fresh choice. Note that if F1 survives in its current form, V0 already over-predicts on rerank-std (C1), so V1 and V2, which only add terms, are less likely to win. That is a property of the base, not evidence about the gap.

## Minor

- **M1. F2 slightly over-penalises high-base-rate burst-kind tasks** (`rv08_p4.py`).
  - Of 138 sampled base-feasible configs whose prediction F2 changes, 115 (83%) fail p95 on both seeds, so the added cold term is warranted.
  - The 23 that pass are all "steady"-scenario tasks drawn as `kind="burst"` with base rates of 7.9–25.6 rps, where base traffic keeps the min-plus-buffer pool warm. Example: devg2-steady-t1.5-k0-a5, A10 B4 min2 buf1, simulated 124–130 against 286.
  - No diurnal or steady-kind prediction changed: the 5% share test rarely passes for diurnal, and steady has `up = 0`.
  - The ruling on l.38 names this direction. Add the measured share. A more faithful alternative is to compare `round(L in the pre-burst segment)` with n.
- **M2. AC-1 and AC-2 do not prove the tests fail on the base.** The rule "watch it fail on the base" (l.61) has no AC. Add a command that runs the new tests against the base `analytic.py` (for example, in a temporary worktree at 6c39f4b with the new test file copied in) and expects failure.
- **M3. Escaped pipes in the AC table.**
  - In AC-0's table cell, `\|` renders correctly in GFM, but a raw copy-paste passes a literal `|` to `git log`.
  - Specs 03 and 04 do the same, so the gate matches them; their parenthetical "(subject lines only …)" is dropped here, which is harmless.
  - Optional: move the command below the table, as AC-4 and AC-7 do.
- **M4. AC-4's keys already exist.** `summary.json` already writes `namespace` and `seed` (`planner_gap_check.py:371-373`), from constants. The tests should assert that they follow the new CLI arguments.
- **M5. v1 diagnostic, rule 14 and scope.**
  - Grading v1 on its held-out seeds is permitted. AGENTS.md rule 14 restricts held-out seeds from deciding oracle acceptance; grading is their purpose; v1 is already scored and public; `calibrate_v1.py` is the precedent.
  - Reporting only margin 1.1 is consistent with "the margin does not change". Still, consider printing the full `MARGINS` sweep as information for the owner's margin decision; F1 alone moves v1 from 0.484 to 0.414 on validation seeds.
  - Or say explicitly why the sweep is withheld.
- **M6. Add an AC that checks the hash in the row:** `shasum -a 256 capacitybench/analytic.py` equals the value in the row.
- **M7. Say that `analytic.py` is itself registered by hash.** It is in Addenda 4 and 5 (preregistration l.541, l.595: `99b0fcab…`) and was superseded by spec 03 (`c3e69cc…`). Spec l.24's "neither does any other file registered by hash" implies this; say plainly that `analytic.py` is released by the same AC-0 gate as spec 03, and that the row supersedes `c3e69cc…`. Frozen-v1 files (AGENTS.md rule 10) are not touched.
- **M8. Stale comment and dates.**
  - The comment at `analytic.py:64` ("tuned on v1 only … frozen before any v2 model run") becomes misleading. The row covers it, but a one-clause comment update is within "minimum code".
  - "Decided 2026-12-31" (l.3): check the date convention (see `task-07-review.md` M3).

## Answers to the six questions, in short

1. **Diagnosis and fixes.** F2 is correctly diagnosed (rule 4: `sim.autoscale` adds `buf` only `if outstanding`) and faithful, with a small over-penalty (M1). The F1 diagnosis is right for its two examples (min-pinned, B = 16, linear profile). The fix is not faithful across profiles (C1). It introduces a dead branch and an optimistic fallback (I4), and it rests on a billing-live count (I5). Flaws of similar size: the B = 1 group and idle prediction (I3); both should at least be named.
2. **Results-awareness.** The guard is not sufficient (I1). Freeze the exact diff first, gate on a pre-registered fidelity criterion rather than on scores, and disclose the exposure, this review included.
3. **The re-run.** Sound in namespace, seed and rule. It needs a fixed order, a provenance check, a stated consequence and a stability report (I8).
4. **Diagnostics.** v1 held-out grading is allowed (M5). Side-by-side "before" is feasible for `queueing_v2` but not for `plan_probe` without a worktree (I7). The diagnostics script is missing from AC-5 (I7).
5. **ACs.** AC-0 matches specs 03 and 04. Missing:
   - red-on-base (M2);
   - fixed-planner provenance for the re-run (I8);
   - the row's hash (M6);
   - the diagnostics script path (I7).

   AC-3 is contradicted by F1 (I6). AC-4's keys exist (M4).
6. **Rules.** Frozen-v1 files are untouched. `analytic.py` is hash-locked by Addenda 4 and 5 and is released by the AC-0 gate (M7). The one appended Deviations row and the no-edit rule are fine. Leaving the margin at 1.1 is acceptable but must be disclosed with `DELTA_STAR` (I2) and with the size of the v1 shift (M5).
