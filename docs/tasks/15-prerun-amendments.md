# 15: pre-run amendments to V3 and V4, and a robustness label for both

**Who:** Leo (owner decisions, 2027-01-02) and Claude. **Cost:** $0: CPU only, no API or Modal spend. **When:** before any v2 model output exists. **Branch:** `task-15-prerun-amendments`, from `v2-integrate` at `105aaaf`. **Prereg:** Deviations "spec 15 row (a)".

## The problem

The project's v2 soundness review (2027-01-02; its notes are outside the repository) re-ran the frozen scored set's baselines and robustness arms. It found three problems with the registered V3 and V4 comparators:

- **V3's comparator is a coin flip.** The registered rule picks `template_probe` over `plan_probe` if its mean is strictly greater. On the scored set it is, 0.517 to 0.506, a margin of 0.011. Over 20 fresh five-trace seed sets the order flips in 10. The two probes' expected scores are equal (0.514 and 0.515). `plan_probe` scores at least as high on 15 of 26 perturbed arms, and the better of the two differs by profile and scenario.
- **V4's comparator is weak.** A one-line zero-probe rule, the fastest GPU with template knobs and `min_containers` = 2, scores 0.375. That is above `queueing_v2`'s 0.347.
- **Which comparator wins depends on the arm.** `template_probe` − `queueing_v2` is +0.160 as frozen, but loses its sign, or its interval comes to include 0, on A100 × 1.1, L40S+A100 × 1.1, tier (c)'s A100 batch-4 reading and the measured overhead split.

## Owner decisions (2027-01-02, before any v2 model output)

1. **V3: amend now.** The comparator becomes the per-task best of `template_probe` and `plan_probe`, each with 8 probes. This is deliberately a higher bar. The test, α, family and clustering stay as registered.
2. **V4: add a co-comparator.** V4 must hold against both `queueing_v2` and the trivial rule, under the registered test.
3. **Robustness label: pre-register one.** For V3 and V4, report whether the confirmatory direction holds on every evidence-backed robustness arm. The label is reported beside V3 and V4 and never changes their confirmatory verdict.

The owner also chose to measure L40S and A100 on Modal before the paid run. That is a separate spec; this one spends nothing.

## What is registered

### V3 (amended)

- **Estimand:** the cell-cluster mean of the per-task difference Opus 5.5 `loadtest` − B\*_i, over all n = 129 tasks. Here B\*_i = max(s_template_probe,i, s_plan_probe,i), with each score from task i's registered held-out grading. `plan_probe` is read at `search.DELTA_STAR` = 0.0 and `template_probe` at δ = 0, as `v2_report.filter_baseline_delta` reads them.
- **Test:** as registered: `v2_report._paired_line`, a cell-cluster t with df G − 1, or the exact cell sign flip under the floor/ceiling rule. Two-sided, predicted > 0.
- **The bar is high.** B\* is chosen per task with held-out outcomes, so it is a bar, not a strategy any searcher could run. Its mean of task means is **0.724** (cell mean 0.731), against 0.517 for `template_probe` and 0.506 for `plan_probe`. It lies above `dev_exhaustive` (0.582), which probes every grid config on the dev trace.

### V4 (amended)

- **Two comparisons, each by the registered paired test:** Opus 5.5 `oneshot` − `queueing_v2` (as registered) and Opus 5.5 `oneshot` − `trivial_rule` (below). Both are two-sided, predicted > 0, and the floor/ceiling rule applies to each.
- **Multiplicity: intersection-union.** V4's null is the union of the two comparisons' nulls, and V4 is rejected only if both are. So V4 enters the Holm family of three (V3, V4, V5) with p_V4 = max(p_queueing_v2, p_trivial_rule). Testing both at the family's level needs no further correction (Berger 1982), and the family stays at three hypotheses.
- **Verdict:** confirmed if p_V4's Holm-adjusted value is below 0.05 and both estimates are > 0. Significant against prediction if it is below 0.05 and both are < 0. Otherwise not confirmed; with mixed signs that holds even if both comparisons are significant. In code, the Holm entry's estimate is the smaller of the two estimates if both are > 0, the larger if both are < 0, and 0 otherwise. `v2_report.confirmatory_verdicts` then applies the registered rule unchanged.

### The trivial rule (`capacitybench/trivial_rule.py`, baseline name `trivial_rule`)

`search.template_config(task, search.template_gpus(task)[0], 2)`. In words:

| Knob | Value |
|---|---|
| `gpu` | the fastest GPU, the lowest batch-32 latency in the stated table (`generate.fastest_gpu`, the first of `template_gpus`) |
| `max_batch_size` | the largest grid batch that GPU allows |
| `wait_ms` | the grid minimum |
| `min_containers` | 2 (a grid without 2 is refused) |
| `buffer_containers` | the grid minimum |
| `max_containers` | the smallest grid value ≥ 2 |
| `scaledown_window_s` | the grid minimum |

- It uses no LLM, no probe and no seed. On every scored task it gives the same config: A100-40GB, batch 32, wait 0, min 2, buffer 0, max 4, scaledown 10 s.
- It is the measurement note's `template_gpu0_m2`, the best of 48 fixed zero-probe template rules.
- **Score:** graded with the registered grader on each task's held-out seeds, on all 129 scored tasks. The mean of task scores is **0.3746** (the note's 0.375, rounded). The cell mean, the estimator's weighting, is 0.383. It passes on 62 of 129 tasks.
- **Rows:** `results/v2/trivial_rule_baselines.csv`, in `search_baselines.csv`'s columns (`search._row`, `n_probes` 0, δ 0). `results/v2/search_baselines.csv` is unchanged.

### Amendment C references

- **B\*** in N0, N2 and W2 is "the V3 comparator", so it is the amended per-task max. Family 2's W3 and the effect size G on the V3 line use it.
- **Q** stays `queueing_v2`. W4 is unchanged.
- **Family 2's serial gate** reads the amended family: W3 and W4 are tested only if the amended V3, V4 and V5 are all rejected.

### The robustness label (`analysis/v2_robust_label.py`)

For each label arm other than `null`, the arm is built in memory. The oracle is re-solved on every task the arm changes, with `sensitivity.solve_all` and the validation check, as `robustness_arms.solve_arm` does. A task is kept if its oracle passes at least 4 of 5 validation seeds. An unchanged task keeps its frozen oracle (ruling R6). Opus 5.5's answers and the four comparator configs (`template_probe`, `plan_probe`, `queueing_v2`, `trivial_rule`) are held fixed and re-graded on the kept tasks. The amended point estimates are then recomputed: one for V3, and for V4 one against `queueing_v2` and one against `trivial_rule`.

**Rule:**
- **robust:** every estimate of the hypothesis is > 0 on the primary (the registered grading) and on every label arm;
- **not robust:** some estimate is ≤ 0 on the primary or on an arm. The output names each arm and comparator where this happens;
- **not evaluable:** otherwise, when some estimate is missing.

The label uses point estimates only, on all 129 tasks. Beside it, the null arm's shift from the primary is printed as the trace-noise reference. The label never changes a verdict, and it enters no family.

**The arm list.** The candidates are every arm in the review's external-validity check: the 10 registered arms, the 2 registered latency-shift arms, and its 15 extra arms. An arm is in if a measurement in the repository points the simulator's error in that arm's direction, at roughly that size, or if it is the validation's own resolution bound on GPUs the validation did not establish.

| Arm | In? | Why |
|---|---|---|
| `null` (fresh traces) | **in** | The noise reference. Only the 5 grading traces change, to `derive_seed(task_id, "robust", i)`, i = 0..4 (`robust_regrade`'s first 5). The oracle config is unchanged, because its oracle and validation seeds are, and its held-out cost and passes are recomputed on the new traces. An effect that loses its sign on fresh traces is not robust |
| `a100-b4` (A100 table × 1/0.860) | **in** | Tier (c)'s report-only B = 4 phase: on all 4 A100 hosts the simulator was 14–17% fast (ratio 0.860). It is the largest ranking change of any evidence-backed arm (37 oracles on A100) |
| `latency-L40S-x0.9` | **in** | Tier (c)'s L40S readings, 1.079 at load 0.5 and 1.082 at B = 4, put the simulator about 8% slow on L40S. This is the registered arm nearest that |
| `latency-L40S+A100-40GB-x1.1` | **in** | The registered combined arm. It is ±10%, tier (c)'s equivalence margin, in the slow direction, on the two GPUs tier (c) did not establish (75 of 129 oracles) |
| `resplit` | **in** | The rerank-std rebuild measured its overhead as about 61–78 ms blocking plus 58–76 ms non-blocking. Before that rebuild, the O3 construction the folded profiles still use missed ±10% on 6 of 10 conditions. The arm moves the folded profiles' blocking overhead above rerank-std's rebuilt blocking part (Δ_g 52.5–68.3 ms) out of the tables, and lowers the simulated target by the mean Δ (61.8 ms), so the end-to-end target is unchanged |
| `arrival-gamma` | **in** | The registered arm. It is the only arrival arm in the direction the realism check measured: real sub-second traffic is burstier than the fitted layer (gaps under 1 ms are 0.13–0.40 of real traffic, against 0.02–0.06 simulated). Only the 15 sub-second tasks change |
| `latency-L40S-x1.1` | out | No L40S reading puts the simulator slow by 10% (load 0.8: 0.968). The combined arm covers the slow direction on L40S |
| `latency-A100-40GB-x0.9`, `latency-L40S+A100-40GB-x0.9` | out | Every A100 reading points the other way (B = 4: 0.860; load 0.8 without the outlier host: about 0.94) |
| `latency-A100-40GB-x1.1` | out | `a100-b4` is the measured A100 value, and it is larger (× 1.163) |
| `arrival-off`, `arrival-tick` | out | Both replace the fitted sub-second layer with shapes no measurement points to: the registered MMPP steady process, or the smoother tick layer. Their effects are within the null arm's (3 oracle passes lost each, τ 0.93) |
| `shift45`, `shift90`, `add45` | out | No measurement on the v2 profiles shows an unmodelled overhead of 45 or 90 ms. `shift45` is V2's own registered perturbation |
| `latall-x0.95`, `latall-x1.05`, `latall-x1.1` | out | There is no evidence of a uniform error on every GPU. Tier (c) established T4, L4 and A10 within 0.99–1.05, and the simulator was conservative in 5 of 6 conditions |
| `cold-p90`, `cold-max` | out | The measured cold-start distribution is centred on the simulator's median. A constant p90 or maximum is a stress bound, not a measured error. Their effects are within the null arm's |
| `handler-0.05` | out | The measured host spread (log SD 0.003–0.034) is below the arm's σ of 0.05 |
| `noise-cv0.02` | out | It matches the measured fixed-length jitter (CV 0.6–1.8%). But it needs a patched simulator that the registered oracle solver cannot re-solve, and its effect is within the null arm's (flip 0.008 against 0.040) |
| `noise-cv0.05`, `noise-cv0.1`, `noise-cv0.3` | out | Variable-length jitter of these sizes is unmeasured, and the arms need a patched simulator |
| `routing-random` | out | The only evidence is v1's single CPU-sleep trace. The arm is the simulator's report-only diagnostic, which the solver cannot re-solve, and its effect is within the null arm's (τ 0.91) |

## Rulings (made in this spec; each is a Deviations item)

- **R1. B\* reads the registered rows.** `template_probe` is read at δ = 0 and `plan_probe` at δ\*, rep 0, as `v2_report` reads them. The per-task max uses held-out scores, because the owner's decision defines it that way. It is a bar, not a deployable strategy.
- **R2. V4's Holm entry is the intersection-union p.** The verdict's sign rule is as above. The floor/ceiling rule applies per comparison, as registered. This is the conservative reading the owner asked for: no α split, and no extra family member.
- **R3. B\* in Amendment C follows the amendment, and Q does not change.** Family 2's gate reads the amended family. W4 stays against `queueing_v2`, because the trivial rule is a co-comparator of V4, not Q.
- **R4. `analysis/v2_report.py` is hash-pinned and unchanged.** Its V3 line (against `template_probe`), its "Confirmatory family" block and its Family 2 block are still printed, and become descriptive. The confirmatory verdicts of V3, V4 and V5 are read from `analysis/v2_amended.py`'s "Amended confirmatory family" block. V5 is in that block too, because its Holm-adjusted p depends on the other two. The amended blocks run on all 129 tasks and on the 102-task weak-oracle subset, as registered.
- **R5. The trivial rule is not a member of the shortcut family S** (`capacitybench/shortcut_gate.py` is frozen). Γ is unchanged either way: 0.375 is below `template_probe`'s 0.517. It is reported beside V4 only.
- **R6. In a re-solved arm, an unchanged task keeps its frozen oracle.** The solver is deterministic (AGENTS.md rule 6), and pruned and exhaustive search return the same optimum (`test_pruned_equals_exhaustive`), so re-solving an unchanged task returns the frozen oracle's config, oracle cost, held-out cost and held-out passes. Only the `evaluated` counter can differ: `sensitivity._solve_one` falls back to exhaustive search when the pruning bound is unsafe, as it is for the gap-model `rerank-std` tasks. Two spot checks, `v2b-burst-rerank-std-t0.6-k0-a0` and `v2b-ramp-rerank-std-t0.8-k0-a5`, gave 11,520 evaluations against 6,912 and 9,792, with every other field equal. The `dev10` rehearsal's identity arm kept 162 of 162. Only `resplit` (31 rerank-std tasks) and `arrival-gamma` (114 tasks without sub-second traffic) have unchanged tasks.
- **R7. Label arms hold the answers and the comparator configs fixed**, as `robustness_arms.py` does. Probes are not re-run under an arm, because the agents' answers were not chosen under it either.
- **R8. An estimate of exactly 0 counts as not robust.** The predicted sign is strictly > 0.
- **R9. The label is computed on all 129 tasks only.** The weak-oracle subset is a sensitivity analysis of the verdict, not of the label.
- **R10. `--stand-in MODE=BASELINE` exists for dry runs only.** It lets a baseline's rows stand in for Opus 5.5 in one mode, and every output it writes says DRY RUN.

## Dry run on baselines (before any model output)

Stand-ins: `dev_exhaustive` for Opus 5.5 `loadtest` (V3) and `plan_probe` for Opus 5.5 `oneshot` (V4). No Haiku stand-in is given, so V5 is missing, the family is incomplete and no verdict is issued. That is the registered behaviour. Outputs: `results/v2/spec15_dryrun/`.

**Amended family** (`v2_amended.py`; `amended/amended_output.txt` and `amended_confirmatory.csv`). Estimates are cell-cluster means. The brackets are the registered 95% intervals.

| Subset | V3: stand-in − B\* | V4 vs `queueing_v2` | V4 vs `trivial_rule` | V4 Holm entry (IUT) | V5 |
|---|---|---|---|---|---|
| all (129 tasks) | −0.144 [−0.241, −0.047], p 0.0044 | +0.147, p 0.0003 | +0.129 [+0.012, +0.245], p 0.031 | +0.129, p 0.031 | missing: family incomplete, no verdict |
| without weak oracle (102) | −0.081, p 0.197 | +0.147, p 0.0013 | +0.154, p 0.016 | +0.147, p 0.016 | missing: family incomplete, no verdict |

Against B\*, `dev_exhaustive`, which probes every grid config on the dev trace, comes out significantly *below*. That is the size of the bar the owner chose. V4's intersection-union p is the trivial-rule comparison's, because that comparison is the weaker of the two.

**Robustness label** (`v2_robust_label.py`, 8 workers, about 2 h 40 min wall time on a shared machine; `robust_label/`). Point estimates:

| Arm | Tasks kept (cells) | Tasks changed | Dropped (oracle fails validation) | V3 | V4 vs `queueing_v2` | V4 vs `trivial_rule` |
|---|---|---|---|---|---|---|
| primary | 129 (48) | 0 | 0 | −0.144 | +0.147 | +0.129 |
| `null` | 129 (48) | 129 | 0 | −0.126 | +0.116 | +0.167 |
| `a100-b4` | 117 (47) | 129 | 12 | −0.134 | +0.101 | +0.240 |
| `latency-L40S-x0.9` | 119 (47) | 129 | 10 | −0.101 | +0.121 | +0.166 |
| `latency-L40S+A100-40GB-x1.1` | 100 (47) | 129 | 29 | −0.103 | +0.090 | +0.095 |
| `resplit` | 113 (47) | 98 | 16 | −0.004 | +0.110 | +0.080 |
| `arrival-gamma` | 119 (47) | 15 | 10 | −0.110 | +0.189 | +0.169 |

- **Labels (dry run):** V3 is **not robust**: the estimate is ≤ 0 on the primary and on all six arms, as expected for a stand-in that is significantly below B\*. V4 is **robust**: both estimates are > 0 on the primary and on all six arms.
- **Null-arm shift from the primary** (the noise reference): V3 +0.018, V4 vs `queueing_v2` −0.030, V4 vs `trivial_rule` +0.038. The arms move the estimates by up to 0.14 (V3 under `resplit`) and 0.11 (V4 vs `trivial_rule` under `a100-b4`). That is several times the null shift, so the arms are not just trace noise.
- **Consistency with the review.** With the stand-in `plan_probe` − `queueing_v2` stays positive on every arm, as the review found. Its `template_probe` − `queueing_v2` comparison did not: it turned negative under `a100-b4` and `resplit`.
- **Dropped tasks.** `arrival-gamma` drops 10 of its 15 changed (sub-second) tasks, whose re-solved oracle fails validation on burstier traffic. The combined ×1.1 arm drops 29. The label reads only the kept tasks, as `robustness_arms` does.
- **R6 spot check.** Two unchanged `rerank-std` tasks were re-solved, and each returned its frozen oracle exactly except for the `evaluated` count.

## What is committed

- `capacitybench/trivial_rule.py` and `results/v2/trivial_rule_baselines.csv`;
- `analysis/v2_amended.py` (the amended V3, V4 and V5 family and Family 2) and `analysis/v2_robust_label.py` (the label);
- `tests/test_trivial_rule.py` and `tests/test_v2_amended.py`;
- `results/v2/spec15_dryrun/` (the dry run above);
- this spec, the prereg's Deviations row "spec 15 row (a)", and matching thesis A8 and A9 paragraphs.

No rule-10 frozen file changes, and `analysis/v2_report.py` keeps its registered sha256. A new tag is the owner's call at merge; this spec does not create one.

## Commands after the main run

Add the same `--allow-extra-log` flags as the registered commands (prereg section 8):

```bash
python analysis/v2_amended.py logs-v2 --tasks data/v2/tasks.jsonl --baselines results/v2/search_baselines.csv \
  --trivial results/v2/trivial_rule_baselines.csv --slots data/v2/generation_log.jsonl --out results/v2/amended
python analysis/v2_robust_label.py logs-v2 --tasks data/v2/tasks.jsonl --baselines results/v2/search_baselines.csv \
  --trivial results/v2/trivial_rule_baselines.csv --slots data/v2/generation_log.jsonl --workers 8 \
  --out results/v2/robust_label
```

## Acceptance criteria

Run them from the worktree root, in bash. Variables:
- `PY`: the project venv's Python.
- `E="env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD"`.
- `PT="$E $PY -m pytest -q -o addopts= -p no:cacheprovider"`.
- `T`: a scratch directory outside the repo.
- `B=origin/v2-integrate`.

**AC-1. No frozen file changed.**
```
( git diff --quiet $B...HEAD -- data/tasks.jsonl data/profiles.json pyproject.toml models.txt models_v2.txt requirements-lock.txt \
  data/v2 results/v2/search_baselines.csv results/v2/profile_choice.json results/v2/scored_set_diagnostics.json \
  results/v2/scored_set_gate.json results/v2/seed_audit.json results/v2/tuning scripts/run_all.sh modal_serving data/measured \
  docs/tasks/02-tierc-reporting.md docs/tasks/10-frozen-v2.md \
  capacitybench/{schema,traffic,sim,grade,prompts,inspect_task,prompts_v2,inspect_task_v2,slots,search,analytic,oracle,generate,generate_v2,set_diagnostics,shortcut_gate,tune_v2,realism}.py \
  analysis/{v2_report,sensitivity,robust_regrade,calibrate_v1,variant_compare,report,_logs,slack,profile_settings,robustness_arms,scored_set_gate}.py \
  && echo frozen-ok )
```
Expected: `frozen-ok`.

**AC-2. `v2_report.py` keeps its registered hash.**
```
( shasum -a 256 analysis/v2_report.py | cut -d' ' -f1 )
```
Expected: `d88c6b7bcc3d6c841c4faab8e20c9eb41324870f34064d5cd41f2f04ede0431c`.

**AC-3. The preregistration changes only by appended rows, one of them spec 15's.**
```
( git diff $B...HEAD -- docs/v2/preregistration.md | grep -c '^-[^-]'; grep -c 'spec 15 row (a)' docs/v2/preregistration.md; \
  grep -c 'spec 15' docs/thesis.md )
```
Expected: `0`; at least `1`; at least `2`.

**AC-4. The trivial rule's rows reproduce.**
```
( rm -f $T/triv.csv; $E $PY -m capacitybench.trivial_rule --tasks data/v2/tasks.jsonl --workers 8 --out $T/triv.csv \
  && cmp $T/triv.csv results/v2/trivial_rule_baselines.csv && echo triv-same )
```
Expected: `triv-same`.

**AC-5. The trivial rule scores 0.375 on the 129 tasks.**
```
( $E $PY -c "import csv; r=list(csv.DictReader(open('results/v2/trivial_rule_baselines.csv'))); print(len(r), round(sum(float(x['score']) for x in r)/len(r), 4))" )
```
Expected: `129 0.3746`.

**AC-6. Spec 15's tests pass.** They cover the max-of-two comparator, the intersection-union V4, the label (robust, not robust, not evaluable), the arms, and the 0.375 reproduction.
```
( $PT tests/test_trivial_rule.py tests/test_v2_amended.py )
```
Expected: all pass.

**AC-7. The amended dry run reproduces.**
```
( rm -rf $T/am; $E $PY analysis/v2_amended.py --tasks data/v2/tasks.jsonl --baselines results/v2/search_baselines.csv \
  --trivial results/v2/trivial_rule_baselines.csv --slots data/v2/generation_log.jsonl \
  --stand-in loadtest=dev_exhaustive --stand-in oneshot=plan_probe --out $T/am >/dev/null \
  && for f in amended_output.txt amended_confirmatory.csv; do cmp $T/am/$f results/v2/spec15_dryrun/amended/$f || exit 1; done && echo amended-same )
```
Expected: `amended-same`.

**AC-8. The label dry run reproduces** (about 2 to 3 hours on 8 workers: it re-solves every changed task in five arms).
```
( rm -rf $T/rl; $E $PY analysis/v2_robust_label.py --tasks data/v2/tasks.jsonl --baselines results/v2/search_baselines.csv \
  --trivial results/v2/trivial_rule_baselines.csv --slots data/v2/generation_log.jsonl \
  --stand-in loadtest=dev_exhaustive --stand-in oneshot=plan_probe --workers 8 --out $T/rl >/dev/null \
  && for f in robust_label.txt robust_label.csv robust_label_arms.csv; do cmp $T/rl/$f results/v2/spec15_dryrun/robust_label/$f || exit 1; done && echo label-same )
```
Expected: `label-same`.

**AC-9. The full suite passes, at R = 2 and at R = 3** (spec 10 AC-22's convention).
```
( $PT >/dev/null && echo suite-ok
git worktree remove --force $T/r 2>/dev/null; git worktree prune; rm -rf $T/r
git worktree add --detach $T/r HEAD >/dev/null || exit 1
for R in 2 3; do (cd $T/r && printf '{"R": %s}' $R > data/v2/replicates.json && env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$T/r $PY -m pytest -q -o addopts= -p no:cacheprovider >/dev/null && echo R$R-ok); done
git worktree remove --force $T/r )
```
Expected: `suite-ok`; `R2-ok`; `R3-ok`.

**AC-10. No local path in the committed files, and the commit identity and trailer are right.** The bracket keeps the pattern from matching itself.
```
( git diff $B...HEAD | grep -c '/Use[r]s/'; git log --format='%ae %ce' $B..HEAD | sort -u; \
  test "$(git log --format=%B $B..HEAD | grep -c '^Claude-Session: ')" = "$(git rev-list --count $B..HEAD)" && echo trailer-ok )
```
Expected: `0`; `113803000+leojqian@users.noreply.github.com 113803000+leojqian@users.noreply.github.com`; `trailer-ok`.
