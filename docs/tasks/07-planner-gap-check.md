# 07: does the planner's latency check need a slow-container term?

**Who:** Leo and Claude (decided 2026-12-30). **Cost:** $0: CPU only, no Modal, no LLM. **Size:** a few hours. Most of it is task generation, about 1 hour of wall time at 14 workers; the simulations are trivial.

Spec 03 (finding 3) makes the analytic planner add the per-container gap's median to every batch: 71.32 ms on the rebuilt `rerank-std` profile. The planner-gap research round (report "CapacityBench planner gap fix", 2026-12-30) found the median is right for capacity but that the planner's p95 latency check may be optimistic. Each container keeps its own gap for the whole run, so the slowest containers set the p95. The borderline extra is about +4 to +15 ms, depending on how many containers serve, and the planner's 1.1 margin may or may not cover it already. This task measures that against the simulator, and decides by a rule written down here before anything runs.

## Why it matters

The planner is the `queueing_v2` baseline, the confirmatory comparator for V4 in `docs/v2/preregistration.md`. If its latency check passes configs the simulator fails, the baseline scores lower than it should, and the model-minus-baseline gap is overstated. No committed or drawn scored task carries a gap model today. So this choice can still be made, and logged, before any scored result can steer it. That stops being true once the first gap-bearing scored task is drawn.

## Branch and gate

- Branch `task-07-planner-gap-check`, from the tip of `task-03-deferred-review-fixes` (c268fec), which carries the median fix. Don't rebase; merge later commits in.
- The PR goes into `v2-integrate` after spec 03's PR merges; merge `v2-integrate` in first.
- `capacitybench/`, `modal_profiling/`, `scripts/` and every file registered by hash in Addenda 4–6 stay unchanged on this branch. The variants live in the analysis script only. If a tail variant is adopted, the change to `analytic.py` is a separate follow-up with its own Deviations row, made before any gap-bearing scored task is drawn.
- `PLANNER_MARGIN` stays 1.1 throughout. Changing it is the owner's decision and out of scope.
- `pyproject.toml` is frozen, and scipy is not a dependency. Compute t quantiles with `analysis.v2_report.t_crit`: the p-quantile of t_df is `t_crit(df, alpha=2*(1-p))`. Import it; don't edit `v2_report.py`, which is registered by hash. Don't use Monte Carlo.

## The variants

Every variant uses the median gap for capacity, batch fill and the container count, exactly as `analytic.predict_v2` does on this branch. Compute `predict_v2` once per config, then add each variant's term to its p95. Feasibility is `margin × p95_v ≤ target` and `idle ≤ budget`, as in `analytic.ranked_v2`.

| ID | Added to the predicted p95 | On rebuilt rerank-std |
| --- | --- | --- |
| V0 | nothing: the planner as spec 03 leaves it | 0 |
| V1 | the gap's 90th percentile minus its median, fixed | 82.04 − 71.32 = +10.72 ms |
| V2 | `F_g⁻¹(0.686^(1/min(n, 19))) − median`, where `n = analytic._containers_needed(task, c)` | +3.7 / +7.6 / +11.3 / +15.1 / +19.0 ms at n = 1 / 2 / 4 / 8 / 16 |

- **F_g** is the gap's clipped distribution as the simulator draws it: `GapModel` family `log_t` with the task's own median, scale and df, then clipped to `[lo_ms, cap_ms]`. Compute it from the task's `gap_model`, never from hard-coded numbers.
- **0.686** is the per-trace pass probability at which 4 of 5 passes has probability 0.5. With n equally loaded containers, the per-request p95 gap is the largest of the n gaps while n ≤ 19, hence the `min(n, 19)`.
- **Ruling, n:** n is `_containers_needed` and ignores `min_containers` and `buffer_containers`. Routing goes to the most recently idle container, so idle extras carry little load. Report how n is distributed.
- **Fallback:** if a variant finds no feasible config, it takes the config with its own lowest p95_v, then cost, then grid rank.
- **Out of scope, so stop and report:** a task whose `handler_model` is set, or whose `gap_model.straggler_p > 0`. On rebuilt rerank-std, all handler models are null and straggler_p is 0.

## Data

1. **Gap tasks.** Draw the `rerank-std` cells (12 cells, 4 replicates: 48 slots).
   - Call `generate.generate(main, [], seed=3002, out=..., log_path=..., workers=..., sampler=...)`.
   - Build `main` with `generate_v2.main_slots_v2b(replicates=4, namespace="devg2", profiles=("rerank-std",))`.
   - Use the sampler `tune_v2.sampler_for(None, generate_v2.REPO / "data/v2/profiles_rebuilt.json")`.
   - Keep acceptance as it is: only accepted tasks count. Record each slot's accepted task, or its rejection.
   - **Why `devg2` and seed 3002:** the spec's independent reviewer simulated two attempts of the first draft's namespace (`devg1`, seed 3001). The run uses a fresh namespace and seed, and the Deviations row says so.
2. **Controls.** For each accepted gap task, a copy with the gap removed: `task.model_copy(update={"gap_model": None, "gap_sha256": {}})`. Traffic, seeds and targets stay the same, and no second generation runs. A control isolates the gap's effect on the planner's verdicts. Controls are descriptive only.
3. **Scoring traces.** Use 5 fresh analysis-only seeds per task, `schema.derive_seed(task_id, "gapcheck", i)` for i in 0..4. Simulate them with `grade.evaluate(task, config, seeds)`, which uses full simulation and `trace_seed = seed`, so each trace has its own gap table.
   - The validation seeds already accepted each task's oracle, so they favour configs near the border; fresh seeds avoid that.
   - Also report the validation-seed version, as a sensitivity only.
4. Write the tasks under `results/v2/planner_gap_check/`, as `tasks_gap.jsonl` and its generation log.
5. **Held-out seeds.** The analysis never uses held-out seeds or held-out-derived fields (`heldout_seeds`, `oracle.heldout_*`, `baselines`). Acceptance's own internal use of them on these dev-namespace tasks is unchanged; no dev task is ever scored.

## Measures

For each accepted gap task:

- **Choice:** each variant's cheapest feasible config, ties broken by grid rank.
- **Score of a choice:** `pass × min(1, oracle_cost ÷ choice_cost)`.
  - `pass` means it meets every target (`sim.meets`) on at least 4 of the 5 scoring traces.
  - Both costs are means over the same 5 scoring traces.
  - `oracle_cost` is the accepted oracle config re-simulated on those traces, because acceptance stores no costs for them.
- **False-pass rate:** take the 20 cheapest V0-feasible configs per task (fewer if fewer exist). For each variant, find the subset it also predicts feasible, and the fraction of that subset that fails the 4-of-5 rule on the scoring traces. Report it overall and for each task's 5 cheapest. Report V0's false-pass rate on the controls next to it.
- **Power:** the distribution of n over those configs, and the number of tasks on which each variant's choice differs from V0's.

Report each measure per variant and per scenario.

## Adoption rule (fixed before the run)

1. S_v is the mean score of variant v over the accepted gap tasks, on the scoring traces.
2. v* is the variant with the highest S_v. Any variant within 0.01 of the best counts as tied, and a tie goes to the simplest: V0, then V1, then V2.
3. If v* is not V0, adopt it only if the paired difference S_v* − S_V0 has a one-sided 90% lower bound above 0. The bound:
   - is a cell-cluster percentile bootstrap: resample the 12 cells with replacement, and take all of each drawn cell's accepted tasks;
   - uses 10,000 resamples and `np.random.default_rng(0)`, with cells in sorted order;
   - is the 10th percentile, `np.percentile(diffs, 10, method="linear")`, of the resampled mean differences.

   Otherwise keep V0.
4. The rule's output is the decision. Nothing else changes it: not the false-pass rates, not the controls, not the validation-seed sensitivity.
5. **The rule leans toward keeping V0, on purpose.** Three features do this: the tie margin, the bootstrap requirement, and testing only the best variant. That bias suits a registered comparator, and the Deviations row says so.
6. **The decision is provisional while `data/v2/profiles_rebuilt.json` can change.** If the tier (c) results commit changes that file, re-run with the same rule before the decision is logged.

## Deliverables

- `analysis/planner_gap_check.py`:
  - draws the tasks, computes the measures, applies the rule, and writes `results/v2/planner_gap_check/summary.json` and `summary.md`;
  - the JSON holds the profiles file's sha256, the git head, `limit`, the per-task rows and `decision`;
  - flags: `--workers N`, and `--limit N` for a smoke run, which writes to `results/v2/planner_gap_check/smoke/` instead.
- `tests/test_planner_gap_check.py`: the variant terms, the rule and the agreement with the registered planner (ACs below).
- One appended Deviations row in `docs/v2/preregistration.md`. It covers:
  - the check, its rule and the rule's lean;
  - the outcome;
  - that the variants are analysis-only;
  - the reviewer's exposure on `devg1`.

  Never edit an earlier row.
- Nothing under `data/` changes.

## Acceptance criteria

In the commands:
- **`PY`** is the project venv's Python (AGENTS.md section 8). Every Python command runs from the worktree root as `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY ...`.
- **`PT`** stands for `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -m pytest -q -o addopts="" -p no:cacheprovider`.
- **`OWN`** is `origin/v2-integrate...HEAD` (three dots), so only this branch's own changes count. Run AC-5 and AC-6 after spec 03 has merged and `v2-integrate` has been merged into this branch.

| ID | Check | Command | Expected |
| --- | --- | --- | --- |
| AC-1 | V2's quantile, from a task's own gap model: 75.0 / 78.9 / 82.7 / 86.4 / 90.3 ms at n = 1 / 2 / 4 / 8 / 16 (±0.1), and the same value at n = 19 and n = 30. V1's p90 is 82.04 (±0.05) | PT `tests/test_planner_gap_check.py -k quantile` | at least 1 passed, 0 failed |
| AC-2 | The rule: a tie within 0.01 goes to V0, then V1; a better variant whose bound is ≤ 0 is not adopted; a hand-built case gives a known bootstrap bound; a task without a gap model gets a 0 term | PT `tests/test_planner_gap_check.py -k "rule or no_gap"` | at least 4 passed, 0 failed |
| AC-3 | Agreement with the registered planner: V0's choice equals `analytic.queueing_planner_v2(task, analytic.PLANNER_MARGIN)`, and V1 and V2 with a zero term reproduce V0, on fixture tasks | PT `tests/test_planner_gap_check.py -k registered` | at least 1 passed, 0 failed |
| AC-4 | No held-out seed is simulated in the measure phase: a test patches `grade.evaluate` to fail on any seed in `task.heldout_seeds`, then runs the measures on a fixture task | PT `tests/test_planner_gap_check.py -k heldout` | at least 1 passed, 0 failed |
| AC-5 | This branch's own commits touch only its own files | `git diff --name-only OWN` | only `docs/tasks/07-planner-gap-check.md`, `analysis/planner_gap_check.py`, `tests/test_planner_gap_check.py`, `docs/v2/preregistration.md` and paths under `results/v2/planner_gap_check/` |
| AC-6 | One Deviations row added, none edited | see the commands below the table | `1` and `0` |
| AC-7 | The full run wrote a decision on the current profile, not a smoke run | see the commands below the table | `V0`, `V1` or `V2`; then `True None` |
| AC-8 | Full suite green | PT | 0 failed |

AC-6:

```bash
git diff OWN -- docs/v2/preregistration.md | grep -c '^+| '
git diff OWN -- docs/v2/preregistration.md | grep -c '^-| '
```

AC-7:

```bash
env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -c "import json,hashlib;d=json.load(open('results/v2/planner_gap_check/summary.json'));print(d['decision']);print(d['profiles_sha256']==hashlib.sha256(open('data/v2/profiles_rebuilt.json','rb').read()).hexdigest(), d['limit'])"
```
