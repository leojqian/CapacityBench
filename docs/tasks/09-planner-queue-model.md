# 09: replace the planner's queue term with a bulk-service chain (F1, batch size 1, idle)

**Who:** Leo and Claude (decided 2026-12-31 UTC). **Cost:** $0: CPU only, no Modal, no LLM. **Size:** one to two days.

Spec 08 fixed the planner's cold-start condition (F2) and deferred three flaws in `analytic.predict_v2` to this spec:
- **F1:** the queue term is Erlang C over `max_containers` servers, but often only one container is serving, so waiting is underpredicted. A request-level M/M/k fix overpredicted 3–7×, because it ignores bulk service.
- **Batch size 1:** at `max_batch_size` 1 the predictions fail, for the same two reasons (too many servers, cold starts), not for want of a special case.
- **Idle:** busy time comes from a fixed effective batch, and the on-demand slot triggers from a Poisson outstanding count, so idle spend is missed.

The literature round (`reports/CapacityBench planner queue model.md`, outside this repo; its notes go in as research round `planner-queue-model` under `docs/research/`) found no published p95 model that fits. It recommends one model for all three: each serving container is a bulk-service queue, solved as a small embedded Markov chain, fed the number of containers the autoscaler actually keeps serving. In the researchers' own numpy tests (not `capacitybench.sim`) the chain's p95 came within 1.5% of simulation; every cheaper approximation missed by 5–41%.

## Scope

Two units, each frozen and gated separately:
- **Unit Q (p95):** the chain and the serving-count rule replace the Erlang C and residual terms. This fixes F1 and batch size 1.
- **Unit I (idle):** busy time and the on-demand slot triggers come from the same chain. Gated only if unit Q is adopted, since it uses Q's quantities.

**Out of scope, stays as it is:**
- the cold term, which stays spec 08's all-or-nothing term. A graded per-burst cold delay would also fix spec 08's known over-penalty (13 burst-kind configs on steady devg2 tasks, 23 of 138 in its review), but it is a third unit for a later spec;
- the gap's tail: spec 07's provisional V1 decision is settled by its `devg3` re-run after this spec, not here;
- any multi-container pooling refinement beyond the split in step 3;
- `PLANNER_MARGIN` (1.1) and `DELTA_STAR` (0.0): re-tuning either is the owner's decision. The diagnostics report how far this spec moves their basis;
- the v1 planner `predict`, whose results are final.

## The model, frozen here

Notation:
- s(b) = `interp_latency(_gpu(task, c), b)` in ms. It already includes the gap's median (spec 03).
- W_e = `_eff_wait(task, c)`; B = `max_batch_size`; (dur_i, λ_i) are the segments from `_segments`.
- All Poisson draws below are truncated where their upper tail mass falls under 1e-12.
- The model has **no fitted constants**. Every number below is fixed here.

### Step 1: single-container chain at rate λ

The state q is the number of requests waiting just after a batch ends (or, for q = 0, when the container falls idle).

- **wait 0, or B = 1:** batch b(q) = min(q, B) for q > 0; for q = 0 the container waits for the next arrival and takes it alone, b = 1. Duration d = s(b). Next state q' = q − b + A, A ~ Poisson(λ·d/1000).
- **wait > 0 and B > 1, with q0 = max(q, 1) < B:** the batch opens with q0 requests and waits up to W_e to fill. With A_W ~ Poisson(λ·W_e/1000):
  - if q0 + A_W < B: the window runs its full W_e, b = q0 + A_W, and the batch starts at W_e;
  - otherwise: the batch fills at the deterministic fluid time 1000·(B − q0)/λ (capped at W_e), b = B, and later window arrivals are counted with the service period.
  - Then q' = Poisson(λ·s(b)/1000), plus, in the second case, Poisson(λ·(W_e − fill time)/1000) for the window's leftover time only if the batch filled before W_e.
- **q ≥ B:** b = B at once, d = s(B), whatever the wait.
- **Stability:** the chain exists only if λ·s(B)/1000 < B. Truncate q at the smallest N whose stationary tail mass is under 1e-9. If N would exceed 20,000, treat the container as unstable.
- Solve π = πP with one dense linear solve.
- Utilisation U = (λ / E_π[b]) · Σ_q π(q)·d(q) / 1000, where d(q) counts service time only, not the window.

### Step 2: the tagged request's latency distribution

- Weight batch states by π(q)·d(q), scaled to U. The idle mass 1 − U has latency W_e' + s(1), where W_e' is the window the arrival opens (0 at wait 0 or B = 1; at wait > 0, the same window rule as step 1 with q0 = 1).
- An arrival at offset u into a service period of length d, with r = q − b(q) still waiting, has position p = r + J + 1, J ~ Poisson(λu/1000). It waits m = floor((p − 1)/B) full batches, so its latency is (d − u) + m·s(B) + s(b_own), with b_own = min(B, max(p − mB, Q − mB + round(λ·m·s(B)/1000))) and Q = r + J + 1 + K, K ~ Poisson(λ(d − u)/1000).
- An arrival during a filling window waits the rest of the window and then s(b) for its batch.
- Integrate u over 24 equal midpoints. The result is a discrete distribution of latency values with weights.

### Step 3: serving count per segment

This replaces `max_containers` in the queue term and `round(L_peak)` in the residual term.
- O^(j) = the total outstanding count over j containers each at rate λ_i/j: the j-fold convolution of one container's time-average outstanding count from step 1.
- k_i = the smallest k ≥ 1, with k + buf ≤ max and λ_i/(k + buf) stable, such that λ_i·dur_i·P(O^(k+buf) > k·B) < 1. This is the same "at least one trigger per segment" threshold that `_on_demand` uses. If no k qualifies, the segment is unstable.
- Traffic is continuous in segment i if λ_i·`scaledown_window_s` ≥ 3, so a window with no arrival has chance under 5%.
- serving_i = clip(k_i + buf·[continuous], min, max). Then take a running maximum over the segments that start within `scaledown_window_s` before segment i ends, since a container that scaled up stays up for one window.
- The queue for segment i is the step-1 chain at λ_i/serving_i. This even split is conservative: in the researchers' tests it overstated p95 by 7–27% at 2 and 4 containers.

### Step 4: the p95 (unit Q)

- p95 = the 95th percentile, nearest-rank on the cumulative weights, of the mixture of the segments' step-2 distributions, each weighted by λ_i·dur_i. Then add spec 08's cold term, unchanged.
- The prediction is `inf` if any segment with λ_i > 0 is unstable at serving count `max_containers`. This replaces today's `peak >= k * mu` test.
- `fill`, `q95` and `resid` are removed from the p95: the chain's window and queue replace them. `_containers_needed` stays for the cold term and `_on_demand`.
- **Cost and cache.** The chain depends only on (GPU, B, W_e, per-container rate). Cache it on that key, with the rate rounded to 3 significant figures, and solve at the rounded rate. Vectorise over q.

### Step 5: busy time and slot triggers (unit I)

- busy = Σ_i dur_i · serving_i · U_i, with U_i from the chain at λ_i/serving_i.
- In `_on_demand`, the scale trigger for slot j uses P(O^(j−1−buf) ≥ (j − buf − 1)·B), from step 3's convolution at the segment's rate, in place of the Poisson(λ(w + s)/1000) outstanding count. Everything else in `_on_demand` stays.
- `idle = max(0, billed − busy − cold)`, as today.

### The fallback, F1b

F1b replaces only `k` in today's Erlang C term with the serving count k_s = clip(round(L_peak), 1, max), drained at the full-batch rate: q95 = 1000·ln(C/0.05)/(k_s·μ_B − peak), C = `erlang_c(k_s, peak/μ_B)`, μ_B = 1000·B/s(B). Nothing else changes.

- F1b replaces the chain as unit Q's candidate **only if the chain cannot be frozen**: it fails a precondition below, or the timing run's budget. It then goes through the same gate.
- If the chain is frozen and fails the gate, F1b is **not** tried: one candidate meets the gate, never two. Another attempt needs a new spec.
- Unit I needs the chain. If F1b is the candidate, unit I is dropped.
- **Exposure:** the literature round already probed F1b on devg2 tasks (median |log(sim/pred)| on burst/ramp/steady 0.47/0.50/0.19 against the base's 1.04/0.68/0.19). The gate's traces are fresh.

## Freezing the code

1. **Develop** against unit tests and the preconditions only. Preconditions may be re-run while developing; they use namespace `q09dev` and synthetic tasks, never the gate's task sets.
2. **Freeze unit Q:** one commit sets `analytic.py` to the unit Q version and writes `results/v2/planner_queue/freeze.json` with:
   - the commit's `analytic.py` sha256;
   - the precondition results;
   - the timing run.
3. **Freeze unit I:** one commit on top changes `analytic.py` to the unit I version and adds its sha256 to `freeze.json`.
4. **Only then** run the gate. No change to `analytic.py` after step 3, ever, under this spec. If a unit is rejected, revert it (unit I alone, or both units if Q is rejected) in one follow-up commit, together with that unit's tests.

**Existing tests.** An existing test that fails under the new model may change only if it encodes a value of the old formula rather than a simulator fact. Name each one, with that reason, in the freeze commit's message and in the Deviations row (spec 08 review, I6).

### Preconditions (degenerate checks), recorded at the freeze

These run on synthetic tasks built from the first rerank-std task in `results/v2/tuning/dev8/tasks.jsonl`: its GPUs, gap model removed, steady traffic, one container pinned (`min_containers` = `max_containers` = 1, buffer 0). If `Config` refuses that off-grid config, the implementer may build the simulator call directly, and records a `Ruling:` in the commit.

- **P1, wait 0:** B ∈ {1, 4, 16, 32} at load λ·s(B)/(1000·B) ∈ {0.3, 0.6, 0.9}, on that task's cheapest GPU. The chain's p95 is within ±10% of the median simulated p95 over 5 `q09dev` seeds, in all 12 cases.
- **P2, wait > 0:** B = 16, load 0.6, wait ∈ {20, 50, 100}. Within ±15% in all 3 cases. This tests the window transition, which the literature round never ran.
- **P3, exact result:** at B = 1 the chain's mean wait equals Pollaczek–Khinchine's M/D/1 value λs²/(2·1000·(1 − ρ)) within 1%, at ρ ∈ {0.3, 0.6, 0.9}. This is a unit test.

**Timing run:** `ranked_v2(task, 1.1)` on all 86 gate tasks, single process. It records wall time only, no simulation. The budget: median ≤ 60 s and maximum ≤ 600 s per task. The base's times are recorded beside it.

## Adoption: the gate, fixed before it runs

Scores never decide. The structure follows Sargent (WSC 2010): the accuracy needed is set before the model is measured, and the check is broken out finely enough to catch a fix that is right on average but wrong where the planner picks.

**Tasks:** the same 86 as spec 08, and the script asserts the counts:
- 23 dev8 rerank-std and 22 dev8 rerank-deep, from `results/v2/tuning/dev8/tasks.jsonl`;
- spec 07's 41 devg2 gap tasks, from `results/v2/planner_gap_check/tasks_gap.jsonl`.

**Traces:** 5 fresh analysis-only seeds per task, `schema.derive_seed(task_id, "q09check", i)` for i in 0..4. Simulate with `grade.evaluate`: full simulation, `trace_seed = seed`.

**Config sample per task:** the union of
- the base planner's first 20 configs in the feasible head of `ranked_v2(task, 1.1)`;
- the candidate planner's first 20, which catches drift like the first F1 draft's toward batch size 1;
- 10 configs per B value, drawn from the grid with `np.random.default_rng(schema.derive_seed(task_id, "q09sample", 0))`.

**Per config:** sim = the median of the 5 simulated p95s; ratio error e = |log(sim ÷ pred)|, with e = 0 when both are infinite and e = +inf when only one is. Infinite simulated p95s (drops) count as +inf.

**Cells:** profile (rerank-std, rerank-deep, gap) × scenario (steady, burst, diurnal) × batch group (B = 1, B > 1). A cell with fewer than 20 configs is reported, not judged.

**Adopt unit Q only if all four hold**, candidate against base (base = this branch's `analytic.py` before step 2):
1. The overall median e is lower. A tie is not lower.
2. No judged cell's median e is more than 0.05 higher.
3. The false-pass rate is no higher, both overall and in the boundary band, where 1.1 × predicted p95 lies within ±20% of the p95 target. Report each with a 90% Wilson interval.
   - A false pass is a config predicted feasible on p95 (1.1 × p95 ≤ target) whose simulation meets the p95 target on fewer than 4 of 5 traces.
   - Each planner's rate is over its own predicted-feasible configs in the sample.
4. The timing run met its budget.

**Adopt unit I only if unit Q was adopted and all three hold**, unit I against unit Q:
1. The overall median of |sim idle − pred idle| ÷ idle budget is lower. Sim idle is the median over the 5 traces.
2. No judged cell's median is more than 0.05 higher.
3. The false-pass rate against the idle budget is no higher: predicted idle ≤ budget, but simulated idle over budget on 2 or more of 5 traces.

Billed, busy and cold time, predicted and simulated, are reported per cell beside it.

**Same code apart from `analytic.py`:** run base, Q and I from temporary worktrees at their three commits. `gate.json` records each commit and the sha256 of `capacitybench/{analytic,sim,grade,search}.py`; only `analytic.py` may differ. Remove the worktrees afterwards.

**Cost:** roughly 86 × up to 120 configs × 5 traces. A `--limit N` smoke run writes to `results/v2/planner_queue/smoke/` and must not touch the gate's outputs.

**Exposure, disclosed in the row:**
- The author saw spec 07's and spec 08's results, their reviews' per-task analyses, and the literature round's F1b numbers on devg2.
- The traces here are fresh.
- `devg3` and seed 3003 stay unseen. They are reserved for the gap check's re-run, which comes after this spec, under its own commit.

## Diagnostics (reported, never decisive)

`analysis/planner_queue_check.py` writes `results/v2/planner_queue/gate.json` and `.md`:
1. the gate above, with each criterion's numbers and the decisions;
2. per config in the sample: the predicted serving count against the simulated time-averaged ready (not cold) count per segment. On `buffer_containers` > 0 configs, add per-container batch counts and stop times, which show whether buffer containers serve and persist;
3. the split's bias on pinned 2- and 4-container steady runs;
4. on one-container configs, the spread of per-trace p95 with the gap on and off;
5. `queueing_v2` and `plan_probe` on the 24 v1 tasks for base, Q and I, over `calibrate_v1.MARGINS`, with `plan_probe` at δ* = 0.0, graded as `analysis/calibrate_v1.py` grades them (spec 08's precedent, AGENTS.md rule 14);
6. `queueing_v2` scores on the 86 tasks, base, Q and I, on the `q09check` traces, with the oracle re-simulated on them.

## Why it matters, and what else moves

- `queueing_v2` is V4's confirmatory comparator. `plan_probe` walks `ranked_v2` (`capacitybench/search.py:246`), so it changes too, and it is a candidate for B*, V3's comparator.
- A faithful planner changes what the 1.1 margin, tuned on v1 against an underpredicting planner, compensates for. The margin stays; diagnostic 5 shows the shift.
- No scored task has been drawn. This is a dated, disclosed amendment made before any data, like specs 03 and 08.

## Branch and gate

- Branch `task-09-planner-queue-model`, from the tip of `task-08-planner-fixes` (c2b8e36). Don't rebase; merge later commits in.
- **PR gate:** `analytic.py` is registered by hash in Addenda 4 and 5 and locked while tier (c) runs. Open the PR, into `v2-integrate`, only after:
  - the tier (c) results commit is on `origin/v2-integrate` (AC-0);
  - specs 03, 07 and 08 have merged.
- The only file changed under `capacitybench/` is `analytic.py`. Nothing under `data/`, `modal_profiling/` or `scripts/` changes. Generation never imports `analytic`, so committed tasks and prompts are unaffected.
- One appended Deviations row in `docs/v2/preregistration.md`. It covers:
  - both units' sha256 values and decisions;
  - the gate's numbers;
  - the preconditions and timing;
  - the existing tests changed;
  - the diagnostics;
  - the effect on `plan_probe`;
  - the margin and δ* left as tuned;
  - the exposure note.

  Never edit an earlier row. No absolute local paths in committed files.

## Acceptance criteria

In the commands:
- **`PY`** is the project venv's Python (AGENTS.md section 8). Every Python command runs from the worktree root as `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY ...`.
- **`PT`** stands for `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -m pytest -q -o addopts="" -p no:cacheprovider`.
- **`OWN`** is `origin/v2-integrate...HEAD` (three dots). Run AC-6 and AC-8 after specs 03, 07 and 08 have merged and `v2-integrate` has been merged into this branch.
- **`Q`** is the directory `results/v2/planner_queue`.

| ID | Check | Command | Expected |
| --- | --- | --- | --- |
| AC-0 | The tier (c) results are committed before the PR opens | see the commands below the table | `1` or more |
| AC-1 | Chain unit tests pass, including P3 (M/D/1), stability, truncation mass and the B = 1 reduction | PT `tests/test_analytic_chain.py` | 0 failed |
| AC-2 | Preconditions P1 and P2 passed at the freeze, and the timing run met its budget | see the commands below the table | `True True True` |
| AC-3 | `analytic.py` is a frozen version: unit I's hash if both units are adopted, unit Q's if only Q is, the base's if Q is rejected | see the commands below the table | `True` |
| AC-4 | The freeze record was committed before the gate's results | see the commands below the table | `ok` |
| AC-5 | The gate's decisions are the rules' output, recomputed from the stored values, on checkouts that differ only in `analytic.py` | see the commands below the table | `True True True`, then the decisions |
| AC-6 | Only this task's files change | `git diff --name-only OWN` | only `docs/tasks/09-planner-queue-model.md`, `capacitybench/analytic.py`, `tests/test_analytic.py`, `tests/test_analytic_chain.py`, `analysis/planner_queue_check.py`, `tests/test_planner_queue_check.py`, `docs/v2/preregistration.md`, and paths under `results/v2/planner_queue/` and `docs/research/planner-queue-model/` |
| AC-7 | Committed task data and default prompts unchanged | `git diff --stat OWN -- data/`, and PT `tests/test_prompts_v2.py tests/test_v1_golden.py` | no output; 0 failed |
| AC-8 | One Deviations row added, none edited, and it names the final `analytic.py` hash | see the commands below the table | `1`, `0`, `1` |
| AC-9 | No absolute local paths in committed research notes | `grep -rn "/Users/\|/private/tmp" docs/research/planner-queue-model` | no output |
| AC-10 | Full suite green | PT | 0 failed |

AC-0:

```bash
git fetch -q origin && git log origin/v2-integrate --format=%s | grep -c '^data(v2): tier (c) results'
```

AC-2:

```bash
env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -c "import json;f=json.load(open('results/v2/planner_queue/freeze.json'));p=f['preconditions'];t=f['timing'];print(all(abs(x['pred']/x['sim']-1)<=0.10 for x in p['P1']) and len(p['P1'])==12, all(abs(x['pred']/x['sim']-1)<=0.15 for x in p['P2']) and len(p['P2'])==3, t['median_s']<=60 and t['max_s']<=600)"
```

AC-3:

```bash
env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -c "import json,hashlib;f=json.load(open('results/v2/planner_queue/freeze.json'));g=json.load(open('results/v2/planner_queue/gate.json'));h=hashlib.sha256(open('capacitybench/analytic.py','rb').read()).hexdigest();d=g['decisions'];want=f['sha_I'] if d['I']=='adopt' else f['sha_Q'] if d['Q']=='adopt' else f['sha_base'];print(h==want)"
```

AC-4:

```bash
git merge-base --is-ancestor "$(git log --format=%H --diff-filter=A -- results/v2/planner_queue/freeze.json | tail -1)" "$(git log --format=%H --diff-filter=A -- results/v2/planner_queue/gate.json | tail -1)" && echo ok
```

AC-5:

```bash
env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -c "
import json;g=json.load(open('results/v2/planner_queue/gate.json'));q,i,t,h=g['Q'],g['I'],g['timing_ok'],g['hashes']
okq=t and q['median_e_cand']<q['median_e_base'] and q['max_cell_worsening']<=0.05 and q['fp_cand']<=q['fp_base'] and q['fp_band_cand']<=q['fp_band_base']
oki=okq and g['I_tested'] and i['median_err_cand']<i['median_err_base'] and i['max_cell_worsening']<=0.05 and i['fp_cand']<=i['fp_base']
same=all(len({h[k][f] for k in h})==1 for f in ('sim.py','grade.py','search.py')) and len({h[k]['analytic.py'] for k in h})==len(h)
d=g['decisions'];print((d['Q']=='adopt')==okq,(d['I']=='adopt')==oki,same);print(d)"
```

AC-8:

```bash
git diff OWN -- docs/v2/preregistration.md | grep -c '^+| '
git diff OWN -- docs/v2/preregistration.md | grep -c '^-| '
git diff OWN -- docs/v2/preregistration.md | grep '^+| ' | grep -c "$(shasum -a 256 capacitybench/analytic.py | cut -d' ' -f1)"
```
