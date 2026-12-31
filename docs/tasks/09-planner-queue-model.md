# 09: replace the planner's queue term with a bulk-service chain (F1, batch size 1, idle)

**Who:** Leo and Claude (decided 2026-12-31 UTC). **Cost:** $0: CPU only, no Modal, no LLM. **Size:** two to three days.

**Revision 8.** Revision 7 (b14ee54) had a scoped check: approve with changes, 4 important (W-1 to W-4) and 6 minor (W-5 to W-10), all wording. This revision applies them.

**Revision 7.** Revision 6 (a9904e1) had an independent clean-context review: approve with changes, 0 critical, 5 important (V-1 to V-5), 8 minor (V-6 to V-13). This revision addresses them; each fix cites its label. To decide V-4, the review ran 11 new grid-style simulations in namespace `q09rev6`. They are not P5 configurations, and the exposure note lists them.

**Revision 6.** Revision 5 (5fda220) was approved and built up to the freeze (5fda220..7be5493, not frozen). Smoke run 1 (development data, `q09smoke`) then showed unit Q failing the gate as written: median |log(sim/pred)| 0.457 against the base's 0.172. The cause was step 3's even split, not the code. The simulator keeps one FIFO queue for all containers and at most one forming batch, so splitting λ over k containers overpredicted the p95 by 1.03× to 5.7× with 2–8 containers pinned (`q09dev`, no gap model). The grid's cases labelled `g1` are seed replicates, not gap cases, because the dev8 task has no gap model (V-12). The owner approved a revision (2026-12-31). A literature round, `pooled-container-queue` (`reports/CapacityBench pooled container queue.md`, outside this repo; its notes go in under `docs/research/pooled-container-queue/`, with a correction note that the report's "gap-on" grid cases are seed replicates, V-12), found no published p95 model for several batch servers sharing a queue. It pointed to van Hoorn & Tijms's M/G/c construction, which revision 6 adapts as step 3b. Revision 6 changes:
- step 3's last bullet, steps 3b and 4;
- Scope;
- P4's band, the new P5 and the precondition count;
- the timing paragraph's base time;
- the `freeze.json` schema;
- AC-1, AC-2, AC-6 and AC-9;
- the exposure note and the row's list of guesses (V-12).

Steps 1–3 and 5, the gate and its criteria are unchanged.

**Revision 5.** Revision 1 (c94ce1e) had an independent review: rework, with 3 critical, 12 important and 10 minor findings. Revision 2 (9b05fb3) addressed them, and its re-review approved with changes: 0 critical, 7 important (I-1 to I-7), 9 minor (N1–N9). Revision 3 (2aa1d9e) addressed those; its scoped check approved with changes (2 important, R-1 and R-2; 7 minor, R-3 to R-9), and revision 4 (7b271b1) addressed them. Its scoped check approved with changes (1 important, N-1; 5 minor, N-2 to N-6), which this revision 5 addresses as wording only. Each fix cites its finding's label.

Spec 08 fixed the planner's cold-start condition (F2) and deferred three flaws in `analytic.predict_v2` to this spec:
- **F1:** the queue term is Erlang C over `max_containers` servers, but often only one container is serving, so waiting is underpredicted. A request-level M/M/k fix overpredicted 3–7×, because it ignores bulk service.
- **Batch size 1:** at `max_batch_size` 1 the predictions fail, for the same two reasons (too many servers, cold starts), not for want of a special case.
- **Idle:** busy time comes from a fixed effective batch, and the on-demand slot triggers from a Poisson outstanding count, so idle spend is missed.

The literature round (`reports/CapacityBench planner queue model.md`, outside this repo; its notes go in as research round `planner-queue-model` under `docs/research/`) found no published p95 model that fits. It recommends one model for all three: each serving container is a bulk-service queue, solved as a small embedded Markov chain, fed the number of containers the autoscaler actually keeps serving. In the researchers' own numpy tests (not `capacitybench.sim`) the chain's p95 came within 1.5% of simulation; every cheaper approximation missed by 5–41%.

## Scope

Two units, each frozen and gated separately:
- **Unit Q (p95):** the chain, the serving-count rule and the pooled latency (step 3b, revision 6) replace the Erlang C and residual terms. This fixes F1 and batch size 1.
- **Unit I (idle):** busy time and the on-demand slot triggers come from the same chain. Gated only if unit Q is adopted, since it uses Q's quantities.

**Out of scope, stays as it is:**
- the cold term, which stays spec 08's all-or-nothing term. A graded per-burst cold delay would also fix spec 08's known over-penalty (13 burst-kind configs on steady devg2 tasks, 23 of 138 in its review), but it is a third unit for a later spec;
- the gap's tail: spec 07's provisional V1 decision is settled by its `devg3` re-run after this spec, not here;
- pooling refinements beyond step 3b, such as per-container gaps in the pooled wait;
- `PLANNER_MARGIN` (1.1) and `DELTA_STAR` (0.0): re-tuning either is the owner's decision. The diagnostics report how far this spec moves their basis;
- the v1 planner `predict`, whose results are final;
- sub-second (OU) traffic: no gate task uses it (M8). If v2b draws it, the planner is unvalidated there, and the row says so.

## The model, frozen here

Notation:
- s(b) = `interp_latency(_gpu(task, c), b)` in ms. It already includes the gap's median (spec 03). Queueing is convex, so the median gap is expected to bias one-container predictions low at high load (M5).
- W_e = `_eff_wait(task, c)`. The window applies only when **windowed** = (`wait_ms` > 0 and B > 1); otherwise a batch executes at once. B = `max_batch_size`.
- (dur_i, λ_i) are the segments from `_segments`. Segments with λ_i = 0 are skipped in step 3 and have weight 0 in step 4 (M3). sd = `scaledown_window_s`.
- **Poisson truncation (M1).** Every Poisson draw is truncated where the upper tail is under 1e-12, and the lost mass is added to the last kept value.
- The model has **no fitted constants**. Every number below is fixed here.

What the simulator does (`sim.py:317–327, 342–353, 397–431`, as the review checked it):
- A completion with q ≥ B waiting executes B at once.
- A completion with 0 < q < B executes min(q, B) at once if not windowed. If windowed, it opens a forming batch with the q requests, which closes at open + W_e.
- An arrival at an idle container opens a batch with itself, which executes at once if not windowed.
- Every arrival joins the oldest forming batch. A batch executes the instant it fills to B.
- Outstanding is incremented before the autoscaler runs. The target is ceil(outstanding/B) + buffer while outstanding > 0, floored at `min_containers` and capped at `max_containers`.
- A ready container that has gone unused for sd is stopped when it is above target.

### Step 1: single-container chain at rate λ (C3)

The state q is the number of requests waiting at a completion; q = 0 means the container falls idle. A **cycle** runs from one completion to the next, in up to three phases:
1. **Idle**, only if q = 0: it lasts until the next arrival, with mean 1000/λ ms. That arrival becomes the batch's first request, so q0 = 1. Otherwise q0 = q.
2. **Forming**, only if windowed and q0 < B. A_W ~ Poisson(λ·W_e/1000) arrivals join.
   - If q0 + A_W < B, the forming phase lasts f = W_e, and b = q0 + A_W.
   - Otherwise it lasts f = min(W_e, 1000·(B − q0)/λ), the fluid fill time, and b = B. The fluid time is a guess; P2-fill tests it (R-3).
3. **Service**: when not forming, b = min(q0, B) and f = 0. Service takes d = s(b).

Next state: q' = max(q0 − b, 0) + Poisson(λ·d/1000) (N1). Only service-time arrivals queue, because a forming batch executes the instant it fills (`sim.py:401–403`).

- **Stability:** λ·s(B)/1000 < B.
- **Truncation (M1, I10):** solve with N0 = 4B + 64 states, and double N until the stationary mass in states above N/2 is under 1e-9. If N would exceed 5,000, treat the rate as unstable.
- **Solver:** P is upper Hessenberg in blocks, since q' ≥ q − B. Solve π = πP with a banded or dense solve; the method is the implementer's choice, the result is not.
- **Time weights:** cycle mean length E[C|q] = 1000/λ·[q = 0] + E[f|q] + E[d|q]. The time share of each phase is π(q)·E[phase|q] / Σ_q π(q)·E[C|q].
- **Utilisation:** U = Σ π(q)·E[d|q] / Σ π(q)·E[C|q].

### Step 2: the tagged request's latency, and the outstanding count (C3, I2)

By PASTA, an arrival lands in each phase with probability equal to that phase's time share. Offsets inside a phase are integrated over 24 equal midpoints.

- **Idle phase:** the arrival opens the batch. Latency = f + s(b), with f and b from step 1 at q0 = 1 (f = 0, b = 1 if not windowed).
- **Forming phase**, of a batch with q0 and outcome (A_W, f, b), at offset v ∈ (0, f): latency = (f − v) + s(b). The outcomes are weighted by P(A_W)·f, and the tagged request is taken as one of the b, with no size-bias correction (N2).
- **Service phase** of state q, batch b, r = max(q0 − b, 0) still waiting, at offset u ∈ (0, d):
  - Position p = r + J + 1, with J ~ Poisson(λ·u/1000). The request waits m = floor((p − 1)/B) full batches of s(B).
  - Its own batch opens with Q_own = (p − m·B) + K requests, K ~ Poisson(λ·(d − u + m·s(B))/1000).
  - If Q_own ≥ B or not windowed: b_own = min(B, Q_own) and the window is 0.
  - Otherwise: a forming phase from q0 = Q_own, with outcome (f_own, b_own) as in step 1.
  - Latency = (d − u) + m·s(B) + f_own + s(b_own).
- **Outstanding count O**, seen by an arrival just before it is counted:
  - 0 in the idle phase;
  - q0 + Poisson(λ·v/1000) at offset v of a forming phase, capped at B − 1;
  - b + r + Poisson(λ·u/1000) at offset u of a service phase.

  O's distribution is the same phase mixture, with the same weights.

The result of step 2 is a discrete latency distribution and a discrete O distribution for (GPU, B, W_e, λ).

### Step 3: serving count per segment (C1, I1, I3)

O^(m) is the outstanding count over m containers, each at rate λ_i/m: the m-fold convolution of step 2's O. Below, s_k is defined for every k ≤ max − buf by the formula in the search, whether or not the search reaches k (R-5). P(O^(m) ≥ x) is taken as 1 when λ_i/m is unstable.

- **Trigger window:** T_i = sd for every segment of a steady or diurnal task, and min(dur_i, sd) for every segment of a burst-kind task (N8). A container scaled up stays up for one window, so what decides whether it is kept is triggers per window, not per segment. This is a guess; diagnostic 2 tests it.
- **Buffer in use:** with k serving containers, the buffer is in use if λ_i·T_i·(1 − I_k)^k ≥ 1. Here I_k is the idle-phase time share of one container at λ_i/k, and I_k = 0 when λ_i/k is unstable (I-7). Under most-recently-idle routing, a buffer container gets work only when all k are busy, and forming counts as busy (I1, point 5). The independence across containers is a guess. The simulator's routing departs from it both ways (I-7): at wait 0 any free container takes the next arrival, so more containers serve; under a window an arrival reaches a free container only if none is forming, so fewer do. P4 and diagnostic 2 test it.
- **Search:** for k = 1, 2, … with k + buf ≤ max:
  - s_k = k + buf·[buffer in use at k];
  - the next container is triggered when pre-arrival O^(s_k) ≥ k·B, which is target ≥ k + buf + 1;
  - k qualifies if λ_i/s_k is stable and λ_i·T_i·P(O^(s_k) ≥ k·B) < 1.
  - k_i is the first k that qualifies. If none does, k_i = max − buf, and s is computed the same way, capped at max.
- **Backlog starts (I-1, R-2).** The simulator's start-up and bursts bring up containers that the steady search never reaches: at HAND 150 rps it runs all 8, where the search picks 4. Segments are processed in time order, after a warm-up pseudo-segment w with rate λ_w = `_rate(spec, −WARMUP_S)` (as `_on_demand` uses); serving_w = max(carried_w, min), defined below (N-1).
  - μ_B = 1000·B/s(B). A segment i is a **rise** if λ_i > λ of the previous segment (for w: if λ_w > 0, from a pool of min).
  - At a rise, the pool before it is L = serving of the previous segment, **after** its running max (for w: min). The backlog over the cold start is β = max(0, λ_i − L·μ_B)·cold_start_ms/1000 requests, and the rise starts j_i = min(max, max(min, ceil(β/B) + buf)): `_on_demand`'s rule, with μ_B from the chain's s.
  - **Cut:** cut_i(x) = the largest c ≤ x such that container c is used at least once per window, λ_i·T_i·(1 − I_{c−1})^{c−1} ≥ 1, with I as in the buffer rule; min if none.
  - **Carry:** carried_w = j_w (if w is a rise, else min); then carried_i = max(cut_i(carried_{i−1}), cut_i(j_i) if i is a rise). The cut applies in every segment, the rise segment included. A segment with λ_i = 0 sets carried_i = min, and its serving is max(min, the running maximum over the earlier segments in its window), so the next segment's L is defined (N-1).
- **Floor and memory:** serving_i = max(s_{k_i}, carried_i, min). Then take a running maximum over the segments j with end_j > start_i − sd (M6). The pseudo-segment w ends at t = 0.
- **Unstable segment:** only if λ_i/max is unstable. If serving_i is unstable but a larger count ≤ max is stable, serving_i is raised to the smallest stable count.
- Step 3's triggers, and unit I, use the step-1 chain at λ_i/serving_i: an even split. **Revision 6:** the latency no longer does. The split overpredicted the p95 by 1.03× to 5.7× with 2–8 containers pinned, because the simulator pools containers in one FIFO queue and keeps at most one forming batch. Step 3b replaces it for the p95. Step 3 stays. In smoke run 1 the serving count matched the simulated ready count with a median ratio of 1.0, but it was above the ready count in 14% of wait-0 segments and 30% of windowed ones. In P4 it was below: 2 against 2.6–4 on `p4-hand60`, and 3 against 3–4 on `p4-hand60-buf` (V-8). Under step 3b the p95 falls steeply with k (`p4-hand60`: +13.6% at k = 2, −5.8% at 3, −17.5% at 4), so an over-count becomes an underprediction.

### Step 3b: the latency with k containers sharing one queue (revision 6)

The simulator has one FIFO queue for all containers. At most one batch forms at a time, and it fills at the segment's full rate λ_i. For segment i, with k = serving_i:
- **Rate (V-1, W-2).** Every rate in step 3b is λ_f = k·r, where r = round3(λ_i/k) is step 3's per-container rate and round3(x) = `float(f"{x:.3g}")`, three significant figures. This includes the fast chain's rate, the forming phase's fill rate, and the means of J and K.
- **Fast chain.** Step 1 at rate λ_f with the service table s_f(b) = s(b)/k: one server k times as fast, with the same W_e, truncation and solver. Its stability test, λ_f·s_f(B)/1000 < B, is r·s(B)/1000 < B, so it agrees with step 3's. If its truncation would need N > 5,000, the segment counts as unstable and the prediction is `inf`. U_f is its utilisation.
- **Probability all k are busy:** P_W = C(k, a), Erlang C with k servers and offered load a = k·U_f. C = 1 if a ≥ k; otherwise C = (a^k/k!)·k/(k − a) ÷ (Σ_{n<k} a^n/n! + (a^k/k!)·k/(k − a)). At k = 1, P_W = U_f.
- **Latency distribution.** As step 2, on the fast chain's phases and weights, with three changes:
  1. **Own service at the real s.** Idle phase: f + s(b). Forming phase: (f − v) + s(b). Service phase: the own term is f_own + s(b_own). Requests ahead drain in m full batches of s_f(B).
  2. **Time to the next completion** in a service phase with batch b. With midpoints p_j = (j + 0.5)/24 for j in 0..23:
     - r_j = s(b)·(1 − (1 − p_j)^{1/k}), the minimum of k independent residuals uniform on (0, s(b)) (van Hoorn & Tijms 1982);
     - the elapsed time is u_j = s(b)·(1 − p_j^{1/k});
     - J ~ Poisson(λ·u_j/1000), and K ~ Poisson(λ·(r_j + m·s_f(B))/1000);
     - latency = r_j + m·s_f(B) + f_own + s(b_own).
  3. **Re-weighting.** The idle and forming phases' weights are multiplied by (1 − P_W)/(1 − U_f), and the service phases' by P_W/U_f. A factor is 0 when its denominator is 0.
- **k = 1.** Every change vanishes algebraically: s_f = s, P_W = U_f, r_j = s(b) − u_j, and the 24 offsets are step 2's. To make the reduction bit-identical, step 3b at k = 1 calls step 2 directly (V-10). P1–P3 are unaffected.
- **Guesses.** All are disclosed in the row:
  - Erlang C for P(all k busy), with the fast chain's busy share as the load. On the 36 wait-0 development cases with k ≥ 2, it matched the simulated share of requests that wait to within 0.04. It is not validated under a window, where the simulator's waits include the forming time (V-7).
  - Forming counts as "not all busy".
  - **The fast server's forming phase stalls all k containers (V-2).** By time scaling, the fast chain at (s/k, λ, W_e) is the split chain at (s, λ/k, k·W_e): a window of k·W_e per container. In the simulator, one forming container leaves k − 1 free. So step 3b overpredicts under a window, increasingly with k·W_e/s(B). At B = 32, wait 50 and load 0.6, pred/sim was 1.27, 1.48 and 1.86 at k = 2, 4 and 8 (grid), and 2.02 and 1.96 at k = 12 and 16 (`q09rev6`). At wait 0 there is no such trend: 0.93–1.35 for k ≥ 2.
  - The elapsed time u_j is paired anti-comonotonically with r_j. That is exact at k = 1 and a guess above it, and it implies a phase length 2s(b)/(k + 1) against the s(b)/k the fast chain weights it by (V-6).
  - All k residuals use the current phase's batch size b (V-6).
  - The fast server for the drain.
  - Residuals uniform and independent.
  - Per-container gaps ignored beyond the median gap already in s.
- **Development evidence** (exposure; these are the cases the model was chosen on):
  - **Pinned grid.** 84 `q09dev` cases, one GPU (the dev8 task's cheapest), k ∈ {1, 2, 4, 8}, B ∈ {1, 4, 16, 32}, wait 0 or 50, per-container load 0.3/0.6/0.9, 10 traces each. Median |log(pred/sim)| was 0.079, against the split's 0.186; pred/sim ran from 0.85 to 1.86, with one case below 0.90.
  - **Variant 1, not chosen (V-3).** It used a uniform residual on (0, s(b)/k) in place of change 2.

    | | Variant 1 | Step 3b | Split |
    | --- | --- | --- | --- |
    | Grid median, all 84 cases | 0.023 | 0.079 | 0.186 |
    | Grid median, the 63 cases with k ≥ 2 | 0.029 | 0.114 | 0.291 |
    | Grid cases below 0.90 | 12 (worst 0.76) | 1 | — |
    | `p4-hand150` | −33% | −16.9% | — |
    | Smoke median e, `q09smoke` tasks | 0.052 | 0.053 | — |
    | Smoke median e, 2 secondary tasks | 0.069 | 0.144 | — |
    | Smoke false passes | 4 of 135 | 0 of 131 | — |

    So variant 1 is as accurate or more on every median. Step 3b gives up median accuracy, mainly by overpredicting under a window (V-2), in exchange for fewer underpredictions. It was chosen because underprediction is the costly direction for a planner. Variant 1 also gives 0.74 at `rev6-k12-B32-w0-r0.6`, a −26% error that would fall outside a −25% lower bound like P5's. That is a `q09rev6` case, not a P5 case (W-9).
  - **Smoke run 1's rows, re-predicted offline.** On its 4 `q09smoke` tasks: median e 0.053 against the base's 0.172, with every judged cell lower. On its 2 secondary tasks: 0.144 against 0.241. False passes: 0 of 131, against the base's 35 of 169.

### Step 4: the p95 (unit Q)

- p95 = the nearest-rank 95th percentile of the mixture of the segments' step-3b latency distributions at (λ_i, serving_i), each weighted by λ_i·dur_i, with λ_i the unrounded segment rate (only the chains and Poisson means use rounded rates, W-8): the smallest latency whose cumulative weight is at least 0.95. Then add spec 08's cold term, unchanged.
- The prediction is `inf` if any segment with λ_i > 0 is unstable by step 3's rule, or if step 3b's fast chain for that segment would need N > 5,000 (W-3). This replaces today's `peak >= k * mu` test.
- `fill`, `q95` and `resid` leave the p95, replaced by the chain's window and queue. `_containers_needed` stays for the cold term and `_on_demand`.
- **Cache (M2, I10):**
  - Cache the chain and its O distribution on (GPU, B, W_e, ρ), where ρ = the per-container rate rounded by `float(f"{x:.3g}")`. Stability is judged at the rounded rate.
  - Cache the convolutions and trigger probabilities on (GPU, B, W_e, rounded λ_i, m).
  - Cache step 3b's fast chain and latency distribution on (GPU, B, W_e, k, r), with r = round3(λ_i/k) as in step 3b; the chain's rate is k·r (W-1).
  - Vectorise over q.

### Step 5: busy time and slot triggers (unit I)

- busy = Σ_i dur_i · serving_i · U_i, with U_i from the chain at λ_i/serving_i.
- In `_on_demand`, three things change (I-2), so that unit I uses step 3's rules:
  - slot j's scale trigger `ps` becomes P(O^(m_j) ≥ (j − buf − 1)·B), with m_j = s_{j−buf−1} from step 3's search, in place of the Poisson(λ(w + s)/1000) count. It is 1 for j ≤ buf + 1;
  - slot j's use trigger `pu` becomes (1 − I_{j−1})^{j−1}, the chance that all j − 1 lower slots are busy, with the same independence guess as the buffer rule;
  - which slots ever start: `lam * dur * ps >= 1` becomes λ·T_i·ps ≥ 1, step 3's trigger window.
- Everything else in `_on_demand` stays, including its rise rule, and `idle = max(0, billed − busy − cold)`. So unit I computes rises from `_on_demand`'s own live pool, and keeps a carried container only for `_live_fraction`'s share of the time, while step 3 keeps it whole. Busy can therefore rest on more containers than billing keeps. This is a stated guess (R-6).

### The fallback, F1b

F1b changes only today's Erlang C term:
- k_s = clip(round(L_peak), 1, max) and μ_B = 1000·B/s(B);
- C = `erlang_c(k_s, peak/μ_B)`;
- q95 = 0 if C ≤ 0.05, otherwise 1000·ln(C/0.05)/(k_s·μ_B − peak);
- the prediction is `inf` if k_s·μ_B ≤ peak.

Today's `peak >= k * mu` test, at k = max, stays (M4).

- F1b becomes unit Q's candidate **only if the chain cannot be frozen**, under the stopping rule below. It then goes through the same gate.
- If the chain is frozen and fails the gate, F1b is **not** tried: one candidate meets the gate, never two.
- Unit I needs the chain. If F1b is the candidate, unit I is dropped.
- **Exposure:** the literature round already probed F1b on devg2 tasks: median |log(sim/pred)| on burst/ramp/steady was 0.47/0.50/0.19, against the base's 1.04/0.68/0.19. On those tasks an F1b gate would be close to known in advance (I5). That is one reason the confirmatory sample below is a freshly generated task set.

## Freezing the code

- **Base (I8):** `analytic.py` sha256 `0038c79482fb5443f59bbf130a9bb5ad2d962b9108e104f4a2199e1049c17811`, at c2b8e36. Any upstream change to `analytic.py` merged in before the PR voids the freezes, and the spec restarts at a new revision.
- **Base worktree (I-5):** the unit Q freeze commit, with `capacitybench/analytic.py` replaced by `git show c2b8e36:capacitybench/analytic.py`. The script asserts its sha equals the pinned base and records this as `base_source` in `gate.json`. So base, Q and I differ only in `analytic.py`, whatever else was merged.
- **Speed-ups (I-6, R-7)** are allowed before each freeze if they leave predictions bit-identical. The check: a sha256 over `predict_v2`'s outputs, as `repr` of the floats, for every config of the first steady rerank-std and the first burst rerank-deep task in `results/v2/tuning/dev8/tasks.jsonl`. Each speed-up appends its before and after hashes to `results/v2/planner_queue/dev_log.jsonl`, which is committed. The final values go in `freeze.json` as `pred_hash_Q` and `pred_hash_I`.
- **Smoke runs (R-8)** may run any time, and each one appends a line to `dev_log.jsonl` (time, commit, `analytic.py` sha). They are development data on tasks no gate uses.
- **What may change before the freeze (I9):**
  - code changes that make the implementation match this text;
  - changes to the text itself, each appended to this spec as a dated `Ruling:` before the freeze and listed in the freeze commit and in the row.

  After the freeze, nothing changes.
- **Stopping rule (I9):**
  - Preconditions P1, P2, P4 and P5 may be run at most **3 times** in total, and every run is logged in `freeze.json`. Revision 6 restarts the count. The two revision-5 runs (on the split) stay logged in `dev_log.jsonl` and do not count. Every precondition line written under revision 7 or later carries `"revision": 7`. Only lines with `revision` ≥ 7 count toward the limit of 3, lines without the field (revision 5) do not, and `preconditions_main` filters on it (V-11, W-5). `timing_chain` and `timing_candidate` must be measured on step 3b's code, with its `analytic.py` sha in the record's `analytic_sha` field (W-7); revision 5's timing lines are superseded. A run is one invocation of the precondition command, which always computes every case; a partial run still counts (N6).
  - If they still fail on the third run, the chain cannot be frozen and F1b becomes the candidate.
  - **Order (I-4):** the timing run comes after the preconditions pass, and never decides anything about fidelity. So it may be repeated after a speed-up. If the chain still misses the budget, F1b becomes the candidate.
  - P3 is a unit test and may run freely.

Steps, in order:
1. **Develop** against unit tests, and the preconditions within the stopping rule. Preconditions use namespace `q09dev` and synthetic tasks, never a gate task set.
2. **Freeze unit Q.** One commit sets `analytic.py` to the unit Q version and writes `results/v2/planner_queue/freeze.json` (schema below).
3. **Freeze unit I**, only if the candidate is the chain. One commit on top changes `analytic.py` to the unit I version, and fills in `sha_I` and `timing_I` in `freeze.json` (I-6).
4. **Close the freeze (R-1).** One commit, always made, whatever the outcome above:
   - if unit I missed the timing budget, it reverts `analytic.py` to the unit Q version and sets `sha_I` to null and `unit_I` to `"dropped_timing"`;
   - `unit_I` is otherwise `"frozen"`, or `"absent"` under F1b;
   - it records `sha_gate_script`, the sha256 of `analysis/planner_queue_check.py` and `tests/test_planner_queue_check.py` (I-3), and `last_sha`, the `analytic.py` sha the gate will run on.
5. **Run the gate** (I7). The gate script refuses to run unless all five hold (N-2):
   - the tree is clean;
   - HEAD's `analytic.py` sha equals `freeze.json`'s `last_sha`;
   - `sha_base` equals the pinned base;
   - `gate.json` does not exist yet;
   - the gate script and its tests match `sha_gate_script` (I-3).

   It records `freeze_commit` (the last commit touching `freeze.json`) and its start time in `gate.json`. That run order is enforced by this guard, not by git, and the row says so.
6. **On a reject:** revert the rejected unit (unit I alone, or Q, and with it unit I if `unit_I` is `"frozen"`) in one follow-up commit. Keep the check script, its tests and its results. `decisions.I` is `"not_tested"` exactly when Q is rejected or `unit_I` is not `"frozen"` (N-5).

Unit I's own tests live in a separate test module, `tests/test_analytic_unit_i.py`. So the close commit's revert of a timing-dropped unit I, or a reject of unit I, deletes that file with the code, and the suite stays green (N-3).

**Existing tests.** An existing test that fails under the new model may change only if it encodes a value of the old formula rather than a simulator fact. Name each one, with that reason, in the freeze commit's message and in the Deviations row (spec 08 review, I6).

**Test-suite time (I10).** `tests/test_search.py` runs `plan_probe` and `queueing_v2`. The full suite may grow by at most 5 minutes; record before and after in the row.

### Preconditions (degenerate checks), recorded at the freeze

**Common setup:**
- Synthetic tasks built from the first rerank-std task in `results/v2/tuning/dev8/tasks.jsonl`: its GPUs, its cheapest GPU unless named otherwise, gap model removed, steady traffic.
- One container pinned: `min_containers` = `max_containers` = 1, buffer 0. `Config` accepts this off-grid config.
- Load ρ = λ·s(B)/(1000·B).
- **Seeds (C2):** 20 per case, `schema.derive_seed(f"{case}", "q09dev", i)` for i in 0..19, where `case` is the id shown in each list below.
- **Simulated value:** the nearest-rank p95 of all measured requests pooled over the 20 traces. Prediction and simulation compare as |pred/sim − 1|.

**P1, wait 0:** case `p1-B{B}-rho{rho}`, B ∈ {1, 4, 16, 32}, ρ ∈ {0.3, 0.6, 0.9}. The band is ±10% at ρ ≤ 0.6 and ±20% at ρ = 0.9. The wider band at 0.9 is set from noise: the pooled p95 of 20 traces has a standard deviation of about 5–6% there (re-review, `p1.py`), and a literal implementation of steps 1–2 fell within −9% to +14% across disjoint 20-seed groups (N9).

**P2, windowed, 5 cases, ±15%:**
- `p2-w{W}`: B = 16, ρ = 0.6, wait ∈ {20, 50, 100}.
- `p2-rearm`: wait 50 with `rearm_ms` copied from the first devg2 gap task (I11).
- `p2-fill`: B = 16, wait 100, ρ = 0.9, on the GPU with the smallest s(16), so batches fill before W_e (C3).

**P3, exact result (unit test):** at B = 1 the chain's mean wait equals the M/D/1 Pollaczek–Khinchine value λs²/(2·1000·(1 − ρ)) within 1%, at ρ ∈ {0.3, 0.6, 0.9}.

**P4, several containers, 4 cases (I11, I-1, I-7).** These test steps 3 and 3b where several containers serve, the regime where the first F1 draft overshot 3–7× and the split 2–5×. **Revision 6 band:** −25% ≤ pred/sim − 1 ≤ +60%. It was set after step 3b's prototype gave +13.6%, −16.9%, +1.7% and +46.1% on the four cases (revision 5's simulated values). Both P4's simulations (the same seeds as revision 5) and its predictions are deterministic, so its outcome is known in advance (V-9). P4 now checks only that the implementation matches the prototype, within a band that catches gross errors. The row says so.
- `p4-hand60` and `p4-hand150`: the `hand_gpu` fixture GPU (`tests/conftest.py`), steady at 60 and 150 rps, B = 16, wait 0, min 1, buffer 0, max 8, `scaledown_window_s` 60. These start 2–3 and 8 containers.
- `p4-hand60-buf`: as `p4-hand60` with buffer 1, for the buffer-in-use rule.
- `p4-t4w50`: the dev8 task's T4, B = 16, wait 50, four containers pinned (min = max = 4, buffer 0), at per-container load 0.6.

**P5, pooled containers, 12 cases (revision 6).** These are case ids no one has simulated. Case `p5-k{k}-B{B}-{v}`, with k ∈ {3, 6, 12} containers pinned (min = max = k, buffer 0), B ∈ {2, 24}, per-container load ρ = λ·s(B)/(1000·B·k) = 0.5, and v one of:
- `w0`: wait 0, gap model removed;
- `w20g`: wait 20, with `gap_model` copied from the first devg2 gap task (`results/v2/planner_gap_check/tasks_gap.jsonl`).

**Definitions (V-5):**
- λ = 0.5·1000·B·k / s(B) rps, unrounded, as `build_case` computes it, with the raw profile table s(B) = `interp_latency(task.gpus[gpu], B)`. The gap model is applied afterwards for `w20g`. Since the model's s includes the gap median (Notation), its own load there is above the nominal 0.5, by much more at B = 2 than at B = 24; the 0.5 is a label (W-4).
- `rearm_ms` stays None, so W_e = 20.
- `gap_sha256` and `trace_sha256` stay empty.
- The GPU is the common setup's cheapest, the dev8 task's T4.
- s(24) is `interp_latency`'s linear interpolation between 16 and 32.

**Band: −25% ≤ pred/sim − 1 ≤ +150%** (V-4). The lower bound is strict, because underprediction is the costly direction and nothing else in the preconditions guards it at several containers. The upper bound only catches gross errors. Overprediction is already penalised by gate criteria 1 and 2, and step 3b's known windowed overprediction (V-2) puts the k = 6 and k = 12 `w20g` cases near +50% to +100%: an inference from the `q09rev6` points, which are not P5 cases (W-10). A fail there would send unit Q to F1b, which is much worse (median e 0.47/0.50/0.19 on devg2).

**Disclosed (V-4):**
- P5's points (wait 20, load 0.5, k ∈ {3, 6, 12}, B ∈ {2, 24}) and its first band (+90%) were set after the author's grid. They follow the literature report's untested regimes: k not a power of two, k above 8, another window, a gap.
- The upper bound moved from +90% to +150% after the review's `q09rev6` runs. Two of them, k = 12 at wait 50 and load 0.6, came out at +88% and +102%.
- Both P5's simulations and its predictions are deterministic, so P5 is effectively one shot.

**Timing run:**
- `predict_v2` on every config of all 86 secondary gate tasks, single process. Wall time only, no simulation.
- Budget: median ≤ 120 s and maximum ≤ 900 s per task. The base takes about 4–5 s per task (11,520 configs; median 4.3 s on the implementer's machine; revision 5 said about 22 s).
- The re-review counted about 455, 910 and 5,250 distinct chain keys per steady, burst and diurnal task. That leaves roughly 0.13–0.17 s per key, so vectorise. Time one diurnal task first, as a spike, before writing the gate script.
- At B = 1, `_eff_wait` returns `wait_ms`, but the chain ignores the window there, so all four `wait_ms` values share the key with W_e = 0.
- Recorded as `timing_chain` (the chain, whenever it ran), `timing_candidate` (the frozen unit Q candidate's, which criterion 4 reads) and `timing_I` (at the unit I freeze). Each records the base's times beside it, with the machine, Python and numpy versions (M9).

## Adoption: the gate, fixed before it runs

Scores never decide. The structure follows Sargent (WSC 2010): the accuracy needed is set before the model is measured, and the check is broken out finely enough to catch a fix that is right on average but wrong where the planner picks.

### Task sets (I5, M10)

- **Confirmatory, decides adoption:** a fresh set generated by the gate script **after the freeze**, with spec 07's calls (N5): `generate_v2.main_slots_v2b(replicates=4, namespace="q09g", profiles=("rerank-std", "rerank-deep"))`, then `generate.generate(..., seed=3009, sampler=tune_v2.sampler_for(None, data/v2/profiles_rebuilt.json))`.
  - The script records these parameters, the generation wall time and acceptance per cell in `gate.json`.
  - Generation runs the oracle search: expect 35–45 minutes for 96 slots at 10 workers.
  - `rerank-deep` has no gap model in that file and has never been generated from it. That is fine: it widens the set to the profile where bigger batches are cheapest.
  - Its accepted tasks are the confirmatory set. No one has seen them.
- **Secondary, reported only:** the 86 tasks of spec 08, whose per-config results the author has already seen. The script asserts the counts:
  - 23 dev8 rerank-std and 22 dev8 rerank-deep, from `results/v2/tuning/dev8/tasks.jsonl`;
  - spec 07's 41 devg2 gap tasks, from `results/v2/planner_gap_check/tasks_gap.jsonl`.
- **Cells** are defined by source and profile (rerank-std, rerank-deep, and for the secondary set dev8 vs devg2), × `task.scenario` (`steady`, `burst`, `ramp`; N7) × batch group (B = 1, B > 1).

### Traces and sample

- **Traces:** 5 analysis-only seeds per task, `schema.derive_seed(task_id, "q09check", i)` for i in 0..4. Simulate with `grade.evaluate`: full simulation, `trace_seed = seed`.
- **Config sample per task (I4):** the union of
  - the base planner's feasible head of `ranked_v2(task, 1.1)`, its first 20 configs or all of it if shorter;
  - the candidate's, the same way. This catches drift like the first F1 draft's toward batch size 1;
  - a random draw: one generator `rng = np.random.default_rng(schema.derive_seed(task_id, "q09sample", 0))`, consumed in B order 1, 4, 16, 32. For each B, take `rng.choice(len(L_B), size=min(10, len(L_B)), replace=False)` over L_B, the configs of `task.space.enumerate(task.gpus)` with that B, in enumeration order.
- Duplicates count once.
- Unit I's sample is the union of unit Q's head, unit I's head and the same random draw.

### Per-config error and rules for edge cases (I4)

- sim = the median of the 5 simulated p95s. Infinite (drops) counts as +inf.
- e = |log(sim ÷ pred)|. e = 0 when both are infinite, and e = +inf when only one is.
- **Medians** are taken with inf as +inf.
- **Cell worsening** = candidate median e − base median e, with inf − inf = 0 and inf − finite = +inf.
- **Judged cells:** a cell with fewer than 20 configs in the sample is reported, not judged.
- **False-pass rate:**
  - A false pass is a config predicted feasible on p95 (1.1 × p95 ≤ target) whose simulation meets the p95 target on fewer than 4 of 5 traces.
  - Each planner's rate is over its own predicted-feasible configs in the sample, so the two denominators differ, and the report shows both.
  - If one planner has a zero denominator: criterion 3 fails if the candidate's rate is undefined and the base's is defined, and passes if the base's is undefined (N4).
  - The boundary band is each planner's own: 1.1 × its predicted p95 within ±20% of the target.
- **False-fail rate:** a config predicted infeasible that passes in simulation. Reported per planner, never judged, so the cost of conservatism shows (M7).

### Adopting unit Q

Candidate against base, on the **confirmatory** set. Adopt only if all four hold:
1. The overall median e is lower. A tie is not lower.
2. No judged cell worsens by more than 0.05.
3. The false-pass rate is no higher, both overall and in the boundary band. Each is reported with a 90% Wilson interval.
4. `timing_candidate` met its budget.

### Adopting unit I

Only if unit Q was adopted, unit I against unit Q, on the confirmatory set. Adopt only if all three hold:
1. The overall median of |sim idle − pred idle| ÷ idle budget is lower, where sim idle is the median over the 5 traces.
2. No judged cell worsens by more than 0.05.
3. The false-pass rate against the idle budget is no higher. A false pass here is predicted idle ≤ budget, but simulated idle over budget on 2 or more of 5 traces.

Billed, busy and cold time, predicted and simulated, are reported per cell beside it.

**The secondary set** gets the same numbers, reported but not decisive.

**Same code apart from `analytic.py` (I8):**
- Run base, Q and I from temporary worktrees: base as defined under "Base worktree", Q and I at their freeze commits.
- `gate.json` records each commit and the sha256 of `capacitybench/{analytic,sim,grade,search,generate,schema,slots,traffic}.py`. Only `analytic.py` may differ.
- Remove the worktrees afterwards.

**Cost.** The planner dominates, at up to three versions × two task sets × the timing budget. Simulation is about 16 ms per trace. A `--smoke N` run uses its own namespaces and never the gate's (I-3): tasks from namespace `q09smoke` with seed 3010, traces from `derive_seed(task_id, "q09smokecheck", i)`. It writes to `results/v2/planner_queue/smoke/` and may run at any time.

### Exposure, disclosed in the row

- The author saw spec 07's and spec 08's results, their reviews' per-task analyses, the literature round's F1b numbers on devg2, and this spec's reviews, which simulated synthetic tasks and `q09dev` seeds only (never the spec's own precondition case ids).
- The backlog-start rule was added after the re-review's `q09dev` simulations at HAND 150 rps showed 8 containers serving. P4's band passed hand150 with the rule (+5%) and without it (+31%) under the split. Under step 3b and revision 6's band, it gives −16.9% at k = 8 and +22.2% at k = 4. So no precondition can fail on the rule, and only diagnostic 2 tests it (R-4, V-9).
- The confirmatory set is generated after the freeze.
- **Revision 6:**
  - The author saw smoke run 1's results: its 4 `q09smoke` tasks, 2 secondary and 2 v1 tasks, under base, the split and the split's unit I.
  - Step 3b was chosen on 84 pinned `q09dev` cases, on revision 5's P4 values and on smoke run 1's rows re-predicted offline (step 3b lists the numbers).
  - P4's band was then widened with those values known.
  - The confirmatory set and the P5 case ids remain unseen.
  - The revision-6 review ran offline re-predictions, and 11 new grid-style simulations in namespace `q09rev6`: ids `rev6-k{8,12,16}-…`, T4, no gap, B ∈ {4, 16, 32}, wait ∈ {0, 20, 50}, load ∈ {0.3, 0.6, 0.9}, 10 traces each. P5's upper bound was set after them (V-4).
  - Unit I is unchanged, so smoke run 1's unit I numbers (median idle error 0.075 against 0.098, false passes 3 of 155 against 0 of 141, one judged cell +0.052) are a fair preview, and the row says so.
- `devg3` and seed 3003 stay unseen. They are reserved for the gap check's re-run, which comes after this spec, under its own commit.

## Output files (I6)

**`results/v2/planner_queue/freeze.json`:**
- `sha_base` (string);
- `sha_Q` (string): the chain or F1b version;
- `candidate` (`"chain"` or `"F1b"`);
- `sha_I` (string, or null if unit I is dropped);
- `precondition_runs` (int, at most 3);
- `preconditions`: a dict holding `P1`, `P2`, `P4` and `P5`. Each is a list of `{case, pred, sim, band}`, from the last run;
- `preconditions_ok` (bool): every case is within its band (`band` is `[lo, hi]` for pred/sim − 1);
- `timing_chain`, `timing_candidate` and `timing_I`: each `{median_s, max_s, base_median_s, base_max_s, analytic_sha, machine, python, numpy}`, or null if it never ran;
- `pred_hash_Q`, `pred_hash_I` (strings, or null), `unit_I` (`"frozen"`, `"dropped_timing"` or `"absent"`), `last_sha` (string) and `sha_gate_script`: `{file: sha}`;
- `smoke_runs` (int): the count of smoke lines in `dev_log.jsonl` at the close.

`freeze.json` never holds an infinity: a precondition case with an infinite prediction or simulation fails, and is stored with `pred` or `sim` as null (N4).

**`results/v2/planner_queue/gate.json`:**
- `freeze_commit`, `started_utc`, `recipe`, `generation` (wall time, acceptance per cell) and `base_source`;
- `hashes`: `{base|Q|I: {file: sha}}`, with the I entry omitted when `unit_I` is not `"frozen"` (N-6);
- `timing_ok`;
- `rows`: one object per (set, task, config), with
  - `set`, `task_id`, `config`, `cell`, `target_p95`, `idle_budget`;
  - `in_sample_Q` and `in_sample_I`;
  - `pred_base`, `pred_Q`, `pred_I`: each `{p95, idle}`;
  - `sim_p95`, `sim_idle`: 5 values each;
- `summary`: per set and per unit, `median_e_cand`, `median_e_base`, `max_cell_worsening`, `fp_cand`, `fp_base`, `fp_band_cand` and `fp_band_base`;
- `decisions`: `{Q: "adopt"|"reject", I: "adopt"|"reject"|"not_tested"}`.

`gate.md` renders the same contents. Infinite values are stored as the string `"inf"`.

## Diagnostics (reported, never decisive)

`analysis/planner_queue_check.py` writes `gate.json` and `gate.md`. Beside the gate it reports:
1. the gate's numbers, as above, plus e for unit Q by wait 0 against windowed, crossed with serving count bands 1, 2–4, 5–8 and 9 or more (V-2, W-6);
2. per sampled config, the predicted serving count per segment against the simulated time-averaged ready (not cold) count, from `SimRun.containers`. On `buffer_containers` > 0 configs, also container stop times. Per-container batch counts are not available without changing `sim.py`, so they are left out (I12);
   Report it separately for wait 0 and windowed configs (I-7), and report unit Q's e split by predicted serving count above, equal to and below the simulated ready count (V-8);
3. `queueing_v2` on the 24 v1 tasks over `calibrate_v1.MARGINS`, for base, Q and I, from one prediction pass per task and version. `plan_probe` at δ* = 0.0 and margin 1.1 only, to bound the cost. Both are graded as `analysis/calibrate_v1.py` grades them (spec 08's precedent, AGENTS.md rule 14);
4. `queueing_v2` scores on the secondary set, base, Q and I, on the `q09check` traces, with the oracle re-simulated on them.

## Why it matters, and what else moves

- `queueing_v2` is V4's confirmatory comparator. `plan_probe` walks `ranked_v2` (`capacitybench/search.py:246`), so it changes too, and it is a candidate for B*, V3's comparator.
- A faithful planner changes what the 1.1 margin, tuned on v1 against an underpredicting planner, compensates for. The margin stays; diagnostic 3 shows the shift.
- No scored task has been drawn. This is a dated, disclosed amendment made before any data, like specs 03 and 08.

## Branch and gate

- Branch `task-09-planner-queue-model`, from the tip of `task-08-planner-fixes` (c2b8e36). Don't rebase; merge later commits in, subject to the base rule above.
- **PR gate:** `analytic.py` is registered by hash in Addenda 4 and 5 and locked while tier (c) runs. Open the PR, into `v2-integrate`, only after:
  - the tier (c) results commit is on `origin/v2-integrate` (AC-0);
  - specs 03, 07 and 08 have merged.
- The only file changed under `capacitybench/` is `analytic.py`. Nothing under `data/`, `modal_profiling/` or `scripts/` changes. Generation never imports `analytic`, so committed tasks and prompts are unaffected.
- One appended Deviations row in `docs/v2/preregistration.md`. It covers:
  - the candidate, the frozen hashes, the decisions, and the final `analytic.py` sha256;
  - the gate's numbers on both sets;
  - the preconditions, their run count, and the timing;
  - the rulings and the existing tests changed;
  - the diagnostics;
  - the effect on `plan_probe`;
  - the margin and δ* left as tuned;
  - the known guesses (fluid fill time, trigger window, buffer-in-use and backlog-carry rules, step 3b's pooled approximation (Erlang C for all-busy, the fast drain, the minimum of k residuals, the median gap, forming stalling the fast server, V-2 and V-6), units Q and I modelling all-busy differently (unit I's busy time keeps the split, V-13), unit I's differing rise and carry, R-6) and the OU gap;
  - the exposure note.

  Never edit an earlier row. No absolute local paths in committed files.

## Acceptance criteria

In the commands:
- **`PY`** is the project venv's Python (AGENTS.md section 8). Every Python command runs from the worktree root as `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY ...`.
- **`PT`** stands for `env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -m pytest -q -o addopts="" -p no:cacheprovider`.
- **`OWN`** is `origin/v2-integrate...HEAD` (three dots). Run AC-6 and AC-8 after specs 03, 07 and 08 have merged and `v2-integrate` has been merged into this branch.

| ID | Check | Command | Expected |
| --- | --- | --- | --- |
| AC-0 | The tier (c) results are committed before the PR opens | see the commands below the table | `1` or more |
| AC-1 | The candidate's unit tests pass: for the chain, P3 (M/D/1), stability, truncation mass, the B = 1 reduction, the capped serving count (C1), the windowed cycle (C3), a backlog start (HAND 150 rps, min 1, max 8: serving 8; R-4), and step 3b's reduction to step 2 at k = 1 (bit-identical, V-10), its Erlang C weights, and its rate λ_f = k·round3(λ_i/k) (V-1); for F1b, its negative-drain and C ≤ 0.05 cases | PT `tests/test_analytic_chain.py` | 0 failed |
| AC-2 | The freeze record is complete and consistent | see the commands below the table | `True True` |
| AC-3 | `analytic.py` is the frozen version the decisions call for | see the commands below the table | `True` |
| AC-4 | The gate ran once, on the last freeze, which was committed before the gate's results | see the commands below the table | `1`, `0`, `True`, then `ok` |
| AC-5 | The decisions are the rules' output, recomputed from the stored per-config rows, on checkouts that differ only in `analytic.py` | `$PY analysis/planner_queue_check.py --verify results/v2/planner_queue/gate.json` | `verify: True True True`, then the decisions |
| AC-6 | Only this task's files change | `git diff --name-only OWN` | only `docs/tasks/09-planner-queue-model.md`, `capacitybench/analytic.py`, `tests/test_analytic.py`, `tests/test_analytic_chain.py`, `tests/test_analytic_unit_i.py`, `analysis/planner_queue_check.py`, `tests/test_planner_queue_check.py`, `docs/v2/preregistration.md`, and paths under `results/v2/planner_queue/` (including `dev_log.jsonl`), `docs/research/planner-queue-model/` and `docs/research/pooled-container-queue/` |
| AC-7 | Committed task data and default prompts unchanged | `git diff --stat OWN -- data/`, and PT `tests/test_prompts_v2.py tests/test_v1_golden.py` | no output; 0 failed |
| AC-8 | One Deviations row added, none edited, and it names the final `analytic.py` hash | see the commands below the table | `1`, `0`, `1` |
| AC-9 | No absolute local paths in committed research notes | `grep -rn "/Users/\|/private/tmp" docs/research/planner-queue-model docs/research/pooled-container-queue` | no output |
| AC-10 | The gate script's rules for edge cases are tested: inf medians, cell worsening with inf, zero denominators, the random draw, the run guard | PT `tests/test_planner_queue_check.py` | 0 failed |
| AC-11 | Full suite green | PT | 0 failed |

`--verify` recomputes:
- every median, cell and false-pass rate from `rows`, and compares them with `summary`;
- the decision rules from those values, and compares them with `decisions`;
- the hash rule.

It prints the three comparisons as booleans.

**On each outcome (I6):**
- **Q rejected.** The revert commit removes the chain code and deletes `tests/test_analytic_chain.py`; the frozen model and its tests stay in history at `sha_Q`'s commit. AC-1 is not run. AC-3 expects `sha_base` (N3).
- **F1b is the candidate.** AC-2's first value checks that the chain's preconditions or `timing_chain` failed. That is expected, and the row says so; `candidate` must be `"F1b"`.
- **Unit I rejected or not tested.** `decisions.I` is `"reject"` or `"not_tested"`, and AC-3 expects `sha_Q`.

AC-0:

```bash
git fetch -q origin && git log origin/v2-integrate --format=%s | grep -c '^data(v2): tier (c) results'
```

AC-2 (first value: preconditions and timing passed, or `candidate` is F1b; second value: the hashes and run count are well formed):

```bash
env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -c "
import json;f=json.load(open('results/v2/planner_queue/freeze.json'));p=f['preconditions']
cases=[x for k in ('P1','P2','P4','P5') for x in p[k]];inb=lambda x:x['pred'] is not None and x['sim'] is not None and x['band'][0]<=x['pred']/x['sim']-1<=x['band'][1]
t=f['timing_chain'];ok=all(map(inb,cases)) and [len(p[k]) for k in ('P1','P2','P4','P5')]==[12,5,4,12] and t is not None and t['median_s']<=120 and t['max_s']<=900
u={'frozen':f['sha_I'] is not None and f['candidate']=='chain' and f['last_sha']==f['sha_I'],'dropped_timing':f['sha_I'] is None and f['candidate']=='chain' and f['last_sha']==f['sha_Q'] and f['timing_I'] is not None and (f['timing_I']['median_s']>120 or f['timing_I']['max_s']>900),'absent':f['sha_I'] is None and f['candidate']=='F1b' and f['last_sha']==f['sha_Q']}
print(ok==(f['candidate']=='chain'), f['sha_base']=='0038c79482fb5443f59bbf130a9bb5ad2d962b9108e104f4a2199e1049c17811' and 1<=f['precondition_runs']<=3 and u.get(f['unit_I'],False))"
```

AC-3:

```bash
env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -c "import json,hashlib;f=json.load(open('results/v2/planner_queue/freeze.json'));d=json.load(open('results/v2/planner_queue/gate.json'))['decisions'];h=hashlib.sha256(open('capacitybench/analytic.py','rb').read()).hexdigest();want=f['sha_I'] if d['I']=='adopt' else f['sha_Q'] if d['Q']=='adopt' else f['sha_base'];print(h==want)"
```

AC-4:

```bash
git log --format=%H --diff-filter=A -- results/v2/planner_queue/gate.json | wc -l | tr -d ' '
git log --format=%H --diff-filter=D -- results/v2/planner_queue/gate.json | wc -l | tr -d ' '
G=$(git log --format=%H --diff-filter=A -- results/v2/planner_queue/gate.json | tail -1)
F=$(git log -1 --format=%H "$G^" -- results/v2/planner_queue/freeze.json)
env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD $PY -c "import json;print(json.load(open('results/v2/planner_queue/gate.json'))['freeze_commit']=='$F')"
git merge-base --is-ancestor "$F" "$G" && echo ok
```

AC-8:

```bash
git diff OWN -- docs/v2/preregistration.md | grep -c '^+| '
git diff OWN -- docs/v2/preregistration.md | grep -c '^-| '
git diff OWN -- docs/v2/preregistration.md | grep '^+| ' | grep -c "$(shasum -a 256 capacitybench/analytic.py | cut -d' ' -f1)"
```
