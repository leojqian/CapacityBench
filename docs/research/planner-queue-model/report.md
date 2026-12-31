# Replace Erlang C with a bulk-service chain

*The question: what model should spec 09 give `queueing_v2` (`capacitybench/analytic.py`, `predict_v2`) so that its p95, idle-spend and feasibility predictions match `capacitybench.sim`? Which published bulk-queue and serving-planner results help? How should live containers and cold starts be modelled under this autoscaler? And how should the fix be validated before it changes a registered baseline?*

**Recommendation.** Model each serving container as its own **bulk-service queue**, solved with a small **embedded Markov chain**, and feed it the number of containers the autoscaler actually keeps ready, not `max_containers`.

The chain works like this. Its state is the number of requests still waiting when a batch ends. The next batch takes min(queue, B) of them. A batch takes as long as the measured latency table says for its size, plus the 71 ms median gap. From that the chain gives the whole distribution of request latency. So the p95, the busy time (which sets idle spend) and the chance that the autoscaler adds a container all come out of one consistent model.

**How accurate it is, so far only in our own tests.** In the researchers' own numpy experiments, the chain's p95 came within **1.5%** of simulation at **2–7 ms per solve**. Those tests used Poisson traffic, wait 0, one server, a sublinear latency curve, B of 8 and 32, and loads from 0.3 to 0.9. Every cheaper approximation tested missed by **5–41%**.

**What the literature offers.** No published closed form gives the p95 for this system. The literature gives:
- root and transform solutions that assume the batch time does not depend on batch size (Neuts, Chaudhry);
- a bound on mean latency only (Inoue);
- a full latency distribution for the batching buffer, but with no queue at the server (BATCH).

**It also covers the batch-size-1 group.** At B = 1 the chain reduces to the textbook single-server queue with fixed service time (M/D/1) on each container. That matters because the current planner's B = 1 failures come from queueing over too many servers and from cold starts, not from a missing special case.

**What is unproven.** Four things:
- The chain has never been run against `capacitybench.sim`.
- Pooling across several containers is handled only by a conservative split, which overstated p95 by **7–27%** in our own tests.
- The rule for how many containers serve rests on inference from the simulator's code.
- The idle model rests on that inference too, plus one exact identity checked only in a toy simulation without batching.

**What that means for spec 09.** Freeze the code before measuring anything. Adopt the fix only if it passes a **fidelity gate** written down in advance and broken out by profile, scenario and batch size. The test sample must include the configs the new model newly accepts. That omission is what let the first-draft F1 fix's drift toward B = 1 go uncaught.

*How claims are marked.*
- **[lit]**: published sources.
- **[own numpy]**: the researchers' own numpy experiments, run against a roughly 10-line Poisson simulator of their own, **not** `capacitybench.sim`.
- **[sim]**: measurements on `capacitybench.sim` from the task-07 and spec-08 reviews.
- **[code]**: read from the repository.
- **[inference]**: reasoning not yet tested.

## Three wrong inputs, not one wrong formula, sink `queueing_v2`

**The planner's current formula [code].** `predict_v2` predicts p95 = fill + s(b_eff) + max(q95, resid) + cold:
- b_eff comes from the fixed point b = λ·(w + s(b)).
- q95 is an Erlang C queueing tail over **k = `max_containers`** servers, drained at the rate of the mean effective batch.
- resid uses Erlang C over round(L_peak) servers, where L_peak is a count of containers being billed, not containers serving.

([`analytic.py`, `predict_v2`](../../../capacitybench/analytic.py))

**What the simulator does [code].** It runs one global FIFO queue. A free container takes min(queue, B) requests. The autoscaler's target is clamp(⌈outstanding/B⌉ + buffer·1[outstanding > 0], min, max):
- *outstanding* counts both queued requests and requests inside running batches;
- the live count includes containers that are still cold-starting;
- a ready container that has been idle for at least the scale-down window is shut down only while live > max(min, desired);
- an arrival goes to the free container that became idle most recently.

([`sim.py` docstring and `autoscale`](../../../capacitybench/sim.py))

So at B = 16 a second container starts only when **more than 16 requests are outstanding**. In practice one container often carries the whole load while the planner computes queueing over four, eight or sixteen.

**The task-07 review measured this directly [sim].** Take `steady-t0.6-k2-a0` with L4, B = 16, min 1, buffer 0, max 4:
- One container served the entire run.
- The median gap lifted L4's batch-1 time from **77 to 148 ms**, which raised utilisation from about 0.39 to about 0.74.
- The planner predicted **286 ms**: Erlang C over four servers is negligible, and the residual term is about 138 ms.
- The simulator gave **569–665 ms**.

Across the gap tasks, the median ratio of simulated to predicted p95 was **1.76** with the real gap distribution and **1.79** with the gap fixed at its median. So the gap's spread contributes almost nothing; the queueing path is the error ([task-07 review, I2 and B1](notes/task-07-review.md)).

**The billed-container count is a poor proxy for serving containers [sim].** The spec-08 review found round(L_peak) above the planner's own container need n on **406,022 of 466,416** devg2 configs, because L_peak counts containers that are still cold-starting ([spec-08 review, I5](notes/spec08-review.md)).

**The first F1 fix overshot [sim].** The first-draft F1 treated a container as a request-level M/M/k queue at the mean batch. On the HAND fixture at B = 16 and 5, 8 and 15 rps:

| | 5 rps | 8 rps | 15 rps |
|---|---|---|---|
| F1 prediction (ms) | 560 | 1,486 | 1,167 |
| Simulated p95 (ms) | 193–197 | 201–205 | 249–253 |
| Old planner (ms) | 190 | 194 | 215 |

The reason: with a sublinear latency curve, one container absorbs its backlog into the next, larger batch. A request-level queue cannot represent that. F1 also only ever raised predictions, which shrank the feasible set onto B = 1. There, **10 of 23** dev8 rerank-std choices were B = 1, and all of them failed ([spec-08 review, C1](notes/spec08-review.md)).

**The two flaws spec 08 deferred are of the same size [sim].**
- **B = 1 burst choices** simulated at **129–930 ms**. The review's inference is a utilisation near 0.8 on one warm A10, plus scale-up cold starts.
- **Idle.** Before the fixes, failing traces broke the idle budget 32 times on dev8 and 12 times on devg2. With F1 and F2 those counts rose to 35 and 21, as choices moved onto configs that pass p95 but fail idle. One example: A10, B4, min 2, buffer 2, max 8 had a p95 of 124–144 ms against a 286 ms target, yet passed **0 of 5** traces ([spec-08 review, I3](notes/spec08-review.md)).

**The cold-start condition is being fixed separately [code].** Spec 08 now fixes only the cold-start condition (F2), with a frozen one-line diff and fidelity-gated adoption. It sends F1, B = 1 and idle to spec 09 and keeps namespace `devg3` unseen for the gap-check re-run after spec 09 ([spec 08](../../tasks/08-planner-fixes.md)).

| Flaw | What the simulator does | What the planner assumes | Size [sim] |
|---|---|---|---|
| F1, queueing | Bulk service on the few containers the target ⌈outstanding/B⌉ keeps ready | Erlang C on `max_containers`, request-level, at the mean batch | Median sim/pred 1.76 on gap tasks; 286 vs 569–665 ms |
| B = 1 group | Scale-per-request: each overlap starts a container that takes seconds to cold-start | The same Erlang C, over a large k that includes cold-starting containers | 129–930 ms simulated on burst tasks |
| Idle | Billed = live container-time from t = 0; idle = billed − busy − cold | Renewal keep-alive per slot; busy at one effective batch at peak | 12–35 idle-failing traces per set |

## Exact theory is intractable, but a truncated embedded chain is cheap and near-exact

**The literature has no ready p95 [lit].**
- Bulk service was first analysed by Bailey in 1954 ([Wikipedia: Bulk queue](https://en.wikipedia.org/wiki/Bulk_queue)).
- Neuts introduced the general bulk rule: a batch holds between a and b units, and a = 1 with b = B is exactly the simulator's rule. Holman, Chaudhry and Ghosal record that Neuts's exact solution was "not computationally tractable" ([Holman et al. 1981](https://www.cambridge.org/core/journals/bulletin-of-the-australian-mathematical-society/article/some-results-for-the-general-bulk-service-queueing-system/3167652B591F6B8B4D9E8DDF88D7C476)).
- Later work expresses waiting-time distributions through the roots of a characteristic equation. Medhi did this for exponential service ([Medhi 1975](https://pubsonline.informs.org/doi/10.1287/mnsc.21.7.777)). Chaudhry et al. did it in 2025 for general service that **does not depend on batch size** ([Annals of OR 352](https://ideas.repec.org/a/spr/annopr/v352y2025i1d10.1007_s10479-025-06765-8.html)).
- For batch-size-dependent service, Inoue states that a closed form is "difficult to obtain … even in the M/M/1 model". He turns to truncation of an embedded chain ([Inoue 2021](https://arxiv.org/abs/1912.06322)).

**Root-finding is a poor fit here [inference].** It needs about B complex roots per config, which is ill-conditioned at large B. And it assumes the batch-size-independent service that our latency table violates.

**What serving planners do [lit].** They split three ways:
- **Deterministic worst-case rules.** Nexus requires 2·ℓ(b) ≤ SLO at saturation and b/r + ℓ(b) below it ([Nexus](https://homes.cs.washington.edu/~arvind/papers/nexus.pdf)). MArk requires wait + T_b ≤ RT_max and notes that the proper M/D/c model "has no closed-form solution even without considering request batching" ([MArk](https://www.usenix.org/system/files/atc19-zhang-chengliang.pdf)).
- **Stochastic models covering only part of the system.** BATCH computes a full latency distribution for the size-or-timeout batching buffer but has no server queue, because every batch gets its own function. It plans by exhaustive search over that model in under 10 seconds ([BATCH](https://par.nsf.gov/servlets/purl/10206149)). Inoue gives a closed-form **mean** bound for a work-conserving batcher with linear batch time and no cap ([Inoue 2021](https://arxiv.org/abs/1912.06322)).
- **Simulation.** AlpaServe plans with a discrete-event simulator because queueing approximations "can only analyze simple cases" ([AlpaServe](https://www.usenix.org/system/files/osdi23-li-zhuohan.pdf)).

**None covers our case [lit].** None gives a p95 for a finite pool with a central queue, a batch cap, a timeout and batch-size-dependent service ([serving-planner notes](notes/serving_planners_validation.md)).

**The researchers tested the candidates against their own Poisson simulator [own numpy].** The setup was h(b) = 20 + 8·b^0.6 ms, wait 0, 200,000 arrivals and the nearest-rank p95 ([bulk-queue notes](notes/bulk_service_queues.md)).

**The winner is the embedded chain at batch ends, plus a tagged-customer latency distribution:**
- Per (λ, B), one dense `np.linalg.solve` over 300–400 truncated states took **1.6–6.5 ms**.
- Integrating an arriving request's position over 24 points within the batch it lands in gave p95 errors of **−0.0% to −1.4%**, and mean errors under 1%.
- The latency-distribution step, unvectorised, took **37–1,250 ms per config**.

**Every cheaper method was biased low:**
- The effective-batch fixed point (essentially the planner's own `_batch_at`, with p95 ≈ 1.95·h(b*)) erred **−5% to −12%** up to load 0.7, and **−21% and −41%** at loads 0.8 and 0.9 with B = 8.
- An exponential tail from the dominant root, built on full batches, erred **−4% to −41%**.

**Why the full-batch tail fails [own numpy].** At moderate load, batches are not full. A request's latency is dominated by "the rest of the current batch, plus my own batch", not by a growing backlog. The simulation also reproduced Inoue's observation: the server is busy **88–100%** of the time even at load 0.3, because a work-conserving batcher runs many small batches ([Inoue 2021](https://arxiv.org/abs/1912.06322)).

| Method | p95 error vs own sim [own numpy] | Cost per evaluation | Use in spec 09 |
|---|---|---|---|
| Embedded chain + tagged customer, 1 server | −0.0% to −1.4% (B 8, 32; load 0.3–0.9) | 1.6–6.5 ms solve; 37–1,250 ms unvectorised distribution | **Core** |
| Effective-batch fixed point, p95 ≈ 1.95·h(b*) | −5% to −41% | microseconds | Screen only |
| Dominant-root exponential tail | −4% to −41% | microseconds | Reject |
| Split k servers into k chains at λ/k | +7.4% to +27.0% (c = 2, 4; B = 16) | k-independent single chain | **Conservative pooling** |
| "Staggered" one server with interval h/c | −14.4% to −25.1% | microseconds | Reject (optimistic) |
| Inoue's mean bound φ = min(φ0, φ1) [lit] | Mean only; needs linear h, no cap | closed form | Degenerate test only |

**Pooling across several containers is the weakest link.** The researchers found no published p95 approximation for a central-queue bulk system with c servers and general deterministic service [lit gap]. Their two heuristics bracket the truth but do not hit it [own numpy]. A planner using the split is safe in the direction that matters: it produces false fails, which cost cost-ratio score, rather than false passes, which cost everything.

The geometric mean of the two heuristics happens to land within about ±10% on all four test points. But that is a fit to four points, so it is a variant to pre-register and test, not a result [inference].

## The autoscaler decides how many containers serve, and remembers peaks for one window

**The queue model is only as good as its server count.** The simulator fixes that count by three rules [code]:
1. **Containers start** when ⌈outstanding/B⌉ + buffer exceeds the live count. Starting containers count as live immediately.
2. **Containers stop** only after a full window idle, and only while live > max(min, desired).
3. **Requests go** to the most recently idle free container.

Three consequences follow [inference from code].

**First, the trigger for container k + 1 is that total outstanding exceeds k·B**, not that "an arrival finds everyone busy". At large B, a single container can run at high utilisation without ever triggering a second. That is the steady-t0.6 case. The planner's existing slot logic already has the right shape: it starts slot j if λ·dur·P(trigger) ≥ 1. But it draws outstanding from a Poisson(λ(w + s)) count, which ignores queueing, rather than from the queue's own distribution ([`_on_demand`](../../../capacitybench/analytic.py)).

**Second, buffer containers are extra servers while traffic is continuous.** A ready buffer container is free whenever the others are busy, so the global queue hands it a batch at once. Under work-conserving batching the other containers are busy most of the time. So the buffer container is used often, never reaches the idle timeout, and serves. Across gaps longer than the window, the buffer vanishes, because it counts only while requests are outstanding. That is spec 08's F2.

**Third, the live count remembers peaks.** For most-recently-idle routing with one request per container, no cap and zero setup, the researchers derived and checked an exact identity [own numpy]: **live(t) = max of busy(s) over [t − W, t]**, with a cold start exactly when busy reaches a new window maximum. The check found 0 mismatches in 10,057 arrivals, at λ = 5/s with 2 s mean service and W = 3 s ([autoscaling notes, Q3](notes/autoscaling_setup_models.md)). The extension to batched containers under ⌈outstanding/B⌉ + buffer is approximate and untested. It implies that on a ramp the live count tracks demand upward and lags it downward by the window.

**The literature supports the structure, not a formula [lit].**
- AutoScale's per-server idle timer plus packing routing kept server counts "just slightly above what is needed". A longer timeout traded idle for tail: twait of 60, 120 and 260 s gave 7.0, 7.2 and 8.8 servers and T95 of 503, 491 and 445 ms ([AutoScale, TOCS 2012](https://www3.cs.stonybrook.edu/~anshul/tocs12.pdf)).
- Serverless platforms route newest-first precisely to let older instances expire ([SimFaaS](https://arxiv.org/abs/2102.08904)).
- Williams, Harchol-Balter and Wang show that **deterministic** setup, which matches a constant cold start, behaves much worse than the exponential setup assumed by every exact M/M/k/setup solution. Queueing delay falls only as Ω((setup)/√(kρ)), and exponential models are "more forgiving" ([Williams et al. 2022](https://www.cs.cmu.edu/~harchol/Papers/Sigmetrics23b.pdf)).
- Those exact solutions (recursive renewal reward, Phung-Duc) give transforms or means at O(k²) cost ([Williams et al. 2022](https://www.cs.cmu.edu/~harchol/Papers/Sigmetrics23b.pdf)).

So they are mis-specified for this simulator, and at best useful as references [inference].

**The B = 1 group is scale-per-request plus queueing [inference].** At B = 1 the target is outstanding + buffer. Every overlap of two requests starts a container, which is not ready for seconds. Meanwhile the waiting request queues behind a container whose batch-1 time (119–148 ms with the gap, per the reviews [sim]) puts it near utilisation 0.8. Once started, extra containers persist under the running-max rule. They then add idle billing, which fits the review's B = 1 choices failing the idle budget [sim].

The chain at B = 1 is M/D/1 per server. So one model treats B = 1 and B > 1 alike. The only special handling needed is the server count, which is the same rule.

**Bursts are a deterministic transient [inference].** When the gap between bursts exceeds the window, each burst starts from `min_containers`. Requests in roughly the first cold-start period D wait about D − u, where u is how far into the burst they arrive. The review's example, `burst-t0.8-k3-a4` (A10, cold start 8,636 ms), showed this [sim]:
- 13–16% of requests waited more than 1 s;
- p95 was 5.9–6.7 s;
- the planner predicted 121.6 ms.

The literature supports treating this as a fluid build-up-and-drain cycle. Williams et al. describe the two phases [lit], and fluid limits with time-varying arrivals exist for TABS ([Mukherjee et al. 2017](https://arxiv.org/abs/1703.08373)). But no source gives a percentile formula, so the graded term below is the researchers' construction [inference].

**Idle has no published model for this autoscaler [lit gap], and the current one makes a testable assumption [code].**
- The simulator bills container time from t = 0 and defines idle = billed − busy − cold.
- `_live_fraction` treats each slot as a renewal process in which **every trigger resets the keep-alive**.
- In the simulator, an arrival resets a container's idle timer only if it is routed to that container.

Whether that difference raises or lowers predicted idle depends on whether buffer slots are used or cycle through restarts. The direction is not established. Two other candidate error sources [inference]:
- **busy** is computed from one effective batch at peak, rather than from per-segment utilisation;
- **scale-up overshoot**: outstanding grows during a cold start, so the target overshoots, and every overshoot container then lives at least one window.

SimFaaS shows that a simulator can reproduce mean instance count (MAPE 3.43%) and idle capacity (0.17%) on AWS Lambda ([SimFaaS](https://arxiv.org/abs/2102.08904)). That is evidence the quantity is predictable, not that an analytic formula achieves it.

## A minimal spec 09 model, in four steps

The recommended model changes inputs and the queue term, and keeps `predict_v2`'s structure. All batch times are s(b) = `interp_latency(_gpu(task, c), b)`, which already includes the median gap. W_e is `_eff_wait`, and the traffic segments (dur_i, λ_i) come from `_segments`.

```
1. Single-server chain at rate λ, wait 0 (per key: GPU, B, λ)
   state q = requests waiting just after a batch ends, q = 0..N-1 (truncate at tail mass < 1e-9)
   batch b(q) = min(q, B) if q > 0 else 1          # an idle container takes the next arrival alone
   duration d(q) = s(b(q));  q' = q - b(q) + A,  A ~ Poisson(λ·d(q)/1000)
   stable iff λ·s(B)/1000 < B;  solve π = πP (one np.linalg.solve)
   utilisation U = (λ/E_π[b])·Σ π(q)·d(q)/1000

2. Latency distribution (tagged customer)
   weight batch states by π(q)·d(q), scaled to U; idle mass 1-U has latency s(1)
   arrival at offset u in a batch of length d, with r = q - b(q) still waiting:
     position p = r + J + 1, J ~ Poisson(λu);  m = floor((p-1)/B) full batches ahead
     latency = (d - u) + m·s(B) + s(b_own),
     b_own = min(B, max(p - mB, Q - mB + round(λ·m·s(B)/1000))), Q = r + J + 1 + K, K ~ Poisson(λ(d-u)/1000)
   integrate u over 24 midpoints -> discrete distribution
   wait_ms > 0 (untested): at a batch opening with q < B, the batch closes at min(W_e, fill time),
     with b = min(B, max(q,1) + Poisson(λ·W_e/1000)) (BATCH's truncated Poisson), and duration = window + s(b)

3. Serving count per segment i (replaces max_containers and round(L_peak))
   O^(j) = total outstanding over j servers at λ_i/j (k-fold convolution of the per-server time-average count)
   k_i = smallest k >= 1 (capped so that k + buf <= max), with λ_i/(k+buf) stable,
         such that λ_i·dur_i·P(O^(k+buf) > k·B) < 1     # same ">= 1 trigger per segment" threshold _on_demand uses
   serving_i = clip(k_i + buf·1[traffic continuous], min, max);  then a running max over segments within the last W
   queue for segment i = the chain at λ_i / serving_i  (split: conservative, +7 to +27% p95 [own numpy])

4. p95, busy, idle
   p95 = weighted 95th percentile of the arrival-weighted mixture of segment distributions
         + a cold-delay component: per burst, (λ_b - μ_warm)^+ requests per second over min(D, L_b)
           each delayed D - u, where μ_warm uses the live count just before the burst
   busy = Σ_i dur_i·serving_i·U_i;  idle = billed - busy - cold, with billed and cold from _on_demand's
         structure, its slot triggers drawn from O^(j) instead of Poisson(λ(w+s))
```

Steps 1 and 2 are the researchers' tested construction [own numpy]. The wait > 0 transition, steps 3 and 4, and the cold-delay mixture are inference.

**What this design gets right by construction [inference]:**
- **F1 at large B**: one container at high utilisation is modelled as one server with bulk service.
- **Sublinear profiles**: a backlog drains into a larger, cheaper batch, which is why F1 failed and the old residual term worked on HAND.
- **B = 1**: M/D/1 per server.
- **Diurnal ramps**: a mixture over segments, not peak only, so the planner stops paying for the peak p95 on every request.

The cold-delay mixture replaces today's all-or-nothing `cold = cold_start_ms`. Because it uses the live count before each burst, it also addresses the over-penalty spec 08 recorded: in 23 of 138 changed configs, base traffic keeps the pool warm.

The same U drives both the p95 and busy time, so p95 and idle stop disagreeing about how hard a container works.

**Expected accuracy is uneven, and the gate must be broken out by group to show it:**

| Regime | Expected p95 accuracy | Basis |
|---|---|---|
| One serving container, wait 0, steady | Within ~10% of `capacitybench.sim` | ±1.5% vs own sim [own numpy]; the remaining sources are the persistent per-trace gap draw, warm-up and finite-trace p95 noise [inference] |
| Several serving containers | Over by roughly 7–27% (conservative) | Split heuristic [own numpy] |
| B = 1 | Exact for one server (M/D/1); conservative split above that | [inference] |
| wait > 0 | Unknown | Untested extension |
| Bursts with cold starts | Dominated by the graded cold term; unknown | [inference] |
| Idle spend | Unknown; no analytic precedent | [lit gap] |

**Run time is a real constraint [inference].** The grid is B ∈ {1, 4, 16, 32}, wait ∈ {0, 20, 50, 100}, three buffer values, four min values, three max values and three windows ([`schema.py` GRID](../../../capacitybench/schema.py)). So 11,000 configs is about 1,728 per GPU across roughly six GPUs. The queue depends only on (GPU, B, wait, λ/serving): about **78 keys per rate**, because wait is irrelevant at B = 1.

Diurnal tasks multiply that by up to 24 segments and a few serving counts. At the unvectorised 37–1,250 ms per distribution, that is minutes per task. Vectorising over q and caching on rounded per-server rates should cut it substantially, but that has not been measured [own numpy]. A runtime budget belongs in the gate.

**Three options for the spec's scope:**

| Option | What changes | Evidence | Trade-off |
|---|---|---|---|
| A. Keep the base | Nothing | Median sim/pred 1.76 on gap tasks; accurate on HAND [sim] | Comparator stays weak: 0.08–0.12 on gap tasks, about 0.27 on rerank-std [sim] |
| B. F1b patch | Erlang C on the serving count, drained at the full-batch rate k·1000·B/s(B) − λ | Matches base on HAND; 717 and 385 vs 568–665 and 323–374 ms; under on one ramp (232 vs 446–668); median \|log(sim/pred)\| on devg2 burst/ramp/steady 0.47/0.50/0.19 vs base 1.04/0.68/0.19 [sim] | Two lines, already probed. Still a request-level tail with no bulk-service physics; no B = 1 or idle fix |
| C. Chain (recommended) | Steps 1–4 | ±1.5% single server [own numpy]; never run on `capacitybench.sim` | Larger diff and run-time risk. One model for p95, B = 1, busy and idle inputs |

**Scope recommendation (opinion).** Put the chain, wait 0 and wait > 0, plus the serving-count rule into spec 09's core, as **one gated unit for p95**. Put the idle input changes (busy from U, slot triggers from the queue's outstanding count) in a **second, separately gated unit**. Make the graded burst cold term a third, optional unit.

Leave three things out:
- the gap tail term: spec 07's V1 acted as a generic margin, not a tail model, so leave it to the planned `devg3` re-run;
- any multi-server refinement beyond the split;
- changes to `PLANNER_MARGIN` or `DELTA_STAR`, which remain the owner's decision. A faithful model changes what the 1.1 margin, tuned on v1 against a planner that under-predicts, is compensating for.

Keep option B as a pre-declared fallback if the chain fails its run-time budget.

## Gate adoption on fidelity measured against `capacitybench.sim`

**Validation discipline exists in the simulation literature, not in serving papers [lit].** Serving papers report their own ad hoc fidelity:
- BATCH: average latency-distribution error under 9% ([BATCH](https://par.nsf.gov/servlets/purl/10206149));
- AlpaServe: SLO attainment within 2 percentage points ([AlpaServe](https://www.usenix.org/system/files/osdi23-li-zhuohan.pdf));
- DeepBAT: an SLO-violation ratio. It found that BATCH's model underestimated configs once traffic drifted, with violation ratios of 14.18% and 17.06% ([DeepBAT](https://www.doc.ic.ac.uk/~gcasale/content/pdfs/ipdps25deepbat.pdf)).

None writes an acceptance band down in advance or reports false passes near the SLO boundary. Sargent supplies the discipline. The required accuracy "should be specified prior to starting the development of the model". Accepting an invalid model is the model user's risk, which "must be kept small". With small samples, "an inaccurate model has a high probability of being accepted". He also recommends degenerate and extreme-condition tests, and comparison with known analytic results ([Sargent, WSC 2010](https://www.informs-sim.org/wsc10papers/016.pdf)).

For a planner that picks the cheapest feasible config, a false pass (predicted feasible, fails in simulation) scores zero. A false fail only costs cost ratio [inference].

**The proposed gate (opinion on thresholds; structure from Sargent and spec 08).** Commit the following before anything is measured.

**Frozen code.** The exact `analytic.py` diff and its sha256, under spec 08's rule that any later change needs a new spec.

**Degenerate checks on `capacitybench.sim`, with the gap off:**
- Hold one container serving: min = max = 1 if the simulator accepts that off-grid config; otherwise use a config whose run shows one live container.
- Run steady traffic at B ∈ {1, 4, 16, 32}, wait 0, loads 0.3–0.9, and require the chain's p95 within ±10% of the simulated median over 5 seeds. This tests the queue in isolation from the autoscaler.
- Require the spec-08 review's HAND grid within ±15%.

**A main config sample, per task.** Take the union of:
- the base planner's 20 cheapest predicted-feasible configs;
- the **new** planner's 20 cheapest predicted-feasible configs;
- a seeded stratified draw of 20 configs per B value.

Use the dev8 rerank-std and rerank-deep tasks and spec 07's 41 devg2 gap tasks, on a fresh analysis-only namespace (for example `derive_seed(task_id, "q09check", i)`). Never use `devg3` or held-out seeds. The second set in the union is the one that would have caught F1's B = 1 drift.

**Adopt the p95 unit only if four conditions all hold:**
1. Overall median |log(simulated median p95 ÷ predicted p95)| improves.
2. No cell of profile × scenario × (B = 1 or B > 1) worsens by more than 0.05.
3. The false-pass rate at margin 1.1 is no higher than the base planner's, overall and among configs whose predicted p95 lies within ±20% of target/1.1, reported with a 90% Wilson interval. A false pass is predicted feasible but failing on at least 2 of 5 traces.
4. The per-task planner run time is within a stated budget.

**Gate the idle unit the same way,** on idle predictions and on false passes against the idle budget. Also report component errors on billed, busy and cold time, since the simulator accounts for each separately.

**Tests and scores.**
- Existing tests that encode simulator-accurate predictions may change only with simulator evidence (spec-08 review, I6).
- Scores and the V1/V2 rule stay descriptive.
- Report the base planner before and after on `devg3` only in the gap-check re-run.

**What to check against `capacitybench.sim` before adoption,** beyond the gate's aggregate numbers:

| Check | Why it can break the model | How |
|---|---|---|
| Ready-container count per segment vs predicted serving count | Steps 3 and 4 rest on inference about trigger, buffer use and running-max memory | Log the time-averaged ready (not cold) count per segment from runs; compare per config |
| Buffer containers serve and persist under continuous traffic | If they cycle through restarts instead, both p95 (fewer servers) and idle (cold vs idle split) move | Inspect per-container batch counts and stop times on buffer > 0 configs; repeat with the simulator's `routing="random"` diagnostic to measure routing sensitivity |
| Split pooling bias at the realised serving counts (mostly 1–4 [sim]) | +7 to +27% came from a toy at c = 2 and 4 | Pinned multi-container steady runs |
| wait > 0 and the re-arm extra R | The timer transition is untested; `_eff_wait` adds R | Pinned one-server runs at each wait value |
| Persistent per-container gap with a single server | One gap draw per trace shifts that trace's utilisation, and per-trace p95 decides the 4-of-5 rule | Compare the spread of per-trace p95 with the gap on and off on one-server configs |
| Burst cold-delay mixture | The graded term is a fluid construction | Fraction of requests delayed more than x per burst, vs predicted |
| Idle components | No analytic precedent; the direction of `_live_fraction`'s error is unknown | billed, busy and cold from the simulator vs prediction, per config |

## Conclusion

**One model can fix all three deferred flaws.** The flaws spec 08 deferred look separate, but each comes from the planner not knowing how many containers actually serve and how a batching container drains its queue. A batch-ending chain on the serving count answers both questions with one consistent set of numbers. That is why it can fix F1, B = 1 and the busy-time input to idle together, where the first F1 attempt fixed one regime and broke the others.

**The real choice is the evidence standard, not the formula.** The literature has nothing off the shelf for p95. The chain's accuracy so far rests on the researchers' own toy simulator. And the live-count and idle reasoning is inference from simulator code. So spec 09's real decision is the bar a registered comparator must clear on `capacitybench.sim`, set before anyone sees the numbers. That bar must be broken out finely enough, by profile, scenario and B, and sampled on the new model's own choices, to catch a fix that is right on average and wrong where the planner will actually pick.
