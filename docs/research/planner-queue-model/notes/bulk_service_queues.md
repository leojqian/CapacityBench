# Analytic models for bulk-service (batch-service) queues to predict p95 latency in the CapacityBench planner

Scope: a server that takes min(queue, B) waiting requests per batch (Neuts' general bulk service rule with a = 1, b = B), batch service time h(b) taken from a measured lookup table plus a fixed per-batch overhead, optionally waiting up to wait_ms for a batch to fill, and c servers. The planner must evaluate about 11,000 configs per task in Python with numpy only, with no simulation.

Context checked in the repo (main worktree `<worktree cb-v2>`, `capacitybench/sim.py` docstring, lines 1-30): the simulator has **one global FIFO queue shared by all containers**, so it is a central-queue M/G^[1,B]/c system and not c independently routed servers. Batch latency is deterministic, `interp_latency(gpu, b)` interpolated linearly over a measured table. A free container opens a batch and takes up to `max_batch_size` queued requests. The batch runs at once if it is full or if `wait_ms == 0`; otherwise later arrivals join it until it is full or `wait_ms` has passed since it opened. On top of this the simulator adds an autoscaler, cold starts and drops at `timeout_ms`; none of the queueing models below cover those.

Own computations: some findings below come from numpy experiments run in this session, not from literature. They are labelled **[own experiment]**. Scripts: `<scratchpad>/bq/run2.py` (single server), `<scratchpad>/bq/run3.py` (c servers, split heuristic) and `<scratchpad>/bq/run4.py` (c servers, staggered heuristic). The scratchpad can be cleared, so the method is also written out below. The experiments used the project venv (`.venv/bin/python`). The test model was Poisson arrivals with deterministic h(b) = 20 + 8·b^0.6 ms (sublinear, with a 20 ms fixed overhead) and wait_ms = 0. Ground truth was one seeded simulation of 200,000 arrivals (first 10% discarded) with nearest-rank p95 (`method="inverted_cdf"`). That simulation reimplements the queue in about 10 lines and **is not CapacityBench's simulator**: it has no autoscaling, cold starts, timeouts or non-Poisson traffic.

## Q1. Classic exact results (Bailey, Neuts, Medhi, Chaudhry & Templeton, batch-size-dependent service): closed forms or characteristic-root methods, and their cost

### Takeaway
The exact theory for M/G^[a,b]/1 gives transforms (PGF/LST). Turning them into numbers needs the roots of a characteristic equation of the form z^b = K(z), where K is the PGF of the number of arrivals during one service. Batch-size-dependent service, which our planner needs, makes closed forms hard even for exponential service. For our case (deterministic h(b), a = 1), the practical exact route is a truncated **embedded Markov chain at batch-departure epochs**, solved with one dense `np.linalg.solve`. My experiment shows it can also give the p95 of the sojourn time to within about 1.5% of simulation.

### Cited findings
- Bailey (1954) was the first to analyse a single-server queue with bulk service: an M/G/1 queue where service is given in batches of varying size — [Wikipedia: Bulk queue](https://en.wikipedia.org/wiki/Bulk_queue). Secondary summary; primary paper not fetched.
- Neuts (1967), "A General Class of Bulk Queues with Poisson Input", *Annals of Mathematical Statistics* 38(3):759–770, introduced the general bulk service rule: a batch holds no fewer than a and no more than b units. a = 1 is the usual bulk service rule and a = b = k is fixed-size batching — [Medhi 1975, Management Science](https://pubsonline.informs.org/doi/10.1287/mnsc.21.7.777); [Holman, Chaudhry & Ghosal 1981, Bull. Austral. Math. Soc.](https://www.cambridge.org/core/journals/bulletin-of-the-australian-mathematical-society/article/some-results-for-the-general-bulk-service-queueing-system/3167652B591F6B8B4D9E8DDF88D7C476)
- Holman, Chaudhry & Ghosal (1981) note that Neuts obtained an exact solution for M/G^[a,b]/1 with a semi-Markov process, but that "the results were not computationally tractable" — [Holman et al. 1981](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/3167652B591F6B8B4D9E8DDF88D7C476/S0004972700007012a.pdf/some-results-for-the-general-bulk-service-queueing-system.pdf). Seen as a search summary; full text not read.
- Medhi (1975) derived the waiting-time distribution of the Poisson-input queue with the general bulk service rule and **exponential** service (M/M^[a,b]/1), in terms of roots. Easton & Chaudhry extended it to E_k/M^[a,b]/1 — [Medhi 1975](https://pubsonline.informs.org/doi/10.1287/mnsc.21.7.777); [Chaudhry et al. 2025 summary of prior work, via MDPI Mathematics 11(5):1142](https://www.mdpi.com/2227-7390/11/5/1142/html)
- Chaudhry (1992, INFORMS Journal on Computing 4(3):300) gives closed-form expressions in roots for the waiting-time distributions of M/G^B/1 and M/G^d/1, and reports that the root-finding works even with many roots — [INFORMS JOC 4(3):300](https://pubsonline.informs.org/doi/fpi/10.1287/ijoc.4.3.300). From a search summary; formulas not verified.
- Chaudhry, Banik, Barik & Dev (2025), "A simple derivation of the waiting-time distribution (in the queue) for the bulk-service M/G^(a,b)/1 queueing system", *Annals of OR* 352(1):1–24. It covers Poisson arrivals, an infinite buffer and general (including heavy-tailed) batch service that is **independent of batch size**. It derives the queue-length PGFs at arbitrary and post-departure epochs from an embedded Markov chain, then the LST of a random customer's waiting time, then the density and moments from "the roots of the characteristic equation associated with the LST". The abstract gives no figures on computational cost — [IDEAS/RePEc abstract](https://ideas.repec.org/a/spr/annopr/v352y2025i1d10.1007_s10479-025-06765-8.html)
- Batch-size-dependent service (G_n^(a,b)) has been analysed with BMAP and discrete-time MAP arrivals: BMAP/G_n^(a,b)/1 and D-MAP/G_n^(a,b)/1 — [arXiv 2001.03308](https://arxiv.org/pdf/2001.03308); [arXiv 2005.13942](https://arxiv.org/pdf/2005.13942). Titles and abstracts only.
- Takine (2026) analyses the gated-service M/GI/1 queue with single vacations (PGF of queue length, LST of system delay). As an application, he treats a batch-service M/G/1 queue whose service time depends on the number of customers in the batch — [arXiv 2604.10891](https://arxiv.org/abs/2604.10891). Abstract only. This is the "serve everyone waiting" rule (B = ∞), not a cap B.
- Inoue (2021) states that with batch-size-dependent service times "it is difficult to obtain a closed-form formula even in the M/M/1 model". For the B = ∞ "take all waiting" policy he writes the batch-size sequence as a discrete-time Markov chain with transition P(B_{n+1} = A_n + 1{A_n=0}), where A_n ~ mixed Poisson over the service time of batch n. He notes that the chain is GI/G/1-type (not skip-free), so its stationary distribution needs "numerical approximation methods such as the truncation techniques" — [Inoue, arXiv 1912.06322 (Performance Evaluation 147, 2021), eqs. (2)–(6)](https://arxiv.org/abs/1912.06322)
- With a **finite** maximum batch size, earlier approaches based on a finite B are the norm, and Inoue notes that the finiteness assumption "is essential" in those (root-based) approaches — [Inoue 2021, Sec. 1](https://arxiv.org/abs/1912.06322)

### Inferences
- Cost of the root method: for M/G^[1,B]/1 the characteristic equation z^B = K(z) has B roots in the closed unit disk. Finding them in numpy needs a complex polynomial or fixed-point root-finder per config (O(B) roots, plus conditioning trouble for B = 64–128). It also assumes service independent of batch size, which our h(b) breaks. For the planner this is a poor fit compared with the embedded chain below. (Inference from the cited structure; not benchmarked.)
- **Embedded chain for our exact model (a = 1, cap B, deterministic h(b), wait_ms = 0) [own experiment].** Let q be the number waiting just after a batch departs. The next batch has size b = min(q, B), or b = 1 started by the next arrival if q = 0. Its duration is h(b), and q' = q − b + A with A ~ Poisson(λ·h(b)). Truncate at N = 300–400 states and solve πP = π with one `np.linalg.solve`. This took **1.6–6.5 ms per (λ, B)** in unoptimised numpy.
- **Tagged-customer p95 from the chain [own experiment].** Weight each batch state by π(q)·h(b(q)) (PASTA: an arrival lands in a batch in proportion to its duration). Put a point mass h(1) on arrivals that find the server idle, with probability 1 − U, where U = (λ/E[b])·Σπ h(b). For an arrival at offset u in a batch with r = q − b requests still waiting:
  - its position is p = r + J + 1, with J ~ Poisson(λu);
  - its wait is (h − u) + ⌊(p−1)/B⌋·h(B) (the batches ahead of it are full);
  - its own batch size is min(B, max(p − kB, Q − kB + round(λ·k·h(B)))), where Q = r + J + 1 + K and K ~ Poisson(λ(h − u)).

  Integrating u over 24 midpoints gives a discrete sojourn distribution, and p95 is a weighted quantile. Against the simulation, p95 error was **−0.0% to −1.4%** and mean error under 1%, for B ∈ {8, 32} and ρ = λ·h(B)/B ∈ {0.3, 0.5, 0.7, 0.8, 0.9}. The unoptimised version (Python loops over q and u) took **37–1,250 ms per config**, rising with B and ρ. Precomputed Poisson tables and vectorising over q should cut this substantially, but I did not measure that.

  | B | ρ | sim mean / p95 (ms) | tagged-chain mean / p95 | p95 error |
  |---|---|---|---|---|
  | 8 | 0.3 | 46.7 / 66.0 | 46.7 / 65.8 | −0.3% |
  | 8 | 0.7 | 63.8 / 89.5 | 63.7 / 88.8 | −0.8% |
  | 8 | 0.9 | 87.7 / 150.6 | 86.9 / 148.6 | −1.4% |
  | 32 | 0.3 | 61.9 / 85.1 | 61.8 / 84.9 | −0.3% |
  | 32 | 0.7 | 97.2 / 131.7 | 97.0 / 131.1 | −0.5% |
  | 32 | 0.9 | 120.3 / 165.1 | 120.0 / 165.0 | −0.0% |

- The queue part of a config depends only on (GPU, B, wait_ms, λ per server, and c). The other knobs (min/buffer/max containers, scaledown_window) mainly change cost and cold-start exposure. So 11,000 configs probably collapse to far fewer distinct queue evaluations, which can be cached. (Inference; not counted.)

### Gaps
- I did not read Neuts 1967, Bailey 1954, Medhi 1975, Chaudhry 1992 or Chaudhry & Templeton's *A First Course in Bulk Queues* (Wiley 1983) in full. The exact characteristic equations and waiting-time LSTs above are not quoted from the primary text.
- I found no source benchmarking the run time of root-based M/G^[a,b]/1 waiting-time computation.
- Curry & Feldman and Neuts & Nadarajan were not found in my searches.
- The Banerjee, Gupta & Chaudhry batch-size-dependent M/G^(a,b)/1 paper was not located directly. The related BMAP/G_n^(a,b)/1 and D-MAP/G_n^(a,b)/1 arXiv papers appear to come from that line of work, but this was not confirmed.

## Q2. Simple approximations (heavy-traffic, two-moment, Kingman or Allen–Cunneen adapted to batching, effective-batch fixed point) and their known accuracy

### Takeaway
The best-documented simple formula for batch-size-dependent service is **Inoue's closed-form upper bound** for B = ∞ with linear deterministic h(b) = αb + τ0. It is close to exact for most loads and stays usable with finite B. Kingman-style decompositions exist for fixed-size batching, but I could not retrieve their formulas. **[own experiment]** A naive "effective batch" fixed point b* = λ·h(b*) underestimates p95 by 5–41%, and the error grows near the cap B.

### Cited findings
- Inoue's model: Poisson(λ) arrivals, one server, infinite buffer. When the server is idle and at least one job is waiting, **all** waiting jobs form one batch (B = ∞). Service times are i.i.d. given batch size, with mean throughput μ[b] = b/E[H[b]] assumed non-decreasing in b — [Inoue 2021, Sec. 2](https://arxiv.org/abs/1912.06322)
- Exact mean in terms of the stationary batch size B: E[W] = (E[B²] − E[B]) / (2λE[B]) + E[Ĥ], where Ĥ is the service time of the size-biased batch seen by a random job (eq. 15). It follows from Little's law — [Inoue 2021, Lemma 2](https://arxiv.org/abs/1912.06322)
- Under deterministic linear service τ[b] = αb + τ0 (Assumption 4, eq. 25), stability is ρ := λα < 1 (eq. 27). E[B] = (λτ0 + Pr(A=0)) / (1 − λα) and E[B²] = ((1 + 2λ²ατ0)E[B] + λ²τ0²) / (1 − λ²α²) (eqs. 31–32) — [Inoue 2021, Lemma 3](https://arxiv.org/abs/1912.06322)
- Exact mean in terms of the idle probability π0 (eq. 35): E[W] = α + τ0 + λ(1+2λα)(2ατ0 + α² + (1−π0−λα)τ0/λ) / (2(1−λ²α²)) — [Inoue 2021, Lemma 4](https://arxiv.org/abs/1912.06322)
- **Theorem 2 (closed-form upper bounds)** — [Inoue 2021, eqs. 41–43](https://arxiv.org/abs/1912.06322):
  - φ0 = (α+τ0) / (2(1−λα)) · (1 + 2λτ0 + (1−λτ0)/(1+λα)), from π0 ≥ 1 − λ(α+τ0);
  - φ1 = (3/2)·τ0/(1−λα) + (α/2)·(λα+2)/(1−λ²α²), from π0 ≥ 0;
  - E[W] ≤ φ := min(φ0, φ1), and φ0 ≤ φ1 if and only if λ ≤ 1/(α+τ0).
- Accuracy claims (simulation, V100 and P4 parameters, ρ from 0 to 1): "the combination (43) of these upper bounds quite well approximates the exact curve of E[W]". Except at small ρ, E[W] is "fairly close" to φ1, because server utilisation 1 − π0 is close to 1 "even for a moderate value of ρ". Batching makes the system overloaded at small batch sizes, unlike ordinary queues where utilisation equals traffic intensity. φ0 is accurate at small ρ, where E[B] ≈ 1. The bound was also checked against finite b_max ∈ {1, …, 128} by simulation (Fig. 8) and against measured MLPerf latency on V100 and T4 — [Inoue 2021, Sec. 4](https://arxiv.org/abs/1912.06322). No numeric error percentages are stated in the text I extracted, only figures.
- Inoue fitted the linear model to measured ResNet-50 throughput tables with R² ≈ 0.99975 (α = 0.1438, τ0 = 1.8874 ms) and R² ≈ 0.99986 (α = 0.5833, τ0 = 1.4284 ms) — [Inoue 2021, Sec. 3.3](https://arxiv.org/abs/1912.06322)
- Yang, Xu & Jiao (2024) reuse a bulk-queue model in which batch time depends on batch size and on the maximum token count in the batch. They derive queueing delays for dynamic batching (all buffered requests), fixed batching (a constant number) and elastic batching (no intra-batch waiting), and report agreement with event-driven simulation — [arXiv 2407.05347](https://arxiv.org/abs/2407.05347). Abstract only; formulas not extracted.
- Batch-queue decompositions: cycle time = wait-to-batch time + queueing time + batch service time, with G/G/1 approximations from Bitran & Tirupati and Segal & Whitt (late 1980s). Wu, McGinnis & Zwart correct this and benchmark against the exactly solvable M/M^k/1 queue. One snippet gives a variability term of (1/k + 1)/2 applied to an M/M/1 queueing time — [NTU repository (Wu, McGinnis, Zwart)](https://dr.ntu.edu.sg/server/api/core/bitstreams/5b20775d-fdba-49c2-9e09-e6eb60356c10/content). The PDF redirected and I could not read it, so the formula is from a search snippet and unverified.
- A 2026 approximate queueing model for LLM serving (Ramani & Tantawi) combines mean-value analysis with a state-dependent Markov chain over batch occupancy. It predicts **mean** TTFT and inter-token latency with offline errors of about 5–16%, and gives no percentile approximation — [arXiv 2609.20957](https://arxiv.org/abs/2609.20957). Its setting is continuous batching, not request-level batching.

### Inferences
- Inoue's φ needs h(b) linear in b. Our h(b) is a measured, often sublinear table. A linear least-squares fit over the relevant b range would let φ serve as a mean screen. It is a mean bound for B = ∞ and gives no p95. (Inference.)
- **Effective-batch fixed point [own experiment].** Iterating b ← min(B, max(1, λ·h(b))) and predicting mean ≈ 1.5·h(b*) and p95 ≈ 1.95·h(b*) (residual uniform over the current batch plus one full batch) gave p95 errors of −5% to −12% for ρ ≤ 0.7. At B = 8 it gave −21% at ρ = 0.8 and −41% at ρ = 0.9, because Poisson fluctuations push the queue past B. That is too optimistic to use alone, but it is a zero-cost first screen. Its mean error was −1% to −9% at ρ ≤ 0.7.

### Gaps
- I found no published two-moment (Kingman or Allen–Cunneen) formula for M/G^[1,B]/1 **with batch-size-dependent service** that states its accuracy.
- Heavy-traffic or diffusion results specific to bulk service with h(b) were not found in this pass.

## Q3. Getting a p95, not just the mean (dominant-root exponential tail, gamma or two-moment fits)

### Takeaway
I found no literature giving a ready p95 formula for M/G^[1,B]/1 with h(b). The textbook route is the full waiting-time distribution from roots (Q1). **[own experiment]** A dominant-root exponential tail built on full-batch service h(B) **underestimated p95 by 15–40%** at ρ = 0.3–0.8. That is because at moderate load the batches are not full and the latency is dominated by "remaining time of the current batch plus own batch", not by queue build-up. The tagged-customer embedded chain (Q1) gave p95 within about 1.5%.

### Cited findings
- The exact waiting-time density and moments of M/G^(a,b)/1 follow from the LST via the roots of its characteristic equation (Chaudhry et al. 2025). This is the primary-source path to any percentile — [IDEAS abstract](https://ideas.repec.org/a/spr/annopr/v352y2025i1d10.1007_s10479-025-06765-8.html)
- Medhi's M/M^(a,b)/1 waiting-time density is in terms of roots — [Medhi 1975](https://pubsonline.informs.org/doi/10.1287/mnsc.21.7.777)
- Inoue's paper gives mean-latency results only, with no distribution or percentile — [Inoue 2021](https://arxiv.org/abs/1912.06322) (whole text checked by keyword for "percentile", "tail" and "distribution").

### Inferences
- **Dominant-root tail (my derivation, not taken from a source).** Departure-epoch dynamics are Q' = (Q − B)^+ + A with A ~ Poisson(λ·h(B)) when batches are full. A Cramér–Lundberg argument gives a geometric queue tail with ratio 1/z0, where z0 > 1 solves z^B = E[z^A] = exp(λ·h(B)·(z − 1)) for deterministic service. The waiting-time decay rate is θ = λ(z0 − 1). The B = 1 exponential-service case reduces correctly to θ = μ − λ. This is a scalar bisection in numpy, so it costs microseconds.
- **[own experiment]** p95 ≈ ln(U/0.05)/θ plus the size-biased batch service from the chain, with U the server utilisation:

  | B | ρ | sim p95 (ms) | dominant-root p95 (ms) |
  |---|---|---|---|
  | 8 | 0.3 | 66.0 | 52.0 |
  | 8 | 0.5 | 76.3 | 73.2 |
  | 8 | 0.8 | 105.6 | 85.7 |
  | 32 | 0.3 | 85.1 | 50.6 |
  | 32 | 0.5 | 107.8 | 68.7 |
  | 32 | 0.8 | 144.8 | 89.6 |

  Errors range from −4% to −41%, so this method is **not suitable** at the planner's operating loads. It may become reasonable only when ρ → 1 with full batches (untested).
- The experiment also reproduced Inoue's qualitative finding: utilisation U was 0.88–1.00 even at ρ = 0.3. This explains why tail models built on an "idle server" regime fail.

### Gaps
- A gamma or two-moment fit of the sojourn distribution, from mean and variance computed via the chain, was not tested. The chain already gives the whole distribution, so it may be unnecessary.
- No published accuracy figures for p95 approximations in bulk queues were found.

## Q4. Dynamic batching with a timeout (dispatch when full or after wait T), including ML-inference queueing papers

### Takeaway
The inference-serving papers (Inoue 2021; Yang, Xu & Jiao 2024; Xu et al. 2023) analyse "take all waiting", fixed-size or elastic batching, or use SMDP control. **None I found gives an analytic p95 for the "full or timeout T" rule with batch-size-dependent service.** The embedded-chain method extends naturally to the timer (inference, untested).

### Cited findings
- Inoue's batching scheme has no timer: an idle server immediately takes **all** waiting jobs. The closed-form bound requires B = ∞ and linear h(b) — [Inoue 2021, Sec. 2 and 3.3](https://arxiv.org/abs/1912.06322)
- Yang, Xu & Jiao (2024) derive queueing delays for dynamic batching (all buffered requests), fixed batching (constant number of requests) and elastic batching (no intra-batch waiting), with batch time depending on batch size and maximum token length — [arXiv 2407.05347](https://arxiv.org/abs/2407.05347)
- Xu, Sun, Zhou & Niu (2023), "SMDP-Based Dynamic Batching for Efficient Inference on GPU-Based Platforms", treat batching as a semi-Markov decision process: an optimal control policy, not a closed-form latency model — [arXiv 2301.12865](https://arxiv.org/abs/2301.12865). Title and snippet only.
- Holman et al. note that the (a, b) quorum rule (dispatch once at least a are present) is the classic analytic relative of minimum-batch policies — [Holman et al. 1981](https://www.cambridge.org/core/journals/bulletin-of-the-australian-mathematical-society/article/some-results-for-the-general-bulk-service-queueing-system/3167652B591F6B8B4D9E8DDF88D7C476). A quorum rule is not a timer.
- CapacityBench's simulator semantics: a free container opens a batch and takes up to B queued requests. A full batch, or any batch when wait_ms = 0, runs at once; otherwise new arrivals join the oldest open batch until it is full or wait_ms has passed since it opened — [repo: `capacitybench/sim.py` docstring, lines 8–10](../../../../capacitybench/sim.py)

### Inferences
- **Timer extension of the embedded chain (untested design).** When a batch opens with q < B requests and wait_ms = W > 0, the collection window lasts T = min(W, time of the (B−q)-th further arrival), and the batch size is min(B, q + Poisson(λW)). The truncated Poisson gives the size distribution in closed form. Every request in the batch gains the window time T (requests that joined during the window gain part of it). Transitions then continue with service h(b). This adds one convolution per state, so the cost should stay in the same order as the wait_ms = 0 chain.
- In the "server almost always busy" regime the planner targets, a batch usually opens with q > 0 already queued. So wait_ms mostly matters at low load, where the server finds an empty queue and the timer adds up to W of latency. (Inference from the U ≈ 1 finding.)

### Gaps
- I found no primary paper with exact or approximate waiting-time distributions for "dispatch when full or after T" bulk service with batch-size-dependent service times.
- I did not read the full text of Yang et al. 2024 or Xu et al. 2023, so any timer-like elements in them are unconfirmed.

## Q5. Multi-server batch service (c servers): which results extend, and recommended approximations

### Takeaway
Exact multi-server bulk results exist mainly for Markovian service (GI/M^(a,b)/c queue lengths; M/M/c with fixed batch and setup). I found none for general deterministic h(b) with a central queue. **[own experiment]** Two cheap heuristics bracket the truth but neither is accurate. Splitting into c independent single servers at λ/c **overestimates** p95 by 7–27%. Treating the c servers as one server with interval h/c ("staggered") **underestimates** it by 14–25%. The error of both grows with c.

### Cited findings
- GI/M^(a,b)/c: analytic and computational analysis of **queue-length** distributions for multi-server bulk service with general inter-arrival times and exponential service — [Mathematics, Sep 2022 (DOAJ)](https://doaj.org/article/5953526a45e741c3bac6d4e02a9de9dc). Abstract only.
- Le-Anh & Phung-Duc (2026): M/M/c/SET-BATCH, a multi-server batch-service queue with fixed batch size and setup times, plus variants with idle delay before turn-off and dynamic batch size. It computes steady-state probabilities exploiting the model's structure — [arXiv 2610.04881](https://arxiv.org/abs/2610.04881). This is relevant to the planner's cold-start and scaledown trade-off, but it is exponential-service only.
- A Queueing Systems (2020) paper derives waiting-time distributions for heterogeneous multi-server bulk-service queues with thresholds by renewal-theory decomposition — [doi 10.1007/s11134-020-09654-y](https://www.doi.org/10.1007/s11134-020-09654-y). Not read; described only by a search snippet.
- The repo simulator uses one global FIFO queue across containers and, when several are free, routes an arrival to the most recently idle container — [repo: `capacitybench/sim.py` docstring](../../../../capacitybench/sim.py)

### Inferences
- **[own experiment]** Results for B = 16, h(b) = 20 + 8b^0.6 ms, central-queue simulation with c servers:

  | c | ρ | sim p95 (ms) | split λ/c (single-server chain) | staggered h/c heuristic |
  |---|---|---|---|---|
  | 2 | 0.3 | 69.2 | +7.4% | −16.3% |
  | 2 | 0.8 | 102.9 | +12.1% | −14.4% |
  | 4 | 0.3 | 67.7 | +9.6% | −25.1% |
  | 4 | 0.8 | 90.8 | +27.0% | −17.6% |

  The split heuristic is conservative: a planner using it would pick configs that pass but are over-provisioned, which costs score through the oracle-cost ratio. The staggered heuristic is optimistic and would pick configs that fail the p95 limit.
- Pooling helps a lot under batching. At ρ = 0.8, p95 fell from 105.6 ms (c = 1, B = 8; different B, so not strictly comparable) to 90.8 ms (c = 4, B = 16). A model that ignores the central queue will misrank configs with different c.
- A candidate exact-ish route, untested: extend the tagged-customer method with the state "time until the next of c servers frees up". This approximates the c residual service times as independent uniforms, with the minimum of c uniforms having closed-form quantiles. It is speculative and needs validation against `capacitybench.sim`.
- Whichever model is used, final validation should be against CapacityBench's own simulator. That simulator adds bursty or non-Poisson traffic, autoscaling (desired = ceil(outstanding/B) + buffer), cold starts and drops, none of which these models include.

### Gaps
- I found no published approximation for p95 waiting time in an M/G^[1,B]/c central-queue system with batch-size-dependent deterministic service.
- The Queueing Systems 2020 and Mathematics 2022 multi-server papers were not read in full.
- All experiments assume Poisson arrivals. CapacityBench traces may be burstier (see the sibling notes on traffic realism), and I did not test how the models degrade under burstiness.
