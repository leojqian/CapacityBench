# Multi-server (pooled queue) approximations built from a single-server result, for p95 latency with bulk service

Scope: cheap deterministic approximations that turn a validated single-server (bulk-service embedded chain) model into a c-server shared-FIFO-queue model, with the emphasis on waiting-time percentiles. System context: `<scratchpad>/pooled-queue-context.md` (not committed).

Notation used below: c (= k in the simulator) servers, arrival rate λ, mean service ES, per-server load ρ = λES/c, offered load a = λES = cρ, C(c, a) = the Erlang C delay probability, c_s² and c_a² = squared coefficients of variation of service and interarrival times.

Primary texts read in full (OCR text from the scanned PDFs):
- van Hoorn, M.H. & Tijms, H.C. (1981), *Approximations for the waiting time distribution of the M/G/c queue*, Mathematisch Centrum preprint BW 144/81 — [CWI repository](https://ir.cwi.nl/pub/9625/9625D.pdf). Published as van Hoorn & Tijms (1982), Performance Evaluation 2(1):22–28. I did not open the journal version, so that citation is from memory.
- Tijms, H.C., van Hoorn, M.H. & Federgruen, A. (1979 preprint BW 109/79), *Approximations for the steady-state probabilities in the multi-server M/G/c queue* — [CWI repository](https://ir.cwi.nl/pub/9660/9660D.pdf). Published in Advances in Applied Probability 13(1):186–206, 1981, [doi:10.2307/1426474](https://doi.org/10.2307/1426474).
- Kimura, T. (1986), *Heuristic approximations for the mean delay in the GI/G/s queue*, Hokudai Economic Papers 16:87–98 — [HUSCAP](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/30730/16_P87-98.pdf), [hdl:2115/30730](https://hdl.handle.net/2115/30730).
- Whitt, W. (2004), *A diffusion approximation for the G/GI/n/m queue*, Operations Research 52(6):922–941 — [PDF](https://www.columbia.edu/~ww2040/approxPublished.pdf).

---

## Q1. Classic M/G/c and GI/G/c approximations built from M/M/c or M/G/1 pieces: which give the waiting-time distribution or percentiles, and how accurate are they?

### Takeaway
Most classic formulas give only the mean wait: Lee–Longton, Allen–Cunneen, Cosmetatos, Page, Kimura and Boxma–Cohen–Huffels. Only two published methods give the whole waiting-time distribution, and so percentiles:
- the van Hoorn–Tijms (1981) defective renewal equation for M/G/c, with Erlang C as the delay probability;
- Eikeboom–Tijms's (1987) interpolation in c_s² between M/M/c and M/D/c percentiles.

Van Hoorn–Tijms is accurate to a few hundredths in absolute tail probability against exact M/D/c results and simulation. Its structure is "P(delay) × a single-server-like tail with c-fold faster service", which is the structure needed here.

### Cited Findings

**The mean-wait family (scaling M/M/c by a single-server factor)**
- Lee & Longton (1959) give the two-moment approximation Wq(M/G/c) ≈ ((1 + c_s²)/2) · Wq(M/M/c). Wikipedia quotes Whitt calling this "usually an excellent approximation, even given extra information about the service-time distribution". Citation: Lee, A.M. & Longton, P.A. (1959), JORS 10:56–71, doi:10.1057/jors.1959.5. — [Wikipedia: M/G/k queue](https://en.wikipedia.org/wiki/M/G/k_queue)
- Gupta, Harchol-Balter, Dai & Zwart (2009) show that "no approximation using only the first two moments can be accurate in all cases" for M/G/K. Citation: Queueing Systems 64:5–48, doi:10.1007/s11134-009-9133-x. — [Wikipedia: M/G/k queue](https://en.wikipedia.org/wiki/M/G/k_queue)
- Cosmetatos (1974, 1976) uses the ratio relation EW(M/G/m)/EW(M/G/n) ≈ ((1−c_s²)/(1+c_s²))·EW(M/D/m)/EW(M/D/n) + (2c_s²/(1+c_s²))·EW(M/M/m)/EW(M/M/n). He applies it with n = 1, that is, scaling an M/G/1 result up to m servers. Citations: Cosmetatos (1974), Operational Research Quarterly 25:625–634; Cosmetatos (1976), ORQ 27:615–620. — [Kimura 1986, eq. 3](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/30730/16_P87-98.pdf)
- Kimura generalises this to GI/G/s ("Type I", his eq. 11):
  `EW(GI/G/s) ≈ EW(GI/G/1) · [w01·EW(D/M/s)/EW(D/M/1) + w10·EW(M/D/s)/EW(M/D/1) + w11·EW(M/M/s)/EW(M/M/1)]`.
  The weights depend on c_a² and c_s², for example w11 = 2(c_a²+c_s²−1)/(c_a²+c_s²) in Case A. Kimura states that the mean service time and the traffic intensity are common to all the mean waits in the formula. So EW(GI/G/1) is evaluated at the same per-server load ρ, that is, at arrival rate λ/s with the same service time. "Type II" (eq. 12) chains the same ratio over n = 2..s. — [Kimura 1986](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/30730/16_P87-98.pdf)
- For M/G/s (Poisson arrivals), Kimura's Types I and II with an exact M/G/1 reduce to Page's approximation EW(M/G/s) ≈ (1−c_s²)·EW(M/D/s) + c_s²·EW(M/M/s) (his eq. 14). Kimura's best overall formula (eq. 1) is exact for M/D/s, M/M/s and M/G/1. It is asymptotically exact as ρ → 1, consistent with Köllerström's (1974) heavy-traffic limit. — [Kimura 1986](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/30730/16_P87-98.pdf)
- Kimura's (1986, Management Science 32:751–763) system interpolation is a weighted harmonic mean of the mean waits of three systems:
  `1/EW(GI/G/s) = ((1−c_a²)/(c_a²+c_s²))/EW(D/M/s) + ((1−c_s²)/(c_a²+c_s²))/EW(M/D/s) + (2(c_a²+c_s²−1)/(c_a²+c_s²))/EW(M/M/s)` (eq. 8 of the 1986 Hokudai paper). — [Kimura 1986 (Hokudai)](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/30730/16_P87-98.pdf)

**Published accuracy of the mean-wait approximations (Kimura 1986, Hokudai)**
- M/PH/s mean queue length (exact values from Tijms et al. 1981). All the approximations are within about 1% for c_s² = 0.5. For highly variable service (c_s² = 3–5) they overpredict by 5–16%. Example: M/H2/10 with c_s² = 5 and ρ = 0.8 has exact 4.036, Type I/II 4.669–4.681 (+16%), and harmonic-mean formula 3.853 (−5%). — [Kimura 1986, Table 1](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/30730/16_P87-98.pdf)
- Light-traffic relative errors explode. For E4/E2/5 at ρ = 0.3 the errors are: IA +112%, IB +337%, IIA −37%, IIB +145%, harmonic mean −64%, Page +1250%. At ρ = 0.5 IA is +2.7% and IIA −10.6%. At ρ ≥ 0.8 all are within about 1–6%. Kimura notes the light-traffic mean wait "could be almost ignored", and that IA and IIA can even go negative in light traffic when c_a² and c_s² are both much less than 1. — [Kimura 1986, Table 2 and text](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/30730/16_P87-98.pdf)
- For Em/E2/s with s = 4 and 8 at ρ = 0.5, the mean absolute errors are: IA 26.6%, IIA 8.1%, harmonic mean 32.7%, Page 105%. At ρ = 0.9 they are about 1.2–1.3% for IA, IIA and the harmonic mean. — [Kimura 1986, Table 4](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/30730/16_P87-98.pdf)

**The delay probability P(W > 0)**
- Tijms, van Hoorn & Federgruen's recursion for M/G/c state probabilities gives cumulative probabilities "with errors typically below 5% and in many cases within 0-2%". For the delay probability it gives either the Erlang delay probability (Erlang C) or a new approximation that "improves in many cases" on Erlang C. The van Hoorn–Tijms recursion yields exactly Erlang C: P_W = C(c, λES). — [Tijms, van Hoorn & Federgruen preprint](https://ir.cwi.nl/pub/9660/9660D.pdf); [van Hoorn & Tijms 1981](https://ir.cwi.nl/pub/9625/9625D.pdf)
- Whitt (2004) calls the delay probability of M/GI/n ≈ the M/M/n value "a longstanding approximation" (citing Hokstad 1978, Nozaki & Ross 1978, §3.2 of Whitt 1993 and Kimura 2000). He says the delay probability "should not be significantly altered by a heavy-tailed service-time distribution, provided that it has finite mean". The service-time distribution beyond its mean does matter for the conditional queue length given that all servers are busy. In his heuristic z, with c_a² = 1, the service distribution drops out of the delay probability. — [Whitt 2004, §1](https://www.columbia.edu/~ww2040/approxPublished.pdf)
- The Halfin–Whitt asymptotic delay function approximates the M/M/n delay probability well for all n provided the delay probability is at least about 0.10 (Table 13 of Whitt 1993). Whitt (2004) records that an error in Halfin & Whitt (1981) was carried into Whitt (1993): in formula (3.2) for GI/M/n, z appears where √z should. — [Whitt 2004](https://www.columbia.edu/~ww2040/approxPublished.pdf)

**The waiting-time distribution: van Hoorn & Tijms (1981)**
- P_W = P(Wq > 0) is Erlang C. The conditional distribution of the wait for delayed customers, V(t) = 1 − P(Wq > t | Wq > 0), satisfies the defective renewal equation (eq. 5)
  `V(t) = (1−ρ)·[1 − (1 − F_e(t))^c] + λ ∫_0^t V(x)·(1 − F(c(t−x))) dx`.
  Here F is the service CDF and F_e(t) = (1/ES) ∫_0^t (1−F(x)) dx is its equilibrium (residual-life) distribution. Equivalently, V = (1−ρ) Σ_n ρ^n (G * H^{n*}), with G(t) = 1 − (1 − F_e(t))^c, the time until the first of c residual services ends. H(t) is the equilibrium distribution of the scaled service time S/c. — [van Hoorn & Tijms 1981, §2](https://ir.cwi.nl/pub/9625/9625D.pdf)
- Interpretation: a delayed customer first waits for the first departure among c busy servers. After that, the queue drains like an M/G/1 queue whose service time is S/c, one c-fold faster server. — [van Hoorn & Tijms 1981, eqs. 3–5](https://ir.cwi.nl/pub/9625/9625D.pdf)
- The asymptotic tail is V(t) ≈ const·e^{−κt}, where κ > 0 solves λ ∫_0^∞ e^{κy}(1 − F(cy)) dy = 1. That is the decay rate of an M/G/1 queue with service time S/c. The authors show κ equals the exact decay rate ξ that Takahashi (1980) derived for phase-type M/G/c. Their approximation is therefore exact in the decay rate and differs from the exact asymptote only by a multiplicative constant. — [van Hoorn & Tijms 1981, eqs. 6–7](https://ir.cwi.nl/pub/9625/9625D.pdf)
- Their approximate mean wait is EWq ≈ {ρ·ES²/(2(ES)²) + (1−ρ)·(c/ES) ∫_0^∞ (1−F_e(t))^c dt}·EWq(M/M/c). They state it is exact as ρ → 0 and as ρ → 1 (citing Boxma et al. 1980, Köllerström 1974, Burman & Smith 1981). — [van Hoorn & Tijms 1981, §2](https://ir.cwi.nl/pub/9625/9625D.pdf)

**Published accuracy of van Hoorn & Tijms: P(Wq > T | Wq > 0), with ES = 1**
- Deterministic service, against exact results (Kuhn 1976):
  - c = 3, ρ = 0.8: approximation .4696 against exact .4396 at T = 0.75; .0256 against .0240 at T = 3.
  - c = 5, ρ = 0.8: .2597 against .2409 at T = 0.75.
  - c = 10, ρ = 0.8: .1606 against .1578 at T = 0.5.
  - c = 5, ρ = 0.5: .1311 against .1192 at T = 0.5, and .0293 against .0215 at T = 0.75.
  - c = 5, ρ = 0.9: .3982 against .3854 at T = 1.0.

  With deterministic service the approximation overpredicts the conditional tail in every tabulated case, by about 0.003–0.03 absolute and up to about 35% relative far out in light traffic. — [van Hoorn & Tijms 1981, Tables 1–2](https://ir.cwi.nl/pub/9625/9625D.pdf)
- E2 and E1,3 service (c_s² = 0.5), against simulation of 10^6 customers: the approximation lies inside or within about 0.01 of the simulation confidence intervals throughout. Example: c = 5, ρ = 0.8, T = 1.0 gives .2747 against .27(1). — [van Hoorn & Tijms 1981, Table 1](https://ir.cwi.nl/pub/9625/9625D.pdf)
- H2 service (c_s² = 2.25): close, with small errors in both directions.
  - c = 3, ρ = 0.8: .6188 against simulated .64(1) at T = 1, an underprediction.
  - c = 10, ρ = 0.8: .2666 against .25(1), an overprediction.
  - c = 5, ρ = 0.5: .0847 against .073(7) at T = 1.5, an overprediction.

  — [van Hoorn & Tijms 1981, Tables 1–2](https://ir.cwi.nl/pub/9625/9625D.pdf)
- The authors' verdict: the approximate results are "accurate enough for practical purposes and are at least as accurate as" simulating one million customers. Each example took about 1 s of CPU time (1981 hardware), "practically independent of the values of c, ρ and cv²". The exact asymptotic method took 1–15 s and simulation about 180 s. — [van Hoorn & Tijms 1981, §3](https://ir.cwi.nl/pub/9625/9625D.pdf)
- The integral equation is solved by a forward recursion with the repeated Simpson rule (Delves & Walsh 1974), started with Day's procedure. M/D/c needs only slight changes because its functions are piecewise differentiable. — [van Hoorn & Tijms 1981, Appendix](https://ir.cwi.nl/pub/9625/9625D.pdf)

**Two-moment percentile interpolation (batch arrivals)**
- Eikeboom & Tijms (1987) take exact waiting-time results for M^X/M/c and M^X/D/c and interpolate the percentiles linearly in c_s² of the service time. The abstract claims the approximation "performs quite well for practical purposes", with tail percentiles "approximated extremely well". I saw only the abstract; it gives no numerical error bounds. Citation: Eikeboom, A.M. & Tijms, H.C. (1987), *Waiting-time percentiles in the multi-server M^X/G/c queue with batch arrivals*, Probability in the Engineering and Informational Sciences 1(1):75–96, doi:10.1017/S0269964800000310. — [Cambridge Core](https://www.cambridge.org/core/journals/probability-in-the-engineering-and-informational-sciences/article/waitingtime-percentiles-in-the-multiserver-mxgc-queue-with-batch-arrivals/709DD1E7B340EE35CCB93C52C8954C37)

**Whitt (1993) and QNA**
- Whitt's GI/G/m approximations depend on the interarrival and service distributions only through their first two moments. They focus on the mean wait and the probability of waiting, and also cover other measures, including the waiting-time and queue-length distributions. Citation: Whitt, W. (1993), *Approximations for the GI/G/m queue*, Production and Operations Management 2(2):114–161, doi:10.1111/j.1937-5956.1993.tb00094.x. — [Scilit record](https://scilit.com/publications/7dff52fd271ea1c87f790504c02d9ad1); [Wiley](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1937-5956.1993.tb00094.x)

### Inferences
- Lee–Longton is Kimura Type I with c_a² = 1 and the exact M/G/1 factor EW(M/G/1)/EW(M/M/1) = (1+c_s²)/2. Generalising that pattern gives a pooling correction for any single-server model:
  `EWq(c servers) ≈ EWq(single server at λ/c, same service) × EWq(M/M/c)/EWq(M/M/1) = EWq,split × C(c, cρ)/(cρ)`,
  using EWq(M/M/c) = C(c,a)/(cμ(1−ρ)) and EWq(M/M/1) = ρ/(μ(1−ρ)). The factor is exactly 1 at c = 1, which meets the reduction constraint. It is the cheapest correction of the existing split model's queueing component, but it scales a mean, not a percentile. (My algebra; the method is Kimura's Type I.)
- Van Hoorn–Tijms has exactly the structure the planner needs: P(delay) = Erlang C, times "first departure among c busy servers" convolved with "an M/G/1 queue with c-fold faster service". The exact tail decay rate equals that of one server with service S/c. That is published support for the heuristic "an equivalent single server of rate c·μ, entered only when all c servers are busy".
- For near-deterministic service, which h(b) mostly is, van Hoorn–Tijms errs on the conservative side, overpredicting the conditional tail. That is the safe direction for a planner whose costly error is a predicted pass that actually fails.
- The mean-wait formulas (Lee–Longton, Allen–Cunneen, Kimura) are not enough for p95. They also have large relative errors at low load, the regime where the split model is most wrong. Percentiles need a distribution: either van Hoorn–Tijms, or P_W · exponential with mean E[W | W > 0] = EW/P_W.

### Gaps
- I could not open Whitt (1993) itself: the Columbia site returned 403 and there is no open PDF. So I cannot quote its waiting-time distribution formula or its accuracy tables. The common heuristic P(W > t) ≈ P_W·exp(−t·P_W/EW), the conditional wait taken as exponential, is often attributed to Whitt (1993) and Tijms's textbook. I have not verified that attribution.
- I did not open Tijms, *A First Course in Stochastic Models* (Wiley, 2003), or Bolch et al., *Queueing Networks and Markov Chains*. Their textbook statements of the M/G/c tail approximation and of Allen–Cunneen are not quoted here.
- I found no source for Boxma–Cohen–Huffels's exact formula (Operations Research 27(6):1115–1127, 1979, doi:10.1287/opre.27.6.1115). Allen–Cunneen, Wq ≈ ((c_a²+c_s²)/2)·Wq(M/M/c), is also stated from memory without a source I opened.

---

## Q2. How do these extend to batch (bulk) service? Are there published bulk-service multi-server approximations?

### Takeaway
I found no published cheap approximation for the p95 latency of a multi-server bulk-service (M/G^(1,B)/c) queue. Multi-server bulk-service results exist, but they are exact Markov-chain analyses with exponential service (M/M^(a,b)/c, GI/M^(a,b)/c) or renewal decompositions, not single-server-to-c-server scaling rules. The closest published results are van Hoorn–Tijms's "c-fold faster single server after the first departure" structure for M/G/c, and Eikeboom–Tijms's percentile interpolation for batch arrivals. Adapting either to bulk service is my own inference, not a published, validated method.

### Cited Findings
- The classic exact multi-server bulk-service reference is Sim, S.H. & Templeton, J.G.C. (1985), *Steady state results for the M/M(a,b)/c batch-service system*, European Journal of Operational Research 21(2). It assumes exponential service; I saw it only as a citation. — [search summary via IDEAS / Ma & Mark listing](https://ideas.repec.org/a/inm/oropre/v43y1995i1p158-165.html) (the reference itself was not retrieved)
- Chaudhry & Gai (2022) analyse queue-length distributions for GI/M^(a,b)/c: renewal arrivals, exponential bulk service with quorum a and capacity b, c servers. Citation: *Mathematics* 10(19):3445. — [IDEAS/RePEc](https://ideas.repec.org/a/gam/jmathe/v10y2022i19p3445-d921880.html)
- A 2020 Queueing Systems paper treats bulk-service multi-server queues with heterogeneous capacities and thresholds, using a renewal-theory decomposition for the waiting-time distribution. I could not open it (the Springer login redirect), so I could not verify its authors or method. — [Springer, doi:10.1007/s11134-020-09654-y](https://link.springer.com/article/10.1007/s11134-020-09654-y)
- Single-server general bulk-service waiting-time distributions: Medhi (1975), Management Science 21(7):777–782, for Poisson input and exponential service; Chaudhry & Banik (2025, Annals of Operations Research) for M/G^(a,b)/1. — [Medhi 1975, INFORMS](https://pubsonline.informs.org/doi/10.1287/mnsc.21.7.777); [IDEAS, Annals of OR 2025](https://ideas.repec.org/a/spr/annopr/v352y2025i1d10.1007_s10479-025-06765-8.html)
- Batch arrivals (not bulk service) on c servers: Eikeboom & Tijms (1987) give the M^X/G/c percentiles by interpolating in c_s² between M^X/M/c and M^X/D/c. — [Cambridge Core](https://www.cambridge.org/core/journals/probability-in-the-engineering-and-informational-sciences/article/waitingtime-percentiles-in-the-multiserver-mxgc-queue-with-batch-arrivals/709DD1E7B340EE35CCB93C52C8954C37)
- GPU inference with dynamic batching, single server: Inoue's arXiv 1912.06322 models one GPU server as a batch-service queue with Poisson arrivals and batch-size-dependent service. It derives a closed-form upper bound on mean latency, which simulation suggests is a good approximation. It does not cover multiple replicas or percentiles. I saw this only in a search summary, not the full text. — [arXiv 1912.06322](https://arxiv.org/pdf/1912.06322)
- A 2026 arXiv paper (FleetOpt, 2603.16514) reportedly models a GPU pool as M/G/c with a tail-wait approximation, for LLM continuous batching. I saw only a search summary; this is unverified. — [arXiv 2603.16514](https://arxiv.org/pdf/2603.16514)

### Inferences (not published; my proposals for this system)
- **The servers are batch processors and the customers are requests.** When the queue is long, each departure removes up to B requests. While all c containers are busy, the queue therefore drains like one server whose "service" is the inter-departure time of c staggered batch servers, about s(B)/c on average. Mapping van Hoorn–Tijms onto this gives a bulk version:
  1. With probability P_W(c), an arriving request finds all c containers busy.
  2. It then waits the first residual service among c busy containers. Its distribution is 1 − (1 − F_e(t))^c, which for near-deterministic s(B) is about uniform on (0, s/c).
  3. It then waits as in a single bulk server with service time s(b)/c.

  The existing single-server chain can be reused with its service table scaled by 1/c for the queued phase. At c = 1 this reduces to the original chain.
- **Factor-scaling alternative (Kimura Type I applied to the queue-wait component only):** Wq,c ≈ Wq,1(λ/c) × C(c, cρ_b)/(cρ_b). Here ρ_b is the fraction of time a container is busy (batch-level utilisation from the chain), not λ·ES_request/c. It is cheap (O(c)), but it scales a mean and needs a tail shape. One choice is P_W·exp(−t/E[W | W > 0]). Another is to rescale the split model's conditional queue-wait distribution by the factor.
- **A choice of P_W specific to bulk service:** Erlang C uses request-level a = λ·ES. With batching, the right "offered load" is in containers: the mean number of busy containers, which the chain gives as the busy fraction ρ_b times c. Using C(c, c·ρ_b) is a natural choice. It is untested here and must be checked against the simulator.
- **None of this is validated in the literature for bulk service.** Bulk service departs from M/G/c in three ways:
  - the "customer" served depends on the queue length (b = min(q, B));
  - service time depends on b;
  - the per-container gap g is fixed per container, so the servers are heterogeneous rather than i.i.d.

  Each of these breaks an assumption behind van Hoorn–Tijms and Erlang C.

### Gaps
- I found no published multi-server general-service bulk-queue approximation with percentile accuracy figures. A targeted search (for example "M/G^(a,b)/c approximation", or work by Chaudhry, Sim & Templeton, or Neuts multiserver) found only exact exponential-service analyses.
- I found no published validation of "an equivalent single server with rate c·μ_B" for bulk service. It has to be checked against the simulator.

---

## Q3. Behaviour at low per-server load and near saturation; which approximations are conservative and which optimistic

### Takeaway
Near saturation, Kimura's formulas, van Hoorn–Tijms and Lee–Longton-type formulas are all asymptotically exact and accurate to within a few percent. At low load they all have large relative errors in the mean wait, but the waits themselves are tiny. For p95, what matters at low load is whether P_W falls below 5%, because then the queue barely moves the 95th percentile. Van Hoorn–Tijms overpredicts the tail for deterministic service, which is conservative. Kimura's types differ in sign at light traffic. Formulas built on mean scaling can be optimistic for highly variable service at small c.

### Cited Findings
- Kimura's approximations, including Type I (factor-scaling), are asymptotically exact as ρ → 1, consistent with Köllerström (1974). At ρ = 0.9 the errors are about 0.3–2.8% (Tables 2–4). — [Kimura 1986](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/30730/16_P87-98.pdf)
- At ρ = 0.3 (E4/E2/5), relative errors range from −64% to +1250% depending on the formula. Type IA overpredicts (+112%) and IIA underpredicts (−37%). Kimura says light-traffic mean waits "could be almost ignored". — [Kimura 1986, Table 2](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/30730/16_P87-98.pdf)
- For highly variable service (M/H2 with c_s² = 2–5), Type I/II overpredict the mean queue length by 3–16%, while the harmonic-mean formula is within about ±5% in both directions. — [Kimura 1986, Table 1](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/30730/16_P87-98.pdf)
- Van Hoorn–Tijms's mean-wait formula is exact as ρ → 0 and as ρ → 1. Its conditional-tail approximation overpredicts relative to exact M/D/c at every tabulated ρ (0.5, 0.7, 0.8, 0.9) and c (3, 5, 10). The relative overprediction is largest at light load and far in the tail: c = 5, ρ = 0.5, T = 0.75 gives .0293 against .0215. — [van Hoorn & Tijms 1981, §2 and Tables 1–2](https://ir.cwi.nl/pub/9625/9625D.pdf)
- For H2 service at ρ = 0.8 and c = 3, van Hoorn–Tijms slightly underpredicts the moderate tail (.6188 against simulated .64 at T = 1), so it is not uniformly conservative for high-variability service at small c. — [van Hoorn & Tijms 1981, Table 1](https://ir.cwi.nl/pub/9625/9625D.pdf)
- Halfin–Whitt asymptotics are good for M/M/n when the delay probability is ≥ 0.10. That is not the low-load regime, where P_W is small. — [Whitt 2004](https://www.columbia.edu/~ww2040/approxPublished.pdf)

### Inferences
- **At low per-container load, the p95 of the pooled system is about the p95 of (forming + service)** whenever P_W ≲ 0.03–0.05. This matches the context's example: pooled 138 ms against split 274 ms, with the split model charging a single-server delay probability and forming at λ/k. So in this regime the approximation of the queueing term matters less than getting P_W (Erlang C style, falling fast with c) and the forming time at λ right.
- **Near saturation, every method converges on the "one fast server" picture,** and the existing chain with service scaled by 1/c should be close. The worst-case regime for error is moderate load (ρ_b of about 0.5–0.8) with small c (2–4). There P_W is about 0.1–0.5, and the shape of the first-departure residual matters. The residual is heavy-tailed here because of g.
- **Conservatism ranking for a planner** (my reading of the published tables): van Hoorn–Tijms with deterministic-like service is conservative. An exponential conditional tail with the correct E[W | W > 0] is conservative for low-variability service: an exponential with a given mean has a heavier tail than the near-uniform-then-geometric shape of M/D/c. That second point is inference, consistent with the M/D/c overprediction above. Pure mean-scaling plus "p95 = mean × constant" is not safe.
- **The heavy-tailed per-container g** makes the servers heterogeneous. The first-departure time among c busy containers is governed by the fastest ones, while a request routed to a slow container (large g) sees its slow service. Both pooled and split models must mix over containers' g for the service component. I found no published M/G/c approximation with fixed heterogeneous server speeds that is also cheap.

### Gaps
- I found no published percentile accuracy for any of these methods at very low load (ρ < 0.3) or with heavy-tailed service. Gupta et al. (2009) imply that two-moment methods can fail badly with heavy tails. — [Wikipedia: M/G/k queue](https://en.wikipedia.org/wiki/M/G/k_queue)
- I did not check whether Erlang C over- or under-predicts P_W for near-deterministic service. Tijms et al. say only that their alternative "improves in many cases" on Erlang C, without a direction in the abstract I read.

---

## Q4. How to combine with a deterministic batch-forming time

### Takeaway
I found no published treatment combining a deterministic batch-forming window with a multi-server queue. The natural construction is a mixture over whether all c containers are busy on arrival. If not all are busy, latency = forming time (batch filling at the full rate λ, closing at min(B/λ, W)) + service. If all are busy, latency = queue wait (van Hoorn–Tijms style) + the service of the batch the request leaves in. The p95 must come from the mixed distribution, not from adding percentiles.

### Cited Findings
- No source found. The closest building blocks:
  - van Hoorn–Tijms's split of the waiting-time CDF into 1 − P_W + P_W·V(t) — [van Hoorn & Tijms 1981](https://ir.cwi.nl/pub/9625/9625D.pdf);
  - Inoue's single-server dynamic-batching latency bound (forming plus batch service plus queueing) — [arXiv 1912.06322](https://arxiv.org/pdf/1912.06322).

### Inferences
- The mixture (all mine, untested):
  `P(L > t) ≈ (1 − P_W)·P(F_λ + S(b_F) > t) + P_W·P(Wq,c + S(b_Q) > t)`.
  - F_λ is the forming time of a batch filling at λ, which the existing k = 1 chain already computes in its "arrive to idle or forming" branch.
  - b_F and b_Q are the batch sizes in the two branches.
  - Wq,c comes from the bulk van Hoorn–Tijms adaptation (first residual among c busy containers, then a single bulk server with service s(b)/c), or from Erlang-C × exponential.

  Evaluating the mixture on the existing chain's time grid and taking the nearest-rank 95th percentile is the cheap route.
- The k = 1 reduction holds automatically. P_W(1) is the chain's own P(server busy), the first residual is the chain's residual service, and s/1 = s. Getting exact equality requires reusing the chain's own busy probability for c = 1 rather than Erlang C, since C(1, a) = ρ only for a non-bulk server.
- Requests that arrive while a batch is forming and a container is idle join that batch. That event is in the "not all busy" branch with forming at λ, which is the first error source the context identifies.

### Gaps
- No published validation; the mixture has to be validated against the simulator over B, W, k and load.

---

## Q5. Cost to evaluate

### Takeaway
Erlang C and the Kimura/Lee–Longton factors cost O(c) arithmetic per configuration: negligible. The exponential-tail version (P_W, plus κ from a one-dimensional root solve) is also negligible. Solving van Hoorn–Tijms's renewal equation on a grid of N points costs O(N²) by direct Simpson recursion, or O(N log N) with FFT convolution of the series Σρ^n G*H^{n*}. In 1981 it took about 1 s of CPU per case, "practically independent" of c, ρ and c_s².

### Cited Findings
- Van Hoorn–Tijms: about 1 s of CPU per example, independent of c, ρ and cv²; against 1–15 s for the exact asymptotic method and about 180 s for a simulation of 10^6 customers. — [van Hoorn & Tijms 1981, §3](https://ir.cwi.nl/pub/9625/9625D.pdf)
- Tijms et al.'s state-probability recursion is "numerically stable" and "can be easily applied in practice". Its inputs α_n and β_n generally need numerical integration. — [Tijms, van Hoorn & Federgruen preprint](https://ir.cwi.nl/pub/9660/9660D.pdf); [van Hoorn & Tijms 1981](https://ir.cwi.nl/pub/9625/9625D.pdf)
- Kimura's formulas need only exact M/M/n, M/D/n and D/M/n mean waits, from closed forms or queueing tables (Hillier & Yu 1981). — [Kimura 1986](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/30730/16_P87-98.pdf)

### Inferences
- With about 11,520 configurations per task and the chain cached on (GPU, B, W_e, rate), the pooled correction adds little in either of two forms:
  - a per-(cached chain, c) Erlang-C factor plus an exponential or scaled-service tail;
  - reusing the chain once more at service scale 1/c.

  Both stay within the 120 s budget, given that the chain alone takes about 8 s. The second form costs about one extra chain solve per distinct (B, W_e, rate, c) and is cacheable.
- In numpy, an FFT solution of the full van Hoorn–Tijms renewal equation over about 2,000 grid points takes milliseconds per case. It is affordable, but probably unnecessary if the simpler forms validate.

### Gaps
- No published timing for a bulk-service version; the numbers above are my estimates.
