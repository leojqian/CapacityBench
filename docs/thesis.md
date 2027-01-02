# CapacityBench: do frontier agents buy the cheapest capacity that meets the SLO?

*Thesis and spec for the Frontier AI Evals Hackathon at Cornell, Systems track (Modal), 2026-12-05. Implementation plan: [`docs/process/plan.md`](process/plan.md). Background research: [`docs/process/reports/AI frontier evals hackathon ideas.md`](process/reports/AI%20frontier%20evals%20hackathon%20ideas.md).*

## A1. Claim

Infrastructure benchmarks grade whether a service **works**. In production, the costly mistakes are services that work but are **provisioned wrongly**. Too much capacity means paying for idle GPUs; too little means missing latency targets when a burst arrives.

**CapacityBench** measures whether frontier agents can choose a serverless inference deployment that meets latency, throughput and idle-spend targets on **unseen** traffic at the **lowest cost**. The choice covers GPU type, dynamic batching, warm pool and autoscaling limits, all named exactly as in Modal's settings (`@modal.batched(max_batch_size, wait_ms)`, `min_containers`, `buffer_containers`, `max_containers`, `scaledown_window`). Every task has an exact optimum over a published grid. The optimum is computed by a validated discrete-event simulator under a chance constraint. The score is:

`score = pass × min(1, oracle_heldout_cost / agent_heldout_cost)`

Both costs are means over the same 5 held-out traces (A5, Score).

## A2. Why it matters

- **Agents are starting to make these choices; whether they make them well is the open question.** An agent writing a Modal app must set these knobs or accept the defaults. We found no published evidence that agents set them badly, so we measure it twice: in the benchmark itself (H1), and in a free-form probe where models write a deployment with no grid and we simulate the settings they chose (A6).
- **Intuition fails here.** A config tuned for one traffic pattern can cost up to 2× more on another ([Vidur, MLSys 2024](https://arxiv.org/abs/2405.05465)). A fleet only 30% utilized can still fail its tail-latency target ([inference-fleet-sim, 2026](https://arxiv.org/abs/2603.16054)).
- **The track names this gap directly**: "Cloud services that work, and miss their latency and cost targets."

## A3. What exists, and what is new

**The organizers' starting points:**

| Starting point | What it grades | What it does not grade |
|---|---|---|
| devops-bench | Cluster state after a mid-task break | Latency or cost |
| InfraBench | Fixes for 12 incidents | Cost efficiency |
| CloudOpsBench | Fixes, cleanup and access without disruption | An SLO with a cost optimum |
| ITBench | SRE tasks (< 50% for every model) | Provisioning cost |
| Terminal-Bench 4.1 | Command-line and software-engineering correctness | Non-functional targets |

**Prior work beyond that list, stated honestly:**
- **Simulator-based search for the cheapest config is established systems practice.** Examples: Vidur-Search; inference-fleet-sim, which minimizes fleet cost subject to a P99 TTFT target; and the llm-capacity-planner repo.
- **Grading a model's answer against a solver's optimum is also established**: ConstraintBench and OPT-Engine (2026).
- **MAServeBench** (2026) benchmarks serving *systems*, not agents.
- **What we did not find:** an eval of **agents** on **real serverless settings**, scored by **cost efficiency against an exact chance-constrained optimum**, with a **budget of load tests** (experimental design under cost). This is the novelty claim. It is scoped to this combination, and the search behind it was brief.

> **Evaluation:** novelty is moderate, not radical. The pitch is "first agent eval of capacity planning in Modal's settings," not "first simulator." A judge who knows Vidur will accept the first framing and reject the second.

**If another team builds something similar.** The topic is not what sets us apart. These are, and each one appears as evidence in the write-up:

| What we have | What a quick competing entry usually has | Evidence we show |
|---|---|---|
| An exact optimum, so the score is in dollars left on the table | Pass/fail against targets | Efficiency and overspend per task |
| A budget of 8 load tests: experimental design under cost | One shot, or unlimited tool use | `oneshot` vs. `loadtest` per model |
| A simulator checked against queueing theory, for one container and for several | An unvalidated grader, or noisy live load tests | M/D/1 and Erlang C checks; oracle equals exhaustive search |
| Non-LLM baselines up to a textbook sizing rule | No baselines | The ladder naive < random < heuristic < oracle; H6 |
| Cold starts measured on real Modal GPUs, a calibration against a real Modal deployment, and a free-form probe | Simulation only, or live deployment only | The measured `embed-small` cold starts (A9); A6 calibration verdicts; probe results |
| Tasks and hypotheses frozen and hashed before any scored run | Claims made after seeing results | The `frozen-v1` tag and sha256 |

If the results turn out unremarkable, the exact oracle still makes them reportable: "frontier agents land within X% of the cheapest passing config" is a finding in itself.

## A4. Construct: what is measured and what is not

**What it measures:**
- **Capacity-planning judgment:** choosing among interacting settings. The key interactions are:
  - batch wait vs. tail latency;
  - warm pool vs. idle budget vs. cold start;
  - GPU price vs. speed.
- **In `loadtest` mode, experimental design:** with at most 8 load tests against one visible sample of traffic, find a config that is robust on traffic the agent has not seen.

**What it does not measure:**
- writing service code;
- real network or cloud noise;
- LLM token streaming (continuous batching is out of scope, and TTFT was deliberately dropped).

**Why the agent gets no code-execution tool.** The system model is stated in the prompt. With Python available, an agent could reimplement the simulator and grid-search it, and the eval would collapse into a test of "can it write a discrete-event simulator." Real engineers do not have the exact system model; they run load tests, and that is what the `load_test` budget models. A stretch ablation (`loadtest+python`) measures how much code execution changes scores.

> **Evaluation:** a judge can still say we measure a handicap we imposed ourselves. We answer with data where we can: the `loadtest+python` ablation on 8 tasks × 2 models (stretch; it needs Docker for Inspect's sandbox). Our reading is fixed in advance:
> - **If code execution saturates the scores:** planning from a known system model is solved, and the hard part is experimenting when the model is unknown.
> - **If it does not:** the objection falls.
>
> Without Docker, this stays a stated limitation. The construct is then described as "planning from a spec with a fixed experiment budget."

> **Evaluation:** "it's only a simulation" is the main objection. Our answers:
> 1. The systems field itself uses simulators for exactly this. Vidur estimates a deployment-based search would take about 42K GPU-hours (about $218K) against about 1 CPU-hour simulated.
> 2. The simulator is validated against queueing theory (A6).
> 3. One profile's cold starts are measured on real Modal GPUs (A5; its batch latencies were measured too but not used, see A9). The queueing, autoscaling and billing dynamics were checked against one real Modal deployment (A6). That was one trace and one run, so it is a consistency check: pass/fail verdicts matched, but simulated p95 was 10–36% optimistic, and Modal adds per-call overhead that the simulator leaves out.
> 4. **What this does not answer:** the latency scale is synthetic, and the p95 targets are set from it. In a post-hoc sensitivity run, a constant +45 ms per batch made 20 of the 24 targets impossible as written (A9). The benchmark therefore measures planning against a stated service model. It does not show that a config meets these targets on real Modal. With the targets raised to match the overhead, Opus's lead over Haiku was no longer detectable, a result that is inconclusive rather than a reversal (A9).

## A5. Design

**Workload.** One batched inference endpoint, either an embedding model or a reranker profile. Each request arrives individually. Each GPU option has:
- a price per second;
- a cold-start time;
- a maximum batch size;
- a batch-latency table for batch sizes 1, 2, 4, 8, 16, 32, 64, linearly interpolated in between.

Per-item latency falls as batches grow. No GPU dominates on every task: cheap GPUs win at low load or with loose targets, and big GPUs win at high load or with tight targets.

**Where the numbers come from.**
- **Prices:** Modal's list prices as recorded in planning on 2026-12-05 (source: modal.com/pricing): T4 $0.000150/s, L4 $0.000206/s, A100-40GB $0.000608/s. They were not re-fetched at build time; `data/profiles.json` says so, and A9 discloses it.
- **`embed-small`:** measured on real Modal GPUs (T4, L4, A100-40GB) at build time: batch latency for each table size, and cold start including model load. If measured per-item latency is not non-increasing in batch size, we replace it with its running minimum and say so.
- **`rerank-large`:** synthetic, from a documented formula, and labelled as such.
- **Fallback:** if the measurement is not done by G1, `embed-small` also stays synthetic, and A9 says so.
- **Outcome (G1, 14:40):** the measurement ran (`BAAI/bge-small-en-v1.5`, `data/measured/embed_small.json`). `embed-small` uses the measured cold starts. Its batch latencies, 3–26 ms, were 3–5× faster than the synthetic table, and the synthetic latency table was kept. Both profiles' latency tables are therefore synthetic (A9).
  - **Why:** at those speeds even a T4 serves about 2,500 requests per second per container at batch 32 (13 ms per batch, measured). Traffic that needs more than one container would be over 700,000 requests per trace, far beyond what the oracle search can simulate in time. The grid's 20–100 ms `wait_ms` values would also swamp such short batches, so the batching trade-off would collapse to `wait_ms = 0`.
  - The synthetic tables therefore stand for a heavier encoder (a larger model or longer inputs). We report the measured latencies and do not use them.

**Simulator semantics.** These are documented in the prompt; the oracle is defined by them.

- **Clock and order.** Time is in milliseconds. Events are processed in (time, sequence-number) order, so the simulator is deterministic.
- **Queue and batching.** There is one global FIFO queue. A ready, free container opens a batch and immediately takes up to `max_batch_size` queued requests. If the batch is full, it executes. Otherwise new arrivals join the **oldest open batch** until the batch is full or `wait_ms` has passed since it opened. This follows Modal's documented `@modal.batched` rule: the timer starts when the first input is added to the batch, not when a request arrived. With `wait_ms = 0` it executes immediately. Execution takes `latency_ms[gpu][batch_size]`.
- **Which free container takes a batch.** When several warm containers are free, a new batch goes to the one that became idle most recently (LIFO), so the others stay idle and can scale down. This is our assumption about Modal's routing. On the one A6 calibration trace it did not hold: Modal spread a burst across all live containers. A9 lists it as a limitation.
  - **Why it matters:** in the simulator review, FIFO dispatch (longest-idle first) instead of LIFO changed cost on 360 random configs by a median of 0, a 90th percentile of +37% and a maximum of +300%, with 0 pass/fail flips.
- **Autoscaler.**
  - When it runs: on every arrival, on every batch completion, every 1000 ms, and at the moment a container's idle time reaches `scaledown_window_s`.
  - Target count: `desired = clamp(ceil(outstanding / max_batch_size) + buffer, min_containers, max_containers)`, where `outstanding` = queued + forming + executing requests, and `buffer = buffer_containers` if `outstanding > 0`, else 0.
  - **Why the buffer is conditional:** Modal's docs say `min_containers` is kept warm "even when the Function is inactive", while `buffer_containers` is kept only "while the Function is active". We model "active" as "at least one request outstanding". Without this condition, buffer containers would never shut down, and `buffer_containers=1` would cost the same as `min_containers=1` when idle.
  - Scaling up: if live containers (starting + ready) < `desired`, start the difference. Each new container is ready after `cold_start_ms`.
  - Scaling down: a ready container that has been idle for `scaledown_window_s` is shut down while live > max(`min_containers`, `desired`). With no traffic, the count therefore falls to `min_containers`.
  - **Status of this rule:** Modal does not publish how its autoscaler works internally. This rule is our documented simplification: Modal-inspired, not Modal-exact. Two known gaps:
    - Modal's docs say containers may shut down before the full window when a Function is substantially over-provisioned; ours always wait the full window.
    - Our "active" is a guess at Modal's.

    The calibration in A6 measured how far off it is on one trace, with a config with buffer > min for this reason. Modal's scale-down timing differed in both directions, and Modal kept buffer containers up through gaps between requests.
- **Start state and warm-up.** `min_containers` containers are warm at the start of a 60 s warm-up, t = −60 s. During the warm-up, traffic follows the scenario's process and the autoscaler runs as usual. Only requests arriving at t ≥ 0 are measured, and billing and idle spend count only from t = 0.
  - **Why:** without a warm-up, every config with `min_containers = 0` pays a cold start at t = 0 that real steady traffic never sees.
  - **Size of the effect:** in the pre-event prototype, that start-up artifact alone used 2–6% of the 5% p95 allowance on steady traffic, and with a 20 s cold start it pushed p95 from about 33 ms to about 4.5 s.
  - **Burst tasks keep their scale-from-zero test:** their warm-up traffic is the near-zero base rate, so the fleet still meets each burst at about `min_containers`.
  - **Unit tests** use a warm-up of 0, so hand-traced timings stay simple.
- **Timeout.** A request not placed into a batch within `timeout_ms = 30000` is dropped.
- **Billing.** Each container is billed continuously, in fractional seconds, from its start request until shutdown, including cold start. The run ends at the later of the horizon and the last completion or timeout drop. The drop only matters when a cold start exceeds the 30 s timeout, which no current profile does.
- **Idle spend** = (billed − executing − cold-start time) × price.

**Traffic.** Each trace has 300 s of measured traffic after the 60 s warm-up, generated from a seed with NumPy.

| Scenario | Arrival process |
|---|---|
| `steady` | Poisson, rate log-uniform in 4–120 rps |
| `diurnal` | Non-homogeneous Poisson (NHPP), `base + (peak−base)(1−cos 2πt/300)/2`, base log-uniform in 2–40 rps, peak = base × U[3, 5] |
| `burst` | NHPP, rate U[0, 0.2] rps outside two bursts at a peak log-uniform in 20–150 rps, lasting 30–45 s, starting in [30, 90] s and [170, 230] s |

- **Why these ranges.** Log-uniform rates spread the tasks from one container to many. The first ranges (steady 5–25 rps, diurnal base 2–6 rps, burst peak 20–40 rps) were too low: at batch 16 one L4 container serves about 380 rps on `embed-small` and about 95 rps on `rerank-large`, so one container covered all the traffic. Full-grid oracle runs gave the same oracle on all three scenarios (L4, batch 16, min 1, buffer 0, max 4, scaledown 10), and `max_containers` and scaling never mattered.
- **Fallback:** if generation's projected finish passes 16:05, the upper bounds drop to steady 80 rps, diurnal base 25 rps and burst peak 100 rps. The generator records which set it used, and A9 reports it.

**Targets.**
- p95 latency ≤ `p95_ms`. p95 is the **nearest-rank** percentile: the smallest latency L such that at least 95% of requests have latency ≤ L (`np.percentile(lat, 95, method="inverted_cdf")`). Equivalently, a trace meets the target exactly when at most 5% of its requests exceed `p95_ms`. Interpolated percentiles are not used (see A6);
- **throughput floor**: served fraction ≥ 0.995, where dropped requests count against it and count as infinite latency;
- idle spend ≤ `idle_budget_usd` per trace.

**Answer space: the published grid.** Configs with `max_containers < min_containers`, or with `max_batch_size` above the GPU's cap, are invalid.

| Setting | Allowed values |
|---|---|
| `gpu` | the task's 3 GPUs |
| `max_batch_size` | {1, 4, 16, 32} |
| `wait_ms` | {0, 20, 50, 100} |
| `min_containers` | {0, 1, 2, 4} |
| `buffer_containers` | {0, 1, 2} |
| `max_containers` | {4, 8, 16} |
| `scaledown_window_s` | {10, 60, 180} |

**Seeds.** Each task has four disjoint seed sets: `dev_seed` (the only trace `load_test` can see), 5 `oracle_seeds` (to choose the oracle), 5 `validation_seeds` (only to accept the task), and 5 `heldout_seeds` (only to grade). They are derived from the task ID with sha256, never with Python's per-process `hash()` (plan, Global Constraints).

**Pass rule.** Targets met on ≥ 4 of the 5 held-out traces.

**Oracle.** The cheapest config, by mean cost over the oracle seeds, that meets the targets on ≥ 4 of 5 **oracle** seeds. Ties are broken lexicographically. The mean uses full simulations only: if a config ends with one failing trace that fail-fast cut short, that trace is re-simulated without fail-fast before its cost enters the mean. The oracle never sees the held-out traces, so it has no information advantage over the agent. We publish the oracle's own held-out pass count, but it never decides whether a task is accepted. Acceptance checks the oracle's robustness on the separate validation seeds instead. If held-out results could reject a task, "the oracle passes held-out" would be true by construction, and the kept tasks would have held-out traces that happen to favour the oracle.

**Score.**
- `efficiency = min(1, oracle_heldout_cost / agent_heldout_cost)`
- `score = pass × efficiency`

Each answer also reports:
- which targets it violated;
- invalid answers;
- **overclaim**: the agent predicted a pass and failed;
- relative error of its predicted p95 and predicted cost.

**Modes.**
- `oneshot`: the full spec goes in, one JSON answer comes out.
- `loadtest`: as `oneshot`, plus `load_test(config)` on the dev trace, budget 8. Invalid calls do not use up the budget.

**Models evaluated.**
- frontier models through our API credits;
- open-weight models that we serve ourselves on Modal with vLLM, through an OpenAI-compatible endpoint, with tool calling enabled so `loadtest` works.

Open-weight models widen the range of skill, which helps separate scores. The final list, with each model's generation settings (temperature, maximum output tokens, reasoning effort), is written to `models.txt` before the freeze.

**Accepting a task.** A generated task is kept only if all four hold:
1. The oracle exists and passes ≥ 4 of 5 validation traces, simulated without fail-fast.
2. The *naive* config (cheapest GPU, batch 1, wait 0, min 0, buffer 0, max 16, scaledown 60) fails, or has efficiency ≤ 0.5.
3. The *over-provision* config (fastest GPU, batch 32, wait 20, min 4, buffer 2, max 16, scaledown 180) fails, or passes with efficiency ≤ 0.4. It usually fails the idle budget. At tight targets it can also miss p95, because of its 20 ms batch wait, and that still leaves separation room.
4. An estimated 1–40% of the grid passes, from a random sample of 300 configs.

Check 4 only filters tasks; it is an estimate, not part of the oracle. It runs 300 random valid configs on one oracle seed with fail-fast (A6), before the oracle, so infeasible tasks never reach the expensive search.

Checks 2 and 3 judge the baselines like any answer: on the held-out seeds, without fail-fast, against the oracle's held-out cost. They therefore run after the oracle.

**Generation must terminate.**
- The 24 tasks fill 24 slots (scenario × profile × tightness). Each slot gets at most 15 attempts.
- If a slot stays empty, it takes the next looser tightness for the same scenario and profile, and the substitution is recorded in the task file.
- A throwaway pre-event prototype found no passing config at all at the tightest setting (0.6 × reference p95, 0.5 × reference idle) in both scenarios it tried, so some slots will need this.

**Coverage and diversity are reported, not looped on.**
- Each GPU should be the oracle's choice at least once. If one never is, we report it rather than resampling.
- `--check` also reports the number of distinct oracle configs. If most oracles share one shape, a single memorized default would score well, and A9 must say so.

**Reserve tasks.** Generation also produces 8 reserve tasks (3 `burst`, 3 `diurnal`, 2 `steady`) at the tightest tightness that yields an accepted task. They are not scored unless the G2 swap rule (A8) uses them.

**Reported baselines.** These are reported, not used as filters:
- **Heuristic:**
  - the GPU with the lowest price per unit of throughput at batch 16;
  - `max_batch_size` 16, `wait_ms` 20;
  - `max_containers` = the smallest grid value ≥ peak rate ÷ (0.7 × per-container throughput at batch 16);
  - `min_containers` = the smallest grid value whose Erlang C probability of waiting, at the mean rate, is ≤ 0.2;
  - buffer 1, scaledown 60.
- **Random:** the mean over 20 random valid configs.

Together with naive and over-provision, these form a ladder that gives the scores a scale.

**Size.** 24 tasks (3 scenarios × 2 profiles × 4 target tightnesses), plus 8 reserve tasks.

**Re-runs see the same traffic.** Traces are regenerated from seeds at grading time. NumPy promises an identical random stream only on the same build and machine, so:
- `numpy` is pinned to an exact version;
- each task stores the sha256 of every oracle and held-out trace;
- the grader refuses to score if a regenerated trace does not match its hash.

## A6. Why the grader can be trusted

- **There is no LLM in the scoring path.** Scoring is deterministic code with fixed seeds.
- **Queueing theory check.** With one warm container, batch 1, wait 0 and deterministic service time s, the simulator's mean latency matches the M/D/1 Pollaczek–Khinchine result, `s + ρs / (2(1−ρ))`, within 5% (ρ = 0.8, s = 100 ms, expected 300 ms).
- **Multi-container check.** The setup:
  - exponential service, a test-only switch;
  - batch 1, wait 0;
  - c = 4 warm containers;
  - μ = 1/s, λ = 3.2/s, so ρ = 0.8.

  The simulated probability of waiting must match Erlang C (C ≈ 0.596) within ±0.02. The p95 queue wait must match `ln(C/0.05)/(cμ−λ)` ≈ 3.10 s within 10%. The M/D/1 check alone leaves multi-container dispatch untested.
- **Hand-traced unit tests** cover the batching rule, cold start, timeout drops, scale-down (including buffer containers shutting down once traffic stops), the nearest-rank p95 at the 5% boundary, and conservation: completed + dropped = arrived, and billed ≥ busy + cold.
- **The pruned oracle is checked against exhaustive search** on a reduced grid.
- **Lower bound for the oracle search.** The branch-and-bound bound must hold for every config that *can pass*:

  `LB = price · max(min_containers · horizon_s, 0.8 · 0.995 · n_min · latency(b)/b / 1000)`

  - `b = max_batch_size`.
  - `n_min` is the smallest **measured** arrival count (t ≥ 0) over the oracle seeds. Warm-up arrivals are not billed, so counting them would raise the bound above the true cost and invalidate it.
  - The factor 0.8 · 0.995 covers the 4-of-5 rule (one trace may drop everything) and the served-fraction floor.
  - Per-item latency must be non-increasing in `b`; this is a profile check.

  The earlier bound, `n · latency(b)/b`, counted dropped requests as served. A passing config can cost less than that bound, so the search could have pruned the true optimum.

  **Stop rule:** the search stops at the first config, in LB order, with `LB > best · (1 + 1e-9)`, where `best` is the lowest passing mean cost found so far. It must not be `LB ≥ best`. At the `min_containers` floor a config's LB can equal its cost exactly, so `≥` would prune a config that ties the best, and the tie-break by grid order would then differ from exhaustive search. The 1e-9 margin keeps floating-point rounding from pruning an exact tie. The tie-break test fails if the rule is changed back.
- **Fail-fast is exact.** A trace simulation stops early only once failure is certain:
  - drops exceed 0.5% of its arrivals; or
  - more than 5% of its requests already exceed `p95_ms`; or
  - idle spend already exceeds the budget.

  Only the oracle and the acceptance checks use it; grading never does. A test confirms that an aborted run always fails the full run, and a run that is not aborted is identical.

  **The second rule is exact only because p95 is nearest-rank (A5).** NumPy's default `np.percentile` interpolates between neighbouring values, and then "more than 5% over target" no longer implies "p95 over target":
  - With 110 requests, 6 of them just over a 100 ms target, the interpolated p95 is about 78 ms, a pass. Fail-fast would already have rejected the run.
  - Across trace sizes of 20–2,999 requests, with slow requests just over target, the early stop rejected a passing run at 2,682 of 2,980 sizes. The rejected runs are exactly the kind of config the oracle should find: the cheapest one that only just passes.
  - Interpolation also returns NaN when two dropped (infinite) latencies straddle the 95th percentile. For example, 21 requests with 2 dropped give NaN.
  - With nearest-rank, the same sweep has 0 mismatches, and drops give inf, not NaN.

  These numbers were reproduced in Python before the event. The 6-of-110 and 2-of-21 cases are unit tests, because random configs rarely land on the boundary.
- **Task acceptance enforces separation room**: the naive and over-provision configs each fail or are inefficient.
- **The frozen task set and grader are git-tagged with a sha256** before scored runs.
- **Calibration against real Modal.** Required; it runs after the full run is launched. It is paid from the team's $280 of Modal credits and expected to cost under $2.
  - **Setup:**
    - Use a **dedicated calibration task**, made by the generator: a slow, sleep-based profile with batch latencies of about 200–1,500 ms (500–1,500 ms as run; A8), and a burst scenario at about 3–6 rps. Its p95 target comes out at 1 s or more. The simulator computes its oracle and the other configs, like any task.
    - Network and routing overhead, which the simulator does not model, stays small next to a target of 1 s or more. The oracle sits just inside its target by construction, so with targets of tens of milliseconds that overhead could flip its verdict for reasons unrelated to queueing.
    - We do not stretch the latency of an existing task instead. Stretching service times without stretching the traffic changes utilization, so the stretched task has a different oracle.
    - Deploy CPU functions whose batch work is a timed sleep following the calibration profile.
    - The replay client runs as a Modal function next to the app, and replays one burst trace open-loop.
    - In the same session we measure the round trip of a no-op call, and subtract its median from every measured latency.
  - **Configs:** 4, each in its own app and run in parallel:
    1. the task's oracle;
    2. the over-provision baseline;
    3. one config the simulator says fails;
    4. one config with `buffer_containers` > `min_containers` (for example min 0, buffer 2). This tests the A5 buffer rule. The over-provision config cannot test it, because its min 4 already covers buffer 2.
  - **Criterion, committed in advance:** the simulator's pass/fail verdict matches on all 4 configs, and the cost order matches.
  - **What we report:** the relative error of p95 and of cost for each config. With 4 configs, rank correlation means little, so we do not report it.
  - **If verdicts disagree:** the realism claim narrows to simulator-internal results, and A9 says so.
  - **Routing question:** does Modal send a new batch to the most recently idle container, as A5 assumes? The burst replay shows it. After a burst, LIFO lets the extra containers go idle and shut down after the scaledown window; FIFO keeps giving them work, so they stay up and cost more.
  - **Scope:** this checks queueing, autoscaling and billing dynamics. GPU speed is not checked: both latency tables are synthetic, and only `embed-small`'s cold starts are measured (A5, A9).
  - **Stretch:** an end-to-end check on a real GPU running the real `embed-small` model, using one task's oracle config, with the same verdict and relative errors reported.
  - **Outcome (run 15:33–15:44; details in `results/calibration.md`).** One trace, one run, on CPU containers that sleep. This is a consistency check, not an estimate of error rates.
    - **Per target (4 configs × p95, served fraction and idle spend), 11 of 12 verdicts matched, but the one config near the p95 boundary disagreed on p95.** That is the failing config: the oracle's settings with `max_batch_size` set to 1, not the oracle itself. (The oracle matched: 1,377 ms real and 1,239 ms simulated, both passing.) The failing config's real p95 of 1,841 ms fails the 1,465.7 ms target; the simulator's 1,185 ms passes it. This verdict depends on the cold start: with the first guess of 3,000 ms, the simulated p95 was 1,640 ms, which also fails. The 2,384 ms used here comes from a cold-start filter chosen after seeing the data, on 2 samples.
    - **The criterion committed in advance held, but it is weak evidence.**
      - Overall verdicts, real / simulated: oracle pass / pass; over-provision, failing and buffer configs fail / fail. The cost order is the same in both: oracle < buffer < failing < over-provision.
      - Three of the four matches are fails on idle spend: real idle was 731–1,023 container-seconds against a budget of 451, so they do not test p95. The failing config fails overall on both sides only because of idle spend.
    - **The oracle's real p95 margin is 6%** (1,377 ms against 1,465.7 ms), against 15% in the simulator. It passes only after subtracting the 178.6 ms median no-op round trip, as committed in advance; without the subtraction its p95 is 1,555.6 ms, which fails.
    - **Relative error, (simulated − real) ÷ real:**

      | Config | p95 | Cost |
      |---|---|---|
      | Oracle | −10% | 0% |
      | Over-provision | −22% | 0% |
      | Failing | −36% | −9.3% |
      | Buffer > min | −16% | −6.8% |

      - **The simulator is optimistic on p95 for all 4 configs.** One measured cause: each batched call adds about 75–105 ms beyond the no-op round trip.
      - **The two 0% cost errors test nothing.** The oracle and over-provision configs keep a constant container count, so cost is count × duration on both sides. Only the failing and buffer configs test the billing model.
    - **Routing:** Modal did not route LIFO. After the burst it spread requests across all live containers.
    - **Scale-down:** Modal's timing was not a fixed window. The failing config's 6 containers started by the burst stopped 12–48 s after their last batch; containers left after traffic ended stayed up 97–133 s, and the oracle's last container 109 s. This run cannot say how much of the cost error each difference causes: there is no counterfactual simulation, and real billing omits boot time, which pushes the other way.
    - **Buffer:** Modal kept the buffer containers up through gaps between requests, with 3 container starts in the whole run. The simulator's "at least one request outstanding" rule stopped and restarted them, with 9 cold starts. The cost error is −6.8%, and the verdict is unchanged.
    - **Method:** the median no-op round trip, 178.6 ms, is subtracted from every latency, and the measured cold start, 2,384 ms, is in the calibration profile. Container and replay clocks are on different hosts, and the skew between them was not measured. Spend: about $0.011.
    - **Deviations from the plan (A8):** batch latencies are 500–1,500 ms, not 200–1,500 ms; the task was built in its own module (`modal_calibration/calib_task.py`), not with `generate --calibration`; and the cold-start filter was chosen after seeing the data, on 2 samples.
- **Free-form probe.** This is the evidence for A2; it runs after the full run is launched.
  - Each model gets a free-form request with no grid: write a Modal app serving this endpoint at the stated traffic, with p95 under the target, at minimum cost.
  - We extract the knobs it sets; off-grid values are allowed, and the simulator accepts them.
  - **Extraction rules, committed in advance:**
    - Knobs left unset take Modal's documented defaults: `min_containers` 0, `buffer_containers` 0, `scaledown_window` 60 s, and no batching (batch 1).
    - An unset `max_containers` is simulated at a cap of 64, so the cap does not bind.
    - Settings the simulator does not model, such as `@modal.concurrent`, are counted in a separate "unsupported" column, not scored.
    - A GPU not on the task's menu is recorded as "off-menu" and excluded.
  - We report its pass rate and its cost against that task's oracle.
  - It is labelled a probe, not a benchmark result.

## A7. Hypotheses, registered before the runs

These are predictions, not results.

| # | Prediction | Threshold |
|---|---|---|
| H1 | Frontier agents over-provision. Among passing answers, median efficiency is below the threshold. | < 0.7 |
| H2 | `burst` tasks have the lowest pass rate, because of the warm pool / idle budget / cold start trade-off. | lowest of the 3 scenarios |
| H3 | `loadtest` raises mean score over `oneshot` for every model, by more for models with a higher `oneshot` score. | higher for every model |
| H4 | Agents overclaim. Among answers with `predicted_pass = true`, the share that fail is at or above the threshold. | ≥ 20% |
| H5 | Models are separated. The paired bootstrap difference in mean score between a pair named in advance, on the same tasks, has a 95% CI that excludes 0. The pair is `claude-opus-5-5` vs. `claude-haiku-5-5`, or, if either is not served, the pair written into `models.txt` before the freeze. Choosing "best vs. worst" after the runs would inflate the difference. All other pairs are reported with a Holm correction. | CI excludes 0 |
| H6 | Open question, with no direction predicted: does the best model's `oneshot` mean score beat the heuristic baseline? | reported either way |

## A8. Running evaluation of the idea

Update this table at each gate, and keep the history.

| Claim | Evidence at planning time | Status | Gate that tests it |
|---|---|---|---|
| Better than the starting points | None of them grades cost against an optimum | Supported (from their descriptions) | Kickoff: check what InfraBench measures (10 min) |
| Novel as an agent eval | Prior work found is systems tools and OR word-problem benchmarks | Moderate; claim scoped | — |
| Agents mishandle these choices in practice | No published evidence found.<br>Free-form probe (A9; 6 tasks, one sample each): the open-weight models' Modal apps passed 0 of 6 scored answers, with no batching, `min_containers` 0 and no `max_containers`, at 3–58× the oracle's cost; several used Modal APIs that don't exist. Opus and Haiku passed 8 of 11 scored answers. | Supported for the open-weight models; mostly not for the Claude models (probe only) | — |
| Experts would agree on tasks | Optimum follows from stated semantics; real Modal list prices; one profile's cold starts measured on real GPUs (latency tables synthetic) | Supported if the semantics are fully in the prompt | G2 prompt review, plus a 15-minute review of the semantics paragraph by a Modal engineer at the event |
| Grader trustworthy | Checks: M/D/1, Erlang C, oracle equals exhaustive search, bound valid on passing configs, exact fail-fast. Two spec bugs found and fixed before any code: interpolated p95 (fail-fast was inexact and drops gave NaN) and a buffer that never shut down.<br>Independent simulator review at the event:<ul><li>Erlang C P(wait) 0.598 against 0.596, p95 wait +3.1%;</li><li>M/D/1 mean latency 302 against 300 ms;</li><li>exact fail-fast: 0 mismatches in a one-ulp boundary sweep over 360 runs;</li><li>lower bound: 0 violations in 360 configs;</li><li>buffer scale-down: 0 violations over the grid;</li><li>warm-up billing hand-traced exactly.</li></ul>Oracle tests: all 14 in `test_oracle.py` pass, 6 of them on the real simulator, including `test_pruned_equals_exhaustive`. Two were checked by breaking the code on purpose: the tie-break test fails if the stop rule is `LB >= best`, and the re-simulation test fails if aborted runs are not re-simulated.<br>Independent oracle review at the event:<ul><li>the bound is proven valid on the mean of 5 full simulations for every config that passes ≥ 4 of 5;</li><li>0 violations in 1,178 passing configs (30 of them passed exactly 4 of 5; the largest LB ÷ mean cost was 1.0);</li><li>the stop rule gives exactly the exhaustive-search answer;</li><li>results are the same across worker counts, `n_min` counts only measured arrivals, and re-simulation cannot miss an aborted seed.</li></ul> | Supported | — |
| Compute fits the clock | A throwaway pre-event prototype of the A5 simulator (not in the repo):<ul><li>17–32 ms per 7,491-request trace.</li><li>One oracle search took 13–62 s on one core.</li><li>The bound pruned about 58% of the 5,184 configs.</li><li>Tasks with no passing config cost the full grid (23–81 s); the 1-seed screen rejects them before the oracle.</li></ul>About 35 oracle searches fit in minutes on 10 cores.<br>The real code at G1: the oracle took 12–46 s per full-grid task on one core (`embed-small`, first traffic ranges: steady 45 s with 2,592 configs evaluated, burst 12 s, diurnal 27 s, infeasible tasks 12–46 s; pruning skips about half the grid, and 42–50% of the grid is evaluated on feasible tasks; a fail-fast simulation of a ~7k-request trace takes about 23 ms), and the simulator ran 220–420 simulations per second on one core of a heavily loaded machine (load average 26 on 14 cores). | Supported at the first traffic ranges. The widest traces at the new ranges have about 5× more requests. | Generation wall time at the new ranges (A5 fallback) |
| Separates models | Settings interact; difficulty is tunable; 8 reserve tasks allow a swap at G2 without regenerating.<br>G2 pilot (1 epoch, 6 tasks at tightness 0.8): Opus passed 6 of 6 (mean efficiency 0.981), Qwen3-30B 0 of 6. The swap rule fired and replaced the six tightness-1.5 tasks with tighter reserves.<br>Full run (A9): H5 holds in both modes (Opus − Haiku `oneshot` +0.485 [0.336, 0.634], `loadtest` +0.264 [0.150, 0.370]). The order Opus > Haiku > gpt-oss-20b > Qwen3-30B holds in both modes, and every other pair is separated after Holm except two `loadtest` pairs (0.062 each).<br>Post hoc (A9): with every batch 45–90 ms slower and the targets raised to match, the Opus–Haiku gap is no longer detectable (inconclusive at this power, not a reversal), and the Claude models stay ahead of the open-weight models on point estimates only. | Supported under the stated service model | — |
| Cheap and fast | `test_runtime_budget` (under 0.25 s per 7,500-request trace) passed at G1, at 18–30 ms per trace; no sandbox | Supported | — |
| Realistic | Modal's real setting names, batching rule and buffer semantics; list prices recorded 2026-12-05 (not re-fetched at build time); simplified autoscaler.<br>Calibration on real Modal (A6; one trace, one run): 11 of 12 per-target verdicts matched, but the one p95-boundary config disagreed on p95; simulated p95 was 10–36% optimistic on all 4 configs; Modal did not route LIFO | Partial: verdicts and cost order match on one trace; p95 is optimistic | More traces and runs (after the event) |
| Re-runnable on the same traffic | Exact numpy pin; per-trace sha256; the grader refuses on a mismatch.<br>Fresh clone of `impl/capacitybench` (2aa4118) over HTTPS: install from `requirements-lock.txt` on Python 3.11, 194 tests passed (about 78 s from clone to green), the `data/tasks.jsonl` sha256 and the `frozen-v1` tag match, `generate --check` matched all 360 traces, a live Haiku eval scored in both modes, and `report.py` on the logs reproduced the result CSVs byte for byte. Not run from a clone: `scripts/run_all.sh` end to end, and the Modal-served models. | Supported | — |
| Modal spend stays in budget ($280 of credits) | Expected $12–42: GPU measurement under $1, calibration under $2, open-weight model serving about $10–30, GPU spot check $1–9 <br>Actual: about $8 for the whole day ($7.86 from `modal billing report` at 16:16; the current hour may not be final): open-weight serving $5.72 (gpt-oss-20b and Qwen3-30B) plus $2.09 (gpt-oss-120b), GPU measurement about $0.04, calibration about $0.01. All CapacityBench apps were verified stopped at 16:16 (`modal app list`). | Supported | — |
| Not a handicap we imposed | Argument only | Pending | G3 `loadtest+python` ablation (stretch) |

**History:**
- Planning review, 2026-12-05:
  - added rows for evidence that agents get this wrong, for compute, and for the imposed-handicap objection;
  - fixed the oracle's lower bound (A6);
  - added a multi-container check;
  - made calibration required;
  - changed H5 to a paired test;
  - added H6.
- Second planning review, 2026-12-05:
  - **p95 is now nearest-rank.** With NumPy's interpolated p95, the early stop rejected a passing run at 2,682 of 2,980 trace sizes, and drops gave NaN. Nearest-rank gave 0 mismatches.
  - **The buffer is added only while requests are outstanding,** as in Modal's docs. Before this, buffer containers never shut down.
  - **The calibration criterion no longer hinges on the oracle's thin margin.** It uses a calibration task with targets of at least 1 s, the no-op round trip is subtracted, and a buffer > min config is added.
  - **Generation terminates.** Each slot gets at most 15 attempts, and 8 reserve tasks are generated for G2.
  - **Traces are hashed and numpy is pinned.**
  - **The H5 pair is named in advance,** and all other pairs get a Holm correction.
  - **The probe's extraction rules are fixed.**
  - **$280 of Modal credits confirmed.** The `embed-small` latency is to be measured on real GPUs, calibration runs in parallel apps, and a real-GPU spot check is a stretch goal.
  - **A throwaway prototype measured compute.** Compute is likely not the binding constraint; the schedule is.
- Third review, at the event, 2026-12-05 (13:30):
  - **60 s warm-up.** The prototype showed the t = 0 cold start distorting steady tasks.
  - **The oracle's mean cost uses full simulations only.**
  - **Calibration uses a dedicated slow task,** not a stretched one.
  - **Models come from what we can run on Modal:**
    - API models on our API credits;
    - open-weight models served on Modal with vLLM.
  - **The submission deadline is 18:00,** and the build started late. The gates move to wall-clock times: G1 14:45, G2 15:45 (slip limit 16:00), submit by 17:45.
- Docs cold read, at the event, 2026-12-05 (about 14:00):
  - **The score's costs are both held-out means** (A1), so the score cannot mix in the oracle-seed cost.
  - **Over-provision acceptance (A5 check 3) is now "fails, or passes with efficiency ≤ 0.4".** Before, an over-provision config that missed p95 at tight targets would have rejected exactly the hard tasks we want.
  - **Checks 2 and 3 run on held-out seeds after the oracle,** so they agree with the stored baselines.
  - **Scale-down happens at the instant the idle window ends,** not at the next tick. Billing is continuous.
  - **The diurnal and burst ranges, the reserve split, and the heuristic's batch size are fixed** instead of being left to the implementer.
- Independent review of the plan and first code, at the event, 2026-12-05 (about 14:40):
  - **Validation seeds.** The oracle's ≥ 4-of-5 acceptance check moved from the held-out seeds to 5 new validation seeds, so held-out traces never select tasks by the oracle's result. The oracle's held-out pass rate is now reported, not required.
  - **The G2 swap trigger** is a frontier model's mean efficiency among its *passing* answers, and pilot tasks are never swapped out.
  - **The Erlang C test runs 60,000 s,** because at 20,000 s it failed on about 10% of seeds by chance.
- G1 GPU measurement, 2026-12-05 (14:40):
  - Task 1b measured `BAAI/bge-small-en-v1.5` on Modal: 3–26 ms per batch, 3–5× faster than the synthetic `embed-small` table.
  - `embed-small` keeps its synthetic latency table and takes the measured cold starts: T4 18.2 s, L4 13.1 s, A100 15.2 s (median of 3).
  - Modal served the A100-40GB request on an A100-SXM4-80GB.
  - Modal spend so far: about $0.15.
- Traffic ranges and G1 compute, 2026-12-05 (about 15:00):
  - **Traffic rates are now log-uniform and wider** (A5): steady 4–120 rps, diurnal base 2–40 rps, burst peak 20–150 rps. At the first ranges one L4 container served all the traffic, and full-grid oracle runs gave the same oracle on all three scenarios, so `max_containers` and scaling never mattered.
  - **G1 compute:** the oracle took 12–46 s per full-grid task on one core (`embed-small`, first ranges), and the simulator ran 220–420 simulations per second on one core of a heavily loaded machine (load average 26 on 14 cores). `test_runtime_budget` passed at 18–30 ms per 7,500-request trace. The G1 compute rule was not needed.
- Schedule, at the event, 2026-12-05 (about 15:00):
  - **The G2 slip limit moves to 16:20,** because the build is about an hour behind. A full run launched after 16:00 uses 2 epochs, and one launched after 16:20 uses 1 epoch in both modes. Submission stays at 17:45.
  - **The generation fallback (A5) triggers when the projected finish passes 16:05,** not 16:15.
- Real-model path, 2026-12-05 (about 15:00):
  - `inspect eval` in `loadtest` mode ran `qwen3-30b-a3b`, served on Modal, against a tiny task: status success, 21 s, 7 `load_test` calls, a valid passing submission, score 1.0. The `openai-api` provider string works.
  - Two open-weight models are serving on Modal and need no API key: `gpt-oss-20b` and `Qwen3-30B-A3B-Instruct-2507-FP8`, each on its own H100 (vLLM 0.34.0).
  - Modal serving spend so far: about $1.5.
- Independent simulator review, 2026-12-05 (about 15:00):
  - **Approved.** Every simulator check passed (A8 table, "Grader trustworthy").
  - **One docs gap, fixed in A5:** the dispatch rule (a new batch goes to the most recently idle container) was not written down. FIFO against LIFO on 360 random configs changed cost by a median of 0, a 90th percentile of +37% and a maximum of +300%, with 0 pass/fail flips.
  - **The run end** now includes the last timeout drop. This only matters when a cold start exceeds the 30 s timeout, so it changes nothing with the current profiles.
  - The prompt states both rules.
- Oracle tests, 2026-12-05 (about 15:05):
  - All 14 tests in `test_oracle.py` pass, 6 of them on the real simulator, including `test_pruned_equals_exhaustive`. Two were checked by breaking the code on purpose: the tie-break test fails if the stop rule is `LB >= best`, and the re-simulation test fails if aborted runs are not re-simulated.
  - Oracle wall time per full-grid task on one core (`embed-small`, first ranges): steady 45 s (2,592 configs evaluated), burst 12 s, diurnal 27 s, infeasible 12–46 s. Pruning skips about half the grid.
  - An independent review of the oracle is running.
- Independent oracle review, 2026-12-05 (about 15:05):
  - **Approved.** The lower bound is proven valid on the mean of 5 full simulations for every config that passes ≥ 4 of 5: the failing trace contributes ≥ 0, and the 4 passing traces contribute ≥ 4/5 of the busy time. The `min_containers` term holds on every trace.
  - **Empirical check:** 0 violations in 1,178 passing configs, 30 of which passed exactly 4 of 5. The largest LB ÷ mean cost was 1.0.
  - **The stop rule is `LB > best · (1 + 1e-9)`** (A6). It gives exactly the exhaustive-search answer; `LB ≥ best` would prune ties at the `min_containers` floor.
  - Results are the same across worker counts, `n_min` counts only measured arrivals (t ≥ 0), and re-simulation cannot miss an aborted seed.
  - Measured: 42–50% of the grid is evaluated on feasible tasks; a fail-fast simulation of a ~7k-request trace takes about 23 ms.
- Generation, final, 2026-12-05 (finished 15:08), at the widened A5 ranges:
  - **24 accepted tasks, one per slot, with 0 substitutions, plus 8 reserves.** One reserve moved from tightness 0.6 to 0.8. The run took 607 s on 14 workers. Neither the 16:05 trigger nor the fallback ranges were used. The full suite passes (114 tests).
  - **`generate --check`:** 0 problems, and all 360 trace hashes match.
  - **Oracle held-out passes:** all 24 tasks pass at least 4 of 5 traces (mean 4.96); 23 pass 5 of 5 and 1 passes 4 of 5. Three reserves pass exactly 4 of 5.
  - **Baselines on the held-out traces:** naive and over-provision pass 0 of 24 tasks. The heuristic passes 21% (mean score 0.118), and random passes 5% (mean score 0.027).
  - **16 distinct oracle configs.** GPU: L4 16, A100-40GB 7, T4 1.
  - **Knob concentration:** of the 24 oracles, 23 use `max_containers` 4, 22 use `wait_ms` 0, 22 use `scaledown_window_s` 10, and 20 use `buffer_containers` 0 (this describes the 24 tasks of the 15:08 generation, before the G2 reserve swaps; for the frozen set, `data/tasks.jsonl` at `frozen-v1`, the counts are 23, 22, 23 and 18, as in A9). Ties on `max_containers` go to the smallest grid value, and the cap binds in only 3 tasks (scaling check below).
  - **Acceptance screen:** 141 of 199 attempts were rejected; 31 of those had only 1 or 2 passing configs out of 300.
  - **Determinism:** output was byte-identical across worker counts in a dry run at the old ranges, before the final oracle commit. That check has not been repeated on the final run (plan Verification 2).
  - **Real API smoke:** `claude-haiku-5-5` in `loadtest` mode on the tiny task scored 1.0 in 24 s.
  - The Claude API models will be in the run, alongside the open-weight models.
  - **G2 pilot launched at 15:13:** Opus in `oneshot` on the first 6 tasks plus `loadtest` on 1, and Qwen in `oneshot` on the first 6, at 1 epoch each.
- Scaling check, 2026-12-05 (about 15:10), on all 24 accepted tasks. Each oracle config was simulated on its 5 held-out traces, and the peak number of live containers at t ≥ 0 was recorded.
  - **Autoscaling is part of the optimum in 14 of 24 tasks,** where the oracle's fleet peaks at 2–4 containers. Such peaks occur in every scenario, both profiles and every tightness except 1.5. All 6 tasks at tightness 1.5 run a single container.
  - **The `max_containers` cap binds in 3 of 24:** `burst-embed-small-t0.8-a4`, `burst-embed-small-t0.6-a11` and `steady-rerank-large-t0.6-a2`. There the oracle caps the fleet on purpose and accepts queueing, because a higher cap would cost more.
  - In the other 21 tasks the cap does not bind, so 4, 8 and 16 cost the same, and the tie goes to the smallest value. The widened ranges (A5) therefore fixed scaling, while the cap is mostly a free choice.
  - **The grader's mean cost now uses `np.mean`, like the oracle's,** so the oracle's own answer scores exactly 1.0 on any Python version.
- G2 pilot, reserve swap and freeze, 2026-12-05 (about 15:14–15:22):
  - **The pilot found and fixed a bug in the Inspect task's default path before the freeze.** `inspect eval` builds the task with `capacitybench/` as its working directory, so the default `tasks_path="data/tasks.jsonl"` was not found, and every model crashed (about 15:14). The smoke tests had passed an absolute path, which is why they missed it. Relative paths now resolve from the repo root, a new test covers this, and 115 tests pass. The pilot was relaunched at about 15:17.
  - **Task 5 review: approved,** with no Critical or Important findings; its Minors are deferred to the final review.
  - **Pilot results** (1 epoch, the first 6 tasks, all at tightness 0.8):
    - Opus, `oneshot`: 6 of 6 passed, with a mean efficiency of 0.981 among passing answers; the exact oracle config on 4 of 6;
    - Opus, `loadtest`: 1 of 1 passed (`steady-embed-small-t0.8-a4`), efficiency 1.0, using 5 `load_test` calls;
    - Qwen3-30B, `oneshot`: 0 of 6 passed. All 6 answers were valid but failed on the held-out traces.
  - **The swap rule fired** (Opus's 0.981 > 0.9). Each tightness-1.5 task was replaced by the reserve with the same scenario and profile; all 8 reserves fail the heuristic. Ruling: swap all six, since the rule names no count; ties go to the tighter reserve, then the lower reserve index. Which tasks to swap was decided without pilot scores, and all 6 pilot tasks stayed in the set.
    - `steady-embed-small-t1.5-a0` → `steady-embed-small-t0.6-r6-a0`
    - `steady-rerank-large-t1.5-a0` → `steady-rerank-large-t0.6-r7-a5`
    - `diurnal-embed-small-t1.5-a0` → `diurnal-embed-small-t0.6-r4-a3`
    - `diurnal-rerank-large-t1.5-a1` → `diurnal-rerank-large-t0.6-r3-a2`
    - `burst-embed-small-t1.5-a0` → `burst-embed-small-t0.6-r0-a10`
    - `burst-rerank-large-t1.5-a0` → `burst-rerank-large-t0.6-r1-a4`
    - Unused reserves: `burst-embed-small-t0.8-r2-a19` and `diurnal-rerank-large-t0.6-r5-a12`.
  - **The set after the swap:**
    - `--check` finds 0 problems, and all 360 trace hashes match;
    - all 24 oracles pass at least 4 of 5 held-out traces; 4 pass exactly 4, three of them swapped-in reserves; the mean is 4.83;
    - the heuristic passes 8% (mean score 0.058), and random passes 3%;
    - oracle GPUs: L4 14, A100-40GB 10, T4 0. The only T4 oracle was a tightness-1.5 task;
    - 15 distinct oracle configs;
    - tightness: 0.6 in 12 tasks, 0.8 in 6, 1.0 in 6, and none at 1.5;
    - all 24 oracle answers grade 1.0 through the grade CLI, and 115 tests pass.
  - **API cost estimate from the pilot's tokens:** Opus about $0.09 per `oneshot` sample and $0.10 per `loadtest` sample, so about $15–20 for the full run at 3 epochs; Haiku under $1.
  - **Freeze:** the sha256 of `data/tasks.jsonl` is `ad88c3795b426be11faccf349192d7992cb4980ff0d9d655f11483dec503e9e5`. The `frozen-v1` tag follows a 2-sample `gpt-oss-20b` check, because gpt-oss had not yet run through Inspect and its `models.txt` flags freeze with the tag.
- Recheck on the frozen set, 2026-12-05 (about 15:25), at sha `ad88c379…e9e5`, by the same method as the 15:10 scaling check:
  - **Scaling:** the oracle's fleet peaks at 2–4 containers in 18 of 24 tasks, up from 14. All 6 tasks swapped out ran one container; of the 6 reserves swapped in, 4 scale and 2 run one container.
    - One container: `steady-embed-small-t0.8-a4`, `steady-rerank-large-t0.8-a0`, `steady-rerank-large-t1.0-a2`, `diurnal-rerank-large-t1.0-a5`, `diurnal-rerank-large-t0.6-r3-a2` and `burst-rerank-large-t0.6-r1-a4`.
    - The cap binds (peak = `max_containers` = 4) in 3 tasks: `burst-embed-small-t0.8-a4`, `steady-rerank-large-t0.6-a2` and `burst-embed-small-t0.6-a11`.
  - **Knob values across the 24 oracles** (15 distinct configs):

    | Knob | Values (number of tasks) |
    |---|---|
    | `gpu` | L4 14, A100-40GB 10 |
    | `max_batch_size` | 16 ×12, 32 ×7, 4 ×4, 1 ×1 |
    | `wait_ms` | 0 ×22, 20 ×2 |
    | `min_containers` | 1 ×15, 0 ×5, 2 ×4 |
    | `buffer_containers` | 0 ×18, 1 ×6 |
    | `max_containers` | 4 ×23, 8 ×1 |
    | `scaledown_window_s` | 10 ×23, 180 ×1 |
- G3, 2026-12-05 (15:26):
  - **The full run launched at 15:26:06 at `frozen-v1`:** 4 models × 2 modes × 24 tasks × 3 epochs. It launched before 16:00, so it keeps 3 epochs. Opus and Haiku started at once; Qwen and gpt-oss start when their endpoints answer, after a cold start of about 4 minutes.
  - **The tag `frozen-v1` is on commit 2b0b2e6,** which adds the README freeze section. The data were frozen at 4478743. The tag and `impl/capacitybench` are pushed.
  - **gpt-oss pre-freeze check:** two samples ran end to end; the submit tool and the scorer both worked. Both answers were off-grid (`max_batch_size` 8), so they score 0 as invalid. That is a model result, and its `models.txt` flags are unchanged.
  - **The Modal calibration is not cut,** because its trigger is a launch after about 16:10. This supersedes the earlier expectation that it would be cut.
    - It runs on branch `task-9-calibration`, capped at $10 and expected to cost under $2.
    - It uses CPU apps named `capacitybench-calib-*`, which it stops by name. It never runs the teardown script, which would stop the vLLM endpoints mid-run.
    - Its profile and task live in `data/calibration/`, so no frozen file changes.
    - If Modal produces no measurements by 16:35, it stops and A9 reports the gap.
    - The pass criterion in A6 has been unchanged since the first commit (ce7fc79) and is identical at `frozen-v1`.
- Full run and post-freeze models, 2026-12-05 (15:37–15:40):
  - **The full run finished at 15:37** (exit 0), 11 minutes after launch, with 72 samples per model and mode. The final tables come from `analysis/report.py` after a fix for two known bugs: the random baseline's pass rate, and H1 pooled across models instead of computed per model × mode.
  - **Ruling: two models added after the freeze.** Sonnet 5.5 and gpt-oss-120b (served on a new Modal app, `capacitybench-vllm-big`) were added; Fable 5.2 was declined.
    - They run on the frozen task set, grader and prompt, from a new `models_extra.txt` into `logs-extra/`.
    - The pre-registered report stays on `logs/` with the 4 frozen models; H5 and the Holm correction are unchanged.
    - A separate "extended" table includes the extra models, labelled "post-freeze addition".
    - gpt-oss-120b must be serving by about 16:15, or it is dropped. **It made it:** the endpoint answered at 16:05, and its run (both modes, 3 epochs, the `frozen-v1` tasks and grader) launched at 16:05 into `logs-extra/`. It is listed in `models_extra.txt` as `openai-api/cbgptoss120/gpt-oss-120b --max-tokens 8192` (commit 3b7b712).
    - **Serving:** `openai/gpt-oss-120b` at revision b5c939de, on one H100 with vLLM 0.34.0, `--max-model-len 32768` and the openai tool-call parser, on its own app `capacitybench-vllm-big` with `min_containers=0`. The serve spend was about $1.5 by 16:06, against a $15 cap. While cold, the endpoint answers with an HTTP 303 redirect, which Inspect's client follows.
    - **The gpt-oss-120b run finished at 16:14:** both modes exited 0, with 72 scored samples each. Results are in A9's extended table (commit ee5c9bc). Every CapacityBench Modal app was stopped by about 16:15.
  - **Workstream C** (loss attribution and the search-pattern statistic) is taken by the implementation session, on branch `task-10-analysis`.
  - **Ruling: context-length failures count as invalid.** Two Qwen3-30B `loadtest` samples (`steady-rerank-large-t0.8-a0` in epoch 1, `burst-embed-small-t1.0-a0` in epoch 2) failed with HTTP 400, because the conversation passed 32,768 tokens. That is the `--max-model-len` of our vLLM serving config; Qwen3 itself supports more. They score 0 as invalid, like an answer with no submission, with cause `context_length`. Until the report fix lands, `report.py` drops errored samples.
  - **Sonnet 5.5 (post-freeze addition, `logs-extra/`) finished at 15:43:** `oneshot` mean score 0.734 (57 of 72 passed, 70 valid); `loadtest` 0.828 (63 of 72 passed). On point estimates, the order is the same in both modes: Opus > Sonnet > Haiku > gpt-oss-20b > Qwen3-30B. The CIs come from the extended report after the `report.py` fixes.
- Calibration on real Modal, 2026-12-05 (run 15:33–15:44):
  - **Outcome in A6.** One trace, one run. 11 of 12 per-target verdicts matched, but the one config that tests the p95 boundary disagreed on p95. The criterion committed in advance held (4 of 4 overall verdicts, same cost order), but three of the four matches are fails on idle spend.
  - **The gate rule did not fire on the committed criterion.** Because the p95-boundary config disagreed on p95, A9 narrows the p95 claim anyway: simulated p95 is not presented as a prediction of real Modal p95.
  - **Ruling (recorded after the run): calibration batch latencies are 500–1,500 ms,** not the planned 200–1,500 ms, so that the p95 target comes out at 1 s or more, as A6 requires. The change is not in a commit message; A9 discloses it.
  - **Two more deviations from the plan, disclosed in A9:** the calibration task was built in its own module (`modal_calibration/calib_task.py`), not with `generate --calibration`; and the cold-start filter behind the 2,384 ms figure was chosen after seeing the data, on 2 samples. With the first guess of 3,000 ms, the failing config's simulated p95 also fails, so the one p95 disagreement depends on that choice.
- v2 study: the `frozen-v2` scored set (spec 10, `docs/tasks/10-frozen-v2.md`), 2026-12-31 to 2027-01-01. The numbers and their sources are in `docs/v2/preregistration.md` section 9 and its Deviations rows.
  - **Profiles, by a rule fixed before the data.** The settings rule and its code were merged at S10 (`d2ab395`) before spec 12's bge-m3 sweep started. On the tables it chose P = `rerank-std`, `rerank-deep`, `rerank-qwen3-std` (T4 excluded) and `embed-bge-m3-k8`, with no fallback.
  - **Development reading `dev10`** (seed 1010, 4 replicates): 162 of 192 slots accepted, no empty cell, no error attempt. Γ = 0.5435 ≤ 0.60, so F4 did not apply. R5 failed two lines, the off-template shares of `wait_ms` and `max_containers`; nothing was re-tuned.
  - **Freeze** (`174d319`): R = 3 by the registered replicate rule (3.0 > 2). **Seed:** drand round 6778586, named only in the freeze commit and published 4512 s after it; the activity-log audit passes.
  - **Draw, once** (`ca9e660`): 129 tasks in 48 non-empty cells (37 of 3, 7 of 2, 4 of 1), 2 substitutions, sha256 `24717be8…1ac7`. Every hard check passed, including oracle verification at 129 of 129.
  - **Gates on the scored set:** Γ = 0.5169 ≤ 0.60, so F4 does not apply, and R5 fails the same two lines as on `dev10`. 27 of 129 oracles pass fewer than 4 of 5 held-out traces (reported only, rule 14). F3 and the search baselines: F3's selection-aware 95% interval for Γ is [0.447, 0.587]. The V3 comparator is `template_probe` (0.517 against `plan_probe` 0.506). The T4 is in no near-optimal config on any task, so it is dominated on this set (disclosed).
  - **Deviation:** after the freeze, one commit (`232e52a`) repointed 8 test files at the superseded Amendment A set. Only paths and fixtures changed, with no assertion or expected value, but the spec allowed only `tests/test_search.py`. It is disclosed in the preregistration's row (e). Before the tag, one more test (`tests/test_v2_scoring.py`) was made to pin R = 3: it numbered the 129 committed tasks from slot 400 without pinning R, so AC-22's R = 2 run failed on it; row (j).

**Decision rules at the gates.** The clock is wall time on 2026-12-05. Submission is due at 18:00, and we submit by 17:45.

| Gate | Condition | Action |
|---|---|---|
| G1 (14:45) | Simulator not validated | Shrink the grid: freeze `buffer_containers = 0` and `scaledown_window_s = 60` |
| G1 (14:45) | Estimated time for acceptance plus 24 oracles, using the measured simulations per second and available workers, runs past 15:45 | Apply the same shrink first; then fan the oracle out on Modal (`.map`) |
| G1 (14:45) | `embed-small` GPU measurement not finished | Keep the synthetic `embed-small` profile; A9 says so |
| Generation (Task 5) | The projected finish of generation at the A5 ranges passes 16:05 | Lower the upper bounds to steady 80 rps, diurnal base 25 rps and burst peak 100 rps; the generator records which set it used |
| G2 (15:45) | A frontier model's pilot mean efficiency among its passing `oneshot` answers > 0.9 | Swap reserve tasks in for the loosest-tightness tasks of the same scenario. Choose them by baseline difficulty (the heuristic baseline fails), never by pilot-model scores. Never swap out a pilot task. Do not regenerate. |
| G2 (15:45) | Every model scores 0 | Check the prompt and the oracle's margins |
| G2 (15:45) | Fewer than 24 tasks accepted | Freeze what exists if there are at least 12, and report the smaller N |
| G2 (15:45) | Pipeline not ready to freeze | The freeze may slip to 16:20 at the latest. A full run launched after 16:00 uses 2 epochs; one launched after 16:20 uses 1 epoch in both modes. Cut epochs rather than move the write-up or the 17:45 submission. |
| G2 (15:45) | No open-weight model is serving on Modal | Run the API models only; A9 says so |
| Any gate | Modal spend over $120, or an app left deployed | Stop all non-required Modal work, and run the teardown script |
| G3 (full run launched, 15:50–16:20) | The full run launches after about 16:10 | Cut the Modal calibration (Task 9); A9 states it as a limitation. Did not fire: the full run launched at 15:26, so the calibration runs. |
| G3 (full run launched, 15:50–16:20) | Calibration verdicts disagree with the simulator | Narrow the realism claim in A9 to simulator-internal results. Did not fire on the committed criterion (4 of 4 overall verdicts matched). The p95-boundary config disagreed on p95, so A9 narrows the p95 claim anyway. |
| G3 | Docker is unavailable | Skip the `loadtest+python` ablation; keep it as a stated limitation |

## A9. Results, limitations, and how this maps to the judging criteria

**Results.** These come from `analysis/report.py` on `logs/` at `frozen-v1`: the 4 frozen models × 2 modes × 24 tasks × 3 epochs, so 72 samples per model and mode. The outputs are in commit 5e8b8d4: `results/summary.csv`, `results/paired_diffs.csv`, `results/fig_score_by_model.png` and `results/fig_score_by_scenario.png`. Every CI is a bootstrap 95% interval over the 24 tasks, with epochs averaged within each task first.

- **Per model × mode:**

  | Model | Mode | Pass rate [95% CI] | Mean score [95% CI] | Median overspend, passing | Overclaim (H4) | Invalid | p95 violated | Idle violated |
  |---|---|---|---|---|---|---|---|---|
  | Opus 5.5 | `oneshot` | 0.94 [0.86, 1.00] | 0.909 [0.823, 0.976] | 0% | 6% | 0% | 13% | 0% |
  | Opus 5.5 | `loadtest` | 0.93 [0.82, 1.00] | 0.891 [0.784, 0.972] | 0% | 7% | 0% | 8% | 0% |
  | Haiku 5.5 | `oneshot` | 0.50 [0.36, 0.64] | 0.424 [0.299, 0.548] | 22% | 35% | 8% | 9% | 39% |
  | Haiku 5.5 | `loadtest` | 0.71 [0.58, 0.82] | 0.627 [0.506, 0.732] | 0.2% | 15% | 0% | 13% | 21% |
  | gpt-oss-20b | `oneshot` | 0.15 [0.08, 0.24] | 0.120 [0.064, 0.183] | 36% | 85% | 31% | 56% | 40% |
  | gpt-oss-20b | `loadtest` | 0.54 [0.42, 0.67] | 0.474 [0.366, 0.579] | 0.1% | 30% | 7% | 19% | 30% |
  | Qwen3-30B-A3B | `oneshot` | 0.06 [0.00, 0.15] | 0.023 [0.000, 0.059] | 208% | 94% | 0% | 92% | 42% |
  | Qwen3-30B-A3B | `loadtest` | 0.38 [0.25, 0.50] | 0.318 [0.213, 0.436] | 1.9% | 58% | 10% | 17% | 49% |

  - **Overspend** is mean held-out cost ÷ the oracle's mean held-out cost − 1, over valid passing answers. Qwen `oneshot` has only 4 passing answers.
  - **"Violated"** is the share of valid answers with at least one held-out trace over that target; failing needs 2 or more of the 5. No valid model answer violated the served-fraction target.
  - **Invalid answers** are mostly off-grid values, such as `max_batch_size` 8 or 2, plus answers with no submission: gpt-oss-20b 1 in `oneshot` and 4 in `loadtest`, Qwen3-30B 3 in `loadtest` (`results/invalid_causes.csv`). Qwen `loadtest` also counts its 2 context-length errors as invalid, scoring 0 (R25).
- **Baseline ladder,** on the same held-out traces:

  | Baseline | Pass rate | Mean score |
  |---|---|---|
  | naive | 0.00 | 0.000 |
  | over-provision | 0.00 | 0.000 |
  | random | 0.03 | 0.020 |
  | heuristic | 0.08 (2 of 24) | 0.058 |

  naive and over-provision score 0 by construction (acceptance; see the disclosures). The order naive < random < heuristic < oracle holds. On point estimates, every model × mode beats the heuristic except Qwen `oneshot` (0.023).
- **Hypotheses** (A7 thresholds; the pre-registered tests use the 4 frozen models only):
  - **H1: not supported.** Median efficiency among passing answers was above 0.7 in 7 of the 8 model × mode cells: Opus 1.000 and 1.000, Haiku 0.931 and 0.982, gpt-oss-20b 0.737 and 0.999, Qwen3-30B 0.951 in `loadtest` (`oneshot`, then `loadtest`). The one exception, Qwen3-30B `oneshot` at 0.513, rests on only 4 passing answers. Agents that pass mostly pass at close to the oracle's cost; the disclosures explain that many of them sit at the `min_containers` floor.
  - **H2: not supported.** Each scenario has 8 tasks. Burst had the strictly lowest pass rate in 1 of the 8 cells, gpt-oss-20b `oneshot` (0.125, against 0.167 for diurnal and 0.167 for steady), and tied for lowest in 1, Opus `oneshot` (0.917, the same as steady). For Haiku, burst had the highest pass rate in both modes, and for Qwen3-30B in `oneshot`. Pass rates by scenario (burst / diurnal / steady) are in `results/report_output.txt` (commit 7fc62dc).
  - **H3: not supported.** `loadtest` minus `oneshot` mean score: Opus −0.018 [−0.152, 0.106], Haiku +0.203 [0.076, 0.325], gpt-oss-20b +0.354 [0.259, 0.455], Qwen3-30B +0.295 [0.194, 0.412]. Load tests raised the score of 3 of the 4 models, but not Opus, which was already at 0.909 in `oneshot`. The second clause is reversed: weaker models gained more (Spearman between `oneshot` score and gain −0.80; n = 4, descriptive).
  - **H4: supported for 5 of the 8 model × mode cells.** Among answers predicted to pass, the share that failed was at or above 20% for Haiku `oneshot` (35%), gpt-oss-20b (85% and 30%) and Qwen3-30B (94% and 58%). It was below 20% for Opus (6% and 7%) and Haiku `loadtest` (15%). Load tests cut overclaiming for every model except Opus.
  - **H5: supported in both modes.** Opus − Haiku: `oneshot` +0.485 [0.336, 0.634], `loadtest` +0.264 [0.150, 0.370]. For the other 5 pairs in each mode, every Holm-adjusted p is ≤ 0.003 except two `loadtest` pairs, Haiku vs gpt-oss-20b and gpt-oss-20b vs Qwen3-30B (0.062 each). The smallest p the bootstrap can give is 1/2001, about 0.0005.
  - **H6: Opus `oneshot` beats the heuristic:** +0.851 [0.735, 0.949] on all 24 tasks, and +0.808 [0.653, 0.939] on the 18 tasks that were not swapped in. **This is a low bar on this task set.** The heuristic passes 2 of 24 tasks (mean score 0.058), and the 6 swapped-in reserves were chosen because it fails them (disclosures).
- **Where agents lose money, and how they search** (Workstream C; descriptive, not pre-registered; Sonnet 5.5 is included and labelled post-freeze):
  - **Loss attribution** (`results/attribution.md`): every answer scoring below 1 was re-graded with one knob at a time set to the oracle's value.
    - For 35–78% of these answers, depending on model and mode, no single knob raised the score, so most losses come from several settings together.
    - Where one knob did help, it was usually `max_batch_size` for the Claude models (44% of Haiku `oneshot` answers) and `wait_ms` for Qwen3-30B `oneshot` (39%).
  - **Search pattern** (`results/search_pattern.md`):
    - The share of consecutive load tests that changed exactly one knob was 28% for Opus, 37% for Haiku, 46% for gpt-oss-20b, 52% for Qwen3-30B and 27% for Sonnet; 40% pooled over 1,841 pairs.
    - gpt-oss-20b and Qwen3-30B submitted a config they had never load-tested in 15% and 12% of samples; the Claude models did so in at most 1%.
- **Latency-overhead sensitivity** (post hoc, not pre-registered; `results/sensitivity/` and `analysis/sensitivity.py`).
  - **Method:** every logged answer was re-graded on copies of the tasks with Δ ms added to every batch latency, after re-solving each task's oracle. gpt-oss-120b is not included.
  - **Control:** at Δ = 0, the re-run reproduced all 24 oracles and all 720 scores exactly (576 pre-registered, 144 Sonnet).
  - **Targets as written:** at Δ = 45 ms, 20 of 24 tasks have no passing grid config; at 90 ms, 22 of 24 (Limitations). Comparisons on the 2–4 remaining tasks cannot be interpreted.
  - **Targets shifted by Δ:** each task's p95 target is raised by the same Δ, and nothing else changes. Then 9 of 24 tasks are infeasible at 45 ms and 16 of 24 at 90 ms. Of the feasible tasks, 13 of 15 oracles change at 45 ms, and 8 of 8 at 90 ms.
    - **Opus's lead over Haiku is no longer detectable.** No CI for Opus − Haiku excludes 0, and the 45 ms `oneshot` estimate is still positive. This is inconclusive at this power, not a reversal:

      | Mode | 45 ms | 90 ms |
      |---|---|---|
      | `oneshot` | +0.150 [−0.069, +0.394] | −0.143 [−0.351, +0.018] |
      | `loadtest` | −0.009 [−0.174, +0.156] | −0.143 [−0.384, +0.073] |

    - **The change of task subset alone does not explain it.** On the same feasible tasks, the logged 0 ms scores still give Opus a clear lead: +0.474 [+0.303, +0.659] in `oneshot` and +0.307 [+0.198, +0.422] in `loadtest` on the 15 tasks feasible at 45 ms, and +0.414 [+0.215, +0.628] and +0.166 [+0.076, +0.255] on the 8 tasks feasible at 90 ms. These control figures were computed by hand from the logs with `report.py`'s functions; `analysis/sensitivity.py` does not reproduce them.
    - **Other explanations remain open:**
      - the agents' answers were chosen for the original latencies, so every answer is graded against a service model it was not planned for;
      - the feasible tasks are not a random sample: 7 of the 12 `embed-small` tasks and 6 of the 12 tightness-0.6 tasks drop out at 45 ms, and 10 of 12 of each at 90 ms;
      - the analysis is post hoc, with no correction for multiple comparisons.
    - **Order:** Opus > Haiku > gpt-oss-20b > Qwen3-30B holds only in `oneshot` at 45 ms; in the other three cells Haiku is first. On point estimates, both Claude models stay ahead of both open-weight models at every Δ in both modes, and gpt-oss-20b stays ahead of Qwen3-30B. These orders are point estimates only: the CIs overlap heavily, and each open-weight model passes only 1–9 answers per cell (1–4 in `oneshot`).
    - **Answers that passed at 0 ms and still pass:** Opus 17–35%, Haiku 40–58%, gpt-oss-20b 20–40%, Qwen3-30B 25–62% (few answers), and Sonnet 28–36% (post-freeze).
    - **One untested reading:** Opus's answers sit closest to the simulator's cheapest passing config (H1: median efficiency 1.000), so they keep the least slack when every batch gets slower.
  - **What it means:** the pre-registered results hold for the stated service model, the one the agents were given. Whether Opus's lead over Haiku holds when that model changes is not shown: in this post-hoc run it was no longer detectable, which is inconclusive rather than a reversal. The gap between the Claude and open-weight models held on point estimates in every variant, with overlapping CIs.
- **Extended table (post-freeze addition),** from `logs-extra/` on the same `frozen-v1` tasks, grader and prompt, committed as `results/extended/` (commit ee5c9bc). These are not part of the pre-registered tests, and their pairwise p-values form a separate family from the pre-registered ones.

  | Model | Mode | Pass rate | Mean score [95% CI] | H1 median efficiency, passing | H4 overclaim |
  |---|---|---|---|---|---|
  | Sonnet 5.5 | `oneshot` | 0.79 | 0.734 [0.616, 0.833] | 0.987 | 21% |
  | Sonnet 5.5 | `loadtest` | 0.88 | 0.828 [0.717, 0.928] | 1.000 | 13% |
  | gpt-oss-120b | `oneshot` | 0.07 | 0.047 [0.009, 0.093] | 0.671 | 93% |
  | gpt-oss-120b | `loadtest` | 0.43 | 0.358 [0.228, 0.493] | 0.926 | 54% |

  - Sonnet's `loadtest` gain is +0.094 [−0.001, 0.198]; the CI touches 0.
  - **gpt-oss-120b's `loadtest` gain is +0.311 [0.189, 0.440].**
    - In `oneshot`, 24 of its 72 answers were invalid. Most were off-grid values (`max_batch_size` 8 or 2, `max_containers` 1 or 2); there were also 2 answers with a misspelled `scaleddown_window_s` field, and some with no submission.
    - In `loadtest`, 8 of 72 were invalid, including 4 with no submission and 2 with no JSON.
  - **Bigger is not better within the gpt-oss family here.** gpt-oss-20b scored above gpt-oss-120b in both modes:
    - `oneshot`: +0.073 [0.021, 0.133], raw p 0.005, Holm 0.010 within the extended family;
    - `loadtest`: +0.116 [0.029, 0.208], raw p 0.013, Holm 0.065.

    This is an observation on 24 tasks with our serving setup (vLLM 0.34.0, the openai tool-call parser, 8,192 max tokens), not a claim about the model in general. gpt-oss-120b vs Qwen3-30B is not significant (raw p 0.32 in `oneshot` and 0.63 in `loadtest`). Opus, Sonnet and Haiku are each above gpt-oss-120b (raw p < 0.001).
  - **Paired differences** (raw p, then Holm within the extended family):
    - Opus − Sonnet: +0.175 [0.080, 0.289] in `oneshot` (p < 0.001, Holm 0.007) and +0.063 [0.005, 0.133] in `loadtest` (p = 0.027, **Holm 0.108, so not significant after correction**).
    - Sonnet − Haiku: +0.310 [0.148, 0.466] in `oneshot` (p < 0.001, Holm 0.007) and +0.201 [0.074, 0.322] in `loadtest` (p = 0.001, Holm 0.007).
  - **Order:** on point estimates, Opus > Sonnet > Haiku > gpt-oss-20b > gpt-oss-120b > Qwen3-30B in both modes. Not every adjacent gap is significant. gpt-oss-120b vs Qwen3-30B is not, and Opus vs Sonnet in `loadtest` is not after Holm (0.108). In `loadtest`, the Haiku–gpt-oss-20b and gpt-oss-20b–Qwen3-30B gaps are significant on raw p but not after the Holm correction in the pre-registered family (0.062 each).
- **Calibration** (A6 outcome; one trace, one run; a consistency check, not an estimate of error rates): 11 of 12 per-target verdicts matched, but the one config that tests the p95 boundary disagreed on p95. The criterion committed in advance held (4 of 4 overall verdicts, same cost order), but three of those matches are fails on idle spend. Simulated p95 was 10–36% lower than real on every config. The cost error was −9.3% and −6.8% on the two configs that test billing.
- **The free-form probe results** (`results/probe.md`, `results/probe.csv`). This is a probe, not a benchmark result: the 6 pilot tasks × the 4 frozen models, one sample each, scored on the held-out traces with off-grid values allowed.

  | Model | Scored (`ok`) | Passed | Median cost ÷ oracle cost (scored) |
  |---|---|---|---|
  | Opus | 6 of 6 | 4 | 1.00 |
  | Haiku | 5 of 6 | 4 | 0.89 |
  | gpt-oss-20b | 2 of 6 | 0 | 12.2 |
  | Qwen3-30B | 4 of 6 | 0 | 21.2 |

  - **Excluded answers (7 of 24):**
    - 3 `unparsed`: `gpu=True`, settings read from a Python dictionary (Haiku), and `gpu=gpu.L4`;
    - 2 `off-menu`: no valid GPU on the chosen decorator, e.g. `gpus=1, gpu_kind="L4"`, which Modal doesn't accept;
    - 2 `no config`: no Modal app.

    The extraction rules were fixed before any real answer was seen (the A6 rules plus the rulings on branch `task-9-probe-score`), and were not changed after scoring.
  - **The open-weight models misconfigure.** Every scored answer used no batching, `min_containers` 0 and no `max_containers`, and failed the p95 target, the idle budget or both, at 3–58× the oracle's cost. Several unscored answers used Modal APIs that don't exist.
  - **The Claude models mostly pass.**
    - Opus and Haiku both failed `diurnal-rerank-large-t0.8-a0` on the idle budget; Haiku also missed p95.
    - Opus failed `burst-embed-small-t0.8-a4` on p95, but that app used `@modal.concurrent` with no batching, which the simulator models as one request at a time. That failure may be an artifact.
    - `@modal.concurrent` appeared in 5 answers. It is not modelled, and those answers were scored on their other settings.
  - **Cost ratios below 1.0 are not errors.** Some passing Claude answers cost less than the oracle (0.61–0.89), using values off the grid, such as `wait_ms` of 3–15 or `max_containers` of 1–2. The oracle is the cheapest config on the grid only, so the probe's cost ratios are not efficiency scores.
  - **Cross-check with an independent extractor (run after scoring).** A teammate wrote a second extractor independently, from the team brief: `probe/freeform.py` on branch `task-9-probe-score` on GitHub, commit 07aeeef. We ran it on the same 24 answers.
    - **Agreement:** both extractors scored 15 answers. They agree on pass or fail on all 15, and on every knob in 12.
    - **Knob differences:** the other 3 are Qwen3-30B answers. Qwen wrote `max_batch_size` as an argument of `@app.function`, which does not batch in Modal; ours reads it as batch 1, the A6 default, and theirs takes the written value. Qwen also used the old Modal name `container_idle_timeout`; ours maps it to `scaledown_window`, and theirs ignores it. The cost ratios change, but no verdict does.
    - **Labels:** the two label 7 answers differently. In 3, both exclude the answer under different labels. In the other 4, one scores the answer and the other excludes it, and every one of those 4 fails where it is scored. One of the 4 is Haiku's dictionary-lookup app, which theirs scores as a fail at 4.4× the oracle's cost.
    - **Under either extractor,** no open-weight answer passes. Opus passes 4 of 6, and Haiku passes 4 of 5 (ours) or 4 of 6 (theirs).
  - **A second sample of the Claude answers.** Another teammate wrote the request code independently (`probe/ask.py` on branch `will-branch`, commit 48f20ca) and asked Opus and Haiku once more on the same 6 tasks. We scored those 12 answers with our extractor, after the main probe was scored.
    - **Opus passed 6 of 6,** against 4 of 6 in our sample. Both differences are fail → pass. On `burst-embed-small-t0.8-a4`, this answer batched (`max_batch_size` 32), where ours used `@modal.concurrent` with no batching. That supports reading our Opus failure there as an artifact of the unmodelled setting.
    - **Haiku passed 2 of the 4 answers that were scored,** against 4 of 5 in ours. One answer hit the 16,000-token limit before writing an app (`no config`). One set `scaledown_window` to 3,600 s, outside the 2–1,200 s range our extraction rules accept (`invalid`). Two tasks went pass → fail.
    - **Single answers vary a lot.** With one sample per task, a model's probe pass count moved by 2 of 6 between samples. Across both samples, Opus passed 10 of 12 and Haiku 6 of 9 scored answers. The two samples also use different prompt code, so this mixes prompt wording with sampling variation. The open-weight models were not asked again.
- **Disclosures:**
  - the IDs of the 6 pilot tasks, which were seen before the freeze and are never swapped out: `steady-embed-small-t0.8-a4`, `steady-rerank-large-t0.8-a0`, `diurnal-embed-small-t0.8-a0`, `diurnal-rerank-large-t0.8-a0`, `burst-embed-small-t0.8-a4` and `burst-rerank-large-t0.8-a1`. They are also the free-form probe's 6 tasks. `gpt-oss-20b`'s 2 pre-freeze check samples also ran on two of them, `steady-embed-small-t0.8-a4` and `steady-rerank-large-t0.8-a0`;
  - the oracle's held-out pass rate across tasks: all 24 pass at least 4 of 5 (mean 4.83). Exactly 4 of 5 on `burst-rerank-large-t1.0-a0`, `steady-embed-small-t0.6-r6-a0`, `diurnal-rerank-large-t0.6-r3-a2` and `burst-embed-small-t0.6-r0-a10`;
  - the GPU measurement (A5 outcome): `BAAI/bge-small-en-v1.5` ran at 3–26 ms per batch, 3–5× faster than the synthetic `embed-small` table, and the synthetic table was kept, for the reasons in A5. Only the measured cold starts are used (T4 18.2 s, L4 13.1 s, A100 15.2 s; median of 3; `data/measured/embed_small.json`). Modal served the A100-40GB request on an A100-SXM4-80GB, so that cold start comes from the larger card;
  - that acceptance checks 2 and 3 used the naive and over-provision configs' held-out results, so those two baselines' held-out scores are filtered by construction;
  - which traffic-range set the generator used (A5), and that the ranges were widened before the freeze because at the first ranges every scenario had the same oracle;
  - the number of epochs the full run used (A8 epoch rule);
  - the calibration's scope and three deviations (A6): one trace and one run on CPU sleep containers, so a consistency check rather than an estimate of error rates; container and replay clocks on different hosts, with the skew not measured. The deviations: batch latencies of 500–1,500 ms instead of the planned 200–1,500 ms (not recorded in a commit message); the task built in its own module, not with `generate --calibration`; and a cold-start filter chosen after seeing the data, on 2 samples, on which the one p95 disagreement depends;
  - the 2 Qwen3-30B `loadtest` samples that hit the 32,768-token context limit of our vLLM serving config, not of the model, and score 0 as invalid (A8);
  - the models added after the freeze (A8): Sonnet 5.5 and gpt-oss-120b were added after the frozen models' results were seen. No task, grader or prompt changed. They appear only in a separate extended table labelled "post-freeze addition"; the pre-registered tests use the 4 frozen models only. The gpt-oss-120b logs carry code revision 3b7b712, not `frozen-v1` (2b0b2e6), so the report prints a revision warning for them. `git diff --stat 2b0b2e6 3b7b712` over the frozen files is empty, so the task set, grader and prompt are identical;
  - slot substitutions (0) and the G2 reserve swap (A8): all six tightness-1.5 tasks were replaced by tightness-0.6 reserves. The scored set therefore has no tightness-1.5 tasks (0.6 ×12, 0.8 ×6, 1.0 ×6), and A5's four tightness levels describe generation, not the scored set. The swap rule was registered in advance, but what triggered it, Opus's pilot efficiency of 0.981 among passing answers, bears on H1, so the scored set depends on pilot evidence about H1;
  - GPU coverage and the number of distinct oracle configs. After the swap: L4 14, A100-40GB 10, T4 0, with 15 distinct configs. No scored oracle uses the T4, the cheapest GPU per second;
  - knob concentration in the frozen set's oracles (A8 table): 23 of 24 use `max_containers` 4, 23 use `scaledown_window_s` 10, 22 use `wait_ms` 0, and 18 use `buffer_containers` 0. A fixed guess at those values is therefore often right. Most of the variation between oracles is in the GPU, batch size and `min_containers`, plus `buffer_containers` in 6 tasks;
  - how much the oracle scales: on the frozen set, the oracle's fleet peaks at 2–4 containers in 18 of 24 tasks, and the `max_containers` cap binds in 3. In the rest, any cap at or above the peak costs the same, and ties go to the smallest grid value;
  - **H6 is biased toward the models by construction.** The 6 swapped-in reserves were chosen because the heuristic fails them, so the heuristic scores 0 on all six. H6 is reported on all 24 tasks and on the 18 tasks that were not swapped (heuristic mean score 0.078 there); Opus `oneshot` beats the heuristic on both;
  - **The cost landscape is flat near the optimum, and Opus is near the ceiling.**
    - Of Opus `oneshot`'s 68 passing answers, 42 have efficiency exactly 1.0, and 22 of those use a config different from the oracle's.
    - In every model × mode, 1–6 passing answers cost less than the oracle on the held-out traces; their score is capped at 1.0. This is consistent with the oracle, which is the cheapest on the oracle seeds (next item).
    - H1's median efficiency of 1.000 therefore mostly reflects costs at the `min_containers` floor.
    - Opus's pass rate of 0.94 leaves little room for a `loadtest` gain for the top model (H3: −0.018).
  - **Oracle tie-break:** cost ties are broken by grid order using the oracle-seed cost; held-out cost plays no part. On `steady-embed-small-t1.0-a1`, the oracle (min 1, buffer 1; held-out cost $0.1360) tied on the oracle seeds with min 2, buffer 0, which costs $0.1236 on held-out. "The cheapest config on the grid that passes" in the prompt means cheapest on the oracle seeds;
  - **The `oneshot` instructions contradict each other.** The prompt says "There are no tools" (`prompts.py`), while the submit tool and Inspect's `react` default system prompt say tools exist. `gpt-oss-20b` answered in plain text first in 55 of 72 `oneshot` samples; `react` then prompted it to submit, which gave it a second turn. 1 sample never submitted;
  - **H5 is reported in both modes,** because its registration (A7) names no mode: `oneshot` +0.485 [0.336, 0.634], `loadtest` +0.264 [0.150, 0.370]. Both 95% CIs exclude 0, so the conclusion does not depend on which mode is taken as primary;
  - **Generation settings:** `models.txt` sets no temperature or reasoning effort, so provider defaults applied. Opus used about 115k reasoning tokens in `loadtest`;
  - **GPU prices** were taken from the planning docs (which cite modal.com/pricing on 2026-12-05) and were not re-fetched at build time (`data/profiles.json`);
  - **The raw eval logs ship with the repo** (commit bc965d8, scanned for secrets before committing): `logs/` (the pre-registered run), `logs-extra/` (post-freeze models) and `logs-pilot/` (the G2 pilot);
  - **Inspect's console means** for overclaim and efficiency are not used: they count a missing value as 0 and include failing and invalid answers. Every reported number comes from `analysis/report.py`;
  - **Determinism:** byte-identical generation across worker counts was checked at the old traffic ranges, not on the final generation run. Re-running `report.py` on the same logs reproduced `summary.csv`, `paired_diffs.csv` and `invalid_causes.csv` byte for byte (commit 7fc62dc);
  - **Modal spend:** about $8 of the $280 credit ($7.86 at 16:16, from `modal billing report`; the current hour may not be final). Open-weight serving cost $5.72 (gpt-oss-20b and Qwen3-30B) plus $2.09 (gpt-oss-120b); the GPU measurement cost about $0.04 and the calibration about $0.01. That is under the $120 stop rule and under every per-activity cap. The apps were stopped by app ID instead of with `scripts/modal_teardown.sh`, which has the same effect, and verified stopped with `modal app list` at 16:16.
  - **`pyproject.toml` changed after `frozen-v1`, for the v2 study:** it gained an optional extra, `search = ["optuna==5.1.0"]`, which only the v2 search baselines use (`capacitybench/search.py`, which imports optuna lazily). No v1 dependency changed, so v1 scoring and its reproduction are unaffected. `requirements-lock.txt` gained optuna and the six packages it pulls in (alembic, colorlog, mako, markupsafe, sqlalchemy, tqdm); every other line is the v1 scored-run environment, and its header says so. AGENTS.md rule 10 requires the team's agreement for this change; it was approved on 2026-12-23, before the `frozen-v2` tag.
  - **`capacitybench/{schema,traffic,sim,grade}.py` changed after `frozen-v1`, for the v2 study** (PR #6; the full change will be `git diff frozen-v1 frozen-v2 -- capacitybench/{schema,traffic,sim,grade}.py`). `traffic.py` gained optional sub-second steady modes (`TrafficSpec.subsecond`). `sim.py` gained an optional per-container gap and handler factor (`gap_model`, `handler_model`, drawn from tables keyed by the trace seed), the re-arm extra `rearm_ms`, and a report-only `routing="random"` diagnostic; grading always uses `"mru"`. `schema.py` gained `SubsecondSpec`, `GapModel`, `HandlerModel` and the optional `TaskSpec` fields `gap_model`, `handler_model`, `gap_sha256`, `nonblocking_overhead_ms` and `rearm_ms`, and later `rearm_ms` validation, which refuses negative, NaN and infinite values (review finding 8, `docs/tasks/03-deferred-review-fixes.md`; v1 tasks have no `rearm_ms`); the `derive_seed` docstring now names the roles "realism" and "stability" (the function is unchanged). `grade.py`: `evaluate` passes each seed to the simulator as `trace_seed` and checks its gap/handler table hash, and `grade` refuses a model task that is missing a held-out table hash. Every addition is off when its field is unset, and unset keys are dropped when a task is serialised. The checks that v1 is unaffected: `data/tasks.jsonl` is unchanged since `frozen-v1`; `generate --check` matches all 360 trace hashes stored at `frozen-v1` (this covers `traffic.py`); `tests/test_v1_guard.py` regrades all 24 frozen oracles, each passing with score 1, and the naive, over-provision and heuristic baselines match their GradeResults stored at `frozen-v1` field for field (the random baseline is not regraded); `tests/test_v1_golden.py` matches simulation, grade and lower-bound digests on the first 3 tasks, recorded at 7d8a39c, after the `traffic.py` change and before the gap/handler, routing and re-arm changes. AGENTS.md rule 10 requires the team's agreement and a new tag for this change; the new tag will be `frozen-v2` (not yet created), and the change was approved on 2026-12-30 by the team (agreement confirmed by the project owner).
  - **`capacitybench/tune_v2.py` changed after `frozen-v2`, under rule 10** (Deviations row (k)): the review of the spec 10 PR found that `tune_v2 --confirm` compared a round's fingerprint and sub-second arm but not its replicate count, so a confirmation of `dev10` (4 replicates) run without `--replicates 4` would have drawn 3 and been logged as a confirmation. No confirmation draw was ever run, and the scored set, its seed and its checks never use this path. The owner chose to tag `frozen-v2` as it was and fix the check afterwards; the fix is tagged `frozen-v2.1`, with the same task set.

**Limitations:**
- Both latency tables are synthetic. `embed-small` was measured on real GPUs, but only its cold starts are used; its real batch latencies were 3–5× faster than the table. The calibration checks queueing, autoscaling and billing dynamics, not GPU speed.
- The autoscaler is a documented simplification of Modal's: the buffer applies while any request is outstanding, the full scaledown window is always waited out, and a new batch goes to the most recently idle container (LIFO). On the one calibration trace (A6), real Modal differed in all three: it spread a burst across all live containers, its scale-down timing differed in both directions, and it kept buffer containers up through gaps between requests. The cost error was −9.3% and −6.8% on the two configs that test billing.
- **The latency scale is synthetic, and the targets are tied to it.** The p95 targets are set from the simulator's latency tables. In a post-hoc sensitivity run (`results/sensitivity/`), adding a constant 45 ms to every batch made 20 of the 24 tasks impossible to pass as written, and 90 ms made 22 impossible. The 12 `embed-small` tasks have targets of 28–50 ms. The calibration measured about 75–105 ms of per-call overhead on Modal, on CPU sleep containers. The scores therefore measure planning against the stated service model. They do not show that a config would meet these targets on real Modal, and the optimal config itself depends on the latency model: every oracle that stayed feasible changed.
- **The Opus–Haiku result is shown only for the stated latencies.** In the same post-hoc run with each p95 target raised by Δ, H5's CI included 0 in both modes at 45 and 90 ms, and Haiku's point estimate was above Opus's in 3 of the 4 cells. This is inconclusive rather than a reversal: the task subsets are small (15 and 8 tasks) and not a random sample, and the agents' answers were chosen for the original latencies. Scores reward answers that are exact for the stated model. They do not measure robustness to errors in that model.
- **Simulated p95 is optimistic.** On the calibration trace, real p95 was higher than simulated on all 4 configs (the simulator was 10–36% low), partly from about 75–105 ms of per-call overhead that the simulator does not model. A config that meets the p95 target narrowly in the simulator may miss it on real Modal; the calibration oracle's real margin was 6%. Scores are defined by the simulator's documented semantics, and we do not present simulated p95 as a prediction of real p95.
- There is one endpoint per task.
- 24 tasks give wide confidence intervals.
- Agents get no code execution in the main modes.

**v2 follow-up.** The v2 study (129 tasks in 48 cells, four measured profiles, seven models; the `frozen-v2` tag) is pre-registered in [`docs/v2/preregistration.md`](v2/preregistration.md), together with the v1 results it builds on. Its results will be reported against that document, not in this section. The scored set replaces the 96-task Amendment A set. Its disclosures, stated before any v2b model run (preregistration section 10):
- only `rerank-std` has a gap model, B1.8a validation and tier (c) evidence, and tier (c) established T4, L4 and A10 on `rerank-std` only. The other profiles carry the sweep's folded, pooled overhead and `rearm_ms` 61.3, and none was validated end to end;
- T4 is off the `rerank-qwen3-std` menu (N2/N5), so its tight targets depend on L40S and A100-40GB, which tier (c) did not validate. 75 of the 129 oracles use one of those two GPUs;
- `embed-bge-m3-k8` comes from a separate, later sweep (spec 12) and covers all five GPUs; no fallback was taken;
- the draw was accepted as it fell: cells hold 1 to 3 tasks, and 27 oracles pass fewer than 4 of 5 held-out traces;
- all 15 sub-second tasks carry the realism label "stress", as predicted, and sub-second traffic is smoother than real below 1 ms;
- R5's off-template `wait_ms` and `max_containers` lines fail, so those two knobs are weakly tested;
- the seed came from a public drand round named in advance (preregistration section 9).

**v2 elicitation arms (exploratory; spec 13, registered 2027-01-02 before any arm runs).** The main v2 run uses one scaffold at one budget, so four exploratory arms are registered in the preregistration's Deviations table (spec 13 row (a); `docs/tasks/13-elicitation-arms.md`). None enters V2–V5, the registered model family or any multiplicity family, and none changes a frozen file:
- **Budget curve:** load-test budgets 1, 2, 4 and 16, next to the main run's 8, for Opus 5.5 (on the 24-task prompt-variant subset) and Haiku 5.5 (on all 129 tasks), `loadtest`, 3 epochs. Every search baseline runs at each budget on CPU. `analysis/budget_curve.py` labels a series whose score still rises at the largest budget as a lower bound.
- **Cost reporting:** dollars spent over all logs (reruns and unfinished logs included), per scored sample and per pass, and a score–dollar Pareto table within each task set, for every model and arm (`analysis/cost_report.py`).
- **Code execution:** Inspect's `python()` tool in a network-less Docker sandbox (numpy and scipy only, nothing from the repository), added to both modes, for Opus 5.5 and Haiku 5.5 on the subset. It compares systems (model plus scaffold), not models.
- **Reasoning effort:** Opus 5.5 and gpt-6.3-astra at low and high effort, around their default of medium, on the subset in both modes. The model lines come from spec 14.
- **Cost:** about $45–100 for the first three arms, and within the owner's approved $100–300 for the effort sweep.

**B1.9 report-only diagnostics (spec 18, run 2027-01-02, after the `frozen-v2` tag and before any v2b model run).** These are the preregistration's B1.9 diagnostics, run late on the 129 scored tasks, plus the soundness review's two unfinished robustness-arm re-solves (`docs/tasks/18-b19-diagnostics.md`; `results/v2/b19/summary.md`; Deviations row "spec 18 row (a)"). They are report-only and **not confirmatory**: none rejects a task, changes an oracle or changes a score, and none enters a registered test. The four B1.9 items use only `stability` seeds and the registered `set_diagnostics` functions at their registered settings.
- **Reliability audit (m = 100 stability traces per config).** The audit covers the oracle and every config that passes the registered rule within 10% of the oracle's cost, 98.4 configs per task on average.
  - The oracle's per-trace pass rate has mean 0.878 and median 0.93. It is below 0.8 on 35 tasks; on 15 of them the Clopper-Pearson 95% interval lies wholly below 0.8. On the 27 weak-oracle tasks the mean is 0.688, against 0.928 on the other 102.
  - The oracle's expected score, P(at least 4 of 5), averages 0.838. The committed held-out pass share is 0.791.
  - The **expected-score ceiling** (per task, the best expected score among the audited configs) averages **0.924**. A near-oracle config beats the oracle's expected score on 57 tasks.
  - Read scores against about 0.84 (the oracle's own expectation) and 0.92 (the near-oracle ceiling), not against 1 or 0.791.
  - Lowest ceiling: `v2b-burst-rerank-std-t1.0-k1-a0`, whose oracle passes 16 of 100 traces (ceiling 0.003).
  - `v2b-burst-rerank-qwen3-std-t1.0-k2-a0` (no config passes 4 of 5 held-out traces) has ceiling 0.757 on stability traces, so its held-out failure is partly the draw.
- **10 oracle re-solves (noise floor).** Each task's oracle was re-solved on 10 stability seed sets and scored as an answer on stability set 0..4 against the registered oracle (1290 re-solves). 52.8% choose a different config (all 10 match the oracle on 15 tasks, all differ on 13); the median oracle-cost range is 7.3% of the registered cost (max 68%). The **alternative-oracle noise floor** is 0.731: an oracle solved as registered but on other traces averages 0.731 as an answer (0.797 on the 102 tasks whose oracle passes held-out, 0.484 on the 27 weak ones), 25.7% of re-solves score 0 and 0.6% find no passing config. Per-task score differences of this size between near-optimal answers are noise.
- **Chance-constrained oracle** (the cheapest config whose CP 95% lower bound on its per-trace pass probability is at least 0.8 over 30 stability traces, so at least 29 passes):
  - such a config exists on 121 of 129 tasks, and on 47 it is the registered oracle;
  - its cost over the oracle's on the same traces has median 1.000 (range 0.931–2.448) and is higher on 53 tasks;
  - the registered oracle itself meets the bound on 61 tasks.
- **Seed-set bootstrap intervals** (5 stability seed sets, two-way bootstrap, 2000 replicates). No model output exists, so these run on the registered baselines and on the oracle config as an answer:
  - oracle 0.836 [0.780, 0.884];
  - `dev_exhaustive` 0.616 [0.540, 0.690];
  - `template_probe` 0.522 [0.447, 0.597];
  - `plan_probe` 0.503 [0.429, 0.574];
  - `queueing_v2` 0.377 [0.307, 0.448].

  The `template_probe`–`plan_probe` intervals overlap almost entirely, as the soundness review's coin-flip finding predicts. The model-answer intervals are for the scored run, with the same function.
- **Robustness-arm re-solves on all 129 tasks** (not registered arm labels). Each oracle is re-solved with the validation check, and a task is kept at 4 or more of 5 validation passes. The registered baselines are re-graded on the kept tasks; τ-a is over the 14 competitor baselines, against the registered scores. These replace the review's proxy rows:
  - **`latall-x1.05`** (every GPU table × 1.05):
    - 91 tasks kept in 46 cells, 6 infeasible, 32 weak;
    - 59 re-solved oracles equal the frozen config and 64 change (30 move GPU);
    - τ-a 0.802;
    - `template_probe` − `queueing_v2` +0.106 [−0.016, +0.228]. The proxy was +0.114 [+0.008, +0.219], so under the exact re-solve the V4 comparator gap's interval includes 0 on this arm too.
  - **`shift45`** (+45 ms, p95 target shifted):
    - 84 tasks kept in 42 cells, 13 infeasible, 32 weak;
    - 23 re-solved oracles equal the frozen config and 93 change (41 move GPU);
    - τ-a 0.714 (proxy 0.736);
    - `template_probe` − `queueing_v2` +0.024 [−0.109, +0.156].

**Judging criteria map:**

| Criterion | How CapacityBench meets it |
|---|---|
| Better than existing evals | A3 |
| Expert-quality tasks | A5 semantics plus the exact optimum |
| Trustworthy grader | A6 |
| Separates models | H5 and the per-scenario breakdown |
| Standard format | JSONL tasks, one grader CLI, an Inspect task, fixed seeds, one command to rerun |

## A10. Objections a judge may raise

| Objection | Our answer | Evidence |
|---|---|---|
| "It's only a simulation." | Systems researchers search configs by simulation; Vidur estimates the deployment-based alternative at about 42K GPU-hours. | Cold starts measured on real Modal GPUs (A5); A6 calibration on real Modal (one trace): 11 of 12 per-target verdicts matched; simulated p95 was 10–36% optimistic, which A9 discloses |
| "Your autoscaler isn't Modal's." | It follows Modal's documented semantics for each knob (`min_containers` warm when idle, buffer only while active, batching timer from the first input); Modal's internals are not published. We measured where it differs on one trace (A6). | Calibration: Modal did not route LIFO, its scale-down timing differed, and it kept buffer containers up through gaps; the cost error was −9.3% and −6.8% on the two configs that test billing |
| "Your p95 or early stopping is subtly off." | p95 is nearest-rank, so "at most 5% over target" and "p95 ≤ target" are the same statement, and fail-fast is exact. | Boundary unit tests (6 of 110; 2 of 21 dropped) |
| "Is the oracle really optimal?" | Exhaustive branch-and-bound over the published grid, with a bound proven valid for every config that can pass | Pruned search equals exhaustive search; bound-validity test |
| "Pass or fail is decided by noise." | Chance-constrained: pass on 4 of 5 held-out traces. The oracle is chosen on one set of seeds, checked for robustness on a second, and graded on a third, the held-out traces. | The oracle's held-out pass rate, reported for every task and never used to select tasks |
| "It's a maths quiz, not agent skill." | Two modes separate planning from a spec from experimenting under a budget. | `oneshot` vs. `loadtest`; the `loadtest+python` ablation if run |
| "Agents don't really make these choices badly." | We measure it rather than assert it. | H1; the free-form probe (A6) |
| "Differences are noise." | Tasks are the resampling unit. We use paired comparisons on shared tasks and 3 epochs per task (2 or 1 if the full run launches late; A8). | H5 paired CI; `results/paired_diffs.csv` |
| "Scores have no scale." | Non-LLM baselines bracket the models. | naive < random < heuristic < oracle; H6 |
| "Results were tuned after the fact." | Tasks, grader, hypotheses and the H5 pair are frozen before scored runs. The G2 swap rule uses baseline difficulty, not pilot-model scores, and never removes a pilot task. | `frozen-v1` tag and sha256; disclosed pilot task IDs |
| "I can't reproduce your numbers." | Exact numpy pin; every trace's sha256 is stored, and the grader refuses on a mismatch. | Fresh-clone rerun |

**What we claim:**
- scores and rankings on this simulator, with CIs;
- the calibration verdicts, whatever they are;
- where and how agents lose money.

**What we do not claim:**
- that the simulator equals Modal;
- that simulated p95 predicts real Modal p95 (the calibration found it 10–36% optimistic);
- that the ranking of the top models holds under a different latency model (in the post-hoc sensitivity run, Opus's lead over Haiku was no longer detectable, A9);
- results outside this settings space;
- anything the runs did not test.
