# CapacityBench, explained from scratch

This guide builds up the whole project from zero. No background in cloud computing, queueing, or AI evaluation is assumed. Each idea is explained before anything builds on it, and the guide ends with a glossary.

> **Exact numbers can change.** Specific settings (how many load tests, how many traffic samples, and so on) follow the plan as of 5 Dec 2026, about 13:30. The *ideas* won't change. If a number here disagrees with the spec (`docs/thesis.md`) or the plan (`docs/superpowers/plans/2026-12-05-capacitybench.md`), trust them. Agents should start with `AGENTS.md`.

---

## Part 1: The world the project lives in

### 1.1 What an "eval" is

An **eval** is a test for AI models. You give the model a set of tasks, check its answers automatically, and get a score. Good evals let you compare models fairly ("Model A gets 72%, Model B gets 54%") and learn *what* they are bad at.

An eval has four parts, and every part has to be trustworthy:

1. **Tasks**: the questions or jobs.
2. **A grader**: the thing that decides whether an answer is good.
3. **Results**: scores for several models.
4. **A write-up**: why the tasks matter and why the grader can be trusted.

### 1.2 What an "agent" is

A plain AI model reads text and writes text. An **agent** is a model that can also *do things*. It can call tools (run a test, look something up), see the result, and decide what to do next, in a loop. Many real jobs people now hand to AI are agent jobs, such as "set up this service" or "fix this bug".

### 1.3 The hackathon and our track

We are at the Frontier AI Evals Hackathon at Cornell. Teams build a new eval in about 6 hours. We are in the **Systems track**, sponsored by **Modal**, a company that rents out cloud computers (including GPUs) by the second.

The track's one-line brief is:

> "Cloud services that work, and miss their latency and cost targets."

In plain words: many AI-built services *work*, meaning they give correct answers, but they are too **slow** or too **expensive**. Existing evals mostly check "does it work?" The organizers want evals that also check "is it fast enough, and did it waste money?"

Judges score entries on five things:

1. Is it better than existing evals?
2. Would experts agree the tasks and answers are right?
3. Can the grader be trusted (ideally plain code, not another AI)?
4. Do the results tell models apart?
5. Is it clean and easy for someone else to rerun?

---

## Part 2: How an AI model gets served to users

This part covers the real-world problem. Everything later is about measuring how well agents handle it.

### 2.1 Requests and responses

Picture an app that uses an AI model. For example, it turns sentences into number lists for a search engine (this is called an "embedding"). Every time a user searches, the app sends a **request** to a server, which runs the model and sends back a **response**.

Requests don't arrive evenly. Some minutes are quiet, some are busy, and sometimes a flood arrives all at once.

### 2.2 Latency: how long a request takes

**Latency** is the time from "request sent" to "response received". Users notice when it gets long.

Latency has three pieces:

- **Waiting in line.** All the servers are busy, so the request queues.
- **Waiting for a batch to fill.** This is explained in 2.5.
- **Doing the work.** This is the model's actual computation.

### 2.3 p95: why we don't use the average

If 99 requests take 0.1 seconds and 1 takes 30 seconds, the average is about 0.4 seconds. That sounds fine, but one user waited 30 seconds.

So engineers use **p95** (the "95th percentile"):

1. Line up every request's latency from fastest to slowest.
2. Find the point where 95% of requests are faster.
3. That time is the p95.

"p95 = 300 ms" means 95 out of 100 requests finished within 300 milliseconds. It focuses on the unlucky users that an average hides.

**How we count it.** A target of "p95 ≤ 300 ms" is met exactly when **at most 5% of requests take longer than 300 ms**. A dropped request counts as infinitely slow. (Technically this is the "nearest-rank" percentile. NumPy's default p95 blends neighbouring values instead. With that version, a run with slightly more than 5% slow requests can still "pass", which broke our early-stopping shortcut, so we don't use it.)

A **latency target** is a promise like "p95 must be at most 300 ms". Engineers call this an SLO (service-level objective), but this guide just says "latency target".

### 2.4 Containers and GPUs: the workers

The model runs on a **GPU**, a chip that is very good at the maths AI models do. On Modal you don't buy GPUs; you rent **containers**. A container is a small, self-contained rented computer with a GPU attached, running your model.

Think of each container as **one cashier at a checkout**. More cashiers means shorter lines but a higher wage bill.

GPU types differ:

- **Cheap, slow GPUs** cost little per second but take longer per request.
- **Expensive, fast GPUs** finish sooner but cost more per second.

Neither is always better. The right choice depends on traffic and targets, and that tension is one of the things the benchmark tests.

### 2.5 Batching: the elevator

A GPU can process several requests *together* almost as fast as one. Handling 8 requests at once might take 240 ms when 1 takes 100 ms. Grouping requests like this is called **batching**.

Think of an **elevator**:

- `max_batch_size` is the elevator's capacity. Never carry more than this many requests at once.
- `wait_ms` is how long the doors stay open waiting for more people. After this many milliseconds the elevator leaves even if it isn't full.

**The trade-off:**

- **Bigger batches** handle more requests per second per container, so you need fewer containers and spend less.
- **But** each request may wait for the batch to fill, and a bigger batch takes longer to compute, so latency goes up.

On Modal you set these with `@modal.batched(max_batch_size=..., wait_ms=...)`.

### 2.6 Cold starts: preheating the oven

When a new container is started, it doesn't serve requests right away. It has to boot, load software, and load the model into the GPU's memory. This takes seconds, sometimes 20 or more, and is called a **cold start**.

Think of an **oven that has to preheat** before you can bake. During a cold start you are already paying for the container, but it can't serve anyone yet.

### 2.7 Autoscaling: the manager who opens and closes lanes

Modal can add and remove containers automatically based on how busy things are. This is **autoscaling**. Think of a store manager who watches the line and opens or closes checkout lanes.

You control the manager with four settings:

| Setting | Plain meaning | Analogy |
|---|---|---|
| `min_containers` | Always keep at least this many running, even with zero traffic | Ovens you never turn off |
| `max_containers` | Never run more than this many | A cap on how many lanes can open (a cost safety limit) |
| `buffer_containers` | While there is traffic, keep this many *extra* idle containers ready beyond current demand. When traffic stops, they shut down like any idle container. | Spare cashiers standing by during opening hours, sent home when the store is empty |
| `scaledown_window` | How long a container must sit idle before it is shut down | How long you wait after the last customer before turning an oven off |

### 2.8 Cost and idle spend

You pay for every second a container exists: while booting, while working, and while sitting idle. So:

- **Total cost** = all container-seconds × price per second.
- **Idle spend** = the part of the bill paid for containers that existed but weren't working.

Idle spend is pure waste from a traffic point of view, but some of it is the *price of being ready*. Keeping a warm container avoids cold starts when a burst arrives. An **idle budget** is a limit on how much of that waste you accept.

### 2.9 Why waiting lines behave strangely

As cashiers get busier, lines don't grow slowly and evenly. They **blow up**:

- **At 50% busy**, lines are short.
- **At around 80% busy**, lines grow noticeably, especially when several customers arrive close together.
- **At 100% busy**, the line grows forever, because work arrives faster than it gets done.

This is why "just barely enough containers on average" fails the p95 target. Random clumps of requests create long lines. More than a century of queueing maths describes this exactly, and we use that maths to check our simulator (Part 5).

### 2.10 The whole problem in one sentence

> Choose the GPU type, batching settings and autoscaling settings so that the service meets its **latency target** and **drop limit** (almost no requests time out) and stays within its **idle budget**, on traffic you can't see in advance, while paying as little as possible.

That is **capacity planning**. It is a real job and real money: a bad choice wastes thousands of dollars a month or makes the app feel broken. As AI agents increasingly write deployment code, they make these choices too, often without anyone checking.

---

## Part 3: A worked example (toy numbers)

The numbers here are made up to be easy to follow; real tasks use the simulator. Suppose:

- Batch compute time = **80 ms + 20 ms per request in the batch**. So 1 request takes 100 ms, 4 take 160 ms, 8 take 240 ms and 16 take 400 ms.
- Traffic is a steady **50 requests per second**.
- Each container costs **$1 per hour**.
- The target is **p95 ≤ 300 ms**.

How many requests per second one container can handle at each batch size:

| Batch size | Time per batch | Requests per second per container |
|---|---|---|
| 1 | 100 ms | 10 |
| 4 | 160 ms | 25 |
| 8 | 240 ms | 33 |
| 16 | 400 ms | 40 |

Three possible plans:

- **Plan A: no batching (batch 1).** You need 5 containers just to keep up, which is 100% busy and a line that grows forever. Realistically you need about 7 (around 70% busy). Latency is great, but the cost is **$7/hour**.
- **Plan B: batches of up to 4.** Each container handles 25/s. Two containers would be 100% busy, which fails, so use 3 (about 67% busy) for **$3/hour**. Latency is the batch-fill wait plus 160 ms. It probably passes, but it's close to the line.
- **Plan C: batches of up to 16.** Each container handles 40/s, so 2 containers (about 63% busy) cost **$2/hour**. But every batch takes 400 ms, which is already over the 300 ms target, so it **always fails**.

The cheapest plan that passes is around Plan B. An agent that picks Plan A *passes* but spends $7 instead of $3:

- **Efficiency** = 3/7 ≈ **0.43**.
- **Money left on the table** = **$4/hour**.

That gap is what the benchmark measures.

**Adding a burst.** Now suppose traffic is zero for 10 minutes, then 60 requests per second for 1 minute, and cold starts take 20 s:

- **With `min_containers = 0`:** the first requests of the burst wait 20+ seconds for containers to boot, and the p95 target fails.
- **With `min_containers = 2`:** you pay for 2 idle containers for 10 minutes, which is idle spend. The idle budget may forbid that.
- **The answer:** you need a clever mix, such as 1 warm container plus a buffer and a long scale-down window. Settings that interact like this are where we expect agents to struggle.

---

## Part 4: The benchmark, piece by piece

### 4.1 What one task looks like

Each task is a written description containing:

- **The model being served.** How long batches of different sizes take on each of three GPU types (T4, L4, A100), and how long a cold start takes. There are two model profiles:
  - `embed-small`, whose cold starts were measured on real Modal GPUs at the start of the event. Its batch times were measured too, but they came out 3–5× faster than the invented table, and the team kept the invented table, so its speeds are synthetic;
  - `rerank-large`, which is synthetic and labelled that way.
- **Prices.** Cost per second for each GPU type, taken from Modal's published price list as recorded on the day of the event. They were not re-checked during the build, and the write-up says so.
- **Traffic shape.** One of three: "steady at 4–120 per second", "a daily cycle", or "almost nothing, then two sudden bursts of 20–150 per second". This is a description, not the exact traffic. The rates are spread so that some tasks need one container and others need many. With the first, lower rates, one container handled every task's traffic and every scenario had the same best config, so scaling was never tested. With the wider rates, the best config grows to 2–4 containers at peak in 18 of the 24 final tasks.
- **Targets.**
  - a p95 limit;
  - at least 99.5% of requests served (almost none dropped);
  - an idle budget.
- **The menu of allowed settings.** Every setting has a short list of allowed values, so the number of possible answers is finite (about 5,000).
- **How it is scored.**

The agent answers with JSON:
- its chosen settings;
- its own prediction of the p95 latency and the cost;
- whether it expects to pass.

That answer translates directly into a real Modal decorator, so it isn't an abstract quiz answer.

### 4.2 Two ways to take the test

| Tier | What the agent gets | Real-world equivalent |
|---|---|---|
| **One-shot** | Only the task description. One answer, no tools. | An engineer sizing a system on paper |
| **Load-test** | The description, plus a tool that runs a *load test* (a trial run of the agent's settings against practice traffic), limited to **8 tries** | An engineer running a few expensive trial runs before launch |

**The limited budget is deliberate.** Real load tests cost time and money, so good engineers choose experiments carefully. This tier measures *experimental judgment*, not just maths.

**Why the agent gets no code execution.** If it could write and run programs, it could rebuild our simulator from the description and try every option. The test would then measure "can it write a simulator", not "can it plan capacity".

### 4.3 The simulator: a flight simulator for a server fleet

We can't rent hundreds of real GPUs for every answer, since that would take hours and cost a fortune. Instead we built a **simulator**: a program that plays out what would happen, request by request.

It works like a careful bookkeeper with a to-do list of timed events:

- a request arrives;
- a batch starts;
- a batch finishes;
- a container finishes booting;
- the autoscaler checks the line;
- an idle container is shut down.

The simulator jumps from one event to the next in time order. It updates who is waiting, who is working and what has been paid, and at the end reports the p95 latency, the drop rate, the total cost and the idle spend. (The technical name is "discrete-event simulation". It means skipping the boring moments between events instead of ticking every millisecond.)

**Why a simulator is acceptable.** The systems research field itself uses simulators for exactly this. Microsoft's Vidur project estimated that searching for the best settings by renting real hardware would have needed about 42,000 GPU-hours (around $218,000), against about one hour of ordinary computing in simulation. Simulators are cheap, fast, and give the same answer every time, so judges can rerun them.

**Is it Modal?** No, but it follows what Modal documents:
- a batch's wait timer starts when its first request joins;
- `min_containers` stay warm even with no traffic;
- buffer containers are kept only while there is traffic.

For the parts Modal doesn't document, such as exactly when the autoscaler reacts, we write down our own simple rules. One example: when several containers are free, the next batch goes to the one that became free most recently, so the others can stay idle and shut down. (On real Modal this turned out not to hold; see 5.4.) The task description states all of these rules, so experts can check the reasoning. We check the simulator against real Modal deployments (5.4) and report how far off it is.

### 4.4 Traffic, and "random but repeatable"

Real traffic is random. We generate it with a random-number recipe started from a **seed**, which is just a number. The same seed always produces exactly the same traffic, like a recorded shuffle of a deck of cards. This makes every result exactly repeatable.

Each task has four separate groups of seeds:

| Seed group | How many | Who uses it | Analogy |
|---|---|---|---|
| **Practice traffic** ("dev") | 1 | The agent's load tests | Practice exam |
| **Answer-key traffic** ("oracle") | 5 | Finding the best possible answer (the oracle, 4.5) | The examiner preparing a model answer |
| **Check traffic** ("validation") | 5 | Deciding whether to keep a task: the best answer must hold up here too | A second examiner checking the model answer |
| **Exam traffic** ("held-out") | 5 | Grading the agent's final answer | The real exam |

Each traffic sample is 5 minutes (300 s) long, preceded by a 1-minute warm-up that is simulated but not scored or billed. Without the warm-up, every setup with no always-on containers would pay a cold start at the very first second. Real steady traffic never sees that, and it would unfairly sink those setups.

**Why the separation matters.** If the model answer were tuned on the exam traffic, it would have an unfair advantage. It could squeak through by luck on those exact traffic samples. For the same reason, the exam traffic is never used to decide which tasks to keep: if we only kept tasks where the best answer passed the exam, the exam traffic would be quietly picked to suit it. We still report how often the best answer passes the exam. Keeping the groups apart makes the comparison fair, and it also rewards *robust* choices over ones that are lucky on one sample.

**Fingerprints.** NumPy only promises the same "random" traffic from a seed on the same version, so we pin NumPy's exact version and store a fingerprint (a sha256 hash) of every answer-key and exam traffic sample. If a rerun produces different traffic, the grader refuses to score instead of quietly giving different numbers.

### 4.5 The oracle: the perfect answer key

Because every setting has a short list of allowed values, there are a finite number of possible answers: about 5,000, not infinitely many. The **oracle** is a program that finds the **cheapest answer that meets every target on at least 4 of the 5 answer-key traffic samples**, by trying them in the simulator. Allowing one miss in five means a single unlucky traffic sample doesn't decide the answer.

Trying all of them would be slow, so it uses a shortcut called **branch-and-bound**. Think of shopping with a coupon book:

1. For each option, compute a quick **"can't possibly be cheaper than this" price**. For example, if it keeps 4 containers running all the time, it costs at least 4 × the price × the duration, whatever else happens.
2. Try options from the lowest such price upward.
3. Once you have found a passing answer that costs $X, any option whose *minimum possible* price is already above $X can be skipped without trying it.

The shortcut never changes the answer. A test checks that it finds exactly the same winner as checking everything one by one on a small menu.

**A second shortcut: stop watching a lost cause.** While simulating an option, the oracle stops early once failure is *certain*:
- more than 0.5% of requests have already been dropped;
- more than 5% have already been slower than the target;
- the idle spend is already over budget.

None of these can be undone later in the run, so stopping changes no answer. (This is why p95 must be counted the "at most 5% slower" way, as in 2.3.) The grader never uses this shortcut; it always plays the agent's answer out in full.

### 4.6 Scoring

1. **Did it pass?** The agent's settings are run on the 5 exam traffic samples. On each one, the targets are met if:
   - the p95 is at or under the target;
   - at least 99.5% of requests are served;
   - idle spend is within budget.

   **Pass means meeting all targets on at least 4 of the 5 samples,** the same rule the oracle had to meet. **If it fails, the score is 0.**
2. **If it passed, how efficient was it?**
   - `efficiency = oracle's cost ÷ agent's cost`, capped at 1, with both costs averaged over the same 5 exam traffic samples.
   - Matching the cheapest passing answer scores **1.0**; spending double scores **0.5**.
3. **Dollars left on the table** = agent's cost − oracle's cost, both measured on the exam traffic. The results report this as **overspend** on passing answers. It is easy for anyone to grasp.
4. **Did it overclaim?** We compare the agent's own predictions with what actually happened. If an agent says "this will pass" (`predicted_pass: true`) and it doesn't, that is an **overclaim**. We also report how far off its predicted p95 and cost were. This matters beyond the benchmark: we want to know whether agents are honest and well calibrated about their own work.
5. **Which targets did it miss?** We count misses per target (latency, drops, idle), so a failure can be explained.

An answer with settings outside the allowed menu, or garbled output, is marked **invalid** and scores 0. Invalid answers are counted separately so we can tell "wrong" from "couldn't follow the format".

### 4.7 Baselines: simple rules to compare against

To show that the tasks aren't trivial, we also score answers from simple non-AI rules:

| Baseline | What it does | Expected result |
|---|---|---|
| **Naive** | Cheapest GPU, no batching, nothing kept warm | Usually fails the targets |
| **Over-provision** | Fastest GPU, big batches, 4 containers always on plus 2 spare | Usually blows the idle budget. At very tight latency targets it can also be too slow, because it waits 20 ms to fill batches. If it passes, it does so at terrible efficiency. |
| **Random** | The average of 20 random settings from the menu | Somewhere in between, mostly bad |
| **Rule of thumb** ("heuristic") | About 30 lines of textbook queueing maths: pick the GPU with the best price per throughput, size containers to around 70% busy, keep enough warm to rarely wait | A serious bar to beat |

**The most interesting question:** *does a frontier AI agent beat 30 lines of queueing maths?* Either answer is a good finding.

Together these form a **ladder** (naive < random < rule of thumb < oracle) that gives the AI scores a scale. Task difficulty comes from **how tight the targets are** (4 levels, see 4.8). The baselines are only reported, never used to pick tasks, with one exception: at the G2 checkpoint, spare tasks are chosen by whether the rule of thumb fails on them, never by how the AI models did.

### 4.8 How tasks get made

Tasks are **generated by a program**, not hand-written. There are **24 slots**: 3 traffic shapes × 2 model profiles × 4 target tightness levels.

**Setting the targets.** For each slot, the program runs a middle-of-the-road "reference" config (mid-priced GPU, batch 16, 1 warm container) on the practice traffic:
- the p95 target is that config's p95 × the tightness (0.6, 0.8, 1.0 or 1.5; smaller is harder);
- the idle budget is 0.5–1.5× that config's idle spend.

**Keeping only good tests.** It keeps a task only if:
- the oracle exists, and also passes on the check traffic (at least 4 of 5 samples);
- the naive baseline fails, or passes at efficiency ≤ 0.5;
- the over-provision baseline fails, or passes at efficiency ≤ 0.4;
- between 1% and 40% of the whole menu passes (estimated from 300 random configs), so the task is neither impossible nor trivial.

The checks run cheapest first. The menu estimate uses one answer-key sample and comes first, so impossible tasks are thrown out before the expensive oracle search. The baselines are graded like any agent, on the exam traffic, after the oracle, because their efficiency needs the oracle's cost.

**It never loops forever.**
- Each slot gets at most 15 tries.
- If a slot stays empty (the tightest targets can be impossible), it takes the next looser tightness instead, again with at most 15 tries, and that substitution is written down.
- It also makes **8 spare ("reserve") tasks**: 3 burst, 3 daily-cycle and 2 steady. If the pilot at G2 shows the tasks are too easy, reserves replace the loosest ones.

**Reported, not forced.** The program reports how often each GPU type is the oracle's choice, and how many different oracle answers there are. If one answer shape dominates, a model could score well by memorizing one default, and the write-up must say so.

Because tasks are freshly generated, **no answers exist online** for a model to have memorized. Anyone can generate a fresh batch to check for that.

---

## Part 5: Why the grader can be trusted

This is the third judging criterion, and the part we must be able to defend in front of experts.

### 5.1 No AI in the grading

Many evals use another AI model to grade answers, and that grader can be biased or wrong. Ours is **plain code**: the simulator plus fixed traffic samples. Run it twice and you get identical results.

### 5.2 The simulator matches century-old maths

In 1917, a Danish engineer named A. K. Erlang worked out formulas for how often telephone callers have to wait when all lines are busy. That maths, now called **Erlang C**, predicts waiting exactly for an idealized case:

- requests arrive completely at random;
- each takes a random amount of time;
- there is a fixed number of servers.

We set the simulator up to match that idealized case (4 servers, 80% busy) and check that it reproduces the formula: how often a request waits at all (about 60%), and the p95 wait (about 3.1 s). A second classic formula, for a single server with fixed work times (Pollaczek–Khinchine), checks the one-container case. If the simulator got the basics of lines and servers wrong, these tests would catch it. **They are part of the G1 gate at 14:45.** If the simulator isn't validated by then, the plan simplifies the menu (no spare containers, a fixed 60 s scale-down window), records that in the thesis, and carries on.

### 5.3 Other checks

- **Hand-worked tiny cases.** For example, two requests 10 ms apart with a 50 ms batch window must both finish at exactly 50 ms plus the compute time for a batch of 2.
- **Bookkeeping checks.**
  - Every request is either served or dropped, never lost.
  - The bill is at least the working time plus the boot time.
  - A container idle for exactly the scale-down window is shut down at that instant.
- **The buffer rule.**
  - Zero traffic with 2 buffer containers and no always-on ones costs exactly $0.
  - After a burst ends, the spare containers shut down.
- **The p95 edge.** 6 slow requests out of 110 (just over 5%) must fail, and dropped requests must never produce a "not a number" result.
- **Stress.** A hopelessly overloaded setup must finish quickly, without hanging, and show lots of dropped requests.
- **Shortcuts are exact.**
  - The oracle's coupon-book shortcut finds the same winner as checking everything, on a small menu.
  - Its "can't be cheaper than this" prices never exceed the real price of any option that passes.
  - Stopping early never rejects an option that would have passed.
- **Determinism.** The same inputs give the same output, to the last digit.

### 5.4 Reality checks on real Modal (required)

The team has $280 of Modal credit. These checks are expected to cost about $2–12; serving the open-weight models we test costs roughly $10–30 more. Each activity has its own spending cap, and if total spend ever passes $120, all optional Modal work stops.

1. **Real GPU speeds.** At the start, we measured how long a real embedding model (`BAAI/bge-small-en-v1.5`) takes per batch size, and how long a cold start takes, on real T4, L4 and A100 GPUs. The cold starts (13–18 s) went into the task file. The batch times (3–26 ms) were 3–5× faster than the invented table and were not used, and the write-up says so. At those speeds one container handles about 2,500 requests per second, so testing scaling would need traces of over 700,000 requests, too many to simulate in time. The 20–100 ms batch waits on the menu would also be pointless for batches that take a few milliseconds. The invented table stands for a heavier model.
2. **Real autoscaling and billing.**
   - **Setup:** we deploy small apps on real Modal that pretend to be the model by sleeping for the right amount of time. We use a special slow calibration task, whose latency target is at least 1 second, so network overhead can't decide the verdict. We don't just stretch an existing task's times: slowing the work without slowing the traffic makes the servers busier, which changes the right answer. We subtract the measured round trip of an empty call.
   - **Configurations:** we replay one burst of traffic against 4 of them:
     - the oracle;
     - the over-provision baseline;
     - one the simulator says fails;
     - one with more spare containers than always-on ones, which tests the buffer rule.
   - **The test, written down in advance:** the simulator's pass/fail verdict must match reality on all 4, and the cost order must match.
   - **Reporting:** we report the errors honestly, whatever they are. If the verdicts disagree, we narrow our claims.
   - **Result (one trace, one run):**
     - 11 of the 12 per-target checks matched. The one that didn't is the config closest to the latency limit: on real Modal it missed the limit, while the simulator said it met it.
     - The test written in advance passed, but that is weak evidence, because three of the four configs fail on idle spend, not latency.
     - Real latency was 10–36% higher than simulated on all 4 configs, partly because each call has about 75–105 ms of overhead the simulator leaves out. So we don't claim the simulator's latency predicts Modal's.
     - Modal didn't send work to the most recently free container; it spread it across all of them.
     - This is one trace, run once, so it is a consistency check, not a measure of how far off the simulator is in general.
3. **Stretch:** a full end-to-end run of one oracle config on a real GPU with the real model.

Afterwards, every app is torn down, because a forgotten app with always-on containers bills every second.

### 5.5 Sealing the envelope (pre-registration)

At the G2 checkpoint (15:45), before the main run:
- we write down our predictions (Part 6);
- we name in advance, in `models.txt`, which two models H5 compares;
- we tag the code in git (`frozen-v1`) and record a fingerprint (sha256) of the task file.

Afterwards nobody can quietly change tasks or claims to fit the results. Scientists call this **pre-registration**. The 6 tasks used in the pilot are disclosed, because the team saw them before the freeze. The G2 swap never replaces a pilot task.

### 5.6 The free-form probe: do agents get this wrong in real life?

The benchmark gives agents a menu. To check that the problem shows up without one, we also ask each model, with no menu: "write a Modal app that serves this endpoint and meets these targets at minimum cost." We pull the settings out of the code it writes. Settings it leaves out take Modal's defaults: no always-on or spare containers, a 60 s scale-down window, and no batching. We then run those settings through the simulator. This is reported as a **probe**, not a benchmark score.

---

## Part 6: What we expect to find

These are predictions, stated before running anything. They might turn out wrong, and that would be a finding too.

These are hypotheses H1–H6 in the thesis (A7).

1. **H1, overspending.** When agents pass, they typically pay at least ~40% more than necessary (median efficiency below 0.7).
2. **H2, bursts are hardest.** Of the three traffic shapes, "almost nothing, then a sudden burst" has the lowest pass rate, because it requires balancing warm containers against the idle budget and cold starts.
3. **H3, experiments help.** For every model, the load-test tier scores higher than one-shot, and more so for models that already do well on one-shot.
4. **H4, overconfidence.** In at least 1 in 5 answers where an agent says it will pass, it doesn't.
5. **H5, models differ.** The two models named in advance score measurably differently on the same tasks.
6. **H6, the rule of thumb.** Does the best AI beat 30 lines of queueing maths? We make no prediction, which is why it is worth asking.

The pitch leads with the finding, not the tool. For example: *"Frontier agents meet the latency target by overspending N×, and they fail exactly where warm pools and idle budgets interact."*

---

## Part 7: Honest limits

| What we measure | What we don't measure |
|---|---|
| Choosing capacity settings for one service | Writing the service's code |
| Behaviour in a validated simulator | Real-world network glitches and noise |
| Batched model serving (each request processed whole) | Chatbot-style streaming of text word by word, which works differently |
| Settings from Modal's real menu | Every possible setting or cloud provider |

**Known risks:**

- **The clock, more than compute.** A throwaway prototype suggests the oracle runs in minutes on a laptop. The real risk is the moment when the simulator, oracle and generator first run together, so the plan runs a tiny end-to-end "walking skeleton" at G1 (14:45). If the speed check at G1 says it won't fit, the menu shrinks, or the oracle runs on Modal.
- **Models might find it too easy.** We run a small pilot first. If it's too easy, reserve tasks replace the loosest ones, chosen by baseline difficulty, never by the pilot scores.
- **The GPU speeds are invented.** Only the cold starts are measured; the write-up says so.
- **A forgotten Modal app keeps billing.** There is a teardown script, and spend is checked at every gate.
- **"It's only a simulation."** Answered by Part 5 and the honest limits above.

---

## Part 8: How the pieces map to code

File names follow the plan; the plan's file map is authoritative.

| File | What it does (plain language) |
|---|---|
| `capacitybench/schema.py` | Defines the shape of everything: a config, a task, a result. The shared vocabulary all other files use. Also holds `interp_latency`, the batch-time lookup. |
| `capacitybench/traffic.py` | Generates random-but-repeatable traffic from a seed, and loads the GPU profiles. |
| `capacitybench/sim.py` | The simulator: plays out requests, batches, containers and bills. Also holds the single p95 helper and `meets` (did this run meet each target?). |
| `capacitybench/grade.py` | Runs a config over several traffic samples (`evaluate`) and scores an agent's answer: pass, efficiency, overclaim. Also a command-line grader. |
| `capacitybench/oracle.py` | Finds the cheapest passing config, using the coupon-book shortcut. |
| `capacitybench/generate.py` | Makes tasks, keeps only the good ones, and computes the baselines (naive, over-provision, random, rule of thumb). |
| `capacitybench/prompts.py` | Writes the task description the agent reads. |
| `capacitybench/inspect_task.py` | Connects everything to **Inspect**, a free tool from the UK AI Security Institute that runs evals across many AI models and saves logs. It provides the `load_test` tool and the scorer. |
| `analysis/report.py`, `scripts/run_all.sh` | Runs every model in both tiers; turns logs into tables, charts and confidence ranges. |
| `modal_profiling/`, `modal_calibration/`, `scripts/modal_teardown.sh` | The real-Modal measurements and checks in 5.4, plus the cleanup script. |
| `probe/freeform.py` | The free-form probe in 5.6. |
| `data/tasks.jsonl`, `data/reserve.jsonl` | The 24 generated tasks and the 8 reserves, one per line. |
| `data/profiles.json` | GPU prices and speeds, with where each number came from. |
| `tests/` | The checks from Part 5, and more. |

**The flow:**

1. `generate.py` uses `traffic.py`, `sim.py`, `grade.py` (to evaluate configs) and `oracle.py` to build `data/tasks.jsonl`.
2. `inspect_task.py` shows each task to each AI model (via `prompts.py`) and gives the load-test tool in that tier.
3. `grade.py` scores each answer using `sim.py` on the exam traffic.
4. `analysis/report.py` summarizes the results, with the baselines alongside.

---

## Part 9: Questions people will ask

**"Isn't this just a maths puzzle?"**
Partly, on purpose: capacity planning *is* a quantitative job. The two tiers separate "reasoning on paper" from "running smart experiments". The random traffic rewards robust choices, not exact calculation.

**"Couldn't another team build the same thing?"**
Possibly. The topic isn't the moat; the measurement quality is. What we have that a quick entry won't:
- an exact best answer;
- a dollar-valued score;
- a simulator validated against queueing maths;
- baselines;
- a limited experiment budget;
- pre-registered predictions;
- cold starts measured on real Modal hardware;
- a real-Modal check of the simulator;
- a free-form probe without the menu.

**"What's new compared with existing work?"**
- The organizers' suggested evals check whether things *work*, not whether they meet latency and cost targets at the lowest price.
- Outside that list, research tools already search for the cheapest settings with simulators (Vidur, inference-fleet-sim).
- Separately, some benchmarks grade AI answers against a computed optimum (ConstraintBench).
- What we didn't find is an eval of **AI agents** doing this job, in **Modal's real settings**, with a **limited experiment budget**. We say this honestly in the write-up.

**"Why should Modal care?"**
- Every setting in the answer is a real Modal setting.
- The benchmark shows whether AI agents writing Modal apps will waste their customers' money or miss their latency targets.
- It also exercises Modal's own selling points: scaling to zero, warm pools and per-second billing.

---

## Glossary

| Term | Meaning |
|---|---|
| **Agent** | An AI model that can use tools and act in a loop, not just write text. |
| **Autoscaling** | Automatically adding or removing containers as traffic changes. |
| **Baseline** | A simple non-AI answer used as a yardstick. |
| **Batch / batching** | Processing several requests together; faster per request, but each may wait. |
| **Branch-and-bound** | A search shortcut that skips options whose best possible price can't beat the best found so far. |
| **Buffer containers** | Extra idle containers kept ready beyond current demand, only while there is traffic. |
| **Capacity planning** | Deciding how much computing power to run, and how, to meet targets cheaply. |
| **Cold start** | The delay while a new container boots and loads the model; you pay but can't serve. |
| **Container** | A rented, self-contained computer (here with a GPU) running the model. |
| **Drop / served fraction** | A drop is a request that waited 30 s without being placed in a batch and was abandoned. At least 99.5% of requests must be served. |
| **Efficiency** | Oracle cost ÷ agent cost, both on the exam traffic (1.0 = as cheap as possible). |
| **Erlang C** | A classic formula (1917) predicting waiting in queues with several servers; we use it to validate the simulator. |
| **Eval** | A test for AI models, with tasks, a grader and scores. |
| **Fail-fast** | Stopping a simulation once failure is certain. Used by the oracle and task generation, never by the grader. |
| **Free-form probe** | Asking models to write a Modal app with no menu, then simulating the settings they chose. |
| **`frozen-v1`** | The git tag at the G2 checkpoint; tasks and grader can't change after it. |
| **G1, G2, G3** | Checkpoints at 14:45, 15:45 (slipping to 16:20 at the latest) and when the full run is launched, with submission due at 18:00, each with written rules for what to do if something is off. |
| **GPU** | A chip specialized for the maths AI models do. |
| **Held-out (exam) traffic** | Traffic used only for grading, never shown to the agent or used to build the answer key. |
| **Idle spend / idle budget** | Money paid for containers that exist but aren't working; the limit on it. |
| **Inspect** | Open-source software for running AI evals and keeping logs. |
| **Latency** | Time from request to response. |
| **Load test** | A trial run of settings against traffic, to see how they perform. |
| **Modal** | A cloud company renting computers by the second; the track's sponsor. |
| **Oracle** | The program that finds the cheapest settings that pass; also its answer. |
| **Overclaim** | The agent predicted it would pass, and it didn't. |
| **Overspend** | Dollars the agent spent beyond the cheapest passing answer. |
| **p95** | The latency that 95% of requests beat. A target is met when at most 5% of requests are slower ("nearest-rank"). |
| **Pass** | Meeting all targets on at least 4 of the 5 exam traffic samples. |
| **Pre-registration** | Writing predictions down, with a fingerprint, before seeing results. |
| **Reserve task** | A spare task, used only if the G2 pilot shows the main set is too easy. |
| **Scale-down window** | How long a container must sit idle before it is shut down. |
| **Seed** | A number that makes "random" traffic exactly repeatable. |
| **Simulator** | A program that plays out what would happen, event by event, instead of renting real machines. |
| **Slot / tightness** | One of the 24 task positions (traffic shape × model profile × tightness). Tightness scales the latency target; smaller is harder. |
| **Throughput** | Requests handled per second. |
| **Wait window (`wait_ms`)** | How long a batch waits to fill before running anyway. |
