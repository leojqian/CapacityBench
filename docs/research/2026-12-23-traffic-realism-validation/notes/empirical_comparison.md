# CapacityBench synthetic traffic vs real production traces: empirical comparison

Date: 2026-12-23. This is analysis of local data only; nothing was downloaded. Every number here was computed in this session by the scripts below. Appendix A holds the full generated tables.

## Bottom line

1. **Synthetic burst tasks pair high rates with long idle gaps. No real stream at 10 req/s or more does.**
   - Real: in 293 windows of 600 s (and 591 of 300 s) with a mean rate of at least 10 req/s, **no** window has an internal gap of 12 s or more. The longest internal gap in any of them is 1.7 s. The longest in the 300 sampled Azure LLM 2024 windows is 2.7 s.
   - Real: the fastest window with any gap of 12 s or more runs at 6.6 req/s (8.6 req/s for 300-s windows). These are Azure Functions and Azure LLM 2023 code windows.
   - Synthetic: **every** burst window has at least one gap of 12 s or more, at 3 to 14 such gaps per window: 16 of 16 in dev6, 32 of 32 in data/v2.
   - Synthetic: dev6 burst windows run at 21 to 472 req/s; data/v2 burst windows at 5 to 41 req/s.
   - Of all synthetic windows at 10 req/s or more, 35% (dev6, 16/46) and 37% (data/v2, 27/73) have such gaps, and all of them are burst tasks.
2. **The burst gaps themselves look real; they just sit at the wrong rate.**
   - Synthetic burst gaps of 12 s or more have a median of 20 s (p90 about 45–58 s).
   - Real 1–10 req/s streams: median 25 s, p90 63 s. Log-scale W1 = 0.08, close.
   - Real <1 req/s streams: median 38 s, p90 132 s. W1 = 0.26.
   - Synthetic burst windows have a median of 6–9 gaps of 12 s or more per window. Real <1 req/s windows with at least 20 requests have a median of 7.
   - So the burst shape grafts a realistic small-tenant on/off gap pattern onto an endpoint 20–500× busier than any real stream that shows that pattern.
3. **Steady (Poisson) is smoother than real aggregated traffic.**
   - At 10–100 req/s, real Azure LLM 2024 has a median inter-arrival CV of 1.68, IDC of 1.5 / 4.5 / 10 at 1 / 10 / 60 s, and lag-1 autocorrelation of 0.29.
   - Synthetic steady has CV 1.00, IDC about 1 at every scale, and lag-1 about 0.
   - 0% of synthetic steady windows fall inside the real p5–p95 for CV, IDC10 or IDC60, so steady is outside, on the smooth side.
4. **Diurnal squeezes a whole day's swing into one 600-s trace.**
   - Real 10–100 req/s windows vary little inside 10 minutes: peak-60s/mean is 1.09, min-60s/mean is 0.90, and IDC60 is 10.
   - Synthetic diurnal windows have peak-60s/mean of 1.6, min-60s/mean of 0.4, IDC60 of 490–3,600, and lag-1 of 0.93. They are outside on all four.
   - The amplitude alone is not unrealistic. Azure 2024 code swings 9.5× (p95/p5 of window rates) over a week, against a median 4.6× (p95 26×) peak/base in a dev6 diurnal task. The problem is that the swing happens about 144× faster than a 24-h cycle.
5. **Above 100 req/s there is no real data to compare against.** 20 of the 53 dev6 windows run above 100 req/s, up to 683 req/s. The fastest real window in the downloaded data runs at 87 req/s (Azure LLM 2024).
6. **Below 10 req/s the synthetic traffic is "inside", but that verdict is weak.**
   - There are few synthetic windows here: dev6 has 1 below 1 req/s and 6 at 1–10; data/v2 has 23 at 1–10.
   - The real band at these rates is very wide, because the real families differ a lot from one another.
   - Synthetic steady and diurnal low-rate windows have **no** gaps of 12 s or more. Real 1–3 req/s windows have them 33% of the time. So the low-rate tasks match the smooth real streams (Azure 2024 off-peak, BurstGPT, Mooncake) and leave out the gap-rich ones (Azure 2023 code, busy Azure Functions).

## Data

### Synthetic traces

- **Task files.**
  - `results/v2/tuning/dev6/tasks.jsonl` in the generator worktree (branch `v2-redesign-gen`, HEAD `78219d8`). Round 6 (arm B) was **still being written** during this analysis, so I used a snapshot taken partway through: 53 tasks, sha256 `2f6bdd7b…5dcfaef8`, kept as a local snapshot file (not committed).
  - `data/v2/tasks.jsonl` (Amendment A): 96 tasks, sha256 `3733a7c7…6b7609`.
- **Tasks used: all of them.** That is 53 + 96 = 149, covering every shape × profile × low- and high-rate combination present. No subsampling was needed.
- **Seeds.** Dev seeds only: `derive_seed(task_id, "dev", 0)`. For every task, the script asserts that this equals the stored `dev_seed`. No oracle, validation or held-out seed was read or used.
- **Trace construction.** `capacitybench.traffic.arrivals(TrafficSpec(**task["traffic"]), dev_seed, warmup_s=60)`. Only the measured part, [0, horizon), is analysed; the warm-up is dropped. This gives one window per task: 600 s for dev6, 300 s for data/v2.
- **Comparison window length.** data/v2 traces are 300 s, so a 600-s window cannot be cut from them. They are compared against real **300-s windows**, the two halves of each sampled real 600-s window. dev6 is compared against real 600-s windows.

### Real traces

All in a local folder of downloaded public traces (not committed). Windows are non-overlapping, aligned to each stream's first arrival, and empty windows are dropped.

| Family | Streams | Windows used (600 s) | Notes |
|---|---|---|---|
| Azure LLM 2023 | code, conv (about 1 h each) | 10 (all) | 7-digit fractional timestamps |
| Azure LLM 2024 | code, conv (1 week each) | 300 (150 per stream, of 1,007) | Seek-sampled at random byte offsets: only the TIMESTAMP field of lines inside the sampled windows is parsed, and the 0.7–1.1 GB files are never read in full |
| Mooncake | conversation, toolagent (about 1 h each) | 10 (all) | Timestamps quantised to 3 s. Statistics that need finer resolution (CV, IDC1, peak1, lag1, IAT shares) are set to NaN |
| BurstGPT_1 | 4 substreams (ChatGPT and GPT-4, API and conversation logs), 61 days | 1,000 (at most 250 per substream) | Timestamps are whole seconds, so each gets seeded U[0, 1) jitter to break ties |
| Azure Functions 2021 | 367 per-function streams, 14 days | 3,966 (at most 20 per function) | Arrival = `end_timestamp − duration`. These are serverless function invocations, not inference |

Real windows per rate class (600 s): <1 req/s: 4,834; 1–10: 159; 10–100: 293, of which **289 are Azure LLM 2024**; >100: **0**.

## Method

These statistics are computed for each window, the same way for both sources (`wstats` in `extract.py`):

- **Inter-arrival CV** (needs at least 3 arrivals).
- **IDC**, the index of dispersion of counts (variance over mean of bin counts), for 1, 10 and 60 s bins.
- **Gaps** are internal inter-arrival times. From them:
  - the share of inter-arrival times of at least 12, 30 and 60 s;
  - the number of gaps of at least 12 s per window;
  - the fraction of the window spent in gaps of at least 12 s;
  - the pooled distribution of gap lengths, for gaps of at least 12 s.
- **Peak-1s/mean and peak-10s/mean.** I added peak-60s/mean and min-60s/mean to measure slow swings inside a window.
- **Lag-1 autocorrelation** of the 1-s counts.
- **Rate classes** use the window mean rate: <1, 1–10, 10–100 and >100 req/s.
- **Envelope and verdict.**
  - `in` is the share of synthetic windows inside the pooled real p5–p95.
  - The verdict is "inside" when `in` is at least 0.8, "partly outside" when it is 0.2–0.8, and "outside" below 0.2.
  - It is "not represented" when the class has fewer than 10 real windows.
- **W1** is the 1-Wasserstein distance between the synthetic and real window distributions. It is on a log10 scale for CV, IDC and the peak ratios, and raw otherwise.
- **The `real-real W1` yardstick** is the largest W1 between two real families that each have at least 10 windows in the class. It shows how far apart real sources already are. In the 10–100 class at 600 s it does not exist, because only one family is there.

## Results, 600-s windows (dev6 vs real)

### Rate class 10–100 req/s

26 synthetic windows; 293 real (289 Azure LLM 2024).

| statistic | real median [p5, p95] | dev6 median [p5, p95] | in | W1 | verdict |
|---|---|---|---|---|---|
| inter-arrival CV | 1.68 [1.11, 2.04] | 1.27 [0.99, 50] | 0.38 | 0.47 | partly outside |
| IDC 1 s | 1.48 [1.06, 1.99] | 14.3 [1.02, 108] | 0.12 | 0.94 | outside |
| IDC 10 s | 4.53 [1.67, 8.64] | 134 [0.80, 963] | 0.00 | 1.33 | outside |
| IDC 60 s | 9.96 [2.56, 24.8] | 780 [0.56, 3873] | 0.00 | 1.65 | outside |
| share of IATs ≥ 12 s | 0 [0, 0] | 0 [0, 6.1e-4] | 0.65 | 1.4e-4 | partly outside |
| gaps ≥ 12 s per window | 0 [0, 0] | 0 [0, 13.2] | 0.65 | 3.00 | partly outside |
| time in gaps ≥ 12 s | 0 [0, 0] | 0 [0, 0.59] | 0.65 | 0.15 | partly outside |
| peak-1s / mean | 1.57 [1.41, 2.13] | 2.12 [1.40, 4.79] | 0.38 | 0.17 | partly outside |
| peak-10s / mean | 1.21 [1.11, 1.48] | 1.72 [1.09, 4.10] | 0.15 | 0.18 | outside |
| peak-60s / mean | 1.09 [1.04, 1.21] | 1.63 [1.02, 3.44] | 0.08 | 0.20 | outside |
| min-60s / mean | 0.90 [0.79, 0.95] | 0.38 [6e-4, 0.98] | 0.00 | 0.48 | outside |
| lag-1 autocorr | 0.29 [−0.01, 0.49] | 0.93 [−0.03, 0.97] | 0.19 | 0.43 | outside |

Share inside the real p5–p95, by shape (10–100 req/s, 600 s):

| shape | n | CV | IDC1 | IDC10 | IDC60 | gaps ≥ 12 s | peak10 | peak60 | min60 | lag1 |
|---|---|---|---|---|---|---|---|---|---|---|
| steady | 7 | 0.00 | 0.43 | 0.00 | 0.00 | 1.00 | 0.57 | 0.29 | 0.00 | 0.71 |
| diurnal | 10 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| burst | 9 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Each shape misses in its own direction:
- Steady is too smooth: CV 1.0 and IDC10 about 1, against real 1.7 and 4.5.
- Diurnal has too much slow swing.
- Burst is outside on every statistic.

### Rate class 1–10 req/s

6 synthetic windows; 159 real. The real windows come from Azure Functions (83), BurstGPT (45), Azure LLM 2024 (11), Azure LLM 2023 (10) and Mooncake (10).

Every statistic is "inside", but the real band is wide; for example, the real IDC10 band is [0.23, 85]. The synthetic medians sit at the smooth end:

| | IDC10 median | gaps ≥ 12 s | lag-1 |
|---|---|---|---|
| synthetic | 1.17 | 0 in every window | 0.05 |
| real | 5.37 | 0 (p95: 8) | 0.36 |

The W1 values (for example 0.64 for IDC10) are below the real-real W1 (0.87). By this yardstick the synthetic windows are no further from the real pool than one real family is from another.

### Rate class <1 req/s

1 synthetic window (a low-rate diurnal task at 0.7 req/s); 4,834 real windows. It is "inside" on everything except peak-1s and peak-10s. Those two real values are dominated by windows holding only a handful of requests: when the real windows are restricted to those with at least 20 requests, all statistics are inside. One window is not evidence either way.

### Rate class >100 req/s

20 synthetic windows; 0 real. **Not represented.** The synthetic windows here are 7 steady, 6 diurnal and 7 burst.
- Steady and diurnal behave as at 10–100 req/s.
- Burst windows have a median of 7 gaps of at least 12 s, and spend 23% of the window in them.

## Results, 300-s windows (data/v2 vs real)

The picture matches 600 s (Appendix A).
- **10–100 req/s** (67 synthetic windows, 591 real): outside on IDC 1, 10 and 60 s and on peak-10s, peak-60s and min-60s; partly outside on CV, the gap statistics and lag-1.
- **1–10 req/s** (23 synthetic, 298 real):
  - Inside on the gap shares, peak ratios and gap counts.
  - Partly outside (0.78 inside) on CV, IDC and lag-1. The cause is 5 burst windows at 5–10 req/s, which have CV 13, IDC60 526 and lag-1 0.92.
- **>100 req/s:** 6 synthetic steady and diurnal windows, not represented.

data/v2 diurnal peak/base ratios are narrow, 3.3–4.9×, against 2.5–36× in dev6.

## Joint distribution: rate vs gap prevalence

600-s windows. The counts columns show windows with 0 / 1 / 2–3 / 4+ internal gaps of at least 12 s.

| rate (req/s) | real windows: 0 / 1 / 2–3 / 4+ | real share with a gap ≥ 12 s | real share with a gap ≥ 30 s | dev6 windows: 0 / 1 / 2–3 / 4+ | dev6 share with a gap ≥ 12 s | dev6 share with a gap ≥ 30 s | dev6 shapes with a gap |
|---|---|---|---|---|---|---|---|
| <0.1 | 1897 / 592 / 528 / 1240 | 0.55 | 0.53 | – | – | – | – |
| 0.1–1 | 140 / 56 / 51 / 330 | 0.76 | 0.54 | 0 / 1 / 0 / 0 | 1.00 | 0.00 | diurnal 1 |
| 1–3 | 65 / 6 / 10 / 16 | 0.33 | 0.25 | 5 / 0 / 0 / 0 | 0.00 | 0.00 | – |
| 3–10 | 55 / 1 / 3 / 3 | 0.11 | 0.10 | 1 / 0 / 0 / 0 | 0.00 | 0.00 | – |
| 10–30 | 64 / 0 / 0 / 0 | **0.00** | 0.00 | 4 / 0 / 0 / 2 | 0.33 | 0.33 | burst 2 |
| 30–100 | 229 / 0 / 0 / 0 | **0.00** | 0.00 | 13 / 0 / 1 / 6 | 0.35 | 0.25 | burst 7 |
| 100–300 | – | – | – | 8 / 0 / 0 / 4 | 0.33 | 0.17 | burst 4 |
| ≥300 | – | – | – | 5 / 0 / 1 / 2 | 0.38 | 0.25 | burst 3 |

The same table for 300-s windows (data/v2):

| rate (req/s) | real share with a gap ≥ 12 s | data/v2 windows: 0 / 1 / 2–3 / 4+ | data/v2 share with a gap ≥ 12 s |
|---|---|---|---|
| 3–10 | 0.10 | 18 / 0 / 1 / 4 | 0.22 (5 bursts) |
| 10–30 | **0.00** (133 windows) | 12 / 0 / 1 / 23 | 0.67 (24 bursts) |
| 30–100 | **0.00** (458 windows) | 28 / 0 / 0 / 3 | 0.10 (3 bursts) |

The real data falls off monotonically: gaps are common at <1 req/s, rarer at 1–10 and absent from 10 req/s up. This confirms the earlier finding, "aggregated high-rate streams never idle ≥ 12 s; low-rate streams are gap-rich", on a larger window sample. **The synthetic generator breaks this relationship for every burst task, and only for burst tasks.**

## Gap lengths (gaps ≥ 12 s, pooled)

| W | class | source | number of gaps | p25 | p50 | p75 | p90 | max |
|---|---|---|---|---|---|---|---|---|
| 600 | <1 | real | 15,592 | 19.5 | 38.5 | 78 | 132 | 600 |
| 600 | 1–10 | real | 168 | 16.2 | 25.2 | 40.1 | 63.2 | 246 |
| 600 | 10–100 | real | **0** | – | – | – | – | – |
| 600 | 10–100 | dev6 | 78 | 15.4 | 21.9 | 31.1 | 44.4 | 315 |
| 600 | >100 | dev6 | 46 | 14.9 | 17.3 | 34.5 | 57.6 | 74 |
| 300 | 10–100 | data/v2 | 155 | 14.7 | 20.4 | 27.1 | 34.0 | 69 |

W1 between the burst-window gap lengths and real gap lengths, on log10 seconds:

| W | against real 1–10 req/s | against real <1 req/s |
|---|---|---|
| 600 | 0.081 | 0.260 |
| 300 | 0.083 | 0.241 |

Synthetic gaps are a bit shorter than real low-rate gaps, and have a thinner tail. Real <1 req/s gaps reach minutes, and Shahrad ATC'20 reports idle times of minutes to hours.

## Window-rate coverage

| source | p5 | p50 | p95 | max (req/s) |
|---|---|---|---|---|
| Azure Functions 2021 | 0.002 | 0.003 | 0.36 | 18 |
| BurstGPT | 0.002 | 0.03 | 0.91 | 8.9 |
| Azure LLM 2023 | 1.7 | 4.2 | 6.8 | 6.9 |
| Mooncake | 3.0 | 4.7 | 7.0 | 7.0 |
| Azure LLM 2024 | 12 | 50 | 77 | 87 |
| dev6 | 2.2 | 80 | 525 | 683 |
| data/v2 (300 s) | 5.0 | 21 | 102 | 111 |

The dev6 rate distribution is centred an order of magnitude above all the real data, apart from Azure LLM 2024.

## Verdict by shape

| shape | below 10 req/s | 10–100 req/s | above 100 req/s |
|---|---|---|---|
| steady (Poisson) | inside, at the smooth end; no gaps, unlike the gap-rich real streams | **outside, too smooth**: CV 1 against 1.7; IDC10 1 against 4.5; IDC60 0.6 against 10 | not represented |
| diurnal | inside (n is small) | **outside, too much swing inside 10 min**: IDC60 about 500–700 against 10; min-60s/mean 0.4 against 0.9; lag-1 0.93 against 0.29. CV is inside | not represented |
| burst | data/v2 at 5–10 req/s: partly outside (CV, IDC and lag-1 far above real) | **outside on every statistic**; 100% of windows have gaps of 12 s or more, where real has 0% | not represented, but the same structure persists up to 472 req/s |

## Caveats

- **The real 10–100 req/s class is one service.** Azure LLM 2024 supplies 289 of the 293 windows, so "outside" there means outside one big Azure tenant mix, not outside every high-rate endpoint. A dedicated single-tenant batch endpoint could plausibly be burstier than Azure's aggregate. These data do not show one, though.
- **Nothing above 100 req/s.** Superposing more independent tenants pushes a stream toward Poisson (Palm–Khintchine), so real streams above 100 req/s would be expected to be even less gap-prone. That is an extrapolation, not a measurement.
- **The pooled real envelope is lenient** in the <1 and 1–10 classes, because those families differ widely. Read "inside" there as "not refuted", not "validated".
- **Real windows below 1 req/s are mostly near-empty:** the Azure Functions median is 2 requests per window. A sensitivity run on real windows with at least 20 requests is in Appendix A. It changes the <1 req/s class only; 1–10 and 10–100 are unaffected.
- **Timestamp limits.** Azure Functions arrivals are derived as end − duration. BurstGPT is integer-second and dejittered. Mooncake is quantised to 3 s, and its fine-scale statistics are excluded. Azure 2023 and Mooncake cover only about 1 h each.
- **Synthetic sample size.** dev6 is a partial round (53 of a planned 96). Each task gets one dev-seed window. For a Poisson-driven generator, variation between tasks dominates variation between seeds, so this matters little.
- **Sampling.** Real window sampling used the analysis RNG `default_rng(20261223)`, which has nothing to do with CapacityBench seeds.

## Implications (for discussion; nothing has been changed)

- To be realistic, a burst task's rate needs to sit where real on/off traffic actually occurs: in these data, at most about 5–9 req/s. Two other options:
  - label high-rate bursts as a deliberate stress or adversarial scenario, not "realistic";
  - make the base rate between bursts high enough that gaps under 12 s dominate.
- The burst gap lengths (median about 20 s) are already close to real low-rate gap lengths, so the gap-length draw itself needs little change.
- Steady could use an overdispersed renewal or MMPP process with CV of about 1.5–2 and IDC10 of about 3–8, matching Azure 2024 at 10–100 req/s.
- Diurnal at 600 s should keep the swing within one window near real levels (peak-60s/mean about 1.1, min-60s/mean about 0.85–0.95), or state openly that it is a time-compressed day.

## Reproduction

Scripts (now committed under `scripts/` in this round's folder; the repo was not modified during the analysis):
- `extract.py`: builds per-window statistics for real and synthetic traces and writes `out/windows.jsonl` and `out/gaps.jsonl`.
- `report.py`: builds the tables from those, writing `out/tables.md`.
- Outputs: `out/{windows.jsonl,gaps.jsonl,tables.md}` in a local scratch folder (not committed); logs `extract.log` and `report.log` alongside.

Exact commands, as run at the time (local paths replaced by placeholders; the portable form is in `scripts/README.md`):

```bash
mkdir -p snap && cp <generator-worktree>/results/v2/tuning/dev6/tasks.jsonl snap/dev6_tasks.jsonl
shasum -a 256 snap/dev6_tasks.jsonl <generator-worktree>/data/v2/tasks.jsonl
DEV6_SNAPSHOT=snap/dev6_tasks.jsonl \
  <venv>/bin/python -I extract.py <downloaded-traces-dir> <generator-worktree> out > extract.log 2>&1   # about 43 s wall
<venv>/bin/python -I report.py out > report.log 2>&1
```

Notes on the commands:
- `-I` (isolated mode) ignores `PYTHONPATH`, so `extract.py` puts the worktree path, its second argument, onto `sys.path` itself.
- The venv has numpy 2.4.6 and pydantic, but no pandas or scipy. The CSV parsing and W1 are therefore hand-written.

---

## Appendix A: full generated tables (`out/tables.md`)


### Window counts, W = 600 s (non-empty windows)

| family | <1 | 1-10 | 10-100 | >100 | total |
|---|---|---|---|---|---|
| Azure Functions 2021 | 3879 | 83 | 4 | 0 | 3966 |
| Azure LLM 2023 | 0 | 10 | 0 | 0 | 10 |
| Azure LLM 2024 | 0 | 11 | 289 | 0 | 300 |
| BurstGPT | 955 | 45 | 0 | 0 | 1000 |
| Mooncake (3-s quantised) | 0 | 10 | 0 | 0 | 10 |
| dev6 (v2b round 6) | 1 | 6 | 26 | 20 | 53 |

### Window counts, W = 300 s (non-empty windows)

| family | <1 | 1-10 | 10-100 | >100 | total |
|---|---|---|---|---|---|
| Azure Functions 2021 | 5632 | 152 | 11 | 0 | 5795 |
| Azure LLM 2023 | 1 | 19 | 0 | 0 | 20 |
| Azure LLM 2024 | 0 | 21 | 579 | 0 | 600 |
| BurstGPT | 1717 | 86 | 1 | 0 | 1804 |
| Mooncake (3-s quantised) | 0 | 20 | 0 | 0 | 20 |
| data/v2 (Amendment A) | 0 | 23 | 67 | 6 | 96 |

### dev6 (v2b round 6) vs real, W = 600 s

Cells: median [p5, p95]. `in` = share of synthetic windows inside the pooled real [p5, p95]. W1 is on log10 for CV, IDC and peak ratios, raw otherwise. `real-real W1` = the largest W1 between two real families that each have >= 10 windows in the class (a yardstick for how far apart real sources already are).


**Rate class <1 req/s** — synthetic n = 1, real n = 4834 (real families: Azure Functions 2021 3879, BurstGPT 955)

| statistic | real | synthetic | in | W1 | real-real W1 | verdict |
|---|---|---|---|---|---|---|
| inter-arrival CV | 0.81 [7.6e-05, 3.49] | 1.11 [1.11, 1.11] | 1.00 | 0.84 | 0.89 | inside |
| IDC 1 s | 1.00 [0.95, 3.99] | 0.99 [0.99, 0.99] | 1.00 | 0.09 | 0.07 | inside |
| IDC 10 s | 0.98 [0.78, 7.87] | 1.59 [1.59, 1.59] | 1.00 | 0.28 | 0.09 | inside |
| IDC 60 s | 0.90 [0.36, 13.2] | 5.57 [5.57, 5.57] | 1.00 | 0.80 | 0.08 | inside |
| share of IATs >= 12 s | 0.75 [0.00, 1.00] | 2.5e-03 [2.5e-03, 2.5e-03] | 1.00 | 0.59 | 0.07 | inside |
| share of IATs >= 30 s | 0.50 [0.00, 1.00] | 0.00 [0.00, 0.00] | 1.00 | 0.51 | 0.17 | inside |
| share of IATs >= 60 s | 0.22 [0.00, 1.00] | 0.00 [0.00, 0.00] | 1.00 | 0.42 | 0.22 | inside |
| gaps >= 12 s per window | 1.00 [0.00, 14.0] | 1.00 [1.00, 1.00] | 1.00 | 3.07 | 3.62 | inside |
| time in gaps >= 12 s (frac) | 0.23 [0.00, 0.92] | 0.03 [0.03, 0.03] | 1.00 | 0.35 | 0.17 | inside |
| peak-1s / mean | 200 [11.7, 600] | 5.87 [5.87, 5.87] | 0.00 | 1.46 | 0.63 | outside |
| peak-10s / mean | 30.0 [2.90, 60.0] | 2.20 [2.20, 2.20] | 0.00 | 0.99 | 0.48 | outside |
| peak-60s / mean | 5.00 [1.35, 10.0] | 1.56 [1.56, 1.56] | 1.00 | 0.49 | 0.27 | inside |
| min-60s / mean | 0.00 [0.00, 0.62] | 0.51 [0.51, 0.51] | 1.00 | 0.48 | 0.11 | inside |
| lag-1 autocorr, 1-s counts | -2.4e-03 [-0.04, 0.40] | 0.07 [0.07, 0.07] | 1.00 | 0.10 | 0.04 | inside |

**Rate class 1-10 req/s** — synthetic n = 6, real n = 159 (real families: Azure Functions 2021 83, BurstGPT 45, Azure LLM 2024 11, Azure LLM 2023 10, Mooncake (3-s quantised) 10)

| statistic | real | synthetic | in | W1 | real-real W1 | verdict |
|---|---|---|---|---|---|---|
| inter-arrival CV | 1.09 [0.60, 9.81] | 1.00 [0.98, 1.11] | 1.00 | 0.28 | 0.53 | inside |
| IDC 1 s | 1.64 [0.39, 15.7] | 1.05 [0.96, 1.24] | 1.00 | 0.42 | 0.63 | inside |
| IDC 10 s | 5.37 [0.23, 85.3] | 1.17 [0.86, 4.11] | 1.00 | 0.64 | 0.87 | inside |
| IDC 60 s | 14.0 [0.42, 379] | 1.24 [0.65, 19.0] | 1.00 | 0.74 | 1.22 | inside |
| share of IATs >= 12 s | 0.00 [0.00, 5.7e-03] | 0.00 [0.00, 0.00] | 1.00 | 1.1e-03 | 2.2e-03 | inside |
| share of IATs >= 30 s | 0.00 [0.00, 2.4e-03] | 0.00 [0.00, 0.00] | 1.00 | 4.1e-04 | 1.2e-03 | inside |
| share of IATs >= 60 s | 0.00 [0.00, 1.0e-03] | 0.00 [0.00, 0.00] | 1.00 | 1.3e-04 | 7.1e-04 | inside |
| gaps >= 12 s per window | 0.00 [0.00, 8.00] | 0.00 [0.00, 0.00] | 1.00 | 1.06 | 3.30 | inside |
| time in gaps >= 12 s (frac) | 0.00 [0.00, 0.41] | 0.00 [0.00, 0.00] | 1.00 | 0.06 | 0.29 | inside |
| peak-1s / mean | 4.14 [2.04, 29.6] | 3.61 [2.98, 5.39] | 1.00 | 0.22 | 0.46 | inside |
| peak-10s / mean | 1.89 [1.24, 9.59] | 1.54 [1.43, 1.97] | 1.00 | 0.19 | 0.32 | inside |
| peak-60s / mean | 1.44 [1.08, 5.71] | 1.19 [1.11, 1.58] | 1.00 | 0.13 | 0.24 | inside |
| min-60s / mean | 0.56 [0.00, 0.90] | 0.83 [0.48, 0.92] | 0.83 | 0.29 | 0.54 | inside |
| lag-1 autocorr, 1-s counts | 0.36 [-0.31, 0.93] | 0.05 [-0.04, 0.28] | 1.00 | 0.30 | 0.33 | inside |

**Rate class 10-100 req/s** — synthetic n = 26, real n = 293 (real families: Azure LLM 2024 289, Azure Functions 2021 4)

| statistic | real | synthetic | in | W1 | real-real W1 | verdict |
|---|---|---|---|---|---|---|
| inter-arrival CV | 1.68 [1.11, 2.04] | 1.27 [0.99, 50.0] | 0.38 | 0.47 | – | partly outside |
| IDC 1 s | 1.48 [1.06, 1.99] | 14.3 [1.02, 108] | 0.12 | 0.94 | – | outside |
| IDC 10 s | 4.53 [1.67, 8.64] | 134 [0.80, 963] | 0.00 | 1.33 | – | outside |
| IDC 60 s | 9.96 [2.56, 24.8] | 780 [0.56, 3873] | 0.00 | 1.65 | – | outside |
| share of IATs >= 12 s | 0.00 [0.00, 0.00] | 0.00 [0.00, 6.1e-04] | 0.65 | 1.4e-04 | – | partly outside |
| share of IATs >= 30 s | 0.00 [0.00, 0.00] | 0.00 [0.00, 2.2e-04] | 0.73 | 3.6e-05 | – | partly outside |
| share of IATs >= 60 s | 0.00 [0.00, 0.00] | 0.00 [0.00, 2.8e-05] | 0.92 | 3.4e-06 | – | inside |
| gaps >= 12 s per window | 0.00 [0.00, 0.00] | 0.00 [0.00, 13.2] | 0.65 | 3.00 | – | partly outside |
| time in gaps >= 12 s (frac) | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.59] | 0.65 | 0.15 | – | partly outside |
| peak-1s / mean | 1.57 [1.41, 2.13] | 2.12 [1.40, 4.79] | 0.38 | 0.17 | – | partly outside |
| peak-10s / mean | 1.21 [1.11, 1.48] | 1.72 [1.09, 4.10] | 0.15 | 0.18 | – | outside |
| peak-60s / mean | 1.09 [1.04, 1.21] | 1.63 [1.02, 3.44] | 0.08 | 0.20 | – | outside |
| min-60s / mean | 0.90 [0.79, 0.95] | 0.38 [6.4e-04, 0.98] | 0.00 | 0.48 | – | outside |
| lag-1 autocorr, 1-s counts | 0.29 [-5.6e-03, 0.49] | 0.93 [-0.03, 0.97] | 0.19 | 0.43 | – | outside |

**Rate class >100 req/s** — synthetic n = 20, real n = 0

| statistic | real | synthetic | in | W1 | real-real W1 | verdict |
|---|---|---|---|---|---|---|
| inter-arrival CV | – (n=0) | 1.34 [1.00, 91.0] | – | – | – | not represented |
| IDC 1 s | – (n=0) | 62.3 [0.90, 529] | – | – | – | not represented |
| IDC 10 s | – (n=0) | 614 [0.72, 4773] | – | – | – | not represented |
| IDC 60 s | – (n=0) | 3566 [0.61, 20212] | – | – | – | not represented |
| share of IATs >= 12 s | – (n=0) | 0.00 [0.00, 7.1e-05] | – | – | – | not represented |
| share of IATs >= 30 s | – (n=0) | 0.00 [0.00, 3.4e-05] | – | – | – | not represented |
| share of IATs >= 60 s | – (n=0) | 0.00 [0.00, 1.4e-05] | – | – | – | not represented |
| gaps >= 12 s per window | – (n=0) | 0.00 [0.00, 9.05] | – | – | – | not represented |
| time in gaps >= 12 s (frac) | – (n=0) | 0.00 [0.00, 0.37] | – | – | – | not represented |
| peak-1s / mean | – (n=0) | 1.89 [1.13, 3.23] | – | – | – | not represented |
| peak-10s / mean | – (n=0) | 1.72 [1.04, 2.99] | – | – | – | not represented |
| peak-60s / mean | – (n=0) | 1.65 [1.01, 2.61] | – | – | – | not represented |
| min-60s / mean | – (n=0) | 0.34 [0.00, 0.99] | – | – | – | not represented |
| lag-1 autocorr, 1-s counts | – (n=0) | 0.97 [-0.04, 0.99] | – | – | – | not represented |

### data/v2 (Amendment A) vs real, W = 300 s

Cells: median [p5, p95]. `in` = share of synthetic windows inside the pooled real [p5, p95]. W1 is on log10 for CV, IDC and peak ratios, raw otherwise. `real-real W1` = the largest W1 between two real families that each have >= 10 windows in the class (a yardstick for how far apart real sources already are).


**Rate class 1-10 req/s** — synthetic n = 23, real n = 298 (real families: Azure Functions 2021 152, BurstGPT 86, Azure LLM 2024 21, Mooncake (3-s quantised) 20, Azure LLM 2023 19)

| statistic | real | synthetic | in | W1 | real-real W1 | verdict |
|---|---|---|---|---|---|---|
| inter-arrival CV | 1.09 [0.59, 7.94] | 1.16 [0.98, 14.1] | 0.78 | 0.16 | 0.52 | partly outside |
| IDC 1 s | 1.43 [0.36, 14.4] | 1.90 [0.89, 27.4] | 0.78 | 0.22 | 0.68 | partly outside |
| IDC 10 s | 3.19 [0.15, 71.3] | 10.3 [0.92, 236] | 0.78 | 0.41 | 1.03 | partly outside |
| IDC 60 s | 5.16 [0.13, 249] | 54.8 [0.35, 670] | 0.78 | 0.55 | 1.13 | partly outside |
| share of IATs >= 12 s | 0.00 [0.00, 7.6e-03] | 0.00 [0.00, 3.6e-03] | 1.00 | 5.8e-04 | 1.9e-03 | inside |
| share of IATs >= 30 s | 0.00 [0.00, 2.8e-03] | 0.00 [0.00, 7.4e-04] | 1.00 | 3.2e-04 | 1.0e-03 | inside |
| share of IATs >= 60 s | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.96 | 7.5e-05 | 4.3e-04 | inside |
| gaps >= 12 s per window | 0.00 [0.00, 4.00] | 0.00 [0.00, 6.00] | 0.83 | 0.85 | 1.63 | inside |
| time in gaps >= 12 s (frac) | 0.00 [0.00, 0.39] | 0.00 [0.00, 0.55] | 0.78 | 0.06 | 0.25 | partly outside |
| peak-1s / mean | 3.77 [1.94, 17.4] | 2.68 [2.04, 6.22] | 1.00 | 0.17 | 0.39 | inside |
| peak-10s / mean | 1.66 [1.18, 6.69] | 1.69 [1.22, 4.65] | 1.00 | 0.06 | 0.26 | inside |
| peak-60s / mean | 1.21 [1.04, 3.06] | 1.52 [1.05, 2.65] | 0.96 | 0.05 | 0.16 | inside |
| min-60s / mean | 0.77 [0.00, 0.96] | 0.56 [4.1e-03, 0.96] | 0.87 | 0.09 | 0.40 | inside |
| lag-1 autocorr, 1-s counts | 0.25 [-0.38, 0.81] | 0.50 [-0.01, 0.92] | 0.78 | 0.19 | 0.41 | partly outside |

**Rate class 10-100 req/s** — synthetic n = 67, real n = 591 (real families: Azure LLM 2024 579, Azure Functions 2021 11, BurstGPT 1)

| statistic | real | synthetic | in | W1 | real-real W1 | verdict |
|---|---|---|---|---|---|---|
| inter-arrival CV | 1.67 [1.10, 2.04] | 1.27 [0.99, 21.8] | 0.33 | 0.44 | 0.41 | partly outside |
| IDC 1 s | 1.39 [1.00, 2.01] | 16.6 [0.94, 82.6] | 0.15 | 0.89 | 0.41 | outside |
| IDC 10 s | 3.91 [1.33, 8.58] | 156 [0.84, 726] | 0.03 | 1.27 | 0.61 | outside |
| IDC 60 s | 6.40 [1.01, 22.7] | 494 [0.41, 2001] | 0.09 | 1.47 | 0.85 | outside |
| share of IATs >= 12 s | 0.00 [0.00, 0.00] | 0.00 [0.00, 1.6e-03] | 0.60 | 4.5e-04 | 0.00 | partly outside |
| share of IATs >= 30 s | 0.00 [0.00, 0.00] | 0.00 [0.00, 3.5e-04] | 0.72 | 8.5e-05 | 0.00 | partly outside |
| share of IATs >= 60 s | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.99 | 1.9e-06 | 0.00 | inside |
| gaps >= 12 s per window | 0.00 [0.00, 0.00] | 0.00 [0.00, 7.00] | 0.60 | 2.31 | 0.00 | partly outside |
| time in gaps >= 12 s (frac) | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.56] | 0.60 | 0.17 | 0.00 | partly outside |
| peak-1s / mean | 1.51 [1.37, 2.03] | 2.11 [1.34, 5.62] | 0.33 | 0.24 | 0.02 | partly outside |
| peak-10s / mean | 1.18 [1.09, 1.43] | 1.68 [1.07, 4.53] | 0.10 | 0.26 | 0.01 | outside |
| peak-60s / mean | 1.07 [1.02, 1.16] | 1.59 [1.01, 2.75] | 0.13 | 0.19 | 0.01 | outside |
| min-60s / mean | 0.93 [0.84, 0.98] | 0.51 [1.2e-03, 0.99] | 0.12 | 0.49 | 0.06 | outside |
| lag-1 autocorr, 1-s counts | 0.26 [-0.04, 0.49] | 0.93 [-0.03, 0.96] | 0.22 | 0.44 | 0.10 | partly outside |

**Rate class >100 req/s** — synthetic n = 6, real n = 0

| statistic | real | synthetic | in | W1 | real-real W1 | verdict |
|---|---|---|---|---|---|---|
| inter-arrival CV | – (n=0) | 1.00 [1.00, 1.21] | – | – | – | not represented |
| IDC 1 s | – (n=0) | 1.02 [0.94, 17.6] | – | – | – | not represented |
| IDC 10 s | – (n=0) | 1.09 [0.99, 165] | – | – | – | not represented |
| IDC 60 s | – (n=0) | 0.54 [0.08, 861] | – | – | – | not represented |
| share of IATs >= 12 s | – (n=0) | 0.00 [0.00, 0.00] | – | – | – | not represented |
| share of IATs >= 30 s | – (n=0) | 0.00 [0.00, 0.00] | – | – | – | not represented |
| share of IATs >= 60 s | – (n=0) | 0.00 [0.00, 0.00] | – | – | – | not represented |
| gaps >= 12 s per window | – (n=0) | 0.00 [0.00, 0.00] | – | – | – | not represented |
| time in gaps >= 12 s (frac) | – (n=0) | 0.00 [0.00, 0.00] | – | – | – | not represented |
| peak-1s / mean | – (n=0) | 1.31 [1.27, 1.78] | – | – | – | not represented |
| peak-10s / mean | – (n=0) | 1.06 [1.05, 1.52] | – | – | – | not represented |
| peak-60s / mean | – (n=0) | 1.01 [1.00, 1.45] | – | – | – | not represented |
| min-60s / mean | – (n=0) | 0.99 [0.63, 1.00] | – | – | – | not represented |
| lag-1 autocorr, 1-s counts | – (n=0) | 0.02 [-0.08, 0.74] | – | – | – | not represented |

### dev6 (v2b round 6) vs real, W = 600 s — sensitivity: real windows with >= 20 requests only

Cells: median [p5, p95]. `in` = share of synthetic windows inside the pooled real [p5, p95]. W1 is on log10 for CV, IDC and peak ratios, raw otherwise. `real-real W1` = the largest W1 between two real families that each have >= 10 windows in the class (a yardstick for how far apart real sources already are).


**Rate class <1 req/s** — synthetic n = 1, real n = 972 (real families: Azure Functions 2021 570, BurstGPT 402)

| statistic | real | synthetic | in | W1 | real-real W1 | verdict |
|---|---|---|---|---|---|---|
| inter-arrival CV | 1.26 [0.54, 5.10] | 1.11 [1.11, 1.11] | 1.00 | 0.25 | 0.24 | inside |
| IDC 1 s | 1.08 [0.67, 11.7] | 0.99 [0.99, 0.99] | 1.00 | 0.25 | 0.25 | inside |
| IDC 10 s | 1.61 [0.33, 20.7] | 1.59 [1.59, 1.59] | 1.00 | 0.47 | 0.45 | inside |
| IDC 60 s | 2.75 [0.19, 45.0] | 5.57 [5.57, 5.57] | 1.00 | 0.69 | 0.49 | inside |
| share of IATs >= 12 s | 0.08 [0.00, 0.65] | 2.5e-03 [2.5e-03, 2.5e-03] | 1.00 | 0.18 | 0.07 | inside |
| share of IATs >= 30 s | 0.02 [0.00, 0.33] | 0.00 [0.00, 0.00] | 1.00 | 0.07 | 0.03 | inside |
| share of IATs >= 60 s | 0.00 [0.00, 0.10] | 0.00 [0.00, 0.00] | 1.00 | 0.02 | 0.01 | inside |
| gaps >= 12 s per window | 7.00 [0.00, 19.0] | 1.00 [1.00, 1.00] | 1.00 | 7.47 | 1.23 | inside |
| time in gaps >= 12 s (frac) | 0.46 [0.00, 0.90] | 0.03 [0.03, 0.03] | 1.00 | 0.41 | 0.07 | inside |
| peak-1s / mean | 23.1 [4.20, 150] | 5.87 [5.87, 5.87] | 1.00 | 0.62 | 0.29 | inside |
| peak-10s / mean | 5.00 [1.52, 28.7] | 2.20 [2.20, 2.20] | 1.00 | 0.43 | 0.25 | inside |
| peak-60s / mean | 2.01 [1.16, 10.0] | 1.56 [1.56, 1.56] | 1.00 | 0.23 | 0.16 | inside |
| min-60s / mean | 0.00 [0.00, 0.83] | 0.51 [0.51, 0.51] | 1.00 | 0.36 | 0.16 | inside |
| lag-1 autocorr, 1-s counts | 0.05 [-0.20, 0.54] | 0.07 [0.07, 0.07] | 1.00 | 0.17 | 0.15 | inside |

**Rate class 1-10 req/s** — synthetic n = 6, real n = 159 (real families: Azure Functions 2021 83, BurstGPT 45, Azure LLM 2024 11, Azure LLM 2023 10, Mooncake (3-s quantised) 10)

| statistic | real | synthetic | in | W1 | real-real W1 | verdict |
|---|---|---|---|---|---|---|
| inter-arrival CV | 1.09 [0.60, 9.81] | 1.00 [0.98, 1.11] | 1.00 | 0.28 | 0.53 | inside |
| IDC 1 s | 1.64 [0.39, 15.7] | 1.05 [0.96, 1.24] | 1.00 | 0.42 | 0.63 | inside |
| IDC 10 s | 5.37 [0.23, 85.3] | 1.17 [0.86, 4.11] | 1.00 | 0.64 | 0.87 | inside |
| IDC 60 s | 14.0 [0.42, 379] | 1.24 [0.65, 19.0] | 1.00 | 0.74 | 1.22 | inside |
| share of IATs >= 12 s | 0.00 [0.00, 5.7e-03] | 0.00 [0.00, 0.00] | 1.00 | 1.1e-03 | 2.2e-03 | inside |
| share of IATs >= 30 s | 0.00 [0.00, 2.4e-03] | 0.00 [0.00, 0.00] | 1.00 | 4.1e-04 | 1.2e-03 | inside |
| share of IATs >= 60 s | 0.00 [0.00, 1.0e-03] | 0.00 [0.00, 0.00] | 1.00 | 1.3e-04 | 7.1e-04 | inside |
| gaps >= 12 s per window | 0.00 [0.00, 8.00] | 0.00 [0.00, 0.00] | 1.00 | 1.06 | 3.30 | inside |
| time in gaps >= 12 s (frac) | 0.00 [0.00, 0.41] | 0.00 [0.00, 0.00] | 1.00 | 0.06 | 0.29 | inside |
| peak-1s / mean | 4.14 [2.04, 29.6] | 3.61 [2.98, 5.39] | 1.00 | 0.22 | 0.46 | inside |
| peak-10s / mean | 1.89 [1.24, 9.59] | 1.54 [1.43, 1.97] | 1.00 | 0.19 | 0.32 | inside |
| peak-60s / mean | 1.44 [1.08, 5.71] | 1.19 [1.11, 1.58] | 1.00 | 0.13 | 0.24 | inside |
| min-60s / mean | 0.56 [0.00, 0.90] | 0.83 [0.48, 0.92] | 0.83 | 0.29 | 0.54 | inside |
| lag-1 autocorr, 1-s counts | 0.36 [-0.31, 0.93] | 0.05 [-0.04, 0.28] | 1.00 | 0.30 | 0.33 | inside |

**Rate class 10-100 req/s** — synthetic n = 26, real n = 293 (real families: Azure LLM 2024 289, Azure Functions 2021 4)

| statistic | real | synthetic | in | W1 | real-real W1 | verdict |
|---|---|---|---|---|---|---|
| inter-arrival CV | 1.68 [1.11, 2.04] | 1.27 [0.99, 50.0] | 0.38 | 0.47 | – | partly outside |
| IDC 1 s | 1.48 [1.06, 1.99] | 14.3 [1.02, 108] | 0.12 | 0.94 | – | outside |
| IDC 10 s | 4.53 [1.67, 8.64] | 134 [0.80, 963] | 0.00 | 1.33 | – | outside |
| IDC 60 s | 9.96 [2.56, 24.8] | 780 [0.56, 3873] | 0.00 | 1.65 | – | outside |
| share of IATs >= 12 s | 0.00 [0.00, 0.00] | 0.00 [0.00, 6.1e-04] | 0.65 | 1.4e-04 | – | partly outside |
| share of IATs >= 30 s | 0.00 [0.00, 0.00] | 0.00 [0.00, 2.2e-04] | 0.73 | 3.6e-05 | – | partly outside |
| share of IATs >= 60 s | 0.00 [0.00, 0.00] | 0.00 [0.00, 2.8e-05] | 0.92 | 3.4e-06 | – | inside |
| gaps >= 12 s per window | 0.00 [0.00, 0.00] | 0.00 [0.00, 13.2] | 0.65 | 3.00 | – | partly outside |
| time in gaps >= 12 s (frac) | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.59] | 0.65 | 0.15 | – | partly outside |
| peak-1s / mean | 1.57 [1.41, 2.13] | 2.12 [1.40, 4.79] | 0.38 | 0.17 | – | partly outside |
| peak-10s / mean | 1.21 [1.11, 1.48] | 1.72 [1.09, 4.10] | 0.15 | 0.18 | – | outside |
| peak-60s / mean | 1.09 [1.04, 1.21] | 1.63 [1.02, 3.44] | 0.08 | 0.20 | – | outside |
| min-60s / mean | 0.90 [0.79, 0.95] | 0.38 [6.4e-04, 0.98] | 0.00 | 0.48 | – | outside |
| lag-1 autocorr, 1-s counts | 0.29 [-5.6e-03, 0.49] | 0.93 [-0.03, 0.97] | 0.19 | 0.43 | – | outside |

**Rate class >100 req/s** — synthetic n = 20, real n = 0

| statistic | real | synthetic | in | W1 | real-real W1 | verdict |
|---|---|---|---|---|---|---|
| inter-arrival CV | – (n=0) | 1.34 [1.00, 91.0] | – | – | – | not represented |
| IDC 1 s | – (n=0) | 62.3 [0.90, 529] | – | – | – | not represented |
| IDC 10 s | – (n=0) | 614 [0.72, 4773] | – | – | – | not represented |
| IDC 60 s | – (n=0) | 3566 [0.61, 20212] | – | – | – | not represented |
| share of IATs >= 12 s | – (n=0) | 0.00 [0.00, 7.1e-05] | – | – | – | not represented |
| share of IATs >= 30 s | – (n=0) | 0.00 [0.00, 3.4e-05] | – | – | – | not represented |
| share of IATs >= 60 s | – (n=0) | 0.00 [0.00, 1.4e-05] | – | – | – | not represented |
| gaps >= 12 s per window | – (n=0) | 0.00 [0.00, 9.05] | – | – | – | not represented |
| time in gaps >= 12 s (frac) | – (n=0) | 0.00 [0.00, 0.37] | – | – | – | not represented |
| peak-1s / mean | – (n=0) | 1.89 [1.13, 3.23] | – | – | – | not represented |
| peak-10s / mean | – (n=0) | 1.72 [1.04, 2.99] | – | – | – | not represented |
| peak-60s / mean | – (n=0) | 1.65 [1.01, 2.61] | – | – | – | not represented |
| min-60s / mean | – (n=0) | 0.34 [0.00, 0.99] | – | – | – | not represented |
| lag-1 autocorr, 1-s counts | – (n=0) | 0.97 [-0.04, 0.99] | – | – | – | not represented |

### dev6 (v2b round 6): medians by shape and rate class (W = 600 s)

| shape | class | n | iat_cv | idc_1 | idc_10 | idc_60 | n_ge12 | idle_ge12_frac | peak1 | peak10 | peak60 | trough60 | lag1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steady | 1-10 | 4 | 0.99 | 1.01 | 1.01 | 0.88 | 0.00 | 0.00 | 3.61 | 1.45 | 1.15 | 0.88 | 0.02 |
| steady | 10-100 | 7 | 1.00 | 1.03 | 0.98 | 0.58 | 0.00 | 0.00 | 1.44 | 1.11 | 1.03 | 0.97 | 0.01 |
| steady | >100 | 7 | 1.00 | 0.93 | 0.80 | 1.06 | 0.00 | 0.00 | 1.19 | 1.05 | 1.01 | 0.99 | -6.0e-03 |
| diurnal | <1 | 1 | 1.11 | 0.99 | 1.59 | 5.57 | 1.00 | 0.03 | 5.87 | 2.20 | 1.56 | 0.51 | 0.07 |
| diurnal | 1-10 | 2 | 1.11 | 1.23 | 3.96 | 18.2 | 0.00 | 0.00 | 3.64 | 1.80 | 1.53 | 0.52 | 0.26 |
| diurnal | 10-100 | 10 | 1.25 | 13.2 | 124 | 716 | 0.00 | 0.00 | 2.07 | 1.70 | 1.61 | 0.40 | 0.93 |
| diurnal | >100 | 6 | 1.34 | 62.3 | 614 | 3566 | 0.00 | 0.00 | 1.89 | 1.72 | 1.65 | 0.34 | 0.98 |
| burst | 10-100 | 9 | 20.3 | 80.4 | 733 | 3084 | 9.00 | 0.44 | 3.88 | 3.08 | 2.90 | 1.2e-03 | 0.96 |
| burst | >100 | 7 | 45.0 | 406 | 3751 | 11583 | 7.00 | 0.23 | 2.46 | 2.26 | 1.96 | 3.1e-04 | 0.97 |

### data/v2 (Amendment A): medians by shape and rate class (W = 300 s)

| shape | class | n | iat_cv | idc_1 | idc_10 | idc_60 | n_ge12 | idle_ge12_frac | peak1 | peak10 | peak60 | trough60 | lag1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steady | 1-10 | 9 | 1.00 | 0.97 | 0.97 | 0.68 | 0.00 | 0.00 | 2.42 | 1.29 | 1.06 | 0.95 | 0.03 |
| steady | 10-100 | 18 | 1.00 | 1.01 | 0.99 | 0.67 | 0.00 | 0.00 | 1.39 | 1.09 | 1.02 | 0.98 | 0.03 |
| steady | >100 | 5 | 1.00 | 1.00 | 1.09 | 0.26 | 0.00 | 0.00 | 1.31 | 1.06 | 1.01 | 0.99 | 4.3e-03 |
| diurnal | 1-10 | 9 | 1.19 | 2.16 | 12.6 | 58.5 | 0.00 | 0.00 | 2.80 | 1.76 | 1.53 | 0.54 | 0.52 |
| diurnal | 10-100 | 22 | 1.23 | 10.3 | 93.7 | 491 | 0.00 | 0.00 | 2.03 | 1.64 | 1.57 | 0.54 | 0.91 |
| diurnal | >100 | 1 | 1.28 | 23.1 | 220 | 1148 | 0.00 | 0.00 | 1.93 | 1.68 | 1.59 | 0.51 | 0.96 |
| burst | 1-10 | 5 | 12.8 | 24.7 | 198 | 526 | 6.00 | 0.49 | 5.61 | 4.34 | 2.51 | 6.9e-03 | 0.92 |
| burst | 10-100 | 27 | 14.7 | 53.5 | 442 | 878 | 6.00 | 0.45 | 5.09 | 4.12 | 2.46 | 4.4e-03 | 0.95 |

### Real: medians by family and rate class (W = 600 s)

| family | class | n | iat_cv | idc_1 | idc_10 | idc_60 | n_ge12 | idle_ge12_frac | peak1 | peak10 | peak60 | trough60 | lag1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Azure Functions 2021 | <1 | 3879 | 0.78 | 1.00 | 0.98 | 0.90 | 1.00 | 0.07 | 300 | 30.0 | 6.67 | 0.00 | -1.7e-03 |
| Azure Functions 2021 | 1-10 | 83 | 1.65 | 4.00 | 15.6 | 31.5 | 0.00 | 0.00 | 8.11 | 3.05 | 1.60 | 0.23 | 0.46 |
| Azure Functions 2021 | 10-100 | 4 | 0.65 | 1.17 | 7.29 | 33.2 | 0.00 | 0.00 | 1.58 | 1.26 | 1.13 | 0.75 | 0.55 |
| Azure LLM 2023 | 1-10 | 10 | 5.42 | 5.51 | 25.5 | 35.5 | 1.50 | 0.22 | 7.27 | 2.84 | 1.59 | 0.41 | 0.42 |
| Azure LLM 2024 | 1-10 | 11 | 1.07 | 1.45 | 4.54 | 9.78 | 0.00 | 0.00 | 2.72 | 1.66 | 1.24 | 0.82 | 0.34 |
| Azure LLM 2024 | 10-100 | 289 | 1.68 | 1.48 | 4.53 | 9.96 | 0.00 | 0.00 | 1.57 | 1.21 | 1.09 | 0.90 | 0.29 |
| BurstGPT | <1 | 955 | 0.83 | 0.99 | 0.95 | 0.90 | 5.00 | 0.59 | 54.5 | 8.57 | 2.50 | 0.00 | -8.4e-03 |
| BurstGPT | 1-10 | 45 | 0.84 | 0.87 | 1.00 | 2.59 | 0.00 | 0.00 | 3.03 | 1.54 | 1.19 | 0.77 | -0.03 |
| Mooncake (3-s quantised) | 1-10 | 10 | – | – | 2.00 | 2.17 | 0.00 | 0.00 | – | 1.60 | 1.15 | 0.84 | – |

### Joint distribution: window rate x number of gaps >= 12 s (W = 600 s)

Cells: windows with 0 / 1 / 2-3 / >= 4 internal gaps >= 12 s; then the share with >= 1 gap >= 12 s and with >= 1 gap >= 30 s.

| rate (req/s) | real: 0 / 1 / 2-3 / 4+ | real >=1 gap12 | real >=1 gap30 | synthetic: 0 / 1 / 2-3 / 4+ | synthetic >=1 gap12 | synthetic >=1 gap30 | synthetic shapes with gap12 |
|---|---|---|---|---|---|---|---|
| <0.1 | 1897 / 592 / 528 / 1240 | 0.55 | 0.53 | – | – | – | – |
| 0.1-1 | 140 / 56 / 51 / 330 | 0.76 | 0.54 | 0 / 1 / 0 / 0 | 1.00 | 0.00 | diurnal 1 |
| 1-3 | 65 / 6 / 10 / 16 | 0.33 | 0.25 | 5 / 0 / 0 / 0 | 0.00 | 0.00 | – |
| 3-10 | 55 / 1 / 3 / 3 | 0.11 | 0.10 | 1 / 0 / 0 / 0 | 0.00 | 0.00 | – |
| 10-30 | 64 / 0 / 0 / 0 | 0.00 | 0.00 | 4 / 0 / 0 / 2 | 0.33 | 0.33 | burst 2 |
| 30-100 | 229 / 0 / 0 / 0 | 0.00 | 0.00 | 13 / 0 / 1 / 6 | 0.35 | 0.25 | burst 7 |
| 100-300 | – | – | – | 8 / 0 / 0 / 4 | 0.33 | 0.17 | burst 4 |
| >=300 | – | – | – | 5 / 0 / 1 / 2 | 0.38 | 0.25 | burst 3 |

### Joint distribution: window rate x number of gaps >= 12 s (W = 300 s)

Cells: windows with 0 / 1 / 2-3 / >= 4 internal gaps >= 12 s; then the share with >= 1 gap >= 12 s and with >= 1 gap >= 30 s.

| rate (req/s) | real: 0 / 1 / 2-3 / 4+ | real >=1 gap12 | real >=1 gap30 | synthetic: 0 / 1 / 2-3 / 4+ | synthetic >=1 gap12 | synthetic >=1 gap30 | synthetic shapes with gap12 |
|---|---|---|---|---|---|---|---|
| <0.1 | 3011 / 1136 / 1024 / 1090 | 0.52 | 0.49 | – | – | – | – |
| 0.1-1 | 334 / 123 / 170 / 462 | 0.69 | 0.41 | – | – | – | – |
| 1-3 | 124 / 14 / 21 / 15 | 0.29 | 0.17 | – | – | – | – |
| 3-10 | 112 / 6 / 4 / 2 | 0.10 | 0.05 | 18 / 0 / 1 / 4 | 0.22 | 0.17 | burst 5 |
| 10-30 | 133 / 0 / 0 / 0 | 0.00 | 0.00 | 12 / 0 / 1 / 23 | 0.67 | 0.50 | burst 24 |
| 30-100 | 458 / 0 / 0 / 0 | 0.00 | 0.00 | 28 / 0 / 0 / 3 | 0.10 | 0.03 | burst 3 |
| 100-300 | – | – | – | 6 / 0 / 0 / 0 | 0.00 | 0.00 | – |

### Idle-gap lengths >= 12 s, pooled per rate class (W = 600 s)

| class | source | windows | gaps >= 12 s | p25 | p50 | p75 | p90 | max | gaps >= 1 s: share >= 12 s |
|---|---|---|---|---|---|---|---|---|---|
| <1 | real | 3300 | 15592 | 19.5 | 38.5 | 78.1 | 132 | 600 | 0.21 |
| <1 | synthetic | 1 | 1 | 15.3 | 15.3 | 15.3 | 15.3 | 15.3 | 4.8e-03 |
| 1-10 | real | 149 | 168 | 16.2 | 25.2 | 40.1 | 63.2 | 246 | 0.01 |
| 1-10 | synthetic | 6 | 0 | – | – | – | – | – | 0.00 |
| 10-100 | real | 293 | 0 | – | – | – | – | – | 0.00 |
| 10-100 | synthetic | 26 | 78 | 15.4 | 21.9 | 31.1 | 44.4 | 315 | 0.28 |
| >100 | synthetic | 20 | 46 | 14.9 | 17.3 | 34.5 | 57.6 | 74.3 | 0.23 |

### Idle-gap lengths >= 12 s, pooled per rate class (W = 300 s)

| class | source | windows | gaps >= 12 s | p25 | p50 | p75 | p90 | max | gaps >= 1 s: share >= 12 s |
|---|---|---|---|---|---|---|---|---|---|
| <1 | real | 4810 | 13444 | 18.4 | 32.8 | 60.2 | 120 | 300 | 0.18 |
| 1-10 | real | 278 | 162 | 15.1 | 23.0 | 36.4 | 56.5 | 174 | 0.01 |
| 1-10 | synthetic | 23 | 32 | 15.5 | 18.9 | 25.0 | 49.0 | 68.3 | 0.13 |
| 10-100 | real | 591 | 0 | – | – | – | – | – | 0.00 |
| 10-100 | synthetic | 67 | 155 | 14.7 | 20.4 | 27.1 | 34.0 | 69.4 | 0.28 |
| >100 | synthetic | 6 | 0 | – | – | – | – | – | – |

### High-rate windows paired with long gaps

| W | source | windows with rate >= 10 | of which >= 1 gap >= 12 s | >= 1 gap >= 30 s | median gaps >= 12 s (those) |
|---|---|---|---|---|---|
| 600 | real | 293 | 0 (0%) | 0 | – |
| 600 | dev6 (v2b round 6) | 46 | 16 (35%) | 11 | 7.00 |
| 300 | real | 591 | 0 (0%) | 0 | – |
| 300 | data/v2 (Amendment A) | 73 | 27 (37%) | 19 | 6.00 |

Synthetic windows with rate >= 10 req/s and >= 1 gap >= 12 s:

| W | task | shape | base rps | peak rps | bursts | window rate | gaps >= 12 s | time in gaps >= 12 s |
|---|---|---|---|---|---|---|---|---|
| 600 | dev6-burst-embed-small-t0.8-k0-a6 | burst | 0.151 | 886.36 | 5 | 472 | 5 | 0.13 |
| 600 | dev6-burst-rerank-large-t0.6-k0-a13 | burst | 0.001 | 934.66 | 5 | 418 | 3 | 0.21 |
| 600 | dev6-burst-rerank-large-t1.0-k0-a0 | burst | 0.033 | 752.3 | 5 | 387 | 5 | 0.31 |
| 600 | dev6-burst-rerank-large-t0.8-k0-a0 | burst | 0.025 | 1030.02 | 3 | 246 | 10 | 0.65 |
| 600 | dev6-burst-rerank-large-t0.8-k1-a0 | burst | 0.11 | 553.67 | 5 | 216 | 9 | 0.23 |
| 600 | dev6-burst-embed-small-t1.0-k0-a6 | burst | 0.183 | 619.45 | 4 | 216 | 7 | 0.20 |
| 600 | dev6-burst-rerank-xl-t1.5-k0-a1 | burst | 0.05 | 220.73 | 5 | 121 | 7 | 0.35 |
| 600 | dev6-burst-rerank-xl-t0.8-k0-a8 | burst | 0.005 | 197.77 | 5 | 96.9 | 5 | 0.48 |
| 600 | dev6-burst-embed-large-t0.8-k0-a7 | burst | 0.176 | 147.33 | 6 | 80.3 | 6 | 0.17 |
| 600 | dev6-burst-rerank-xl-t1.0-k0-a0 | burst | 0.069 | 133.66 | 5 | 55.2 | 11 | 0.44 |
| 600 | dev6-burst-rerank-xl-t0.6-k0-a7 | burst | 0.005 | 173.53 | 3 | 44.6 | 3 | 0.64 |
| 600 | dev6-burst-rerank-xl-t0.8-k1-a8 | burst | 0.07 | 105.61 | 5 | 41.1 | 11 | 0.37 |
| 600 | dev6-burst-embed-large-t1.0-k0-a3 | burst | 0.167 | 137.16 | 4 | 38.9 | 5 | 0.18 |
| 600 | dev6-burst-embed-large-t0.8-k1-a2 | burst | 0.061 | 145.99 | 3 | 37.2 | 14 | 0.62 |
| 600 | dev6-burst-embed-large-t0.6-k0-a1 | burst | 0.097 | 80.23 | 4 | 27.3 | 9 | 0.41 |
| 600 | dev6-burst-embed-large-t1.5-k0-a1 | burst | 0.107 | 103.14 | 3 | 21.5 | 14 | 0.51 |
| 300 | burst-embed-small-t1.0-k1-a0 | burst | 0.042 | 138.38 | 2 | 41.2 | 4 | 0.29 |
| 300 | burst-embed-small-t0.8-k1-a16 | burst | 0.102 | 115.93 | 2 | 33.5 | 5 | 0.27 |
| 300 | burst-rerank-large-t0.8-k0-a1 | burst | 0.14 | 125.02 | 2 | 30.6 | 6 | 0.40 |
| 300 | burst-rerank-large-t1.0-k2-a0 | burst | 0.055 | 103.08 | 2 | 28.8 | 7 | 0.52 |
| 300 | burst-rerank-large-t0.6-k3-a2 | burst | 0.051 | 113.95 | 2 | 28.1 | 6 | 0.47 |
| 300 | burst-rerank-large-t1.0-k1-a0 | burst | 0.067 | 103.03 | 2 | 26.8 | 6 | 0.60 |
| 300 | burst-embed-small-t1.0-k0-a0 | burst | 0.068 | 97.65 | 2 | 25.8 | 5 | 0.56 |
| 300 | burst-rerank-large-t0.6-k0-a11 | burst | 0.086 | 88.3 | 2 | 22.0 | 9 | 0.53 |
| 300 | burst-rerank-large-t1.0-k3-a0 | burst | 0.059 | 98.56 | 2 | 21.9 | 6 | 0.59 |
| 300 | burst-rerank-large-t1.5-k1-a0 | burst | 0.063 | 80.36 | 2 | 21.8 | 6 | 0.55 |
| 300 | burst-rerank-large-t1.5-k2-a0 | burst | 0.125 | 83.92 | 2 | 18.2 | 5 | 0.33 |
| 300 | burst-rerank-large-t1.5-k3-a0 | burst | 0.122 | 61.9 | 2 | 17.9 | 4 | 0.27 |
| 300 | burst-rerank-large-t0.8-k2-a3 | burst | 0.094 | 71.49 | 2 | 17.7 | 6 | 0.33 |
| 300 | burst-embed-small-t0.8-k1-a1 | burst | 0.097 | 65.52 | 2 | 17.5 | 7 | 0.56 |
| 300 | burst-embed-small-t1.0-k2-a3 | burst | 0.195 | 77.31 | 2 | 17.1 | 5 | 0.26 |
| 300 | burst-embed-small-t1.0-k3-a1 | burst | 0.164 | 59.28 | 2 | 16.8 | 3 | 0.15 |
| 300 | burst-embed-small-t1.5-k3-a0 | burst | 0.125 | 67.98 | 2 | 16.6 | 6 | 0.36 |
| 300 | burst-rerank-large-t1.0-k0-a0 | burst | 0.111 | 69.81 | 2 | 16.2 | 5 | 0.37 |
| 300 | burst-embed-small-t1.5-k1-a0 | burst | 0.086 | 58.73 | 2 | 14.1 | 7 | 0.51 |
| 300 | burst-rerank-large-t0.6-k2-a6 | burst | 0.06 | 52.96 | 2 | 13.2 | 9 | 0.60 |
| 300 | burst-embed-small-t1.5-k0-a0 | burst | 0.121 | 50.49 | 2 | 12.8 | 6 | 0.41 |
| 300 | burst-rerank-large-t1.5-k0-a0 | burst | 0.111 | 60.11 | 2 | 12.6 | 7 | 0.50 |
| 300 | burst-embed-small-t0.8-k2-a0 | burst | 0.051 | 46.87 | 2 | 11.7 | 4 | 0.45 |
| 300 | burst-rerank-large-t0.8-k3-a7 | burst | 0.052 | 46.35 | 2 | 11.7 | 5 | 0.40 |
| 300 | burst-embed-small-t0.6-k0-a10 | burst | 0.074 | 44.43 | 2 | 11.4 | 6 | 0.38 |
| 300 | burst-rerank-large-t0.8-k1-a3 | burst | 0.102 | 41.08 | 2 | 11.3 | 5 | 0.45 |
| 300 | burst-rerank-large-t0.6-k1-a8 | burst | 0.033 | 43.8 | 2 | 11.3 | 5 | 0.54 |

Real windows at 1-10 req/s with >= 1 gap >= 12 s, by family (W = 600):

| family | windows 1-10 | with gap >= 12 s |
|---|---|---|
| Azure Functions 2021 | 83 | 26 |
| Azure LLM 2023 | 10 | 5 |
| Azure LLM 2024 | 11 | 0 |
| BurstGPT | 45 | 8 |
| Mooncake (3-s quantised) | 10 | 0 |

### Share of synthetic windows inside the real [p5, p95], by shape (W = 600 s)

| class | shape | n | iat_cv | idc_1 | idc_10 | idc_60 | share_ge12 | share_ge30 | share_ge60 | n_ge12 | idle_ge12_frac | peak1 | peak10 | peak60 | trough60 | lag1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| <1 | diurnal | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| 1-10 | steady | 4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.75 | 1.00 |
| 1-10 | diurnal | 2 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 10-100 | steady | 7 | 0.00 | 0.43 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.57 | 0.57 | 0.29 | 0.00 | 0.71 |
| 10-100 | diurnal | 10 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.60 | 0.00 | 0.00 | 0.00 | 0.00 |
| 10-100 | burst | 9 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.22 | 0.78 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### Share of synthetic windows inside the real [p5, p95], by shape (W = 300 s)

| class | shape | n | iat_cv | idc_1 | idc_10 | idc_60 | share_ge12 | share_ge30 | share_ge60 | n_ge12 | idle_ge12_frac | peak1 | peak10 | peak60 | trough60 | lag1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1-10 | steady | 9 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.89 | 0.67 | 1.00 |
| 1-10 | diurnal | 9 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1-10 | burst | 5 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.80 | 0.20 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| 10-100 | steady | 18 | 0.00 | 0.56 | 0.11 | 0.33 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.56 | 0.39 | 0.50 | 0.44 | 0.83 |
| 10-100 | diurnal | 22 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.55 | 0.00 | 0.00 | 0.00 | 0.00 |
| 10-100 | burst | 27 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.30 | 0.96 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

### Window mean rate (req/s) by family, W = 600 s: quantiles p5 / p25 / p50 / p75 / p95 / max

| family | windows | p5 | p25 | p50 | p75 | p95 | max |
|---|---|---|---|---|---|---|---|
| Azure Functions 2021 | 3966 | 1.7e-03 | 1.7e-03 | 3.3e-03 | 0.01 | 0.36 | 18.0 |
| Azure LLM 2023 | 10 | 1.67 | 3.07 | 4.18 | 5.21 | 6.83 | 6.87 |
| Azure LLM 2024 | 300 | 12.2 | 31.7 | 49.6 | 60.8 | 77.3 | 86.9 |
| BurstGPT | 1000 | 1.7e-03 | 8.3e-03 | 0.03 | 0.13 | 0.91 | 8.85 |
| Mooncake (3-s quantised) | 10 | 3.04 | 3.46 | 4.74 | 6.69 | 7.00 | 7.00 |
| dev6 (v2b round 6) | 53 | 2.24 | 35.2 | 80.3 | 216 | 525 | 683 |
| data/v2 (Amendment A) (W = 300) | 96 | 5.00 | 11.3 | 21.1 | 61.7 | 102 | 111 |

### Rate swing: real (across a week of 600-s windows) vs synthetic diurnal (inside one trace)

| source | what | p95 / p5 of 600-s window rates | max / min |
|---|---|---|---|
| azure2024_code | 150 sampled windows over 7 days | 9.48 | 23.16 |
| azure2024_conv | 150 sampled windows over 7 days | 2.56 | 3.31 |
| dev6 (v2b round 6) diurnal | peak_rps / base_rps inside one 600-s trace, n = 19 | median 4.6, p5 2.5, p95 25.7 | 36.1 |
| data/v2 (Amendment A) diurnal | peak_rps / base_rps inside one 300-s trace, n = 32 | median 3.9, p5 3.3, p95 4.9 | 4.9 |

### W1 between pooled gap-length distributions (gaps >= 12 s, log10 seconds)

| W | synthetic (burst windows) vs | real class | W1 | synthetic median | real median |
|---|---|---|---|---|---|
| 600 | 124 gaps | <1 (15592 gaps) | 0.260 | 20.2 | 38.5 |
| 600 | 124 gaps | 1-10 (168 gaps) | 0.081 | 20.2 | 25.2 |
| 300 | 187 gaps | <1 (13444 gaps) | 0.241 | 19.5 | 32.8 |
| 300 | 187 gaps | 1-10 (162 gaps) | 0.083 | 19.5 | 23.0 |
