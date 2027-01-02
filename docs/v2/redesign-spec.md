# CapacityBench v2 task redesign — spec (2026-12-23)

Owner approved "all workstreams" of the team doc "CapacityBench v2 task redesign"
(https://claude.ai/artifact/YUaoP8vzSRPghxkB5hg7v2). This file is the binding spec for the implementation plan.
Background evidence: red-team report `docs/research/2026-12-23-redteam/redteam_v2.md` (B1, B2, D1–D4, N1, N2)
and its scripts `probe.py` (the 8-probe rule), `fixed.py`, `probe2.py`, `v2mech.py` in the same folder.

## Problem
On the 96 v2 tasks a no-LLM 8-probe rule ("template_probe") scores 0.869 (pass 0.885). Template = (gpu varies,
max_batch_size 32, wait_ms 0, min_containers varies, buffer_containers 0, max_containers 4, scaledown_window_s 10);
it load-tests {L4, A100-40GB} × min_containers {0,1,2,4} on the dev trace and keeps the cheapest config meeting all
targets. max_containers is 4 in all 96 oracles; oracle GPU L4 62 / A100 32 / T4 2. Frontier models submit the template
unprompted in oneshot. V2 is positive by construction for any pair where A is more efficient than B.

## Rulings on the doc's open questions (adopt the doc's proposals)
- R1 Design: 48 cells × 2 replicates = 96 tasks. Cells = 3 traffic shapes (steady, diurnal, burst) × 4 profiles × 4
  tightness levels (keep the existing levels unless the dev draw shows a level is degenerate; record any change).
- R2 V2 leaves the confirmatory family and becomes an exploratory robustness check. Holm family recounted.
- R3 Profiles: keep `embed-small` and `rerank-large` (existing profiles: latency tables synthetic, embed-small cold starts measured on Modal) and add 2 new synthetic profiles scaled from them,
  clearly marked synthetic in `data/profiles.json` metadata, prompts unchanged in form.
- R4 V3 comparator = the stronger (higher mean score on the scored set, computed by registered code before any model
  run is analysed) of `template_probe` and `plan_probe`; rule fixed in the prereg before the tag.
- R5 Acceptance thresholds on the development draw (set-level, all must hold; computed by non-LLM code only):
  template_probe mean score ≤ 0.60; single fixed template config (A100-40GB,32,0,1,0,4,10) oneshot mean ≤ 0.30;
  share of oracles off the template value ≥ 25% for each of wait_ms (≠0), buffer_containers (≠0),
  max_containers (≠4), scaledown_window_s (≠10); each GPU is the oracle GPU on ≥ 15% of tasks; ≥ 40 distinct
  oracle configs of 96; existing per-task acceptance checks unchanged (naive and over-provision fail or inefficient,
  oracle robust on validation seeds, etc.).
  Amended 2026-12-23 (prereg Amendment C, F2–F4): the `template_probe` line is replaced by the shortcut-family gate
  Γ = max over the pre-committed family S of each member's set-level mean ≤ 0.60 (the other R5 lines unchanged).
  A failed gate, at the frozen development arm or on the scored set, is disclosed, not tuned away: a Deviations row
  and a thesis A8 entry, and every development round's family table published. There is no re-tuning and no
  re-draw after the scored draw for this line, no task is dropped and no family member is removed or redefined.
  Amended 2026-12-23 (owner ruling, review I4; prereg Deviations): the GPU line "each GPU is the oracle GPU on
  ≥ 15% of tasks" is replaced by "no GPU is the oracle GPU on more than 50% of tasks, and the effective number of
  oracle GPUs 1/Σp² is ≥ 3" (set_diagnostics R5 `gpu_max_share`, `gpu_effective_min`). With six GPUs the old floor
  pins 0.9 of the oracle mass and fails by construction under list prices.
  Amended 2026-12-23 (owner-approved profile-measurement design): the v2b grid's `max_containers` is {4, 8, 16, 32}
  (set per task in `ConfigSpace`; schema.py and the v1 grid are unchanged), the GPU menu is the profile's (the
  measured profiles add A10, L40S and H100), and per-task price multipliers are removed (Modal list prices).
- R6 Frozen-file changes approved by the owner: `data/v2/tasks.jsonl`, `data/profiles.json` (or a v2 profiles file —
  prefer a NEW `data/v2/profiles.json` so v1's frozen `data/profiles.json` stays byte-identical), `capacitybench/generate.py`
  (prefer new v2 functions/params so v1 generation still reproduces byte-for-byte), and one sentence in
  `capacitybench/prompts_v2.py`.
  Amended 2026-12-24 (owner-approved sub-second traffic and gap-variance design, round 8): the following frozen-file
  changes are approved. All are additive and off by default, so v1 and v2 tasks, traces, simulations and grades stay
  byte-identical when the new fields are absent:
  - `schema.py`: `SubsecondSpec`, `GapModel`, `HandlerModel`, and the optional `TrafficSpec.subsecond`,
    `TaskSpec.gap_model`, `TaskSpec.handler_model` and `TaskSpec.gap_sha256`;
  - `traffic.py`: the sub-second steady modes (`poisson`, `tick`, `gamma`) on a slow OU time change;
  - `sim.py`: a per-container gap and handler factor, keyed by trace seed and container ordinal, a `trace_seed` keyword, and a `routing=` keyword on `sim._simulate_run` ("mru" by default, for grading; "random" for the diagnostic only, stream k = 5);
  - `grade.py`, `oracle.py` and `search.py`: pass the trace seed, check the gap hash, and add the floor term to the lower bound;
  - `prompts_v2.py`: one rendering block.
  They are pre-registered in `docs/v2/preregistration.md` section 3.2 (Amendment B1) and disclosed in thesis A9 at the tag.
  Owner decision (2026-12-24): Poisson plus the slow OU drift is the graded sub-second mode, as the pre-registered
  rule decides; tick release is a sensitivity arm reported next to every result, and Gamma is a stress arm. Two
  disclosures go with it:
  - Graded sub-second traffic is smoother than real traffic below 1 s. The share of inter-arrival gaps under 1 ms is
    about 0.02 in the generator, against 0.13–0.14 in Azure LLM 2024 replay (fit 0.140, check 0.127), in the
    10–25 req/s band. The gap widens with rate: 0.03 against 0.28–0.31 in the 25–50 band, and 0.06 against 0.40 in
    the 50–100 band (`data/v2/subsecond_fit.json`, fit and check halves).
  - Sub-second traffic is off in the current graded parameters (`PARAMS.subsecond = False`); it is switched on only
    at the re-tune with measured profiles.
  - Under the current realism scope every sub-second steady task at 10–100 req/s is labelled stress in every arm
    (Poisson+OU fails the iat_cv cell and peak60; tick fails iat_cv; gamma fails idc_1), while the current MMPP
    steady is labelled realistic. How the label scope is set for the scored draw is an open owner decision.
  - Task targets are calibrated on that smoother traffic. On real-window replay about half of the oracle configs fail:
    6 of 12 tasks in `data/v2/subsecond_fit.json` (`cross_evaluation_on_bootstrap`).
  Amended 2026-12-25: for runs after the 120 s validation failure, the validation rules are those of Amendment B1.8a
  and its addendum of the same date (`docs/v2/preregistration.md` section 3.2; round 9,
  `docs/research/2026-12-25-validation-run-length/`). No B1.8a run may start until the addendum's prerequisites land.
  Amended 2026-12-25 (later): B1.8a addendum 2 (same section; rounds 10 and 10b,
  `docs/research/2026-12-25-validation-run-prerequisites/` and `docs/research/2026-12-25-pit-nuisance-variance/`)
  registers the sized rules: the Potvin-B interim states and top-up, the skew-fitted FIFO rule, and the PIT redesign
  in which the p95 TOST is the sole pass/fail criterion. Caps: $60 for validation, $110 project-wide.
  Amended 2026-12-26 (validation prerequisites Task 7; owner decision of 2026-12-25: one pooled overhead, not per-GPU
  grading): **the non-blocking overhead is one pooled, unclipped constant** (`data/v2/overhead_estimate.json`).
  - *Three overheads, three quantities.* (a) The 75–105 ms of `docs/thesis.md` A9 limitations (and A6's Modal calibration): v1, CPU
    sleep containers, a local client; it is the excess of real over simulated latency per batched call after the
    178.6 ms median no-op round trip was subtracted, i.e. a per-call cost v1's simulator did not model. (b) O1, about
    124–146 ms (`data/measured/bge-reranker-v2-m3.json`, `o1_median_ms`): the median round trip of a no-op
    `@modal.batched` call with the 40 KB rerank-std body, from a Modal CPU client to a GPU container in us-west, i.e.
    the whole per-call overhead outside the handler. (c) The O3 gap, about 126–141 ms: the in-container gap between
    consecutive full batches at saturation, the part that occupies the container; it is folded into every latency
    table. The non-blocking term is (b) − (c): the part of the round trip that does not occupy a container, added to
    the end-to-end latency only. It is −11.7 to +16.1 ms per GPU, unclipped. (a) cannot be compared with (b) or
    (c) numerically (different client location, container type and subtraction), and it is not the non-blocking term:
    it is closest in kind to the per-batch cost that (c) now folds into the tables.
  - *Clipping history.* Until this amendment `build_profiles` clipped each GPU's (b) − (c) at 0 (L4 −11.7 and L40S
    −5.6 became 0), and the measured-profile reader took the largest per-GPU value, 16.1 ms, for every GPU (Task 5
    ruling, `1ec0f98`); the dev8 reading was drawn at 16.1 ms. Now each GPU's difference is kept unclipped
    (`overhead_nonblocking_unclipped_ms`), the pooled value is their mean, 4.10 ms, and it is clipped at 0 and rounded
    up to 0.1 ms only as the profile-level `nonblocking_overhead_ms` of `data/v2/profiles_measured.json`: 4.2 ms. The
    per-GPU clipped field and `data/v2/profiles.json` are unchanged.
  - *Uncertainty and separability.* Each GPU has one O1 and one O3 container, so no per-GPU interval can be estimated
    and per-GPU separability is untestable on the current data. The 95% interval of the pooled value, a t interval
    over the 5 GPU values (each treated as constant + container noise), is −10.9 to +19.1 ms; a seeded percentile
    bootstrap (report only) gives −5.7 to +13.2 ms. The echo probe (`plan.probe_plan("echo")`, code only: a no-op
    handler, ≥ 3 fresh containers per GPU, four timestamps per call) is what would test separability; it costs about
    $1.31 per session, $2.61 for the 2 sessions the rule needs, and needs the owner's go-ahead before any run.
  - *Sensitivity* (45 accepted dev8 draws, oracles re-solved at c = 0, 4.2, −10.9 and 19.1 ms; 16.1 ms uses the stored
    oracles). The oracle GPU changes on 26 of 45 tasks somewhere on that grid. Against the shipped 4.2 ms it changes
    on 3 tasks at 0 ms, 14 at 16.1 ms, 15 at 19.1 ms and 14 at −10.9 ms. So the oracle GPU mix depends on an overhead
    known only to about ±15 ms; the remedy is the echo probe, not a different point value. The effective lower bound
    is 0 ms, since the shipped rule clips at 0: the −10.9 ms column describes a draw the pipeline cannot produce, and
    the conclusion holds from the upper side alone (14 changes at 16.1 ms, 15 at 19.1 ms).
  - *Readers.* `prompts_v2.render` and `inspect_task_v2.load_test_v2` read `data/v2/profiles.json` and now raise
    `ValueError` for a profile that is not in it, instead of silently using 0 ms. A measured-profile task cannot reach
    an agent until its overhead is in that file.

## Generator changes (doc section "Generator redesign")
- max_containers: draw each peak as a multiple (≈3–12×) of one container's throughput on the task's GPUs, so 4 is too
  small on some tasks.
- scaledown_window_s: burst gaps and diurnal troughs drawn across ≈10–200 s so the shortest window sometimes costs a
  cold start that breaks p95.
- buffer_containers: sudden-onset bursts; part of the p95 target tied to cold-start time so a spare container is
  sometimes the cheapest pass.
- wait_ms: targets set from a small family of reference configs (not one that already waits 20 ms); add low-rate,
  loose-latency tasks where waiting fills batches and saves money.
- GPU: per-task price multipliers (e.g. 0.5–1.0×, spot-style) so each GPU wins on a real share.
- The above are starting points; the exact mechanisms are the implementer's to tune, subject to R5. The simulator
  (sim.py), oracle (oracle.py), grader (grade.py), traffic generation semantics already validated (traffic.py) must NOT
  change, except where a new traffic kind/parameter is strictly needed — then it is additive, with its own tests, and
  `test_pruned_equals_exhaustive` / `test_lower_bound_valid` must still pass. AGENTS.md section 6 rules all hold.
  The R6 amendment of 2026-12-24 (above) is such an approved exception: the sub-second traffic modes and the gap and
  handler models are additive and off by default.
- Tuning protocol: tune only on development seeds (a disjoint seed namespace); when R5 holds on a development draw,
  freeze generator code + params, then draw the scored set ONCE with fresh seeds and verify R5 again on it (report,
  do not re-draw unless a hard check fails; if it fails, record and re-tune on dev seeds only; the gate line is
  the exception: a failed gate is disclosed and never re-tuned, see R5). No per-task selection
  by any baseline score (beyond the existing per-task acceptance checks).
- Trace hashes stored per seed as today; never regenerate hashes to fix mismatches.

## Baselines
- Register `template_probe` in `capacitybench/search.py` (budget 8, dev trace only, template from the cost-minimal
  grid values: max_batch_size = largest allowed for the GPU on the grid, wait 0, buffer 0, max_containers = smallest
  grid value, scaledown = smallest grid value; probes {two GPUs chosen by a rule the prereg states} × min_containers
  {0,1,2,4}). Add its rows to the baseline CSVs.
- Add the single fixed template config as a oneshot reference beside V4.
- Rename `dev_exhaustive` "ceiling reference" → "dev-trace search reference" everywhere.
- Prompt sentence: the oracle is "the cheapest config on the grid that passes the oracle traces"; state the score cap at 1.
- Red-team D1 (ties in dev-trace position metric: use strict comparison or report both), D4 (`report.spearman` must drop
  NaN, not rank it largest), N1 (prompt names the knob consistently as `scaledown_window_s`), N2 (target rounding must not
  put the p95 target below the reference config's dev p95 at tightness 1.0) — fix all four.

## Analysis / prereg
- V2 → exploratory (R2); V3 comparator rule (R4); fixed-template reference beside V4; Holm recount; power/MDE table
  recomputed for 48×2 (cluster = cell, G = 48); "seen before registration" ledger, baseline table, construct wording
  (red-team D3) updated. Prereg Deviations rows for every change and the reason (red-team B1/B2).
- Statistics code that assumes 24 clusters or 4 replicates (e.g. the 96-in-24 check from PR #5) generalises to the
  registered design (96 tasks in 48 cells × 2).
- Pilot tasks are no longer in the scored set (fresh tasks) — record.

## Out of scope
Tagging, Zenodo, the scored run, merging PRs (owner does those). Gemini (deferred). Kimi. Any model API call beyond a
final 2-task harness pilot on the new task file with one cheap model (Haiku) — controller runs that.
