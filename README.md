# CapacityBench: do AI agents buy the cheapest GPU capacity that meets the SLO?

Entry for the **Systems track (Modal)** of the Frontier AI Evals Hackathon at Cornell, 2026-12-05. Team: dridteam.

**The claim.** Infrastructure benchmarks grade whether a service *works*. In production, the costly mistakes are services that work but are *provisioned wrongly*: too much capacity pays for idle GPUs, and too little misses the latency target when a burst arrives. CapacityBench gives an agent a batched inference endpoint, its GPU menu with Modal's list prices, a description of its traffic and three targets (p95 latency, served fraction, idle spend).

The agent picks a Modal deployment config with Modal's own setting names: the GPU, `@modal.batched(max_batch_size, wait_ms)`, `min_containers`, `buffer_containers`, `max_containers` and `scaledown_window`. A deterministic simulator grades that config on 5 traffic traces the agent never saw, against the cheapest config on the grid that passes (the *oracle*, chosen on separate seeds):

`score = passed × min(1, oracle held-out cost ÷ agent held-out cost)`

*Passed* means every target met on at least 4 of the 5 held-out traces. So 1.0 means "passed at or below the oracle's cost", and 0.5 means "passed, but paid twice the oracle's cost". There is no LLM anywhere in grading.

## Headline result

**Claude Opus 5.5 lands close to the optimum (0.91). The open-weight models we served mostly fail when they plan from the spec alone (0.02–0.12), and recover partly when they can load-test.** Pre-registered run at tag `frozen-v1`: 4 models × 2 modes × 24 tasks × 3 epochs. Mean score, with a 95% bootstrap CI over the 24 tasks. Opus is near the ceiling on this 24-task set (68 of 72 `oneshot` samples pass), and scores are defined by our simulator, which is not Modal (see [Limitations](#limitations)). These results, including the model ranking, hold under the stated service model; if every batch is 45 or 90 ms slower and the targets are raised to match, Opus's lead over Haiku is no longer detectable (see the [latency-sensitivity limitation](#limitations)).

| Model | `oneshot` (plan from the spec) | `loadtest` (+ 8 load tests on one visible trace) |
|---|---|---|
| Claude Opus 5.5 | **0.909** [0.823, 0.976] | **0.891** [0.784, 0.972] |
| Claude Haiku 5.5 | 0.424 [0.299, 0.548] | 0.627 [0.506, 0.732] |
| gpt-oss-20b (served on Modal) | 0.120 [0.064, 0.183] | 0.474 [0.366, 0.579] |
| Qwen3-30B-A3B (served on Modal) | 0.023 [0.000, 0.059] | 0.318 [0.213, 0.436] |
| Non-LLM baselines: heuristic · random · naive · over-provision | 0.058 · 0.020 · 0.000 · 0.000 | (no mode) |

![Mean score by model and mode, with 95% bootstrap CIs, next to the non-LLM baselines](results/fig_score_by_model.png)

Source: `results/summary.csv`, `results/paired_diffs.csv`, `results/report_output.txt`. Per-scenario scores: [`results/fig_score_by_scenario.png`](results/fig_score_by_scenario.png). Full table with pass rates, overspend and violations: [thesis A9](docs/thesis.md#a9-results-limitations-and-how-this-maps-to-the-judging-criteria).

**Post-freeze additions.** These models were added after the frozen models' results were seen. The tasks, grader and prompt are unchanged. They are not part of the pre-registered tests, and their p-values form a separate family (`results/extended/`).

| Model | `oneshot` | `loadtest` |
|---|---|---|
| Sonnet 5.5 (post-freeze) | 0.734 [0.616, 0.833] | 0.828 [0.717, 0.928] |
| gpt-oss-120b (post-freeze) | 0.047 [0.009, 0.093] | 0.358 [0.228, 0.493] |

- Order by mean score, both modes, under the stated service model: Opus > Sonnet > Haiku > gpt-oss-20b > gpt-oss-120b > Qwen3-30B.
- **Post-freeze, exploratory: under the stated service model, gpt-oss-120b scored below gpt-oss-20b in both modes, significant after Holm correction in `oneshot` only** (`oneshot` +0.073 for 20b, p = 0.005, Holm 0.010; `loadtest` +0.116, p = 0.013, Holm 0.065). A third of its `oneshot` answers (24 of 72) were invalid, mostly off-grid values such as `max_containers` 1 or 2 and `max_batch_size` 8. This is an observation on 24 tasks with our serving setup (vLLM on one H100), not a general claim about the model. Its `loadtest` lead over Qwen3-30B is not significant (0.358 vs 0.318, p = 0.63).
- Holm values in the extended table are over the 6-model family and differ from the pre-registered ones (for example Haiku vs gpt-oss-20b `loadtest`: 0.062 pre-registered, 0.108 extended). Opus vs Sonnet in `loadtest` is +0.063 [0.005, 0.133], Holm p = 0.108, so it is not separated after correction (`oneshot`: +0.175, Holm 0.007).

## Reproduce in one command

```bash
bash scripts/reproduce.sh
```

It creates a Python 3.11 venv from the lock file, runs the tests, verifies the frozen task set, regenerates the three results CSVs (summary, paired differences, invalid causes) for the main and post-freeze sets from the committed logs and compares them byte for byte with `results/` and `results/extended/`, and re-grades the oracle answers. It needs no API keys. `bash scripts/reproduce.sh --live` also runs a 2-task Haiku eval if `ANTHROPIC_API_KEY` is set. The individual commands are under [Step by step](#step-by-step).

## How CapacityBench meets the judging criteria

| Criterion | Where it is answered |
|---|---|
| 1. Better than existing evals | [What makes this different](#what-makes-this-different) |
| 2. Expert-quality tasks | [The tasks](#the-tasks) |
| 3. Trustworthy grader, code checks wherever possible | [Why you can trust the grader](#why-you-can-trust-the-grader) |
| 4. Results that separate models | Supported under the stated service model: [Headline result](#headline-result) and [Key findings](#key-findings); see the latency sensitivity in [Limitations](#limitations) |
| 5. Clean, standard format others can re-run | [Reproduce in one command](#reproduce-in-one-command), [Step by step](#step-by-step) and [Repo map](#repo-map) |

## Key findings

- **The benchmark separates models under the stated service model.** The pre-registered pair, Opus − Haiku, differs by +0.485 [0.336, 0.634] in `oneshot` and +0.264 [0.150, 0.370] in `loadtest` (paired bootstrap, p < 0.001 in both). The order Opus > Haiku > gpt-oss-20b > Qwen3-30B holds in both modes. Every other pair is separated after Holm correction (adjusted p ≤ 0.003), except two `loadtest` pairs, Haiku vs gpt-oss-20b and gpt-oss-20b vs Qwen3-30B (Holm p = 0.062 each). With slower batches and targets raised to match, the Opus–Haiku lead is no longer detectable (post-hoc sensitivity, inconclusive; [Limitations](#limitations)).
- **Load tests help the weaker models, not the strongest.** `loadtest` minus `oneshot`: Haiku +0.203, gpt-oss-20b +0.354, Qwen3-30B +0.295, but Opus −0.018 [−0.152, 0.106]. Weaker models gained more (Spearman −0.80 between `oneshot` score and gain; 4 models, descriptive).
- **Weaker models overclaim.** Among answers that predicted their own pass, the share that failed was 85% for gpt-oss-20b and 94% for Qwen3-30B in `oneshot`, against 6% for Opus. Load tests cut overclaiming for every model except Opus.
- **Agents that pass mostly pass cheaply.** Median efficiency among passing answers was above 0.7 in 7 of 8 model × mode cells, so our prediction that agents over-provision (H1) was not supported; many passing costs sit at the `min_containers` floor, where the cost landscape is flat. Losses come mostly from failing, and usually from several settings together: for 35–78% of sub-1.0 answers, no single setting changed to the oracle's value raised the score (`results/attribution.md`).
- **Opus is near the ceiling.** It passes 68 of 72 `oneshot` samples, and 42 of those score exactly 1.0. That is a limitation of this task set, and the reason for harder tiers (see [Limitations](#limitations)).

Pre-registered hypotheses (thesis A7), with the verdicts from thesis A9:

| # | Prediction | Verdict |
|---|---|---|
| H1 | Agents over-provision (median efficiency of passing answers < 0.7) | **Not supported** (above 0.7 in 7 of 8 cells) |
| H2 | `burst` traffic has the lowest pass rate | **Not supported** (strictly lowest in 1 of 8 cells) |
| H3 | `loadtest` beats `oneshot` for every model, more for stronger models | **Not supported** (not for Opus; weaker models gained more) |
| H4 | Agents overclaim (≥ 20% of predicted passes fail) | **Supported in 5 of 8 cells** |
| H5 | Opus vs Haiku, paired CI excludes 0 | **Supported in both modes**, under the stated service model (in the post-hoc latency sensitivity the lead is no longer detectable) |
| H6 | Does Opus `oneshot` beat the heuristic baseline? | Yes, +0.851 [0.735, 0.949], but **this is a low bar**: the heuristic passes only 2 of 24 tasks, and the 6 swapped-in tasks were chosen because it fails them |

## What makes this different

| Existing eval | What it grades | What it does not grade |
|---|---|---|
| devops-bench | Cluster state after a mid-task break | Latency or cost |
| InfraBench | Fixes for 12 incidents | Cost efficiency |
| CloudOpsBench | Fixes, cleanup and access without disruption | An SLO with a cost optimum |
| ITBench | SRE tasks | Provisioning cost |
| Terminal-Bench 4.1 | Command-line and software-engineering correctness | Non-functional targets |

What CapacityBench adds:
- **An exact optimum on the grid.** Every task has an exact cheapest passing config on the published grid (cheapest on the oracle seeds), so the score is in dollars left on the table, not just pass or fail.
- **Experimental design under a budget.** In `loadtest` mode the agent gets 8 load tests on one visible trace and is graded on 5 traces it never sees.
- **Real settings.** The knobs, the batching rule and the buffer rule follow Modal's documentation. Prices are Modal's list prices as cited in our planning docs (not re-fetched at build time). Cold starts for `embed-small` were measured on real Modal GPUs; `rerank-large` uses synthetic ones.
- **A ladder of non-LLM baselines** (naive < random < heuristic < oracle), so scores have a scale.
- **Frozen before any scored run.** Tasks, grader, prompt and model list were tagged and hashed, and the hypotheses registered, before any scored run.

**Novelty, stated honestly.** Searching a simulator for the cheapest config is established systems practice (Vidur, inference-fleet-sim), and grading a model against a solver's optimum exists too (ConstraintBench, OPT-Engine). What we did not find, after a brief search, is the combination: an eval of *agents*, on *real serverless settings*, scored by *cost against an exact chance-constrained optimum*, with a *budget of load tests*. Details: [thesis A3](docs/thesis.md#a3-what-exists-and-what-is-new).

## The tasks

- **24 tasks** = 3 traffic scenarios (`steady`, `diurnal`, `burst`) × 2 model profiles (`embed-small`, `rerank-large`) × target tightness. Each trace is 300 s of measured traffic after a 60 s warm-up.
- **The answer space is a published grid** of 5,184 configs: 3 GPUs (T4, L4, A100-40GB) × `max_batch_size` {1, 4, 16, 32} × `wait_ms` {0, 20, 50, 100} × `min_containers` {0, 1, 2, 4} × `buffer_containers` {0, 1, 2} × `max_containers` {4, 8, 16} × `scaledown_window` {10, 60, 180} s. An off-grid answer is invalid and scores 0.
- **Pass** means every target met on at least 4 of the 5 held-out traces.
- **Every task is accepted only if it leaves room to separate agents:** the naive config fails or is at most 50% efficient, the over-provisioned config fails or is at most 40% efficient, and an estimated 1–40% of the grid passes. 141 of 199 generated attempts were rejected.
- **Scaling matters.** The oracle's fleet peaks at 2–4 containers in 18 of 24 tasks; there are 15 distinct oracle configs.

**One example** (`burst-rerank-large-t0.6-a1`): near-zero traffic, then two bursts of about 101 requests per second, lasting 30 s and 32 s. Targets: p95 ≤ 593.9 ms, served ≥ 99.5%, idle spend ≤ $0.28 per trace. The oracle is an L4 with batch 32, `wait_ms` 20, one warm container, no buffer, a cap of 4 and a 10 s scale-down window. One Qwen3-30B `oneshot` answer chose the same L4 with batch 16, `wait_ms` 50, 2 warm containers plus 2 buffer containers, a cap of 16 and a 60 s window. It passed, but at about 3.5× the oracle's cost, so it scored 0.29 (`data/tasks.jsonl`, `results/attribution.csv`).

The simulator's rules (batching, autoscaling, billing) are written into the prompt, and the oracle is defined by them: [thesis A5](docs/thesis.md#a5-design).

## Why you can trust the grader

Every check below is code: a unit test, a reproducible run, or a measurement.

- **No LLM in the scoring path.** Scoring is deterministic code with fixed seeds.
- **Queueing theory.** One container, deterministic service: the simulated mean latency is 302 ms against the M/D/1 (Pollaczek–Khinchine) value of 300 ms. Four containers: the probability of waiting is 0.598 against Erlang C's 0.596, and the p95 queue wait is within 3.1%.
- **The oracle really is the optimum on the grid.** It is a branch-and-bound search over the full grid, with a lower bound that is valid by proof and was checked on 1,178 passing configs with 0 violations. A test checks that the pruned search returns exactly what exhaustive search returns on a reduced grid, and the tie-break test fails if the stop rule is changed to `LB ≥ best`.
- **p95 is nearest-rank,** so "at most 5% of requests over target" and "p95 ≤ target" are the same statement. NumPy's default interpolated p95 would have made the early stop reject a passing run at 2,682 of 2,980 trace sizes; nearest-rank gives 0 mismatches.
- **The oracle never sees the grading traffic.** It is chosen on 5 oracle seeds and checked on 5 validation seeds. The oracle and the agent are then both graded on the same 5 held-out traces, which neither saw. All 24 oracles pass at least 4 of 5 held-out traces (mean 4.83).
- **Same traffic on every re-run.** NumPy is pinned to an exact version. Each task stores the sha256 of every trace, and the grader refuses to score on a mismatch (all 360 hashes match).
- **Deterministic analysis.** Re-running `analysis/report.py` on the same logs reproduced `summary.csv`, `paired_diffs.csv` and `invalid_causes.csv` byte for byte. The loss attribution re-graded 720 logged answers and matched the logged score on all 720.
- **Checked against one real Modal deployment (a consistency check: one trace, one run).** We deployed 4 configs of a dedicated slow test task on Modal and replayed one burst trace once. Per target (4 configs × p95, served fraction and idle spend), 11 of 12 verdicts matched the simulator. The one config at the p95 boundary (`fail`) disagreed on p95 (real 1,841 ms, simulated 1,185 ms). The 4 of 4 overall verdicts are weak evidence: three of them are fails on idle spend, and the oracle's real p95 margin was only 6%, which depends on subtracting the 178.6 ms no-op round trip. With one trace and one run, this is a consistency check, not an error-rate estimate (`results/calibration.md`).

Details and every number's source: [thesis A6](docs/thesis.md#a6-why-the-grader-can-be-trusted) and [A8](docs/thesis.md#a8-running-evaluation-of-the-idea).

## Limitations

- **The simulator is not Modal.** Checked against one real Modal deployment (a consistency check: one trace, one run), the overall pass/fail verdicts and the cost order matched, nothing more. **Simulated p95 is optimistic:** it was 10–36% lower than real p95 on all 4 configs in that check. Scores are defined by the simulator's documented rules; we do not present simulated p95 as a prediction of real p95.
- **The latency scale is synthetic, and the p95 targets are set from it.** In a post-hoc sensitivity run, adding a constant 45 ms to every batch made 20 of the 24 tasks impossible to pass as written, and 90 ms made 22 of 24 impossible. The 12 `embed-small` tasks have p95 targets of 28–50 ms, below the roughly 75–105 ms of per-call overhead we measured on Modal in that check, on CPU sleep containers. So CapacityBench measures planning against a stated service model. It does not show whether a config meets these targets on real Modal.

**Latency sensitivity (post hoc, not pre-registered; `results/sensitivity/`).** Re-grading every answer with each batch 45 or 90 ms slower makes 20 or 22 of the 24 tasks impossible as written, because the p95 targets are tied to the simulator's synthetic latency tables. Raising each target by the same amount leaves 15 or 8 tasks. On those, Opus's lead over Haiku is no longer detectable: no 95% CI excludes 0, and Haiku's point estimate is higher in 3 of 4 cells, while the same tasks favour Opus without the overhead. This is inconclusive rather than a reversal: the subsets are small, they are not a random sample of tasks, and the agents' answers were chosen for the original latencies. The Claude models stay ahead of the open-weight models on point estimates. So the pre-registered results hold for the service model the agents were given, but the ranking of the top two models depends on its latencies.

- **The autoscaler is a documented simplification.** On that one real-Modal trace, Modal spread work across containers instead of dispatching LIFO, and kept buffer containers up through gaps between requests. Simulated cost was 9.3% and 6.8% below the measured cost on the two configs that test billing.
- **Both latency tables are synthetic.** `embed-small` was measured on real Modal GPUs, but only its cold starts are used: its real batch latencies were 3–5× faster than the table.
- **Opus is near saturation.** It passes 68 of 72 `oneshot` samples at about the oracle's cost, which leaves little room to rank stronger models. Future work: harder tiers, for example tighter targets or several endpoints per task.
- **The heuristic baseline is a low bar.** It passes 2 of 24 tasks, so "beats the heuristic" says little.
- **The oracles are concentrated.** 23 of 24 use `max_containers` 4, 23 use a 10 s scale-down window, and 22 use `wait_ms` 0, so a fixed guess at those values is often right.
- **24 tasks give wide CIs.** One endpoint per task, and no code execution for the agent.

**Disclosures** (the full list is in [thesis A9](docs/thesis.md#a9-results-limitations-and-how-this-maps-to-the-judging-criteria)):
- **Post-freeze models.** Sonnet 5.5 and gpt-oss-120b were added after the frozen results were seen. They appear only in the separate table above; the pre-registered tests use the 4 frozen models.
- **G2 reserve swap.** The Opus pilot (efficiency 0.981 among passing answers) triggered the pre-registered swap rule: the 6 loosest tasks (tightness 1.5) were replaced by tightness-0.6 reserves, chosen by baseline difficulty, never by model scores. The scored set therefore has no tightness-1.5 tasks.
- **Qwen context-length errors.** 2 Qwen3-30B `loadtest` samples hit the 32,768-token limit of our vLLM serving config (not of the model). They score 0 as invalid (ruling R25).
- **Pilot overlap.** The 6 pilot tasks were seen by Opus and Qwen3-30B before the freeze, and 2 of them by gpt-oss-20b. All 6 stayed in the set; A9 lists their IDs.
- **Scope of the real-Modal check.** One trace, one run, on CPU containers that sleep. Three deviations from the plan, including a cold-start filter chosen after seeing the data, on which the one p95 disagreement depends (A6).
- **Modal spend:** $7.86 of our $280 credit, from `modal billing report --for today` at 16:16: $5.72 serving gpt-oss-20b and Qwen3-30B, $2.09 serving gpt-oss-120b, about $0.04 for the GPU measurement and about $0.01 for the real-Modal check. All apps were verified stopped at 16:16 (`modal app list`).

## Step by step

Verified from a fresh clone on Python 3.11, on one machine: clone to green tests took about 78 s, and 194 tests pass.

```bash
git clone https://github.com/leojqian/CapacityBench.git && cd CapacityBench
uv venv -p 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
uv pip install --python .venv/bin/python -e .
.venv/bin/pytest -q                                   # 194 passed
shasum -a 256 data/tasks.jsonl                        # ad88c3795b426be11faccf349192d7992cb4980ff0d9d655f11483dec503e9e5
.venv/bin/python -m capacitybench.generate --check data/tasks.jsonl
export ANTHROPIC_API_KEY=...                          # your key
.venv/bin/inspect eval capacitybench/inspect_task.py -T mode=oneshot --model anthropic/claude-haiku-5-5 --limit 2
.venv/bin/python analysis/report.py <logs-dir> --tasks data/tasks.jsonl --models models.txt --out report_out

# Reproduce our numbers from our committed logs, and compare with results/
.venv/bin/python analysis/report.py logs --tasks data/tasks.jsonl --models models.txt --out report_out
cmp report_out/summary.csv results/summary.csv && cmp report_out/paired_diffs.csv results/paired_diffs.csv

# Grade answers with the CLI (the oracle's own answers score 1.0)
.venv/bin/python -m capacitybench.grade --tasks data/tasks.jsonl --answers tests/fixtures/oracle_answers.jsonl --out report_out/oracle_results.jsonl

# The full run: every model in models.txt, both modes, 3 epochs (needs inspect on PATH)
source .venv/bin/activate && bash scripts/run_all.sh
```

- **What the checks show.** `generate --check` confirms that all 360 traces match their stored sha256, in about 0.7 s. Re-running `analysis/report.py` on the committed logs reproduced `summary.csv`, `paired_diffs.csv` and `invalid_causes.csv` byte for byte.
- **`--limit 2` runs 6 samples,** because the task defaults to 3 epochs. Add `--epochs 1` for 2 samples.
- **Never run `capacitybench.generate` without `--check`.** Without it, the command generates a new task set instead of checking the frozen one; with `--force` it overwrites `data/tasks.jsonl`, and it does not reproduce the G2 reserve swap.
- **Plain pip instead of uv:** `python3.11 -m venv .venv && .venv/bin/pip install -r requirements-lock.txt && .venv/bin/pip install -e .` (not part of the fresh-clone check).
- **Where the logs live.** The eval logs are committed: `logs/` holds the pre-registered run (the 4 frozen models), `logs-extra/` the post-freeze models (Sonnet 5.5, gpt-oss-120b) and `logs-pilot/` the G2 pilot. `run_all.sh` writes one Inspect `.eval` log per model and mode to `logs/`; set `LOG_DIR` to change it (for example `MODELS_FILE=models_extra.txt LOG_DIR=logs-extra bash scripts/run_all.sh`). Every reported number comes from `analysis/report.py`, not from Inspect's console means.
- **Open-weight models** need the vLLM endpoints on Modal: see [`modal_serving/README.md`](modal_serving/README.md). After any Modal session, run `bash scripts/modal_teardown.sh`. The full run and the Modal-served models were not part of the fresh-clone check.

## Frozen task set (`frozen-v1`)

Scored runs use the task set and grader exactly as tagged `frozen-v1`. Check your copy before re-running:

```bash
shasum -a 256 data/tasks.jsonl   # ad88c3795b426be11faccf349192d7992cb4980ff0d9d655f11483dec503e9e5
```

Frozen at the tag: `data/tasks.jsonl`, `data/profiles.json`, `pyproject.toml`, `models.txt`, and `capacitybench/{schema,traffic,sim,grade,prompts,inspect_task}.py`. Changing any of them needs a new tag and a disclosure in thesis A9.

G2 pilot (before the freeze, 1 epoch): the first 6 tasks (all at tightness 0.8) were seen by `claude-opus-5-5` and `qwen3-30b-a3b`, and two of them (`steady-embed-small-t0.8-a4`, `steady-rerank-large-t0.8-a0`) by `gpt-oss-20b` in a 2-sample pre-freeze check. All 6 stayed in the set. The G2 rule then swapped the 6 loosest tasks (tightness 1.5) for reserve tasks chosen by baseline difficulty; see the commit `data: G2 reserve swap`.

## Repo map

| Folder | What it holds |
|---|---|
| `capacitybench/` | The benchmark: traffic generator, simulator, oracle, grader, task generator, prompts and the Inspect task |
| `data/` | The 24 frozen tasks, GPU profiles, reserve tasks, measured cold starts and the task used for the real-Modal check |
| `tests/` | The test suite, including the queueing-theory and oracle checks |
| `scripts/` | `run_all.sh` (full run) and `modal_teardown.sh` |
| `analysis/` | `report.py` (tables, CIs, figures), loss attribution and search-pattern analysis |
| `results/` | Every reported number and figure; `results/extended/` holds the post-freeze models |
| `logs/`, `logs-extra/`, `logs-pilot/` | Inspect eval logs: the pre-registered run, the post-freeze models and the G2 pilot |
| `modal_serving/` | vLLM apps serving the open-weight models on Modal |
| `modal_profiling/`, `modal_calibration/` | GPU cold-start measurement and the one-trace real-Modal consistency check |
| `probe/` | The free-form probe: models write a Modal app with no grid |
| `docs/` | Thesis (spec and write-up), build plan, explainer, video script, submission-form answers |

## Documents

| Document | What it holds |
|---|---|
| [`docs/thesis.md`](docs/thesis.md) | **The spec and the write-up:** claim (A1), prior work (A3), construct (A4), design (A5), grader validity and the real-Modal check (A6), hypotheses (A7), gates and measured numbers (A8), results, disclosures and limitations (A9), objections (A10) |
| [`docs/explainer.md`](docs/explainer.md) | A plain-language walkthrough of the whole project, from zero background |
| [`docs/video_script.md`](docs/video_script.md) | The video script (under 2 minutes) |
| [`docs/submission.md`](docs/submission.md) | The submission-form answers, including the short write-up |
| [`docs/superpowers/plans/2026-12-05-capacitybench.md`](docs/superpowers/plans/2026-12-05-capacitybench.md) | The implementation plan: tasks, interfaces, tests, timeline and gates |
| [`results/calibration.md`](results/calibration.md), [`results/probe.md`](results/probe.md) | The one-trace real-Modal consistency check and the free-form probe |
| [`results/attribution.md`](results/attribution.md), [`results/search_pattern.md`](results/search_pattern.md) | Where agents lose money, and how they search with load tests |
| [`AGENTS.md`](AGENTS.md) | Instructions for coding agents working on this repo: reading order, shorthand, ownership, commands and the rules that must not break |
| [`reports/AI frontier evals hackathon ideas.md`](reports/AI%20frontier%20evals%20hackathon%20ideas.md) | Background research on the 2026 evals landscape, and why we chose this project |
| [`research_notes/`](research_notes/) | Source notes behind the report |
