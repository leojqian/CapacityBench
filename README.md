# CapacityBench: do AI agents buy the cheapest GPU capacity that meets the SLO?

Entry for the **Systems track (Modal)** of the Frontier AI Evals Hackathon at Cornell, 2026-12-05. Team: dridteam.

Infrastructure benchmarks grade whether a service *works*; CapacityBench grades whether an AI agent can *provision* it. The agent picks a Modal deployment config (GPU, `@modal.batched(max_batch_size, wait_ms)`, `min_containers`, `buffer_containers`, `max_containers`, `scaledown_window`) that must meet p95 latency, served-fraction and idle-spend targets on traffic it never saw. A deterministic simulator grades it against the cheapest config on the grid that passes: `score = passed × min(1, oracle held-out cost ÷ agent held-out cost)`, with no LLM anywhere in grading.

## Headline result

Mean score, with a 95% bootstrap CI over the 24 tasks (4 models × 2 modes × 24 tasks × 3 epochs, pre-registered at tag `frozen-v1`). Post-freeze models were added after we froze the tasks, grader and model list and saw the first results; same tasks, grader and prompt; reported separately and not part of the pre-registered tests. These results, including the model ranking, hold under the stated service model; if every batch is 45 or 90 ms slower and the targets are raised to match, Opus's lead over Haiku is no longer detectable (see [Limitations in brief](#limitations-in-brief)).

| Model | `oneshot` (plan from the spec) | `loadtest` (+ 8 load tests on one visible trace) |
|---|---|---|
| Claude Opus 5.5 | **0.909** [0.823, 0.976] | **0.891** [0.784, 0.972] |
| Claude Sonnet 5.5 (post-freeze) | 0.734 [0.616, 0.833] | 0.828 [0.717, 0.928] |
| Claude Haiku 5.5 | 0.424 [0.299, 0.548] | 0.627 [0.506, 0.732] |
| gpt-oss-20b (served on Modal) | 0.120 [0.064, 0.183] | 0.474 [0.366, 0.579] |
| gpt-oss-120b (post-freeze, served on Modal) | 0.047 [0.009, 0.093] | 0.358 [0.228, 0.493] |
| Qwen3-30B-A3B (served on Modal) | 0.023 [0.000, 0.059] | 0.318 [0.213, 0.436] |
| Non-LLM baselines: heuristic · random · naive · over-provision | 0.058 · 0.020 · 0.000 · 0.000 | (no mode) |

![Mean score by model and mode, with 95% bootstrap CIs, next to the non-LLM baselines](results/fig_score_by_model.png)

Sources: `results/summary.csv` (pre-registered) and `results/extended/summary.csv` (post-freeze). Key findings and hypotheses: [`docs/writeup.md`](docs/writeup.md#results).

## Reproduce in one command

```bash
bash scripts/reproduce.sh
```

It creates a Python 3.11 venv from the lock file, runs the tests, verifies the frozen task set, regenerates the three results CSVs (summary, paired differences, invalid causes) for the main and post-freeze sets from the committed logs and compares them byte for byte with `results/` and `results/extended/`, and re-grades the oracle answers. It needs no API keys. `bash scripts/reproduce.sh --live` also runs a 2-task Haiku eval if `ANTHROPIC_API_KEY` is set. The individual commands are under [`docs/reproduce.md`](docs/reproduce.md).

## Platform, licence and dataset documentation

- **arm64 is the reference platform.** The stored trace hashes are reproduced on arm64 (for example Apple silicon). On x86_64 they differ at about 1e-10 ms, so the grader refuses to score there; it fails loudly. CI ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) runs on an arm64 macOS runner.
- **Licence (proposed until every author agrees).** Code is MIT ([`LICENSE`](LICENSE)); the files under `data/` are CC BY 4.0 ([`data/LICENSE`](data/LICENSE)). The eval logs (`logs/`, `logs-extra/`, `logs-pilot/`) are **not** licensed: the model providers' terms for outputs are still to be checked. No licence is stated yet for `docs/` and `results/`.
- **Dataset documentation:** [`DATASHEET.md`](DATASHEET.md), [`croissant.json`](croissant.json) (v2 task set) and [`CITATION.cff`](CITATION.cff).

## Limitations in brief

- **The latency scale is synthetic, and the p95 targets are set from it.** So CapacityBench measures planning against a stated service model. It does not show whether a config meets these targets on real Modal.
- **Latency sensitivity (post hoc, not pre-registered).** With every batch 45 or 90 ms slower and the targets raised to match, Opus's lead over Haiku is no longer detectable: no 95% CI excludes 0. This is inconclusive rather than a reversal.
- **Checked against one real Modal deployment (a consistency check: one trace, one run, on CPU containers that sleep).** 11 of 12 per-target verdicts matched; the one config at the p95 boundary disagreed on p95. Simulated p95 was 10–36% lower than real p95 on all 4 configs in that check.
- **Opus is near saturation.** It passes 68 of 72 `oneshot` samples, which leaves little room to rank stronger models.

All limitations and disclosures: [`docs/limitations.md`](docs/limitations.md).

## Repo map

| Folder | What it holds |
|---|---|
| `capacitybench/` | The benchmark: simulator, oracle, grader, task generator, prompts and the Inspect task |
| `data/` | The 24 frozen tasks and GPU profiles |
| `tests/` | The test suite |
| `scripts/` | `reproduce.sh`, `run_all.sh` and `modal_teardown.sh` |
| `analysis/` | `report.py` and the other analyses |
| `results/` | Every reported number and figure ([index](results/README.md)) |
| `logs/`, `logs-extra/`, `logs-pilot/` | Inspect eval logs |
| `modal_serving/`, `modal_profiling/`, `modal_calibration/` | Modal apps: model serving, GPU measurement, the real-Modal check |
| `probe/` | The free-form probe |
| `website/` | An interactive demo site (static; replays precomputed grader results for the 6 pilot tasks). See [`website/README.md`](website/README.md) |
| `docs/` | Write-up, thesis, explainer, submission answers, video script; `docs/process/` holds the build plan and planning notes |

## Documents

| Document | What it holds |
|---|---|
| [`docs/writeup.md`](docs/writeup.md) | The write-up: what we measure, why existing evals miss it, tasks, grader, results |
| [`docs/limitations.md`](docs/limitations.md) | All limitations and disclosures |
| [`docs/reproduce.md`](docs/reproduce.md) | Step-by-step commands to reproduce and re-run |
| [`docs/thesis.md`](docs/thesis.md) | The spec and the source of every number (A1–A10) |
| [`docs/explainer.md`](docs/explainer.md) | A plain-language walkthrough of the whole project, from zero background |
| [`docs/submission.md`](docs/submission.md) | The submission-form answers |
| [`docs/video_script.md`](docs/video_script.md) | The video script (under 2 minutes) |
| [`results/README.md`](results/README.md) | What each results file holds, its status and how to regenerate it |

## Frozen task set (`frozen-v1`)

Scored runs use the task set and grader exactly as tagged `frozen-v1`. Check your copy before re-running:

```bash
shasum -a 256 data/tasks.jsonl   # ad88c3795b426be11faccf349192d7992cb4980ff0d9d655f11483dec503e9e5
```

Frozen at the tag: `data/tasks.jsonl`, `data/profiles.json`, `pyproject.toml`, `models.txt`, and `capacitybench/{schema,traffic,sim,grade,prompts,inspect_task}.py`. Changing any of them needs a new tag and a disclosure in thesis A9.

G2 pilot (before the freeze, 1 epoch): the first 6 tasks (all at tightness 0.8) were seen by `claude-opus-5-5` and `qwen3-30b-a3b`, and two of them (`steady-embed-small-t0.8-a4`, `steady-rerank-large-t0.8-a0`) by `gpt-oss-20b` in a 2-sample pre-freeze check. All 6 stayed in the set. The G2 rule then swapped the 6 loosest tasks (tightness 1.5) for reserve tasks chosen by baseline difficulty; see the commit `data: G2 reserve swap`.
