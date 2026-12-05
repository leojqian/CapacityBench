# dridteam: CapacityBench

Entry for the **Systems track (Modal)** of the Frontier AI Evals Hackathon at Cornell (2026-12-05).

**CapacityBench** asks frontier agents to configure a serverless inference endpoint so that it meets its p95 latency, throughput and idle-spend targets on traffic it has never seen, at the lowest cost. The settings the agent controls are GPU, `@modal.batched(max_batch_size, wait_ms)`, `min_containers`, `buffer_containers`, `max_containers` and `scaledown_window`. Each answer is scored against the exact optimum, which a validated discrete-event simulator computes.

| Document | What it holds |
|---|---|
| [`AGENTS.md`](AGENTS.md) | **Start here if you are an agent, or are briefing one:** the reading order, shorthand, ownership, how to claim a task, and the rules that must not break |
| [`docs/thesis.md`](docs/thesis.md) | The thesis and spec: claim, novelty, construct, design, grader validity, pre-registered hypotheses, and a running evaluation of the idea |
| [`docs/superpowers/plans/2026-12-05-capacitybench.md`](docs/superpowers/plans/2026-12-05-capacitybench.md) | The implementation plan: tasks, interfaces, tests, a 3-person timeline and gates |
| [`docs/explainer.md`](docs/explainer.md) | A plain-language walkthrough of the whole project, from zero background |
| [`reports/AI frontier evals hackathon ideas.md`](reports/AI%20frontier%20evals%20hackathon%20ideas.md) | Background research on the 2026 evals landscape, the hackathon's tracks and sponsors, and project ideas we ranked |
| [`research_notes/`](research_notes/) | Source notes behind the report |

Status: implementation complete; task set and grader frozen at tag `frozen-v1`; full run in progress.

## Frozen task set (`frozen-v1`)

Scored runs use the task set and grader exactly as tagged `frozen-v1`. Check your copy before re-running:

```bash
shasum -a 256 data/tasks.jsonl   # ad88c3795b426be11faccf349192d7992cb4980ff0d9d655f11483dec503e9e5
```

Frozen at the tag: `data/tasks.jsonl`, `data/profiles.json`, `pyproject.toml`, `models.txt`, and `capacitybench/{schema,traffic,sim,grade,prompts,inspect_task}.py`. Changing any of them needs a new tag and a disclosure in thesis A9.

G2 pilot (before the freeze, 1 epoch): the first 6 tasks (all at tightness 0.8) were seen by `claude-opus-5-5` and `qwen3-30b-a3b`. All 6 stayed in the set. The G2 rule then swapped the 6 loosest tasks (tightness 1.5) for reserve tasks chosen by baseline difficulty; see the commit `data: G2 reserve swap`.

## What an agent sees

A task describes an inference endpoint, the available GPU options and prices, traffic, and three targets: p95 latency, served fraction, and idle spend. The agent answers with one deployment config:

- GPU
- maximum batch size and batch wait time
- minimum, buffer, and maximum containers
- scale-down window

The agent receives no oracle config or held-out traffic. It may call load tests on a separate development seed, depending on the agent mode.

## Install

Python 3.11 or newer is required. The team uses Python 3.14 in the event environment.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

## Run the evaluation

Rerun the full evaluation and report:

```bash
bash scripts/run_all.sh && python analysis/report.py logs/
```

The report reads the Inspect logs and writes `results/summary.csv` with one row per model and mode.

To grade an answers file directly:

```bash
python -m capacitybench.grade --tasks data/tasks.jsonl --answers answers.jsonl --out results.jsonl
```

Answers are JSON Lines. Each line identifies a task and contains a JSON answer with a `config` object:

```json
{"task_id":"steady-embed-small-t0.8-a4","answer":"{\"config\":{\"gpu\":\"L4\",\"max_batch_size\":16,\"wait_ms\":20,\"min_containers\":1,\"buffer_containers\":0,\"max_containers\":8,\"scaledown_window_s\":60}}"}
```

## Add a model

Add one non-comment line to `models.txt`:

```text
provider/model-name --max-tokens 16000
```

The first field is the Inspect model string. Remaining fields are generation flags passed to `inspect eval`. API keys and open-weight endpoint variables belong in `.env`, not in Git.

Open-weight providers use the base URL and API key variables documented in `modal_serving/README.md`.

## Results

| Model | Mode | Pass rate | Mean score | 95% CI |
|---|---|---:|---:|---:|
| Pending `results/summary.csv` | Pending full run | Pending | Pending | Pending |

This table is a placeholder until the core owner supplies the full-run report. It is not a benchmark result until the run is complete.

## Grader trust

The benchmark freezes the task set and grader before scored runs. A deterministic simulator grades held-out traces and refuses to score if a regenerated trace does not match its stored SHA-256 fingerprint.

Checks already committed in the project include:

- Erlang C waiting probability: 0.598 simulated against 0.596 expected
- M/D/1 mean latency: 302 ms simulated against 300 ms expected
- The pruned oracle matches exhaustive search on the reduced grid
- 0 lower-bound violations in 1,178 passing configurations

These checks support the simulator and oracle. They are not claims from another model or LLM judge.

## Fresh-clone check

After `frozen-v1` exists, verify the checkout and oracle fixture as follows:

```bash
git clone --branch frozen-v1 --single-branch . /tmp/cb
cd /tmp/cb
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -q
.venv/bin/python -m capacitybench.grade \
  --tasks data/tasks.jsonl \
  --answers tests/fixtures/oracle_answers.jsonl \
  --out /tmp/cb-results.jsonl
```

Every oracle answer should score `1.0` on tasks whose oracle held-out pass count is at least 4.

## Limitations

- Scores use a simulator, even though GPU latency and cold-start profiles come from measurements.
- Held-out traces are deterministic and sampled, not a production workload.
- The config grid does not cover every possible Modal deployment pattern.
- The free-form probe is supporting evidence and is not a benchmark result.
- Any omitted or failed calibration, probe, Docker, or real-GPU check is reported as a limitation rather than inferred as a pass.
