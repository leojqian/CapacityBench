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

G2 pilot (before the freeze, 1 epoch): the first 6 tasks (all at tightness 0.8) were seen by `claude-opus-5-5` and `qwen3-30b-a3b`, and two of them (`steady-embed-small-t0.8-a4`, `steady-rerank-large-t0.8-a0`) by `gpt-oss-20b` in a 2-sample pre-freeze check. All 6 stayed in the set. The G2 rule then swapped the 6 loosest tasks (tightness 1.5) for reserve tasks chosen by baseline difficulty; see the commit `data: G2 reserve swap`.
