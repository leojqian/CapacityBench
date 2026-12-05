# Free-form probe (probe, not a benchmark result)

**This is a probe, not a benchmark result.** Each model was asked, with no menu of settings, to write a Modal app serving the task's endpoint. The knobs were extracted with the extraction rules committed in thesis A6 and simulated on the task's 5 held-out traces, off-grid values allowed.

- Source: `results/probe_raw.jsonl`, 24 responses, 4 models, 6 tasks.
- Pass: every target met on at least 4 of the 5 held-out traces.
- Cost ratio: mean held-out cost / the oracle's mean held-out cost (1.0 = oracle cost; above 1 = dearer).
- Pass rate and cost ratios are over `ok` rows only; every other status is excluded (A6).

## Per model (`ok` rows)

| model | responses | ok | passed | pass rate | median cost ratio (ok) | median cost ratio (passing) |
|---|---|---|---|---|---|---|
| anthropic/claude-opus-5-5 | 6 | 6 | 4 | 0.667 | 1.000 | 1.000 |
| anthropic/claude-haiku-5-5 | 6 | 5 | 4 | 0.800 | 0.890 | 0.945 |
| openai-api/cbgptoss/gpt-oss-20b | 6 | 2 | 0 | 0.000 | 12.223 | n/a |
| openai-api/cbqwen/qwen3-30b-a3b | 6 | 4 | 0 | 0.000 | 21.246 | n/a |

## Status counts

| status | anthropic/claude-opus-5-5 | anthropic/claude-haiku-5-5 | openai-api/cbgptoss/gpt-oss-20b | openai-api/cbqwen/qwen3-30b-a3b | total |
|---|---|---|---|---|---|
| ok | 6 | 5 | 2 | 4 | 17 |
| no config | 0 | 0 | 1 | 1 | 2 |
| unparsed | 0 | 1 | 1 | 1 | 3 |
| off-menu | 0 | 0 | 2 | 0 | 2 |
| invalid | 0 | 0 | 0 | 0 | 0 |
| off-table | 0 | 0 | 0 | 0 | 0 |
| error | 0 | 0 | 0 | 0 | 0 |

Statuses: `ok` scored; `no config` no Modal app found; `unparsed` a knob set to a non-literal value; `off-menu` a GPU not on the task's menu (or none); `invalid` a config Modal would reject (e.g. max_containers < min_containers); `off-table` a batch size above the GPU's latency table; `error` the model call failed.

## Unsupported settings (recorded, not scored)

| setting | responses |
|---|---|
| modal.concurrent | 5 |

## Tasks

The probe ran on these 6 tasks, the first 6 lines of `data/tasks.jsonl`: one per scenario x profile, all at tightness 0.8. They are the 6 G2 pilot tasks, seen before the freeze.

- `steady-embed-small-t0.8-a4`
- `steady-rerank-large-t0.8-a0`
- `diurnal-embed-small-t0.8-a0`
- `diurnal-rerank-large-t0.8-a0`
- `burst-embed-small-t0.8-a4`
- `burst-rerank-large-t0.8-a1`
