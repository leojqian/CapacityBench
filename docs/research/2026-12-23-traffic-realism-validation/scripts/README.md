# Analysis scripts (round 7)

`extract.py` builds per-window arrival statistics for CapacityBench synthetic traffic and for public real traces. `report.py` turns that output into the tables in [`../notes/empirical_comparison.md`](../notes/empirical_comparison.md). No trace data and no outputs are committed.

## Commands

```bash
# 1. Download the public traces into one folder (see Sources), then:
python -I extract.py <traces_dir> <worktree> <out_dir> [<dev6_tasks.jsonl>]   # about 1 min
python -I report.py <out_dir>                                                 # writes <out_dir>/tables.md
```

- `<traces_dir>`: the folder of downloaded public traces, with the file names under Sources.
- `<worktree>`: a CapacityBench checkout. `extract.py` puts it on `sys.path` itself (`-I` ignores `PYTHONPATH`) and reads its `data/v2/tasks.jsonl`.
- `<out_dir>`: where `windows.jsonl`, `gaps.jsonl` and `tables.md` are written.
- `<dev6_tasks.jsonl>`: optional, the dev6 task file. Default: `<worktree>/results/v2/tuning/dev6/tasks.jsonl`. The `DEV6_SNAPSHOT` environment variable overrides both.
- Interpreter: Python 3.11 with numpy (the notes used numpy 2.4.6) and pydantic. No pandas or scipy.
- The scripts use a fixed analysis RNG (`default_rng(20261223)`) to sample real windows, so a rerun on the same inputs is byte-identical.

## Inputs used in the analysis

- **dev6:** a 53-task snapshot of the round-6 development draw, taken while that round was still being written. Its sha256 starts `2f6bdd7b` (full value in the notes). The branch that produced it was `v2-redesign-gen`; the file is not in this branch.
- **data/v2:** the 96-task Amendment A set, `data/v2/tasks.jsonl` (sha256 starts `3733a7c7`).
- **Dev seeds only.** Every task's trace is built from `derive_seed(task_id, "dev", 0)`, and the script asserts it equals the task's stored `dev_seed`. No oracle, validation or held-out seed is read.

## Sources

Public traces, downloaded once and not committed. Attribution and licence terms apply to anyone who redistributes them.

| Trace | Licence | Where to get it | File names the script expects |
|---|---|---|---|
| Azure LLM inference 2023, 2024 and Azure Functions 2021 (Azure Public Dataset) | CC BY 4.0 | <https://github.com/Azure/AzurePublicDataset> ([2023](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md), [2024](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md), [Functions 2021](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md)) | `AzureLLMInferenceTrace_code.csv`, `AzureLLMInferenceTrace_conv.csv` (2023); `az24_code.csv`, `az24_conv.csv` (2024 week-long code and conversation files, renamed); `af2021/AzureFunctionsInvocationTraceForTwoWeeksJan2021.txt` |
| BurstGPT | CC BY 4.0 | <https://github.com/HPMLL/BurstGPT> | `BurstGPT_1.csv` |
| Mooncake (FAST25 release) | Apache-2.0 | <https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release> | `mooncake_conv.jsonl`, `mooncake_tool.jsonl` (the conversation and toolagent traces, renamed) |

The licence column follows [`../notes/trace_derived_construction.md`](../notes/trace_derived_construction.md) (Q5), which inferred it from each repository's README and did not fetch every licence file. Check the licence in each repository before redistributing anything derived from it.
