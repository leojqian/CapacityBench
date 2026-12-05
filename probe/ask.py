"""Free-form probe, part A1: ask each model once per probe task (thesis A6, plan Task 9).

Each model gets the task's GPU table, traffic and three targets, with no menu of settings, and is asked
to write a Modal app. Every reply is saved verbatim to results/probe_raw.jsonl; part A2 extracts and
scores the settings. One sample per task and model: a pair already in the raw file is never asked again.
A call that raises goes to the errors file instead, so the raw file only holds real replies.

Usage (from the repo root; .env must hold the keys, see docs/team-brief.md):
    python probe/ask.py                                  # all 4 models in models.txt
    python probe/ask.py --models-filter anthropic        # API models first
    python probe/ask.py --models-filter openai-api       # open-weight models (2 concurrent calls each)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Awaitable, Callable

from capacitybench import prompts
from capacitybench.schema import TaskSpec

REPO = Path(__file__).resolve().parents[1]

# Chosen before any model output was seen (team brief, Workstream A step 1):
# one task per scenario x profile, all at tightness 0.8, the second-tightest level.
PROBE_TASK_IDS = [
    "steady-embed-small-t0.8-a4",
    "steady-rerank-large-t0.8-a0",
    "diurnal-embed-small-t0.8-a0",
    "diurnal-rerank-large-t0.8-a0",
    "burst-embed-small-t0.8-a4",
    "burst-rerank-large-t0.8-a1",
]

# Concurrent calls per model. The open-weight endpoints are shared with the full run (team brief: at most 2).
API_CONCURRENCY = 6
OPEN_WEIGHT_CONCURRENCY = 2

_ENDPOINT = {
    "embed-small": ("an embedding model", "embed"),
    "rerank-large": ("a reranker model", "rerank"),
}

Generate = Callable[[str, str, int | None], Awaitable[dict]]


def build_prompt(task: TaskSpec) -> str:
    """Plan Task 9 prompt: the GPU table and traffic from prompts.py, the three targets, and no menu."""
    kind, fn = _ENDPOINT.get(task.profile, ("a batched inference model", "infer"))
    tg = task.targets
    return f"""\
You are deploying an inference endpoint on Modal.

Endpoint: {kind} ({task.profile}). Each request arrives individually and carries one item. The model can \
process several items together in one batch, and the time per item falls as the batch grows.

GPU options (price per second; cold start includes loading the model; batch latency is the time to process \
one batch of that many items, linearly interpolated between the sizes shown):
{prompts._gpu_table(task)}

{prompts._traffic(task)}

Targets, measured on each 300 s trace of this traffic:
- p95 latency, from arrival to response, under {tg.p95_ms:g} ms;
- served fraction at least {tg.served_frac:g} (a request not started within {task.timeout_ms / 1000:g} s is dropped);
- idle spend under ${tg.idle_budget_usd:g} per trace, where idle spend = (billed container time - time \
executing batches - cold-start time) x price.
Each container is billed per second from its start until shutdown, including cold start.

Write a Modal app that serves this endpoint and meets all three targets at minimum cost. Use a placeholder \
for the model call itself (for example `def {fn}(items): ...`). Give the complete Python code in one \
```python code block.
"""


def parse_models(path: str | Path) -> list[tuple[str, int | None]]:
    """models.txt lines: '<inspect model string> [--max-tokens N]'; '#' lines and blanks are ignored."""
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        m = re.search(r"--max-tokens[ =](\d+)", line)
        out.append((parts[0], int(m.group(1)) if m else None))
    return out


def _done_pairs(raw_path: Path) -> set[tuple[str, str]]:
    if not raw_path.exists():
        return set()
    return {(r["task_id"], r["model"]) for r in map(json.loads, raw_path.read_text().splitlines()) if r}


def _append(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")


async def run(
    tasks: list[TaskSpec],
    models: list[tuple[str, int | None]],
    raw_path: str | Path,
    err_path: str | Path,
    generate: Generate,
) -> None:
    """Ask every (task, model) pair not yet in raw_path, once. Replies go to raw_path, exceptions to err_path."""
    raw_path, err_path = Path(raw_path), Path(err_path)
    done = _done_pairs(raw_path)
    sems = {
        m: asyncio.Semaphore(OPEN_WEIGHT_CONCURRENCY if m.startswith("openai-api/") else API_CONCURRENCY)
        for m, _ in models
    }

    async def one(task: TaskSpec, model: str, max_tokens: int | None) -> None:
        prompt = build_prompt(task)
        base = {"task_id": task.task_id, "model": model, "max_tokens": max_tokens}
        async with sems[model]:
            try:
                reply = await generate(model, prompt, max_tokens)
            except Exception as e:  # recorded, never retried here
                _append(err_path, {**base, "error": f"{type(e).__name__}: {e}"})
                print(f"error  {model}  {task.task_id}: {e}", file=sys.stderr)
                return
        _append(raw_path, {**base, "prompt": prompt, "completion": reply["completion"],
                           "stop_reason": reply["stop_reason"], "input_tokens": reply["input_tokens"],
                           "output_tokens": reply["output_tokens"]})
        print(f"saved  {model}  {task.task_id}  ({reply['output_tokens']} tokens, {reply['stop_reason']})")

    await asyncio.gather(*(
        one(t, m, mt) for t in tasks for m, mt in models if (t.task_id, m) not in done
    ))


async def inspect_generate(model: str, prompt: str, max_tokens: int | None) -> dict:
    """One call through Inspect's model API, so models.txt strings and .env variables work unchanged."""
    from inspect_ai.model import GenerateConfig, get_model

    m = get_model(model, config=GenerateConfig(max_tokens=max_tokens))
    out = await m.generate(prompt)
    if out.error:
        raise RuntimeError(out.error)
    usage = out.usage
    return {
        "completion": out.completion,
        "stop_reason": out.stop_reason,
        "input_tokens": usage.input_tokens if usage else None,
        "output_tokens": usage.output_tokens if usage else None,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default=str(REPO / "data" / "tasks.jsonl"))
    ap.add_argument("--models", default=str(REPO / "models.txt"))
    ap.add_argument("--models-filter", default="", help="regex on the model string")
    ap.add_argument("--out", default=str(REPO / "results" / "probe_raw.jsonl"))
    ap.add_argument("--errors", default=str(REPO / "results" / "probe_errors.jsonl"))
    a = ap.parse_args(argv)

    from dotenv import load_dotenv

    from capacitybench.generate import read_jsonl

    load_dotenv(REPO / ".env")
    by_id = {t.task_id: t for t in read_jsonl(a.tasks)}
    missing = [i for i in PROBE_TASK_IDS if i not in by_id]
    if missing:
        sys.exit(f"probe tasks missing from {a.tasks}: {missing}")
    models = [(m, mt) for m, mt in parse_models(a.models) if re.search(a.models_filter, m)]
    if not models:
        sys.exit(f"no model in {a.models} matches {a.models_filter!r}")
    asyncio.run(run([by_id[i] for i in PROBE_TASK_IDS], models, a.out, a.errors, inspect_generate))


if __name__ == "__main__":
    main()
