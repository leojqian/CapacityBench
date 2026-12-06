"""Free-form probe, part 1 (plan Task 9, thesis A6): prompt and model calls.

Asks every model in models.txt, once per probe task, to write a Modal app for the task's endpoint.
The prompt shows the GPU table, the traffic description and the targets, and never the grid.
Raw responses go to results/probe_raw.jsonl, one JSON object per line:

    {"task_id": ..., "model": ..., "response": "<full output>", "error": null}

`error` is null, or a short message if the call failed, in which case `response` is "".
Part 2 (probe/extract.py, probe/score.py) extracts the knobs and simulates them.

Run from the repo root:  python -m probe.ask
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shlex
import time
from pathlib import Path
from urllib.parse import urlparse

from capacitybench import prompts
from capacitybench.schema import TaskSpec

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_PATH = REPO_ROOT / "data" / "tasks.jsonl"
MODELS_PATH = REPO_ROOT / "models.txt"
OUT_PATH = REPO_ROOT / "results" / "probe_raw.jsonl"

# The first 6 lines of data/tasks.jsonl: one task per scenario x profile, all at tightness 0.8.
# They are also the 6 G2 pilot tasks.
N_PROBE_TASKS = 6

API_CONCURRENCY = 6  # per API model: all 6 tasks at once
OPEN_WEIGHT_CONCURRENCY = 2  # per Modal vLLM endpoint: the scored full run shares these endpoints
WARMUP_BUDGET_S = 600.0  # a cold vLLM endpoint takes 3-4 min; give up on it after about 10 min
WARMUP_POLL_S = 15.0
CALL_TIMEOUT_S = 900  # one request, including Inspect's retries on transient errors
MAX_RETRIES = 3  # Inspect's retries on rate limits / 5xx: the same request re-sent, never a second sample
MAX_ERROR_CHARS = 300

_SECRET_SUFFIXES = ("_API_KEY", "_BASE_URL", "_TOKEN", "_SECRET")


def load_probe_tasks(path: str | Path = TASKS_PATH, n: int = N_PROBE_TASKS) -> list[TaskSpec]:
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip()]
    return [TaskSpec.model_validate_json(ln) for ln in lines[:n]]


def parse_models(path: str | Path = MODELS_PATH) -> list[tuple[str, int | None]]:
    """(Inspect model string, max_tokens) per non-comment line of models.txt."""
    models = []
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        toks = shlex.split(line)
        name, flags = toks[0], toks[1:]
        max_tokens = None
        i = 0
        while i < len(flags):
            if flags[i] == "--max-tokens":
                max_tokens = int(flags[i + 1])
                i += 2
            else:
                raise ValueError(f"models.txt: unsupported flag {flags[i]!r} on line {line!r}")
        models.append((name, max_tokens))
    return models


def build_prompt(task: TaskSpec) -> str:
    """Plan Task 9 wording, with render's GPU table and traffic description. No grid, no knob menu."""
    tg = task.targets
    return "\n\n".join(
        [
            f"Write a Modal app that serves this endpoint with p95 latency under {tg.p95_ms:g} ms, "
            f"served fraction >= {tg.served_frac:g} and idle spend under the budget of ${tg.idle_budget_usd:g}, "
            "at minimum cost.",
            f"Endpoint profile: {task.profile}. Scenario: {task.scenario}.",
            "GPU options:\n" + prompts._gpu_table(task),
            prompts._traffic(task),
            f"Targets (per trace): p95 latency <= {tg.p95_ms:g} ms; served fraction >= {tg.served_frac:g}; "
            f"idle spend <= ${tg.idle_budget_usd:g}.",
        ]
    )


def redact(msg: str) -> str:
    """Remove secret-looking environment values (API keys, endpoint URLs and their hosts) from a message."""
    for name, val in os.environ.items():
        if not name.endswith(_SECRET_SUFFIXES) or len(val) < 8:
            continue
        msg = msg.replace(val, f"<{name}>")
        host = urlparse(val).hostname
        if host:
            msg = msg.replace(host, f"<{name} host>")
    return msg


def _short_error(ex: BaseException | str) -> str:
    text = ex if isinstance(ex, str) else f"{type(ex).__name__}: {ex}"
    text = re.sub(r"\s+", " ", redact(text)).strip()
    return text[:MAX_ERROR_CHARS] or "unknown error"


def record(task_id: str, model: str, response: str, error: str | None) -> dict:
    return {"task_id": task_id, "model": model, "response": response, "error": error}


def endpoint_service(model: str) -> str | None:
    """`openai-api/<service>/<model>` -> the env prefix Inspect reads (<SERVICE>_BASE_URL / _API_KEY)."""
    parts = model.split("/")
    if parts[0] == "openai-api" and len(parts) >= 3:
        return parts[1].upper().replace("-", "_")
    return None


async def wait_for_endpoint(service: str, budget_s: float = WARMUP_BUDGET_S, poll_s: float = WARMUP_POLL_S) -> str | None:
    """Poll <SERVICE>_BASE_URL/models until it answers 200, to get past a cold start.

    Returns None once the endpoint is up, else a short error message. This is not a model call.
    """
    import httpx

    base, key = os.environ.get(f"{service}_BASE_URL"), os.environ.get(f"{service}_API_KEY")
    if not base or not key:
        return f"{service}_BASE_URL or {service}_API_KEY is not set"
    deadline = time.monotonic() + budget_s
    last = "no attempt"
    async with httpx.AsyncClient(timeout=httpx.Timeout(min(120.0, budget_s))) as client:
        while True:
            try:
                r = await client.get(base.rstrip("/") + "/models", headers={"Authorization": f"Bearer {key}"})
                if r.status_code == 200:
                    return None
                last = f"GET /models returned HTTP {r.status_code}"
            except httpx.HTTPError as ex:
                last = f"GET /models failed with {type(ex).__name__}"
            if time.monotonic() + poll_s > deadline:
                return f"endpoint not up after {budget_s:.0f} s ({last})"
            print(f"[probe.ask] {service}: waiting for endpoint ({last})", flush=True)
            await asyncio.sleep(poll_s)


def make_model(name: str, max_tokens: int | None, max_connections: int):
    from inspect_ai.model import GenerateConfig, get_model

    cfg = GenerateConfig(
        max_tokens=max_tokens, max_connections=max_connections, timeout=CALL_TIMEOUT_S, max_retries=MAX_RETRIES
    )
    return get_model(name, config=cfg)


async def ask_one(model, model_name: str, task: TaskSpec) -> dict:
    t0 = time.monotonic()
    try:
        output = await asyncio.wait_for(model.generate(build_prompt(task)), timeout=CALL_TIMEOUT_S + 60)
    except asyncio.TimeoutError:
        rec = record(task.task_id, model_name, "", f"timed out after {CALL_TIMEOUT_S + 60} s")
    except Exception as ex:  # noqa: BLE001 - every failure becomes an error line
        rec = record(task.task_id, model_name, "", _short_error(ex))
    else:
        if output.error:
            rec = record(task.task_id, model_name, "", _short_error(str(output.error)))
        else:
            # An empty completion without an API error is kept as "" with error null: the model
            # answered with nothing, which part 2 counts as `no config`.
            rec = record(task.task_id, model_name, output.completion, None)
        stop = output.stop_reason
        usage = output.usage.output_tokens if output.usage else None
        print(
            f"[probe.ask] {task.task_id} | {model_name}: {len(rec['response'])} chars, "
            f"stop_reason={stop}, output_tokens={usage}, {time.monotonic() - t0:.0f} s",
            flush=True,
        )
    if rec["error"]:
        print(f"[probe.ask] {task.task_id} | {model_name}: ERROR {rec['error']}", flush=True)
    return rec


async def _run_all(tasks: list[TaskSpec], models: list[tuple[str, int | None]], out_path: Path) -> list[dict]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("")
    results: dict[tuple[str, str], dict] = {}

    def emit(rec: dict) -> None:
        # Append as each call finishes, so a crash keeps what was already paid for.
        results[(rec["task_id"], rec["model"])] = rec
        with out_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    async def run_model(name: str, max_tokens: int | None) -> None:
        service = endpoint_service(name)
        conc = OPEN_WEIGHT_CONCURRENCY if service else API_CONCURRENCY
        if service:
            err = await wait_for_endpoint(service)
            if err:
                for t in tasks:
                    emit(record(t.task_id, name, "", err))
                print(f"[probe.ask] {name}: ERROR {err}", flush=True)
                return
        try:
            model = make_model(name, max_tokens, conc)
        except Exception as ex:  # noqa: BLE001
            msg = _short_error(ex)
            for t in tasks:
                emit(record(t.task_id, name, "", msg))
            print(f"[probe.ask] {name}: ERROR {msg}", flush=True)
            return
        sem = asyncio.Semaphore(conc)

        async def one(task: TaskSpec) -> None:
            async with sem:
                rec = await ask_one(model, name, task)
            emit(rec)

        await asyncio.gather(*(one(t) for t in tasks))

    await asyncio.gather(*(run_model(m, mt) for m, mt in models))
    ordered = [results[(t.task_id, m)] for t in tasks for m, _ in models]
    out_path.write_text("".join(json.dumps(r) + "\n" for r in ordered))
    return ordered


def run(tasks: list[TaskSpec], models: list[tuple[str, int | None]], out_path: str | Path = OUT_PATH) -> list[dict]:
    """One call per task x model; writes every result (task-major order) to out_path and returns them."""
    return asyncio.run(_run_all(tasks, models, Path(out_path)))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Free-form probe, part 1: ask each model for a Modal app (no grid).")
    ap.add_argument("--tasks", default=str(TASKS_PATH))
    ap.add_argument("--models", default=str(MODELS_PATH))
    ap.add_argument("--out", default=str(OUT_PATH))
    args = ap.parse_args(argv)

    # Inspect reads .env only under `inspect eval` / eval(), not for a bare get_model(): load it here.
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env", override=False)

    tasks = load_probe_tasks(args.tasks)
    models = parse_models(args.models)
    t0 = time.monotonic()
    recs = run(tasks, models, args.out)
    n_err = sum(r["error"] is not None for r in recs)
    print(f"[probe.ask] wrote {len(recs)} lines to {args.out}; {n_err} with error; {time.monotonic() - t0:.0f} s")


if __name__ == "__main__":
    main()
