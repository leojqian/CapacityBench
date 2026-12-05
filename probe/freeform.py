from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

from capacitybench.grade import evaluate
from capacitybench.schema import Config, TaskSpec
from capacitybench.sim import meets


@dataclass
class Extraction:
    status: str
    config: Config | None = None
    unsupported: str = ""
    off_menu: str = ""
    off_table: str = ""


def _argument(text: str, name: str) -> str | None:
    patterns = (
        rf"\b{name}\s*=\s*([0-9]+(?:\.[0-9]+)?)\b",
        rf"\b{name}\s*=\s*[\"']([^\"']+)[\"']",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def _gpu(text: str) -> str | None:
    match = re.search(r"\bgpu\s*=\s*[\"']([^\"']+)[\"']", text, re.IGNORECASE)
    if match:
        return match.group(1)
    match = re.search(r"\bgpu\s*=\s*modal\.gpu\.([A-Za-z0-9_]+)", text, re.IGNORECASE)
    if match:
        value = match.group(1)
        if value.upper() == "A100":
            return "A100-40GB"
        return value.upper()
    return None


def _scaledown(text: str) -> int:
    value = _argument(text, "scaledown_window")
    if value is None:
        return 60
    if value.endswith(("m", "M")):
        return int(float(value[:-1]) * 60)
    if value.endswith(("s", "S")):
        return int(float(value[:-1]))
    return int(float(value))


def extract_reply(reply: str, task: TaskSpec) -> Extraction:
    unsupported: list[str] = []
    if re.search(r"@modal\.concurrent|modal\.concurrent|concurrent_inputs|concurrent_requests",
                 reply, re.IGNORECASE):
        unsupported.append("modal.concurrent")
    for name in ("concurrency_limit", "keep_warm"):
        if name.lower() in reply.lower():
            unsupported.append(name)

    if not re.search(r"modal\.App|@app\.|@modal\.", reply, re.IGNORECASE):
        return Extraction(status="no config", unsupported=";".join(dict.fromkeys(unsupported)))

    gpu = _gpu(reply)
    if gpu is None:
        return Extraction(status="off-menu", off_menu="default GPU/CPU")
    if gpu not in task.gpus:
        return Extraction(status="off-menu", off_menu=gpu)

    batch = int(float(_argument(reply, "max_batch_size") or 1))
    wait = int(float(_argument(reply, "wait_ms") or 0))
    min_containers = int(float(_argument(reply, "min_containers") or 0))
    buffer_containers = int(float(_argument(reply, "buffer_containers") or 0))
    max_containers = int(float(_argument(reply, "max_containers") or 64))
    scaledown = _scaledown(reply)

    table_max = max(task.gpus[gpu].latency_ms)
    if batch > table_max:
        return Extraction(status="off-table", off_table=f"batch={batch} max={table_max}")

    config = Config(
        gpu=gpu,
        max_batch_size=batch,
        wait_ms=wait,
        min_containers=min_containers,
        buffer_containers=buffer_containers,
        max_containers=max_containers,
        scaledown_window_s=scaledown,
    )
    return Extraction(status="ok", config=config, unsupported=";".join(dict.fromkeys(unsupported)))


def load_raw(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with open(path) as handle:
        for line in handle:
            if not line.strip():
                continue
            data = json.loads(line)
            reply = data.get("reply", data.get("raw", data.get("response",
                     data.get("text", data.get("content", data.get("answer"))))))
            if reply is None:
                reply = ""
            rows.append({
                "task_id": data["task_id"],
                "model": data.get("model", data.get("name", "")),
                "reply": reply,
            })
    return rows


def load_tasks(path: str | Path) -> dict[str, TaskSpec]:
    tasks: dict[str, TaskSpec] = {}
    with open(path) as handle:
        for line in handle:
            if line.strip():
                task = TaskSpec.model_validate_json(line)
                tasks[task.task_id] = task
    return tasks


def score_raw(tasks: dict[str, TaskSpec], rows: list[dict]) -> list[dict]:
    output: list[dict] = []
    for row in rows:
        task = tasks[row["task_id"]]
        extraction = extract_reply(row["reply"], task)
        passed = False
        cost_ratio: float | None = None
        if extraction.config is not None:
            results = evaluate(task, extraction.config, task.heldout_seeds, fail_fast=False)
            passes = sum(all(meets(task, result).values()) for result in results)
            passed = passes >= 4
            mean_cost = sum(result.cost_usd for result in results) / len(results)
            if task.oracle is not None and task.oracle.heldout_cost_usd > 0:
                cost_ratio = mean_cost / task.oracle.heldout_cost_usd

        config = extraction.config
        output.append({
            "task": row["task_id"],
            "model": row["model"],
            "gpu": config.gpu if config else "",
            "max_batch_size": config.max_batch_size if config else "",
            "wait_ms": config.wait_ms if config else "",
            "min_containers": config.min_containers if config else "",
            "buffer_containers": config.buffer_containers if config else "",
            "max_containers": config.max_containers if config else "",
            "scaledown_window_s": config.scaledown_window_s if config else "",
            "unsupported": extraction.unsupported,
            "off-menu": extraction.off_menu,
            "off-table": extraction.off_table,
            "status": extraction.status,
            "pass": passed,
            "cost_ratio": "" if cost_ratio is None else round(cost_ratio, 6),
        })
    return output


def write_outputs(rows: list[dict], csv_path: str | Path, md_path: str | Path, task_ids: list[str]) -> None:
    fieldnames = [
        "task", "model", "gpu", "max_batch_size", "wait_ms", "min_containers",
        "buffer_containers", "max_containers", "scaledown_window_s", "unsupported",
        "off-menu", "off-table", "status", "pass", "cost_ratio",
    ]
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    by_model: dict[str, list[dict]] = {}
    for row in rows:
        by_model.setdefault(row["model"], []).append(row)

    lines = [
        "# Free-form probe",
        "",
        "*Probe, not a benchmark result.*",
        "",
        "## Selected tasks",
        "",
        *[f"- `{task_id}`" for task_id in task_ids],
        "",
        "## Summary",
        "",
        "| model | pass rate | median cost ratio |",
        "|---|---:|---:|",
    ]
    for model in sorted(by_model):
        model_rows = by_model[model]
        pass_rate = sum(bool(row["pass"]) for row in model_rows) / len(model_rows)
        ratios = [row["cost_ratio"] for row in model_rows if row["cost_ratio"] != ""]
        median = statistics.median(ratios) if ratios else None
        median_text = "n/a" if median is None else f"{median:.3f}"
        lines.append(f"| {model} | {pass_rate:.3f} | {median_text} |")

    with open(md_path, "w") as handle:
        handle.write("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m probe.freeform")
    parser.add_argument("--tasks", default="data/tasks.jsonl")
    parser.add_argument("--raw", default="results/probe_raw.jsonl")
    parser.add_argument("--csv", default="results/probe.csv")
    parser.add_argument("--md", default="results/probe.md")
    parsed = parser.parse_args(argv)

    tasks = load_tasks(parsed.tasks)
    rows = load_raw(parsed.raw)
    scored = score_raw(tasks, rows)
    task_ids = list(dict.fromkeys(row["task_id"] for row in rows))
    Path(parsed.csv).parent.mkdir(parents=True, exist_ok=True)
    write_outputs(scored, parsed.csv, parsed.md, task_ids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
