"""Free-form probe, part A1 (ask the models): task choice, prompt, models.txt parsing, the ask loop."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from capacitybench import prompts
from capacitybench.generate import read_jsonl

REPO = Path(__file__).resolve().parents[1]

# probe/ is a script folder, not a package (pyproject.toml is frozen), so load it by path like test_report.py.
_spec = importlib.util.spec_from_file_location("probe_ask", REPO / "probe" / "ask.py")
ask = importlib.util.module_from_spec(_spec)
sys.modules["probe_ask"] = ask
_spec.loader.exec_module(ask)


@pytest.fixture(scope="module")
def tasks():
    return {t.task_id: t for t in read_jsonl(REPO / "data" / "tasks.jsonl")}


def test_probe_tasks_one_per_scenario_profile_at_tightness_0_8(tasks):
    ids = ask.PROBE_TASK_IDS
    assert len(ids) == 6
    assert all(i in tasks for i in ids)
    assert all("-t0.8-" in i for i in ids)
    cells = {(tasks[i].scenario, tasks[i].profile) for i in ids}
    assert cells == {(s, p) for s in ("steady", "diurnal", "burst") for p in ("embed-small", "rerank-large")}


def test_prompt_states_gpus_traffic_and_all_three_targets(tasks):
    t = tasks[ask.PROBE_TASK_IDS[0]]
    p = ask.build_prompt(t)
    assert prompts._gpu_table(t) in p
    assert prompts._traffic(t) in p
    assert f"{t.targets.p95_ms:g} ms" in p
    assert f"{t.targets.served_frac:g}" in p
    assert f"${t.targets.idle_budget_usd:g}" in p
    assert "Modal" in p


def test_prompt_never_shows_grid_seeds_or_oracle(tasks):
    for i in ask.PROBE_TASK_IDS:
        t = tasks[i]
        p = ask.build_prompt(t)
        assert prompts._grid(t) not in p
        low = p.lower()
        for word in ("grid", "seed", "oracle", "allowed values"):
            assert word not in low, word


def test_parse_models_txt_reads_model_and_max_tokens(tmp_path):
    f = tmp_path / "models.txt"
    f.write_text(
        "# comment\n\n"
        "anthropic/claude-opus-5-5 --max-tokens 16000\n"
        "openai-api/cbqwen/qwen3-30b-a3b --max-tokens 8192\n"
        "anthropic/claude-haiku-5-5\n"
    )
    assert ask.parse_models(f) == [
        ("anthropic/claude-opus-5-5", 16000),
        ("openai-api/cbqwen/qwen3-30b-a3b", 8192),
        ("anthropic/claude-haiku-5-5", None),
    ]


def test_parse_real_models_txt_has_the_four_frozen_models():
    models = [m for m, _ in ask.parse_models(REPO / "models.txt")]
    assert models == [
        "anthropic/claude-opus-5-5",
        "anthropic/claude-haiku-5-5",
        "openai-api/cbgptoss/gpt-oss-20b",
        "openai-api/cbqwen/qwen3-30b-a3b",
    ]


def _fake_generate(calls):
    async def gen(model, prompt, max_tokens):
        calls.append((model, prompt, max_tokens))
        return {"completion": f"code from {model}", "stop_reason": "stop",
                "input_tokens": 10, "output_tokens": 20}
    return gen


def _two_tasks(tasks):
    return [tasks[i] for i in ask.PROBE_TASK_IDS[:2]]


MODELS = [("anthropic/m1", 100), ("openai-api/svc/m2", 200)]


def test_run_writes_one_raw_line_per_task_and_model(tasks, tmp_path):
    calls = []
    raw, err = tmp_path / "raw.jsonl", tmp_path / "err.jsonl"
    asyncio.run(ask.run(_two_tasks(tasks), MODELS, raw, err, _fake_generate(calls)))
    lines = [json.loads(l) for l in raw.read_text().splitlines()]
    assert len(lines) == 4 and len(calls) == 4
    assert {(l["task_id"], l["model"]) for l in lines} == {
        (t.task_id, m) for t in _two_tasks(tasks) for m, _ in MODELS
    }
    line = lines[0]
    # "reply" is the field A2's probe/freeform.py load_raw() reads (branch task-9-probe-score).
    assert set(line) == {"task_id", "model", "max_tokens", "prompt", "reply",
                         "stop_reason", "input_tokens", "output_tokens"}
    assert line["reply"] == f"code from {line['model']}"
    assert line["prompt"] == ask.build_prompt(tasks[line["task_id"]])
    assert not err.exists()


def test_run_skips_pairs_already_in_raw_file(tasks, tmp_path):
    raw, err = tmp_path / "raw.jsonl", tmp_path / "err.jsonl"
    asyncio.run(ask.run(_two_tasks(tasks), MODELS, raw, err, _fake_generate([])))
    calls = []
    asyncio.run(ask.run(_two_tasks(tasks), MODELS, raw, err, _fake_generate(calls)))
    assert calls == []
    assert len(raw.read_text().splitlines()) == 4


def test_failed_call_goes_to_error_file_not_raw_file(tasks, tmp_path):
    raw, err = tmp_path / "raw.jsonl", tmp_path / "err.jsonl"

    async def gen(model, prompt, max_tokens):
        if model == "openai-api/svc/m2":
            raise RuntimeError("endpoint down")
        return {"completion": "x", "stop_reason": "stop", "input_tokens": 1, "output_tokens": 1}

    asyncio.run(ask.run(_two_tasks(tasks), MODELS, raw, err, gen))
    assert len(raw.read_text().splitlines()) == 2
    errs = [json.loads(l) for l in err.read_text().splitlines()]
    assert len(errs) == 2
    assert all(e["model"] == "openai-api/svc/m2" and "endpoint down" in e["error"] for e in errs)


def test_open_weight_models_get_at_most_two_concurrent_calls(tasks, tmp_path):
    live = {"n": 0, "max": 0}

    async def gen(model, prompt, max_tokens):
        live["n"] += 1
        live["max"] = max(live["max"], live["n"])
        await asyncio.sleep(0.01)
        live["n"] -= 1
        return {"completion": "x", "stop_reason": "stop", "input_tokens": 1, "output_tokens": 1}

    all6 = [tasks[i] for i in ask.PROBE_TASK_IDS]
    asyncio.run(ask.run(all6, [("openai-api/svc/m2", 10)], tmp_path / "r", tmp_path / "e", gen))
    assert live["max"] == 2
