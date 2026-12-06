"""Tests for probe/ask.py (free-form probe, part 1: prompt and model calls; plan Task 9, thesis A6)."""
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import pytest

from capacitybench import prompts
from capacitybench.inspect_task import _tightness

_spec = importlib.util.spec_from_file_location(
    "probe_ask", Path(__file__).resolve().parent.parent / "probe" / "ask.py"
)
ask = importlib.util.module_from_spec(_spec)
sys.modules["probe_ask"] = ask
_spec.loader.exec_module(ask)

EXPECTED_IDS = [
    "steady-embed-small-t0.8-a4",
    "steady-rerank-large-t0.8-a0",
    "diurnal-embed-small-t0.8-a0",
    "diurnal-rerank-large-t0.8-a0",
    "burst-embed-small-t0.8-a4",
    "burst-rerank-large-t0.8-a1",
]
RAW_KEYS = {"task_id", "model", "response", "error"}


@pytest.fixture(scope="module")
def probe_tasks():
    return ask.load_probe_tasks()


def test_probe_tasks_cover_each_scenario_profile_once_at_t08(probe_tasks):
    assert [t.task_id for t in probe_tasks] == EXPECTED_IDS
    cells = [(t.scenario, t.profile) for t in probe_tasks]
    assert len(set(cells)) == 6
    assert set(cells) == set(itertools.product({"steady", "diurnal", "burst"}, {"embed-small", "rerank-large"}))
    assert all(_tightness(t.task_id) == 0.8 for t in probe_tasks)


def test_prompt_contains_targets(probe_tasks):
    for t in probe_tasks:
        p = ask.build_prompt(t)
        assert f"{t.targets.p95_ms:g} ms" in p
        assert f"${t.targets.idle_budget_usd:g}" in p
        assert "served fraction >= 0.995" in p


def test_prompt_uses_render_gpu_table_and_traffic(probe_tasks):
    for t in probe_tasks:
        p = ask.build_prompt(t)
        assert prompts._gpu_table(t) in p
        assert prompts._traffic(t) in p
        assert "Write a Modal app" in p


def test_prompt_never_shows_the_grid(probe_tasks):
    for t in probe_tasks:
        p = ask.build_prompt(t)
        for line in prompts._grid(t).splitlines():
            assert line not in p, line
        assert "Allowed values" not in p
        assert "grid" not in p.lower()


def test_parse_models_reads_models_txt():
    assert ask.parse_models() == [
        ("anthropic/claude-opus-5-5", 16000),
        ("anthropic/claude-haiku-5-5", 16000),
        ("openai-api/cbgptoss/gpt-oss-20b", 8192),
        ("openai-api/cbqwen/qwen3-30b-a3b", 8192),
    ]


def test_mockllm_one_call_writes_one_wellformed_line(probe_tasks, tmp_path):
    out = tmp_path / "probe_raw.jsonl"
    ask.run(probe_tasks[:1], [("mockllm/model", 256)], out)
    lines = out.read_text().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert set(rec) == RAW_KEYS
    assert rec["task_id"] == EXPECTED_IDS[0]
    assert rec["model"] == "mockllm/model"
    assert rec["error"] is None
    assert isinstance(rec["response"], str) and rec["response"]


def test_failed_call_writes_error_line_with_empty_response(probe_tasks, tmp_path):
    out = tmp_path / "probe_raw.jsonl"
    ask.run(probe_tasks[:1], [("no-such-provider/model", 256)], out)
    lines = out.read_text().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert set(rec) == RAW_KEYS
    assert rec["response"] == ""
    assert isinstance(rec["error"], str) and rec["error"]


def test_redact_hides_env_secrets(monkeypatch):
    monkeypatch.setenv("CBQWEN_API_KEY", "sekrit-value-123")
    monkeypatch.setenv("CBQWEN_BASE_URL", "https://example-workspace--x.modal.run/v1")
    msg = ask.redact("401 for https://example-workspace--x.modal.run/v1 with sekrit-value-123")
    assert "sekrit-value-123" not in msg
    assert "example-workspace" not in msg
