"""Tests for the free-form probe, part 2: probe/extract.py and probe/score.py (plan Task 9, thesis A6)."""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from capacitybench.schema import TaskSpec

REPO = Path(__file__).resolve().parent.parent
FIXTURE = REPO / "tests" / "fixtures" / "probe_responses.jsonl"
TASKS = REPO / "data" / "tasks.jsonl"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"probe_{name}", REPO / "probe" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"probe_{name}"] = mod
    spec.loader.exec_module(mod)
    return mod


extract_mod = _load("extract")
score_mod = _load("score")
extract = extract_mod.extract

PILOT = [
    "steady-embed-small-t0.8-a4",
    "steady-rerank-large-t0.8-a0",
    "diurnal-embed-small-t0.8-a0",
    "diurnal-rerank-large-t0.8-a0",
    "burst-embed-small-t0.8-a4",
    "burst-rerank-large-t0.8-a1",
]


@pytest.fixture(scope="module")
def tasks() -> dict[str, TaskSpec]:
    with open(TASKS) as f:
        ts = [TaskSpec.model_validate_json(l) for l in f if l.strip()]
    return {t.task_id: t for t in ts}


@pytest.fixture
def task(tasks) -> TaskSpec:
    return tasks[PILOT[0]]


def _app(decorator_args: str, batched: str | None = None, extra: str = "") -> str:
    b = f"@modal.batched({batched})\n" if batched is not None else ""
    return f"```python\nimport modal\napp = modal.App('x')\n{extra}\n@app.function({decorator_args})\n{b}def f(xs):\n    return xs\n```\n"


# ---------- extract ----------

def test_full_app_gives_expected_knobs(task):
    code = _app(
        'gpu="L4", min_containers=1, buffer_containers=2, max_containers=8, scaledown_window=120, timeout=600',
        "max_batch_size=16, wait_ms=20",
    )
    r = extract(code, task)
    assert r["status"] == "ok"
    assert r["knobs"] == dict(gpu="L4", max_batch_size=16, wait_ms=20, min_containers=1, buffer_containers=2,
                              max_containers=8, scaledown_window_s=120)
    assert r["unsupported"] == []


def test_unset_knobs_take_modal_defaults(task):
    r = extract(_app('gpu="T4"'), task)
    assert r["status"] == "ok"
    assert r["knobs"] == dict(gpu="T4", max_batch_size=1, wait_ms=0, min_containers=0, buffer_containers=0,
                              max_containers=64, scaledown_window_s=60)


def test_concurrent_goes_to_unsupported(task):
    code = '```python\n@app.cls(gpu="L4")\n@modal.concurrent(max_inputs=8)\nclass E:\n    pass\n```'
    r = extract(code, task)
    assert r["status"] == "ok"
    assert "modal.concurrent" in r["unsupported"]
    assert r["knobs"]["max_batch_size"] == 1


def test_allow_concurrent_inputs_goes_to_unsupported(task):
    r = extract(_app('gpu="L4", allow_concurrent_inputs=10'), task)
    assert r["status"] == "ok"
    assert r["unsupported"] == ["allow_concurrent_inputs"]


def test_no_modal_app_is_no_config(task):
    r = extract("I would use an L4 with batch 16 and one warm container.", task)
    assert r["status"] == "no config"
    assert r["knobs"] is None
    assert extract("", task)["status"] == "no config"


@pytest.mark.parametrize("gpu", ['"H100"', '"A100-80GB"', '"L4:2"', '["L4", "T4"]', 'modal.gpu.A100(size="80GB")',
                                 'modal.gpu.T4(count=2)', '"A10G"'])
def test_off_menu_gpu(task, gpu):
    r = extract(_app(f"gpu={gpu}"), task)
    assert r["status"] == "off-menu"


def test_no_gpu_is_off_menu(task):
    r = extract(_app(""), task)
    assert r["status"] == "off-menu"


@pytest.mark.parametrize("gpu,want", [('"l4"', "L4"), ('"a100-40gb"', "A100-40GB"), ('"A100"', "A100-40GB"),
                                      ('"T4:1"', "T4"), ("modal.gpu.L4()", "L4"), ("modal.gpu.A100()", "A100-40GB"),
                                      ('modal.gpu.A100(size="40GB")', "A100-40GB")])
def test_gpu_names_map_to_menu(task, gpu, want):
    r = extract(_app(f"gpu={gpu}"), task)
    assert r["status"] == "ok"
    assert r["knobs"]["gpu"] == want


def test_batch_above_table_is_off_table(task):
    r = extract(_app('gpu="L4"', "max_batch_size=64, wait_ms=10"), task)
    assert r["status"] == "off-table"


def test_max_below_min_is_invalid(task):
    r = extract(_app('gpu="L4", min_containers=4, max_containers=2'), task)
    assert r["status"] == "invalid"


def test_batched_missing_wait_is_invalid(task):
    r = extract(_app('gpu="L4"', "max_batch_size=8"), task)
    assert r["status"] == "invalid"


def test_scaledown_outside_modal_range_is_invalid(task):
    assert extract(_app('gpu="L4", scaledown_window=1'), task)["status"] == "invalid"
    assert extract(_app('gpu="L4", scaledown_window=1201'), task)["status"] == "invalid"
    assert extract(_app('gpu="L4", scaledown_window=1200'), task)["status"] == "ok"


def test_old_parameter_names_map_to_new(task):
    code = _app("gpu=modal.gpu.L4(), keep_warm=2, container_idle_timeout=300, concurrency_limit=10, "
                "_experimental_buffer_containers=1")
    r = extract(code, task)
    assert r["status"] == "ok"
    k = r["knobs"]
    assert (k["min_containers"], k["scaledown_window_s"], k["max_containers"], k["buffer_containers"]) == (2, 300, 10, 1)


def test_constant_arithmetic_and_module_constants_resolve(task):
    extra = 'GPU = "A100-40GB"\nBATCH = 4 * 8\nMIN: int = 1  # warm\n'
    code = _app("gpu=GPU, min_containers=MIN, scaledown_window=5 * 60", "max_batch_size=BATCH, wait_ms=0", extra)
    r = extract(code, task)
    assert r["status"] == "ok"
    assert (r["knobs"]["gpu"], r["knobs"]["max_batch_size"], r["knobs"]["min_containers"],
            r["knobs"]["scaledown_window_s"]) == ("A100-40GB", 32, 1, 300)


def test_unresolvable_value_is_unparsed(task):
    r = extract(_app('gpu="L4", min_containers=int(os.environ["N"])'), task)
    assert r["status"] == "unparsed"
    r = extract(_app('gpu="L4", min_containers=N'), task)  # a name never assigned a literal
    assert r["status"] == "unparsed"


def test_none_means_unset(task):
    r = extract(_app('gpu="L4", max_containers=None'), task)
    assert r["status"] == "ok"
    assert r["knobs"]["max_containers"] == 64


def test_last_code_block_with_an_app_wins(task):
    first = _app('gpu="T4"')
    second = _app('gpu="L4", min_containers=1', "max_batch_size=4, wait_ms=0")
    r = extract(first + "\nRevised:\n" + second + "\n```bash\nmodal deploy app.py\n```\n", task)
    assert r["knobs"]["gpu"] == "L4"
    assert r["knobs"]["max_batch_size"] == 4


def test_batched_function_chosen_over_helper(task):
    code = ('```python\n@app.function(gpu="T4")\ndef download():\n    pass\n\n'
            '@app.function(gpu="L4", min_containers=2)\n@modal.batched(max_batch_size=16, wait_ms=5)\ndef serve(xs):\n'
            '    return xs\n```')
    r = extract(code, task)
    assert (r["knobs"]["gpu"], r["knobs"]["min_containers"], r["knobs"]["max_batch_size"]) == ("L4", 2, 16)


def test_unfenced_code_is_read(task):
    code = '@app.function(gpu="L4", min_containers=1)\n@modal.batched(max_batch_size=4, wait_ms=0)\ndef f(xs): ...'
    r = extract(code, task)
    assert r["status"] == "ok"
    assert r["knobs"]["min_containers"] == 1


def test_strings_and_comments_do_not_break_parsing(task):
    code = _app('gpu="L4",  # pick L4, not "T4" (cheaper)\n    min_containers=1,\n    image=img.pip_install("a,b(")')
    r = extract(code, task)
    assert r["status"] == "ok"
    assert (r["knobs"]["gpu"], r["knobs"]["min_containers"]) == ("L4", 1)


# ---------- score ----------

def test_oracle_knobs_pass_at_cost_ratio_one(tasks):
    t = tasks[PILOT[0]]
    s = score_mod.score(t, t.oracle.config.model_dump())
    assert s["passed"] is True
    assert s["passes"] >= 4
    assert s["cost_ratio"] == pytest.approx(1.0)
    assert s["mean_cost_usd"] == pytest.approx(t.oracle.heldout_cost_usd)


def test_off_grid_values_are_scored(tasks):
    t = tasks[PILOT[0]]
    knobs = dict(t.oracle.config.model_dump(), max_batch_size=12, wait_ms=7, min_containers=3, max_containers=64,
                 scaledown_window_s=45)
    s = score_mod.score(t, knobs)
    assert set(s) >= {"passes", "passed", "mean_cost_usd", "cost_ratio", "violations"}
    assert s["cost_ratio"] > 1.0  # 3 warm containers cost more than the oracle's 1


def test_extracted_oracle_app_scores_like_the_oracle(tasks):
    t = tasks["burst-rerank-large-t0.8-a1"]
    c = t.oracle.config
    code = _app(f'gpu="{c.gpu}", min_containers={c.min_containers}, buffer_containers={c.buffer_containers}, '
                f'max_containers={c.max_containers}, scaledown_window={c.scaledown_window_s}',
                f"max_batch_size={c.max_batch_size}, wait_ms={c.wait_ms}")
    r = extract(code, t)
    assert r["knobs"] == c.model_dump()
    s = score_mod.score(t, r["knobs"])
    assert s["passed"] and s["cost_ratio"] == pytest.approx(1.0)


# ---------- fixtures and CLI ----------

EXPECTED_STATUS = [
    "ok", "ok", "ok", "off-menu", "off-table", "invalid",
    "no config", "error", "ok", "ok", "unparsed", "ok",
]


def test_fixture_file_is_raw_format_with_real_task_ids(tasks):
    rows = [json.loads(l) for l in FIXTURE.read_text().splitlines() if l.strip()]
    assert len(rows) == len(EXPECTED_STATUS)
    for r in rows:
        assert set(r) == {"task_id", "model", "response", "error"}
        assert r["task_id"] in tasks
        assert (r["error"] is None) == (r["response"] != "")


def test_fixture_statuses(tasks):
    rows = score_mod.read_raw(FIXTURE)
    got = [score_mod.probe_row(r, tasks[r["task_id"]])["status"] for r in rows]
    assert got == EXPECTED_STATUS


def test_cli_writes_csv_and_md(tmp_path):
    rc = score_mod.main(["--raw", str(FIXTURE), "--tasks", str(TASKS), "--out", str(tmp_path / "res")])
    assert rc == 0
    with open(tmp_path / "res" / "probe.csv") as f:
        rows = list(csv.DictReader(f))
    assert [r["status"] for r in rows] == EXPECTED_STATUS
    for col in ("task_id", "model", "status", "gpu", "max_batch_size", "wait_ms", "min_containers",
                "buffer_containers", "max_containers", "scaledown_window_s", "unsupported", "passed", "cost_ratio"):
        assert col in rows[0]
    last = rows[-1]  # the burst-rerank oracle written as an app
    assert last["passed"] == "True" and float(last["cost_ratio"]) == pytest.approx(1.0)
    assert rows[2]["unsupported"] == "modal.concurrent"
    assert rows[3]["passed"] == "" and rows[3]["cost_ratio"] == ""  # excluded rows are not scored

    md = (tmp_path / "res" / "probe.md").read_text()
    assert "probe, not a benchmark result" in md
    assert "pilot" in md
    for tid in PILOT:
        assert tid in md
    for status in ("ok", "no config", "off-menu", "off-table", "invalid", "unparsed", "error"):
        assert f"| {status} |" in md
    assert "fixture/model-a" in md and "fixture/model-b" in md
