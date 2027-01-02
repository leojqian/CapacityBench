"""capacitybench/trivial_rule.py: V4's co-comparator (spec 15, docs/tasks/15-prerun-amendments.md)."""
import csv
from pathlib import Path

import numpy as np
import pytest

from capacitybench import trivial_rule as tr
from capacitybench.generate import read_jsonl
from capacitybench.schema import Config

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "v2" / "trivial_rule_baselines.csv"
TASKS = ROOT / "data" / "v2" / "tasks.jsonl"


def _rows():
    with open(CSV, newline="") as f:
        return list(csv.DictReader(f))


def test_s15_rule_on_fixture(tiny_task):
    """Fastest GPU, its largest grid batch, grid-minimum wait/buffer/scaledown, min 2, smallest max >= 2."""
    t = tiny_task.model_copy(update={"space": tiny_task.space.model_copy(update={"min_containers": [0, 1, 2]})})
    c = tr.trivial_rule_config(t)
    sp = t.space
    assert c.gpu == "HAND" and c.min_containers == 2
    assert c.max_batch_size == max(b for b in sp.max_batch_size if b <= tiny_task.gpus["HAND"].max_batch)
    assert (c.wait_ms, c.buffer_containers, c.scaledown_window_s) == (
        min(sp.wait_ms), min(sp.buffer_containers), min(sp.scaledown_window_s))
    assert c.max_containers == min(v for v in sp.max_containers if v >= 2)


def test_s15_rule_refuses_grid_without_2(tiny_task):
    t = tiny_task.model_copy(update={"space": tiny_task.space.model_copy(update={"min_containers": [0, 1]})})
    with pytest.raises(ValueError, match="min_containers 2"):
        tr.trivial_rule_config(t)


def test_s15_committed_csv_reproduces_0375():
    """The committed rows: one per scored task, the rule's config, and the measurement note's 0.375."""
    rows = _rows()
    ids = sorted(t.task_id for t in read_jsonl(TASKS))
    assert sorted(r["task_id"] for r in rows) == ids and len(ids) == 129
    assert {r["baseline"] for r in rows} == {tr.NAME} and {r["rep"] for r in rows} == {"0"}
    assert {float(r["delta"]) for r in rows} == {0.0} and {r["n_probes"] for r in rows} == {"0"}
    mean = float(np.mean([float(r["score"]) for r in rows]))
    assert round(mean, 3) == 0.375
    want = Config(gpu="A100-40GB", max_batch_size=32, wait_ms=0, min_containers=2, buffer_containers=0,
                  max_containers=4, scaledown_window_s=10)
    assert {Config.model_validate_json(r["config"]) for r in rows} == {want}


def test_s15_committed_csv_regrades():
    """Two committed rows equal a fresh grade with the registered grader (held-out seeds)."""
    tasks = {t.task_id: t for t in read_jsonl(TASKS)}
    rows = {r["task_id"]: r for r in _rows()}
    for tid in sorted(rows)[:: len(rows) // 2][:2]:
        got = tr.trivial_rule_row(tasks[tid])
        assert got["config"] == rows[tid]["config"]
        assert float(rows[tid]["score"]) == pytest.approx(got["score"], abs=1e-12)
        assert rows[tid]["passed"] == str(got["passed"])
