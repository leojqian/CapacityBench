import json
from collections import Counter
from pathlib import Path

import pytest

from capacitybench import slots

ROOT = Path(__file__).resolve().parent.parent


def test_v2_clusters_24_by_4():
    m = slots.load_slots(ROOT / "data/v2/superseded/generation_log.jsonl")
    ids = [json.loads(l)["task_id"] for l in open(ROOT / "data/v2/superseded/tasks.jsonl")]
    assert len(ids) == 96
    cnt = Counter(slots.cluster_of(t, m) for t in ids)
    assert len(cnt) == 24 and set(cnt.values()) == {4}


def test_v1_task_is_its_own_cluster():
    m = slots.load_slots(ROOT / "data/v2/superseded/generation_log.jsonl")
    assert slots.cluster_of("steady-embed-small-t1.0-k0", m) == "steady-embed-small-t1.0-k0"


def test_only_accepted_rows(tmp_path):
    p = tmp_path / "log.jsonl"
    p.write_text(json.dumps({"task_id": "a", "slot_index": 203, "accepted": True}) + "\n"
                 + json.dumps({"task_id": "b", "slot_index": 203, "accepted": False}) + "\n\n")
    assert slots.load_slots(p) == {"a": 3}
    assert slots.cluster_of("a", {"a": 3}) == "s3"


def test_load_slots_refuses_rows_below_base(tmp_path):
    p = tmp_path / "log.jsonl"
    p.write_text(json.dumps({"task_id": "a", "slot_index": 203, "accepted": True}) + "\n")
    with pytest.raises(ValueError, match="203"):
        slots.load_slots(p, base=400, n_slots=48)


def test_load_slots_v2b_cells(tmp_path):
    p = tmp_path / "log.jsonl"
    p.write_text("".join(json.dumps({"task_id": f"t{i}", "slot_index": i, "accepted": True}) + "\n"
                         for i in range(400, 496)))
    m = slots.load_slots(p, base=400, n_slots=48)
    assert Counter(m.values()) == {c: 2 for c in range(48)} and m["t447"] == 47 and m["t448"] == 0


def test_load_slots_refuses_rows_above_the_design(tmp_path):
    p = tmp_path / "log.jsonl"
    p.write_text(json.dumps({"task_id": "a", "slot_index": 496, "accepted": True}) + "\n")
    with pytest.raises(ValueError, match="496"):
        slots.load_slots(p, base=400, n_slots=48, replicates=2)
    p.write_text(json.dumps({"task_id": "a", "slot_index": 495, "accepted": True}) + "\n")
    assert slots.load_slots(p, base=400, n_slots=48, replicates=2) == {"a": 47}
