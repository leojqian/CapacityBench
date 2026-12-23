import json
from collections import Counter
from pathlib import Path

from capacitybench import slots

ROOT = Path(__file__).resolve().parent.parent


def test_v2_clusters_24_by_4():
    m = slots.load_slots(ROOT / "data/v2/generation_log.jsonl")
    ids = [json.loads(l)["task_id"] for l in open(ROOT / "data/v2/tasks.jsonl")]
    assert len(ids) == 96
    cnt = Counter(slots.cluster_of(t, m) for t in ids)
    assert len(cnt) == 24 and set(cnt.values()) == {4}


def test_v1_task_is_its_own_cluster():
    m = slots.load_slots(ROOT / "data/v2/generation_log.jsonl")
    assert slots.cluster_of("steady-embed-small-t1.0-k0", m) == "steady-embed-small-t1.0-k0"


def test_only_accepted_rows(tmp_path):
    p = tmp_path / "log.jsonl"
    p.write_text(json.dumps({"task_id": "a", "slot_index": 203, "accepted": True}) + "\n"
                 + json.dumps({"task_id": "b", "slot_index": 203, "accepted": False}) + "\n\n")
    assert slots.load_slots(p) == {"a": 3}
    assert slots.cluster_of("a", {"a": 3}) == "s3"
