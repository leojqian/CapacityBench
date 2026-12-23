"""Slot clusters: the 4 replicates of one (scenario, profile, tightness) slot form a cluster.
The cluster id comes from the generation log (never from task-id strings, since two slots were
tightness-substituted): `(slot_index - 200) % 24` over accepted rows. A task absent from the log
(every v1 task) is its own cluster."""
from __future__ import annotations

import json
from pathlib import Path

V2_SLOT_BASE = 200
N_SLOTS = 24


def load_slots(log_path: str | Path) -> dict[str, int]:
    out: dict[str, int] = {}
    with open(log_path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("accepted"):
                out[row["task_id"]] = (int(row["slot_index"]) - V2_SLOT_BASE) % N_SLOTS
    return out


def cluster_of(task_id: str, slots: dict[str, int]) -> str:
    return f"s{slots[task_id]}" if task_id in slots else task_id
