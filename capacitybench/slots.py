"""Slot clusters: the 4 replicates of one (scenario, profile, tightness) slot form a cluster.
The cluster id comes from the generation log (never from task-id strings, since two slots were
tightness-substituted): `(slot_index - 200) % 24` over accepted rows. A task absent from the log
(every v1 task) is its own cluster."""
from __future__ import annotations

import json
from pathlib import Path

V2_SLOT_BASE = 200
N_SLOTS = 24
REPLICATES = 4


def load_slots(log_path: str | Path, base: int = V2_SLOT_BASE, n_slots: int = N_SLOTS,
               replicates: int = REPLICATES) -> dict[str, int]:
    """task_id -> cluster `(slot_index - base) % n_slots` over accepted rows. An accepted row outside
    [base, base + n_slots * replicates) belongs to another design (a stale log), so it raises instead of
    being silently re-clustered."""
    out: dict[str, int] = {}
    with open(log_path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("accepted"):
                idx = int(row["slot_index"])
                if not base <= idx < base + n_slots * replicates:
                    raise ValueError(f"{log_path}: accepted row {row['task_id']!r} has slot_index {idx} outside "
                                     f"[{base}, {base + n_slots * replicates}); this log is from another design")
                out[row["task_id"]] = (idx - base) % n_slots
    return out


def cluster_of(task_id: str, slots: dict[str, int]) -> str:
    return f"s{slots[task_id]}" if task_id in slots else task_id
