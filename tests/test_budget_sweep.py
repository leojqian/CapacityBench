"""Spec 13 item 1: analysis/budget_sweep.py reproduces search.py's rows at B = 8 and splits the methods explicitly."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from capacitybench import search

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))  # imported by name, so the process-pool workers can import it too
import budget_sweep as bs  # noqa: E402

BASE = ROOT / "results/v2/search_baselines.csv"
# two light tasks: a burst task and a rerank-std task (which carries a gap model)
TASKS = ("v2b-burst-rerank-qwen3-std-t1.0-k0-a9", "v2b-burst-rerank-std-t1.0-k0-a0")


def test_method_lists_are_explicit_and_complete():
    assert bs.STOCHASTIC == search.STOCHASTIC and set(bs.STOCHASTIC) == set(search.SEARCHERS) - {"local"}
    assert not set(bs.BUDGET_DEPENDENT) & set(bs.BUDGET_INDEPENDENT)
    with open(BASE, newline="") as f:
        rows = list(csv.DictReader(f))
    assert {r["baseline"] for r in rows} == set(bs.BUDGET_DEPENDENT) | set(bs.BUDGET_INDEPENDENT)
    # every budget-independent method makes no probe, or probes the whole grid, on every task
    for name in bs.BUDGET_INDEPENDENT:
        probes = {int(r["n_probes"]) for r in rows if r["baseline"] == name}
        assert probes == {0} or (name == "dev_exhaustive" and min(probes) > 16), name


def test_b8_reproduces_search_baselines_byte_for_byte(tmp_path):
    lines = [ln for ln in (ROOT / "data/v2/tasks.jsonl").read_text().splitlines()
             if any(f'"task_id":"{t}"' in ln.replace(" ", "") for t in TASKS)]
    assert len(lines) == len(TASKS)
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text("\n".join(lines) + "\n")
    assert bs.main(["--tasks", str(tasks), "--budgets", "8", "--workers", "2", "--out-dir", str(tmp_path)]) == 0
    with open(BASE, newline="") as f:
        head, *body = f.read().splitlines()
    want = [head] + [ln for ln in body if ln.split(",", 1)[0] in TASKS]
    got = (tmp_path / "search_B8.csv").read_text().splitlines()
    assert len(want) > 1 + 100 and got == want
