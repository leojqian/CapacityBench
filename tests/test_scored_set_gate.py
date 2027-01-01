"""analysis/scored_set_gate.py: F3 on the scored set (spec 10 step 8)."""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
_spec = importlib.util.spec_from_file_location("scored_set_gate", ROOT / "analysis" / "scored_set_gate.py")
sg = importlib.util.module_from_spec(_spec)
sys.modules["scored_set_gate"] = sg
_spec.loader.exec_module(sg)
V = sg.V

MEMBERS_CSV = ("fixed_template", "reference_rule", "template_probe", "template_probe_long")


def _slot_name(idx: int, ns: str = "dev10", profiles=None) -> str:
    """The generation log's slot name at slot index idx of the v2b design (48 cells unless `profiles`)."""
    from capacitybench import generate_v2 as g2

    cs = g2.cells(profiles or g2.PROFILES_V2)
    sc, pr, t = cs[(idx - 400) % len(cs)]
    return f"{ns}-{sc}-{pr}-t{t}-k{(idx - 400) // len(cs)}"


@pytest.fixture
def gate_inputs(tiny_task, tmp_path, monkeypatch):
    """12 synthetic tasks in 6 cells with task-file baselines and CSV members (not a v2 task file)."""
    from capacitybench import generate_v2 as g2

    monkeypatch.setattr(g2, "REPLICATES", 2)
    tasks, rows, log = [], [], []
    for i in range(12):
        tid = f"syn-{i}"
        b = {k: {"score": round(0.05 * ((i + j) % 7), 3)} for j, k in enumerate(("naive", "over", "heuristic"))}
        b["random"] = {"mean_score": 0.1}
        tasks.append(tiny_task.model_copy(update={"task_id": tid, "baselines": b}))
        log.append(dict(slot=_slot_name(400 + (i % 6) + 48 * (i // 6)), task_id=tid,
                        slot_index=400 + (i % 6) + 48 * (i // 6), attempt=0, accepted=True))
        for j, name in enumerate(MEMBERS_CSV):
            rows.append(dict(task_id=tid, baseline=name, rep=0, score=round(0.1 * ((i * (j + 1)) % 9), 3),
                             passed=True, valid=True, efficiency=1.0, config=""))
    (tmp_path / "tasks.jsonl").write_text("".join(t.model_dump_json() + "\n" for t in tasks))
    (tmp_path / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
    with open(tmp_path / "b.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return tmp_path, {t.task_id: t for t in tasks}, rows


def test_s10_f3_equals_gate_report(gate_inputs):
    """F3 is v2_report's resolve_family + gate_report on the scored set, B = 2000, seed 0, cells from the log."""
    d, tasks, rows = gate_inputs
    got = sg.scored_set_gate(d / "tasks.jsonl", d / "b.csv", d / "log.jsonl")
    sl, clusters, _ = V.v2_cluster_map(d / "log.jsonl", tasks, d / "tasks.jsonl")
    base = V.baseline_records(V.filter_baseline_delta(rows, V._delta_star()))
    scores, src, missing = V.resolve_family(base, V.taskfile_scores(tasks), sorted(tasks), tasks=tasks, cells=sl)
    want = V.gate_report(scores, missing, clusters, sorted(tasks), reps=2000, seed=0, sources=src)
    assert (sg.B, sg.SEED) == (2000, 0) == (V.GATE_REPS, V.GATE_SEED)
    assert got["gamma"] == want["gamma"] and got["fstar"] == want["fstar"] and got["ci"] == list(want["ci"])
    assert got["vbs"] == want["vbs"] and got["lines"] == want["lines"]
    assert json.dumps(got["members"]) == json.dumps(want["rows"])  # nan means of skipped members compare as text
    assert got["n_tasks"] == 12 and got["n_cells"] == 6 and got["B"] == 2000 and got["seed"] == 0
    assert got["missing"] == missing and "constant_loco" in missing  # no constant rows in the fixture
    assert got["f4_applies"] == (want["gamma"] > V.GATE_LIMIT)


def test_s10_f3_cli_deterministic(gate_inputs, capsys):
    d, _tasks, _rows = gate_inputs
    args = ["--tasks", str(d / "tasks.jsonl"), "--baselines", str(d / "b.csv"), "--slots", str(d / "log.jsonl")]
    assert sg.main([*args, "--json", str(d / "a.json")]) == 0
    assert sg.main([*args, "--json", str(d / "b.json")]) == 0
    assert (d / "a.json").read_bytes() == (d / "b.json").read_bytes()
    out = json.loads((d / "a.json").read_text())
    assert out["gamma"] == sg.scored_set_gate(d / "tasks.jsonl", d / "b.csv", d / "log.jsonl")["gamma"]
    assert "Gamma =" in capsys.readouterr().out


def test_s10_fix1_r4_log(gate_inputs):
    """Fix round 1: a dev10 log at R = 4 (slot indices up to 591) is mapped; the cells are unchanged."""
    d, _tasks, _rows = gate_inputs
    want = sg.scored_set_gate(d / "tasks.jsonl", d / "b.csv", d / "log.jsonl")
    rows = [json.loads(ln) for ln in (d / "log.jsonl").read_text().splitlines()]
    for r in rows:
        r["slot_index"] += 2 * 48  # replicates 2 and 3 of the same cells
        r["slot"] = _slot_name(r["slot_index"])
    (d / "log4.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    got = sg.scored_set_gate(d / "tasks.jsonl", d / "b.csv", d / "log4.jsonl")
    assert got["n_cells"] == 6 and got["gamma"] == want["gamma"] and got["lines"] == want["lines"]


def test_s10_fix2_another_design_refused(gate_inputs):
    """Fix round 2: the same tasks logged by a 3-profile (36-cell) R = 3 draw are refused, not re-clustered."""
    from capacitybench import generate_v2 as g2

    d, _tasks, _rows = gate_inputs
    rows = [json.loads(ln) for ln in (d / "log.jsonl").read_text().splitlines()]
    for i, r in enumerate(rows):
        r["slot_index"] = 400 + (i % 6) + 36 * (i // 6)
        r["slot"] = _slot_name(r["slot_index"], "dev11", g2.PROFILES_V2[:3])
    (d / "log36.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match="48-cell"):
        sg.scored_set_gate(d / "tasks.jsonl", d / "b.csv", d / "log36.jsonl")
