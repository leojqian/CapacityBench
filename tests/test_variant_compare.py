"""analysis/variant_compare.py: the registered prompt-variant comparison (prereg section 6.2)."""
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
_spec = importlib.util.spec_from_file_location("variant_compare", ROOT / "analysis" / "variant_compare.py")
vc = importlib.util.module_from_spec(_spec)
sys.modules["variant_compare"] = vc
_spec.loader.exec_module(vc)

@pytest.fixture
def pin_r(monkeypatch):
    """REPLICATES pinned to 2, whatever data/v2/replicates.json says."""
    from capacitybench import generate_v2 as g2

    monkeypatch.setattr(g2, "REPLICATES", 2)


def _v2b_log(path, accepted=range(400, 496)):
    """A synthetic v2b generation log: one accepted row per slot index (plus a rejected attempt before each)."""
    rows = []
    for i in accepted:
        rows += [dict(task_id=f"x{i}-a0", slot_index=i, attempt=0, accepted=False),
                 dict(task_id=f"x{i}-a1", slot_index=i, attempt=1, accepted=True)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_subset_is_24_tasks_in_24_distinct_cells_by_the_balanced_rule(tmp_path):
    from capacitybench import generate_v2 as g2
    from capacitybench import slots as S

    log = _v2b_log(tmp_path / "log.jsonl")
    ids = vc.subset_ids(log)
    assert ids == vc.V.subset_ids_v2(log) and len(ids) == 24
    sl = S.load_slots(log, base=g2.V2B_SLOT_BASE, n_slots=g2.N_CELLS)
    assert len({sl[t] for t in ids}) == 24 and all(sl[t] == int(t[1:].split("-")[0]) - 400 for t in ids)


def test_subset_takes_the_lowest_replicate_and_leaves_an_empty_cell_empty(tmp_path, pin_r):
    """Spec 10: one task per selected non-empty cell (at most 24); a missing replicate 0 is replaced by replicate 1."""
    full = vc.subset_ids(_v2b_log(tmp_path / "full.jsonl"))
    j = int(full[0][1:].split("-")[0]) - 400  # the first selected cell
    log = _v2b_log(tmp_path / "log.jsonl", accepted=[i for i in range(400, 496) if i != 400 + j])
    ids = vc.subset_ids(log)
    assert len(ids) == 24 and ids[0] == f"x{448 + j}-a1"
    log = _v2b_log(tmp_path / "log2.jsonl", accepted=[i for i in range(400, 496) if i not in (400 + j, 448 + j)])
    assert vc.subset_ids(log) == full[1:]


def _recs(model, mode, scores):
    return [dict(model=model, mode=mode, task_id=t, epoch=e, score=s, passed=s > 0, valid=True, errored=False,
                 error=None) for t, s in scores.items() for e in (1, 2, 3)]


def test_variant_rows_paired_diff_and_kendall_tau_a():
    tasks = [f"t{i}" for i in range(6)]
    clusters = {t: f"s{i}" for i, t in enumerate(tasks)}
    base = (_recs("m/a", "oneshot", {t: 0.9 for t in tasks}) + _recs("m/b", "oneshot", {t: 0.5 for t in tasks})
            + _recs("m/c", "oneshot", {t: 0.1 for t in tasks}))
    var = (_recs("m/a", "oneshot", {t: 0.8 for t in tasks}) + _recs("m/b", "oneshot", {t: 0.5 for t in tasks})
           + _recs("m/c", "oneshot", {t: 0.6 for t in tasks}))
    diffs, taus = vc.variant_rows(base, {1: var}, tasks, clusters)
    d = {(r["variant"], r["model"], r["mode"]): r for r in diffs}
    assert d[(1, "m/a", "oneshot")]["diff"] == pytest.approx(-0.1) and d[(1, "m/a", "oneshot")]["n_clusters"] == 6
    assert d[(1, "m/c", "oneshot")]["diff"] == pytest.approx(0.5)
    (tau,) = taus
    # base order a > b > c; variant a > c > b: pairs (a,b) +, (a,c) +, (b,c) -  -> tau-a = 1/3
    assert tau["variant"] == 1 and tau["mode"] == "oneshot" and tau["n_models"] == 3
    assert tau["kendall_tau_a"] == pytest.approx(1 / 3)
    tie = _recs("m/a", "oneshot", {t: 0.5 for t in tasks}) + _recs("m/b", "oneshot", {t: 0.5 for t in tasks}) \
        + _recs("m/c", "oneshot", {t: 0.1 for t in tasks})
    (t2,) = vc.variant_rows(base, {2: tie}, tasks, clusters)[1]
    assert t2["kendall_tau_a"] == pytest.approx(2 / 3)  # the tied pair (a, b) contributes 0


def test_variant_rows_only_models_in_both_runs():
    tasks = ["t0", "t1"]
    clusters = {"t0": "s0", "t1": "s1"}
    base = _recs("m/a", "oneshot", {"t0": 1.0, "t1": 0.0}) + _recs("m/b", "oneshot", {"t0": 0.0, "t1": 0.0})
    var = _recs("m/a", "oneshot", {"t0": 1.0, "t1": 1.0})
    diffs, taus = vc.variant_rows(base, {1: var}, tasks, clusters)
    assert [r["model"] for r in diffs] == ["m/a"]
    assert taus[0]["n_models"] == 1 and math.isnan(taus[0]["kendall_tau_a"])


def test_main_writes_subset_file_and_refuses_bad_variant_spec(tmp_path):
    with pytest.raises(SystemExit):
        vc.main([str(tmp_path), "--variant-logs", "x", "--out", str(tmp_path / "o")])
    out = tmp_path / "o"
    log = _v2b_log(tmp_path / "log.jsonl")
    tasks = tmp_path / "tasks.jsonl"  # write_subset copies the --tasks lines of the subset, unchanged
    tasks.write_text("".join(json.dumps({"task_id": f"x{i}-a1", "n": i}) + "\n" for i in range(400, 496)))
    assert vc.write_subset(tasks, log, out / "s.jsonl") == 24
    lines = (out / "s.jsonl").read_text().splitlines()
    full = tasks.read_text().splitlines()
    assert len(lines) == 24 and all(ln in full for ln in lines)
    assert {json.loads(ln)["task_id"] for ln in lines} == set(vc.subset_ids(log))


def test_base_admission_comes_from_the_full_run(monkeypatch, tmp_path):
    """2 infra errors on subset tasks: excluded if judged on 72 subset samples, admitted on the 288 of the run."""
    import types
    root = tmp_path / "amend_a_root"  # the Amendment A set (96 tasks) as the committed data/v2/tasks.jsonl
    (root / "data/v2").mkdir(parents=True)
    (root / "data/v2/tasks.jsonl").write_text((ROOT / "data/v2/superseded/tasks.jsonl").read_text())
    monkeypatch.setattr(vc.V, "_ROOT", root)
    full = sorted(vc.V._task_lines(root / "data/v2/tasks.jsonl"))
    ids = full[::4]  # any 24 tasks of the run: admission does not depend on which subset
    recs = [dict(model="m/x", mode="oneshot", task_id=t, epoch=e, score=1.0, errored=False, error=None)
            for t in full for e in (1, 2, 3)]
    for r in recs:
        if r["task_id"] in ids[:2] and r["epoch"] == 1:
            r.update(score=0.0, errored=True, error="error:APIConnectionError")
    monkeypatch.setattr(vc.V, "check_logs", lambda *a, **k: [])
    monkeypatch.setitem(sys.modules, "_logs", types.SimpleNamespace(load_samples=lambda d: list(recs)))
    kept, adm = vc._load("logs-v2", 0, "data/v2/tasks.jsonl", set(), ids, 3, {})
    assert adm[0]["admitted"] and adm[0]["n_expected"] == 288 and {r["task_id"] for r in kept} == set(ids)
    sub = [r for r in recs if r["task_id"] in set(ids)]
    monkeypatch.setitem(sys.modules, "_logs", types.SimpleNamespace(load_samples=lambda d: list(sub)))
    kept1, adm1 = vc._load("logs-v2-variant1", 1, "data/v2/tasks.jsonl", set(), ids, 3, {})
    assert not adm1[0]["admitted"] and adm1[0]["n_expected"] == 72 and kept1 == []


def test_tau_is_over_registered_models_only():
    tasks = [f"t{i}" for i in range(4)]
    clusters = {t: f"s{i}" for i, t in enumerate(tasks)}
    base = _recs("m/a", "oneshot", {t: 0.9 for t in tasks}) + _recs("m/b", "oneshot", {t: 0.5 for t in tasks}) \
        + _recs("m/sec", "oneshot", {t: 0.1 for t in tasks})
    var = _recs("m/a", "oneshot", {t: 0.8 for t in tasks}) + _recs("m/b", "oneshot", {t: 0.4 for t in tasks}) \
        + _recs("m/sec", "oneshot", {t: 0.95 for t in tasks})
    diffs, taus = vc.variant_rows(base, {1: var}, tasks, clusters, registered={"m/a", "m/b"})
    assert taus[0]["n_models"] == 2 and taus[0]["kendall_tau_a"] == pytest.approx(1.0)
    assert {r["model"] for r in diffs} == {"m/a", "m/b", "m/sec"}


def test_main_refuses_a_slot_past_the_two_v2b_replicates(tmp_path, pin_r):
    """Review finding 3: slot 496 is outside v2b's 48 cells x 2 replicates and is refused."""
    log = _v2b_log(tmp_path / "log.jsonl", accepted=[*range(400, 496), 496])
    with pytest.raises(SystemExit) as e:
        vc.main([str(tmp_path), "--variant-logs", f"1={tmp_path}", "--slots", str(log), "--out", str(tmp_path / "o")])
    assert "outside [400, 496)" in str(e.value.code)
