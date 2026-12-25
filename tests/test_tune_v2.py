"""Development-seed tuning harness (plan 2026-12-23 Task 6)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from capacitybench import generate as gen
from capacitybench import set_diagnostics as sd
from capacitybench import tune_v2 as tune


def _row(n, ns, fp="f"):
    return json.dumps({"round": n, "namespace": ns, "fingerprint": fp}) + "\n"


def _root(tmp_path: Path, rows: str = "") -> Path:
    (tmp_path / "results/v2/tuning").mkdir(parents=True)
    (tmp_path / "results/v2/tuning/rounds.jsonl").write_text(rows)
    (tmp_path / "capacitybench").mkdir()
    (tmp_path / "capacitybench/generate_v2.py").write_bytes(b"params = 1\n")
    (tmp_path / "data/v2").mkdir(parents=True)
    (tmp_path / "data/v2/profiles.json").write_bytes(b"{}\n")
    return tmp_path


def test_round_spec():
    assert tune.round_spec(3) == ("dev3", 1003) and tune.round_spec(3, confirm=True) == ("dev3c", 2003)
    assert all(tune.round_spec(n)[0] != "v2b" for n in range(1, 50))
    with pytest.raises(ValueError):
        tune.round_spec(0)


def test_round_refuses_reuse_and_dirty_tree(tmp_path, monkeypatch):
    root = _root(tmp_path, _row(3, "dev3"))
    monkeypatch.setattr(tune, "_git_clean", lambda root: True)
    with pytest.raises(SystemExit, match="round 3"):
        tune.run_round(3, "x", root=root)
    monkeypatch.setattr(tune, "_git_clean", lambda root: False)
    with pytest.raises(SystemExit, match="uncommitted"):
        tune.run_round(4, "x", root=root)


def test_confirm_needs_the_same_fingerprint(tmp_path, monkeypatch):
    root = _root(tmp_path, _row(2, "dev2", fp="other"))
    monkeypatch.setattr(tune, "_git_clean", lambda root: True)
    with pytest.raises(SystemExit, match="fingerprint"):
        tune.run_round(2, "x", confirm=True, root=root)
    with pytest.raises(SystemExit, match="round 5"):
        tune.run_round(5, "x", confirm=True, root=root)  # no round 5 to confirm


def test_fingerprint_changes_with_params(tmp_path):
    root = _root(tmp_path)
    a = tune.fingerprint(root)
    assert a == tune.fingerprint(root) and len(a) == 64
    (root / "capacitybench/generate_v2.py").write_bytes(b"params = 2\n")
    b = tune.fingerprint(root)
    (root / "data/v2/profiles.json").write_bytes(b"{} \n")
    assert len({a, b, tune.fingerprint(root)}) == 3


def test_fingerprint_includes_subsecond_fit_only_when_on(tmp_path):
    root = _root(tmp_path)
    base = tune.fingerprint(root)
    (root / "data/v2/subsecond_fit.json").write_bytes(b'{"a": 1}\n')
    assert tune.fingerprint(root) == base == tune.fingerprint(root, subsecond=None)  # off: unchanged
    on = tune.fingerprint(root, subsecond="default")
    assert on != base
    (root / "data/v2/subsecond_fit.json").write_bytes(b'{"a": 2}\n')
    assert tune.fingerprint(root, subsecond="tick") != on and tune.fingerprint(root) == base


def test_round_end_to_end_with_fakes(tmp_path, monkeypatch):
    root = _root(tmp_path, _row(1, "dev1"))
    calls = {}

    def fake_generate(main, reserves, *, seed, out, workers, log_path, sampler, **kw):
        calls.update(n=len(main), ns={s.namespace for s in main}, seed=seed, sampler=sampler)
        Path(out).write_text("")
        Path(log_path).write_text("")
        return {"main": 0, "wall_s": 0.0}

    m = dict(gamma=0.5, fstar="template_probe", family_means={"template_probe": 0.5}, family_missing={},
             template_probe_mean=0.5, fixed_template_mean=0.2, distinct_oracle_configs=45, check_rc=0, n_tasks=96,
             off_template_share={k: 0.3 for k in sd.TEMPLATE_VALUES},
             gpu_share={"T4": 0.25, "L4": 0.25, "A10": 0.25, "A100-40GB": 0.25})
    def fake_check(path, echo=print):
        echo(f"0 tasks in {path} (0 reserve)")
        return 0

    monkeypatch.setattr(gen, "generate", fake_generate)
    monkeypatch.setattr(gen, "check", fake_check)
    monkeypatch.setattr(gen, "read_jsonl", lambda p: [])
    seen = {}

    def fake_metrics(tasks, check_rc, workers=1, *, slots=None):
        seen["slots"] = slots
        return m

    monkeypatch.setattr(sd, "set_metrics", fake_metrics)
    monkeypatch.setattr(tune, "load_slots", lambda path, **kw: {"dev2-x": 0, "_kw": kw})
    monkeypatch.setattr(tune, "_git_clean", lambda root: True)
    monkeypatch.setattr(tune, "_git_head", lambda root: "abc123")
    row = tune.run_round(2, "first", workers=3, root=root)
    assert calls == {"n": 96, "ns": {"dev2"}, "seed": 1002, "sampler": tune.g2.sample_task_v2}
    assert set(row) >= {"round", "namespace", "seed", "fingerprint", "git_head", "note", "metrics", "verdict",
                        "all_pass", "wall_s"}
    assert row["all_pass"] is True and row["git_head"] == "abc123" and row["namespace"] == "dev2"
    # constant_loco (a Gamma member) needs the cell map: the round passes the v2b slot design to set_metrics
    assert seen["slots"]["_kw"] == {"base": 400, "n_slots": 48, "replicates": 2}
    lines = (root / "results/v2/tuning/rounds.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[1])["round"] == 2
    diag = json.loads((root / "results/v2/tuning/dev2/diagnostics.json").read_text())
    assert diag["verdict"] == row["verdict"] and diag["metrics"] == m
    assert str(root) not in json.dumps(diag) and diag["check"] == ["0 tasks in results/v2/tuning/dev2/tasks.jsonl (0 reserve)"]
    with pytest.raises(SystemExit, match="round 2"):
        tune.run_round(2, "again", root=root)


def test_round_subsecond_arm_uses_params(tmp_path, monkeypatch):
    """Plan 2026-12-24 Task 5, Step 4: `--subsecond MODE` runs the round with V2Params(subsecond=True, mode) and records
    the arm in the row; "default" leaves the mode to subsecond_fit.json."""
    root = _root(tmp_path)
    (root / "data/v2/subsecond_fit.json").write_bytes(b"{}\n")
    got = {}

    def fake_generate(main, reserves, *, seed, out, workers, log_path, sampler, **kw):
        got["sampler"] = sampler
        Path(out).write_text("")
        Path(log_path).write_text("")
        return {"main": 0, "wall_s": 0.0}

    monkeypatch.setattr(gen, "generate", fake_generate)
    monkeypatch.setattr(gen, "check", lambda *a, **k: 0)
    monkeypatch.setattr(gen, "read_jsonl", lambda p: [])
    monkeypatch.setattr(sd, "set_metrics", lambda *a, **k: {})
    monkeypatch.setattr(sd, "r5_verdict", lambda m: {"x": True})
    monkeypatch.setattr(tune, "load_slots", lambda path, **kw: {})
    monkeypatch.setattr(tune, "_git_clean", lambda root: True)
    monkeypatch.setattr(tune, "_git_head", lambda root: "abc123")
    for n, arm, mode in ((7, "default", None), (8, "tick", "tick")):
        row = tune.run_round(n, "arm", root=root, subsecond=arm)
        p = got["sampler"].keywords["params"]
        assert got["sampler"].func is tune.g2.sample_task_v2 and row["subsecond"] == arm
        assert p.subsecond and p.subsecond_mode == mode and p.realistic and p == tune.g2.V2Params(
            **{**tune.g2.PARAMS.__dict__, "subsecond": True, "subsecond_mode": mode})
    with pytest.raises(SystemExit, match="subsecond"):
        tune.run_round(7, "x", confirm=True, root=root, subsecond="tick")


def test_fingerprint_profiles_override(tmp_path):
    """Plan 2026-12-25 Task 5, Step 1 (Ruling P8): the default fingerprint is unchanged; an override hashes the file
    actually used and the profile set."""
    root = _root(tmp_path)
    base = tune.fingerprint(root)
    assert tune.fingerprint(root, profiles=None, profile_set=None) == base
    (root / "data/v2/profiles_measured.json").write_bytes(b'{"m": 1}\n')
    assert tune.fingerprint(root) == base  # the default never reads the other file
    a = tune.fingerprint(root, profiles="data/v2/profiles_measured.json", profile_set=("rerank-std", "rerank-deep"))
    b = tune.fingerprint(root, profiles="data/v2/profiles_measured.json", profile_set=("rerank-std",))
    assert len({base, a, b}) == 3
    (root / "data/v2/profiles.json").write_bytes(b"{} \n")  # the default file is not part of the override's hash
    assert tune.fingerprint(root, profiles="data/v2/profiles_measured.json",
                            profile_set=("rerank-std", "rerank-deep")) == a
    (root / "data/v2/profiles_measured.json").write_bytes(b'{"m": 2}\n')
    assert tune.fingerprint(root, profiles="data/v2/profiles_measured.json",
                            profile_set=("rerank-std", "rerank-deep")) != a


def test_round_with_profiles_override(tmp_path, monkeypatch):
    """--profiles PATH --profile-set A,B: the sampler reads PATH, the slots cover only the set (24 cells x 2), the cell
    map uses 24 cells, and the row records the relative path and the set. A profile not in the file is refused."""
    root = _root(tmp_path)
    (root / "data/v2/profiles_measured.json").write_text(json.dumps(
        {"_meta": {}, "rerank-std": {"gpus": {}}, "rerank-deep": {"gpus": {}}, "embed-bge-m3": {"gpus": {}}}))
    got = {}

    def fake_generate(main, reserves, *, seed, out, workers, log_path, sampler, **kw):
        got.update(n=len(main), profiles={s.profile for s in main}, sampler=sampler)
        Path(out).write_text("")
        Path(log_path).write_text("")
        return {"main": 0, "wall_s": 0.0}

    monkeypatch.setattr(gen, "generate", fake_generate)
    monkeypatch.setattr(gen, "check", lambda *a, **k: 0)
    monkeypatch.setattr(gen, "read_jsonl", lambda p: [])
    monkeypatch.setattr(sd, "set_metrics", lambda *a, **k: {})
    monkeypatch.setattr(sd, "r5_verdict", lambda m: {"x": True})
    monkeypatch.setattr(tune, "load_slots", lambda path, **kw: got.setdefault("slots_kw", kw) and {})
    monkeypatch.setattr(tune, "_git_clean", lambda root: True)
    monkeypatch.setattr(tune, "_git_head", lambda root: "abc123")
    row = tune.run_round(8, "measured", root=root, profiles="data/v2/profiles_measured.json",
                         profile_set=("rerank-std", "rerank-deep"))
    assert got["n"] == 48 and got["profiles"] == {"rerank-std", "rerank-deep"}
    assert got["sampler"].func is tune.g2.sample_task_v2
    assert Path(got["sampler"].keywords["profiles_path"]) == root / "data/v2/profiles_measured.json"
    assert got["slots_kw"] == {"base": 400, "n_slots": 24, "replicates": 2}
    assert row["profiles"] == "data/v2/profiles_measured.json" and row["profile_set"] == ["rerank-std", "rerank-deep"]
    assert row["fingerprint"] == tune.fingerprint(root, profiles="data/v2/profiles_measured.json",
                                                  profile_set=("rerank-std", "rerank-deep"))
    assert str(root) not in (root / "results/v2/tuning/rounds.jsonl").read_text()
    row = tune.run_round(11, "abs", root=root, profiles=str(root / "data/v2/profiles_measured.json"),
                         profile_set=("rerank-std", "rerank-deep"))
    assert row["profiles"] == "data/v2/profiles_measured.json" and row["fingerprint"] == tune.fingerprint(
        root, profiles="data/v2/profiles_measured.json", profile_set=("rerank-std", "rerank-deep"))
    with pytest.raises(SystemExit, match="embed-small"):
        tune.run_round(9, "x", root=root, profiles="data/v2/profiles_measured.json")  # default set not in the file
    # the override combines with a sub-second arm
    (root / "data/v2/subsecond_fit.json").write_bytes(b"{}\n")
    tune.run_round(10, "x", root=root, subsecond="tick", profiles="data/v2/profiles_measured.json",
                   profile_set=("rerank-std",))
    kw = got["sampler"].keywords
    assert kw["params"].subsecond_mode == "tick" and Path(kw["profiles_path"]).name == "profiles_measured.json"


def test_cli_parses_profiles_override(monkeypatch):
    seen = {}
    monkeypatch.setattr(tune, "run_round", lambda n, note, **kw: seen.update(kw) or {
        "metrics": {}, "verdict": {}, "namespace": "dev8", "all_pass": True, "wall_s": 0.0})
    monkeypatch.setattr(sd, "_table", lambda m, v: [])
    tune.main(["--round", "8", "--note", "n", "--profiles", "data/v2/profiles_measured.json",
               "--profile-set", "rerank-std,rerank-deep"])
    assert seen["profiles"] == "data/v2/profiles_measured.json" and seen["profile_set"] == ("rerank-std", "rerank-deep")
    tune.main(["--round", "8", "--note", "n"])
    assert seen["profiles"] is None and seen["profile_set"] is None
