"""Spec 12: the bge-m3 sweep extension (P <= 256 on every container) and its candidate embedder tables. No Modal."""
import json
import os
from pathlib import Path

import pytest

from modal_profiling import build_profiles as bp
from modal_profiling import plan as P
from modal_profiling import run_plan
from modal_profiling import runner
from modal_profiling import specs as S

ROOT = Path(__file__).resolve().parent.parent
OLD = ROOT / "data" / "measured" / "bge-m3.json"
REBUILT = ROOT / "data" / "v2" / "profiles_rebuilt.json"
POW2 = [2**i for i in range(9)]  # 1..256
# the embedder grids and the full-plan estimate at the merge base 5f4351d (the 2026-12-25 run's grids)
BASE_EMBED_FULL = [1, 2, 4, 8, 10, 16, 20, 32, 40, 50, 64]
BASE_EMBED_KEYS = [10, 20, 40, 50]
BASE_FULL_PLAN_USD = 37.02396932327053


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(P.EMBED_EXT_ENV, raising=False)
    yield
    os.environ.pop(P.EMBED_EXT_ENV, None)  # run_plan.main sets it for its child processes; never leak it to other tests


def test_default_plans_keep_the_2026_12_25_embedder_grids_and_estimates():
    assert P.EMBED_MAX_P == 64
    assert P.sweep_grids("bge-m3", dense=False) == {512: BASE_EMBED_FULL}
    assert P.sweep_grids("bge-m3", dense=False, keys_only=True) == {512: BASE_EMBED_KEYS}
    assert P.build_plan().cost_usd() == pytest.approx(BASE_FULL_PLAN_USD, abs=1e-9)
    assert P.build_plan(gpus=(*S.DEFAULT_GPUS, "H100")).cost_usd() > BASE_FULL_PLAN_USD  # --h100 adds a GPU, not a grid
    assert P.pilot_plan().cost_usd() == pytest.approx(5.346524340651693, abs=1e-9)
    assert not any(i.embed_ext for i in P.build_plan().items)
    assert all(i.embed_ext for i in P.embed_ext_plan().items)


def test_registered_plans_and_every_default_grid_equal_the_merge_base():
    """The tier (c) and B1.8a plans, every other default plan and every model's grids are unchanged from 5f4351d (the
    registered plan.py, run_plan.py and build_profiles.py are edited only for the extension)."""
    base = {"tierc": 66.53513159999999, "b18a": 37.40372299999998, "full": BASE_FULL_PLAN_USD, "pilot": 5.346524340651693,
            "h100": 51.582298086322346, "region": 0.60736963}
    got = {"tierc": P.tierc_plan().cost_usd(), "b18a": P.b18a_plan().cost_usd(), "full": P.build_plan().cost_usd(),
           "pilot": P.pilot_plan().cost_usd(), "h100": P.build_plan(gpus=(*S.DEFAULT_GPUS, "H100")).cost_usd(),
           "region": P.region_exp_plan().cost_usd()}
    assert got == pytest.approx(base, abs=1e-9)
    for plan in (P.tierc_plan(), P.b18a_plan(), P.build_plan(), P.pilot_plan(), P.region_exp_plan()):
        assert not any(i.embed_ext for i in plan.items)
    assert P.sweep_grids(S.PRIMARY_MODEL, True) == P.sweep_grids(S.PRIMARY_MODEL, True, ext=True)  # rerankers ignore ext
    for it in P.b18a_plan().items:  # item commands carry no extension variable
        assert P.EMBED_EXT_ENV not in runner.item_command(it, 1.0)["env"]


def test_default_dry_run_sets_no_extension_grid(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "LEDGER_PATH", tmp_path / "spend_ledger.json")
    assert run_plan.main(["--budget-usd", "15", "--session", "1", "--dry-run"]) == 0
    assert P.EMBED_EXT_ENV not in capsys.readouterr().out and not P.embed_ext_active()


def test_grids_reach_256_on_every_container_and_container_0_is_the_full_grid(monkeypatch):
    import sys

    monkeypatch.setenv(P.EMBED_EXT_ENV, "1")  # what run_plan --embed-ext gives the sweep entrypoint, with its --out-dir
    monkeypatch.setattr(sys, "argv", ["modal", "run", "profile_modal.py::sweep", "--out-dir", str(runner.MEASURED_DIR / P.EMBED_EXT_DIR)])
    full = P.sweep_grids("bge-m3", dense=False)[512]
    keys = P.sweep_grids("bge-m3", dense=False, keys_only=True)[512]
    assert full == P.sweep_grids("bge-m3", dense=False, ext=True)[512] and keys == P.sweep_grids("bge-m3", False, True, ext=True)[512]
    assert full == sorted(p for p in P.p_grid() if p <= 256) and max(full) == 256
    assert set(POW2) | {10, 20, 40, 50, 80, 100, 160, 200} == set(full)
    assert keys == POW2  # B x k for B in the table keys and k in 1, 2, 4, 8
    assert set(keys) <= set(full)
    assert all(b * k in keys for b in S.BATCH_KEYS for k in P.EMBED_K_VALUES)
    assert list(P.sweep_grids(S.PRIMARY_MODEL, dense=False)) == [256, 512]  # rerankers unchanged


def test_embed_ext_plan_matches_the_2026_12_25_container_counts():
    plan = P.embed_ext_plan()
    old = json.loads(OLD.read_text())["gpus"]
    assert [i.gpu for i in plan.items] == list(S.DEFAULT_GPUS) == list(old)
    assert {i.kind for i in plan.items} == {"sweep"} and {i.model for i in plan.items} == {"bge-m3"}
    assert {i.gpu: i.count for i in plan.items} == {g: len(d["containers"]) for g, d in old.items()}
    assert {i.gpu: i.count for i in plan.items} == {"T4": 3, "L4": 3, "A10": 3, "L40S": 5, "A100-40GB": 5}
    assert 3.0 < plan.cost_usd() < 6.0  # spec 12: estimate $4.16


def test_embed_ext_dry_run_writes_to_its_own_dir_and_never_the_old_file(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "LEDGER_PATH", tmp_path / "spend_ledger.json")
    before = OLD.read_bytes()
    assert run_plan.main(["--embed-ext", "--budget-usd", "15", "--dry-run"]) == 0
    out = capsys.readouterr().out
    cmds = [ln for ln in out.splitlines() if "modal run" in ln]
    assert len(cmds) == 5 and all("::sweep" in c and "CB_MODEL=bge-m3" in c for c in cmds)
    assert all(f"--out-dir {runner.MEASURED_DIR / P.EMBED_EXT_DIR}" in c for c in cmds)
    assert [c.split("--containers ")[1] for c in cmds] == ["3", "3", "3", "5", "5"]
    assert all(f"CB_LEDGER={tmp_path / 'spend_ledger.json'}" in c and f"{P.EMBED_EXT_ENV}=1" in c for c in cmds)
    assert OLD.read_bytes() == before
    assert P.EMBED_EXT_DIR == "bge_m3_ext"


def test_embed_ext_runs_alone(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "LEDGER_PATH", tmp_path / "spend_ledger.json")
    def boom(*a, **k):
        raise AssertionError("a registered session branch ran")

    for name in ("tierc_main", "b18a_main"):
        monkeypatch.setattr(run_plan, name, boom)
    for extra in (["--pilot"], ["--gpus", "T4"], ["--no-teardown"], ["--containers", "1"], ["--tierc"], ["--b18a"],
                  ["--topup"], ["--b18a", "--topup"]):
        with pytest.raises(SystemExit):
            run_plan.main(["--embed-ext", "--budget-usd", "15", "--dry-run", *extra])
        assert not P.embed_ext_active()  # a refused run leaves no extension grid behind


def test_embed_ext_resume_skips_finished_gpus(tmp_path):
    out = tmp_path / P.EMBED_EXT_DIR
    runner.merge_measurement(runner.measurement_path("bge-m3", out), "bge-m3", "T4", "containers", [{"container_id": f"c{i}"} for i in range(3)])
    left, _ = runner.resume_plan(P.embed_ext_plan(), out, tmp_path / "spend_ledger.json")
    assert [i.gpu for i in left.items] == ["L4", "A10", "L40S", "A100-40GB"]


# ------------------------------------------------------------------ the builder
def test_builder_on_the_old_file_at_k1_reproduces_the_shipped_entry():
    out = bp.build_embed_ext(ROOT / "data" / "measured", OLD, ks=(1,))
    shipped = json.loads(REBUILT.read_text())["embed-bge-m3"]
    assert list(out) == ["_meta", "embed-bge-m3-k1"]
    assert json.loads(json.dumps(out["embed-bge-m3-k1"])) == shipped


def test_old_file_cannot_reach_batch_32_at_k_8():
    out = bp.build_embed_ext(ROOT / "data" / "measured", OLD, ks=(1, 2, 4, 8))
    assert set(out["embed-bge-m3-k1"]["gpus"]["T4"]["latency_ms"]) == {"1", "2", "4", "8", "16", "32"}
    assert set(out["embed-bge-m3-k8"]["gpus"]["T4"]["latency_ms"]) == {"1", "2", "4"}  # common P maximum is 50


def _synthetic(tmp_path, n=3, max_p=256):
    """An embedder file with every container measured to max_p, a primary file with O1/O3, and bge-m3 cold starts."""
    def stats(m):
        return {"median": m, "p90": m * 1.1, "p99": m * 1.3, "iqr": m, "n": 300}

    def cont(i):
        grid = [p for p in P.sweep_grids("bge-m3", False, keys_only=i > 0, ext=True)[512] if p <= max_p]
        return {"container_id": f"c{i}", "gpu_name": "NVIDIA T4", "region": "us-east-1",
                "shapes": {"512": {"points": {str(p): {"handler": stats(20 + 2.0 * p)} for p in grid}, "p_max": max(grid)}}}

    meas = tmp_path / "meas"
    meas.mkdir()
    ext = tmp_path / "ext" / "bge-m3.json"
    ext.parent.mkdir()
    base = {"model": "bge-m3", "hf_id": "BAAI/bge-m3", "revision": "r", "date": "2026-12-31", "dtype": "float16",
            "software": S.SOFTWARE, "resources": {"cpu": 2, "memory_mib": 8192}}
    ext.write_text(json.dumps({**base, "gpus": {"T4": {"gpu": "T4", "containers": [cont(i) for i in range(n)]}}}))
    (meas / "bge-m3.json").write_text(json.dumps({**base, "gpus": {"T4": {"gpu": "T4", "cold_starts": [{"cold_ms": 15000}]}}}))
    (meas / f"{S.PRIMARY_MODEL}.json").write_text(json.dumps({"gpus": {"T4": {"overhead": {
        "o1_median_ms": 100.0, "o3": {"verdict": "blocks", "blocking_ms": 60.0}}}}}))
    return meas, ext


def test_k8_reaches_batch_32_when_every_container_measured_256(tmp_path):
    meas, ext = _synthetic(tmp_path)
    out = bp.build_embed_ext(meas, ext)
    assert [k for k in out if k != "_meta"] == [f"embed-bge-m3-k{k}" for k in (1, 2, 4, 8)]
    for k in (1, 2, 4, 8):
        g = out[f"embed-bge-m3-k{k}"]["gpus"]["T4"]
        assert list(g["latency_ms"]) == ["1", "2", "4", "8", "16", "32"] and g["max_batch"] == 32
        assert g["provenance"]["max_pairs_measured"] == 256 and g["cold_start_ms"] == 15000
        assert g["latency_ms"]["32"] == pytest.approx(20 + 2.0 * 32 * k + 60.0, abs=1e-3)  # blocking overhead folded
        assert out[f"embed-bge-m3-k{k}"]["provenance"]["k_per_request"] == k
    assert out["embed-bge-m3-k8"]["nonblocking_overhead_ms"] == out["embed-bge-m3-k1"]["nonblocking_overhead_ms"] == 40.0


def test_a_container_stopped_at_128_limits_k8(tmp_path):
    meas, ext = _synthetic(tmp_path, max_p=128)
    g = bp.build_embed_ext(meas, ext, ks=(8,))["embed-bge-m3-k8"]["gpus"]["T4"]
    assert list(g["latency_ms"]) == ["1", "2", "4", "8", "16"]  # 16 x 8 = 128


def test_builder_cli_never_writes_the_default_profiles_file(tmp_path, monkeypatch):
    meas, ext = _synthetic(tmp_path)
    out = tmp_path / "profiles_embed_ext.json"
    assert bp.main(["--embed-ext", "--measured-dir", str(meas), "--ext-measured", str(ext), "--out", str(out)]) == 0
    assert set(json.loads(out.read_text())) == {"_meta", *(f"embed-bge-m3-k{k}" for k in (1, 2, 4, 8))}
    monkeypatch.setattr(bp, "EMBED_EXT_OUT", tmp_path / "default_out.json")
    assert bp.main(["--embed-ext", "--measured-dir", str(meas), "--ext-measured", str(ext)]) == 0
    assert (tmp_path / "default_out.json").exists()


# ------------------------------------------------------------------ session default, refusal, partial resume, _meta
def _capture_run_plan(monkeypatch, tmp_path):
    seen = {}

    def fake(plan, budget, **kw):
        seen.update(plan=plan, budget=budget, kw=kw)
        return 0.0

    monkeypatch.setattr(runner, "run_plan", fake)
    monkeypatch.setattr(runner, "MEASURED_DIR", tmp_path)
    monkeypatch.setattr(runner, "LEDGER_PATH", tmp_path / "spend_ledger.json")
    return seen


def test_embed_ext_defaults_to_its_single_session_and_refuses_another(monkeypatch, tmp_path, capsys):
    seen = _capture_run_plan(monkeypatch, tmp_path)
    assert run_plan.main(["--embed-ext", "--budget-usd", "6.5"]) == 0  # no --session: runs session 1, not exit 2
    assert [i.gpu for i in seen["plan"].items] == list(S.DEFAULT_GPUS) and seen["kw"]["out_dir"] == tmp_path / P.EMBED_EXT_DIR
    for n in ("2", "3"):
        with pytest.raises(SystemExit):
            run_plan.main(["--embed-ext", "--budget-usd", "6.5", "--session", n, "--dry-run"])
    assert "single session" in capsys.readouterr().err


def _stored(tmp_path, per_gpu):
    """data/measured/bge_m3_ext/bge-m3.json with (n containers, n aborted) per GPU."""
    out = tmp_path / P.EMBED_EXT_DIR
    for gpu, (n, ab) in per_gpu.items():
        runner.merge_measurement(runner.measurement_path("bge-m3", out), "bge-m3", gpu, "containers",
                                 [{"container_id": f"{gpu}{i}", **({"aborted": True} if i < ab else {})} for i in range(n)])


def test_resume_runs_only_the_missing_containers_of_a_partly_finished_gpu(monkeypatch, tmp_path, capsys):
    seen = _capture_run_plan(monkeypatch, tmp_path)
    _stored(tmp_path, {"T4": (2, 0), "L4": (3, 1), "A10": (3, 0), "L40S": (1, 0)})  # A10 finished; A100-40GB untouched
    runner.ledger_add("embed-ext-s1", 0.5, tmp_path / "spend_ledger.json")
    assert run_plan.main(["--embed-ext", "--budget-usd", "6.5", "--resume"]) == 0
    assert {i.gpu: i.count for i in seen["plan"].items} == {"T4": 1, "L4": 1, "L40S": 4, "A100-40GB": 5}
    assert seen["kw"]["resume"] is False and seen["budget"] == pytest.approx(6.0)  # the session's $0.50 comes off the budget
    assert run_plan.main(["--embed-ext", "--budget-usd", "6.5", "--resume", "--dry-run"]) == 0
    cmds = [ln for ln in capsys.readouterr().out.splitlines() if "modal run" in ln]
    assert [c.split("--containers ")[1] for c in cmds] == ["1", "1", "4", "5"] and not any("CB_GPU=A10 " in c for c in cmds)


def test_resume_of_a_complete_run_runs_nothing(monkeypatch, tmp_path):
    seen = _capture_run_plan(monkeypatch, tmp_path)
    _stored(tmp_path, {"T4": (3, 0), "L4": (3, 0), "A10": (3, 0), "L40S": (5, 0), "A100-40GB": (5, 0)})
    assert run_plan.main(["--embed-ext", "--budget-usd", "6.5", "--resume"]) == 0 and not seen


def test_a_resumed_full_grid_container_leaves_the_common_p_table_intact(tmp_path):
    """The resumed run's first container sweeps the full grid again: more points on two containers, none lost."""
    meas, ext = _synthetic(tmp_path)
    doc = json.loads(ext.read_text())
    conts = doc["gpus"]["T4"]["containers"]
    full = {k: v for k, v in conts[0]["shapes"]["512"]["points"].items()}
    conts.append({**conts[1], "container_id": "resumed", "shapes": {"512": {"points": full, "p_max": 256}}})
    ext.write_text(json.dumps(doc))
    g = bp.build_embed_ext(meas, ext, ks=(8,))["embed-bge-m3-k8"]["gpus"]["T4"]
    assert list(g["latency_ms"]) == ["1", "2", "4", "8", "16", "32"] and g["provenance"]["n_containers"] == 4


def test_meta_records_the_actual_file_and_its_sha256(tmp_path):
    import hashlib

    meas, ext = _synthetic(tmp_path)
    m = bp.build_embed_ext(meas, ext)["_meta"]
    assert m["source_dir"] == str(ext) and m["source_sha256"] == hashlib.sha256(ext.read_bytes()).hexdigest()
    shown = bp.build_embed_ext(ROOT / "data" / "measured", OLD, ks=(1,))["_meta"]
    assert shown["source_dir"] == "data/measured/bge-m3.json" and shown["source_sha256"] == hashlib.sha256(OLD.read_bytes()).hexdigest()


def test_session_stamp_is_written_before_the_run_and_a_resume_appends(monkeypatch, tmp_path):
    import datetime as dt

    seen = _capture_run_plan(monkeypatch, tmp_path)
    path = tmp_path / P.EMBED_EXT_DIR / "session.json"
    clock = iter([dt.datetime(2027, 1, 1, 3, 4, 5, tzinfo=dt.timezone.utc), dt.datetime(2027, 1, 1, 9, 0, 0, tzinfo=dt.timezone.utc)])
    monkeypatch.setattr(run_plan, "_utcnow", lambda: next(clock))
    stamped_at_launch = []

    def booking(plan, budget, **kw):  # as a real run: the stamp is on disk first, and money is booked
        stamped_at_launch.append(json.loads(path.read_text()))
        runner.ledger_add(plan.name, 0.25, tmp_path / "spend_ledger.json")
        return 0.25

    monkeypatch.setattr(runner, "run_plan", booking)
    assert run_plan.main(["--embed-ext", "--budget-usd", "6.5"]) == 0
    first = {"started_utc": "2027-01-01T03:04:05Z", "mode": "embed-ext", "resume": False}
    assert stamped_at_launch == [[first]] and json.loads(path.read_text()) == [first]  # on disk before the first modal command
    assert run_plan.main(["--embed-ext", "--budget-usd", "6.5", "--resume"]) == 0
    assert json.loads(path.read_text()) == [first, {"started_utc": "2027-01-01T09:00:00Z", "mode": "embed-ext", "resume": True}]
    assert len(stamped_at_launch) == 2  # the fake runner ran both times


def test_a_dry_run_writes_no_stamp(monkeypatch, tmp_path):
    _capture_run_plan(monkeypatch, tmp_path)
    assert run_plan.main(["--embed-ext", "--budget-usd", "6.5", "--dry-run"]) == 0
    assert not (tmp_path / P.EMBED_EXT_DIR / "session.json").exists()


def _cut(cont, cid, max_p, aborted=False):
    c = json.loads(json.dumps(cont))
    c["container_id"] = cid
    c["shapes"]["512"]["points"] = {p: v for p, v in c["shapes"]["512"]["points"].items() if int(p) <= max_p}
    return {**c, **({"aborted": True} if aborted else {})}


def _with_containers(tmp_path, build):
    meas, ext = _synthetic(tmp_path)
    doc = json.loads(ext.read_text())
    doc["gpus"]["T4"]["containers"] = build(doc["gpus"]["T4"]["containers"])
    ext.write_text(json.dumps(doc))
    return meas, ext


def test_aborted_container_is_dropped_and_a_replacement_restores_the_keys(tmp_path):
    meas, ext = _with_containers(tmp_path, lambda c: [c[0], _cut(c[1], 'dead', 128, aborted=True), c[1], c[2]])
    out = bp.build_embed_ext(meas, ext, ks=(8,))
    g = out["embed-bge-m3-k8"]["gpus"]["T4"]
    assert list(g["latency_ms"]) == ["1", "2", "4", "8", "16", "32"] and g["provenance"]["max_pairs_measured"] == 256
    assert "dead" not in g["provenance"]["container_ids"] and g["provenance"]["aborted_containers"] == []
    assert out["_meta"]["dropped_aborted"] == {"T4": ["dead"]}


def test_without_a_replacement_the_remaining_containers_decide(tmp_path):
    meas, ext = _with_containers(tmp_path, lambda c: [_cut(c[0], 'ok', 128), _cut(c[1], 'dead', 64, aborted=True)])
    out = bp.build_embed_ext(meas, ext, ks=(8,))
    g = out["embed-bge-m3-k8"]["gpus"]["T4"]
    assert g["provenance"]["n_containers"] == 1 and list(g["latency_ms"]) == ["1", "2", "4", "8", "16"]  # the kept one stops at 128
    assert out["_meta"]["dropped_aborted"] == {"T4": ["dead"]}
    doc = json.loads(ext.read_text())  # every container aborted: the GPU is skipped, not built from partial data
    for c in doc["gpus"]["T4"]["containers"]:
        c["aborted"] = True
    ext.write_text(json.dumps(doc))
    out = bp.build_embed_ext(meas, ext, ks=(8,))
    assert "T4" not in out["embed-bge-m3-k8"]["gpus"] and "T4" in out["embed-bge-m3-k8"]["skipped_gpus"]
    assert out["_meta"]["dropped_aborted"]["T4"] == ["ok", "dead"]


def test_the_2026_12_25_file_has_no_aborted_container():
    assert bp.build_embed_ext(ROOT / "data" / "measured", OLD, ks=(1,))["_meta"]["dropped_aborted"] == {}


def test_a_stray_embed_ext_variable_is_refused_and_ignored_for_other_out_dirs(monkeypatch, tmp_path, capsys):
    import sys

    seen = _capture_run_plan(monkeypatch, tmp_path)
    monkeypatch.setenv(P.EMBED_EXT_ENV, "1")
    assert not P.embed_ext_active()  # no --out-dir in argv (the entrypoint would default to data/measured): ignored
    for flags in ([], ["--dry-run"], ["--pilot", "--dry-run"]):  # a plain run: refused before any work
        with pytest.raises(SystemExit):
            run_plan.main(["--budget-usd", "15", "--session", "1", *flags])
    assert "only --embed-ext may set it" in capsys.readouterr().err and not seen
    # the sweep entrypoint of another out dir (data/measured, the frozen 2026-12-25 file) ignores a stray variable
    monkeypatch.setattr(sys, "argv", ["modal", "run", "profile_modal.py::sweep", "--out-dir", str(runner.MEASURED_DIR)])
    assert not P.embed_ext_active() and P.sweep_grids("bge-m3", False) == {512: BASE_EMBED_FULL}
    monkeypatch.setattr(sys, "argv", ["modal", "run", "profile_modal.py::sweep", f"--out-dir={runner.MEASURED_DIR}"])
    assert not P.embed_ext_active()
    monkeypatch.setattr(sys, "argv", ["modal", "run", "profile_modal.py::sweep", "--out-dir", str(runner.MEASURED_DIR / P.EMBED_EXT_DIR)])
    assert P.embed_ext_active() and max(P.sweep_grids("bge-m3", False)[512]) == 256


def test_dry_run_commands_carry_a_warning_line(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(runner, "LEDGER_PATH", tmp_path / "spend_ledger.json")
    assert run_plan.main(["--embed-ext", "--budget-usd", "15", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "never export it" in out and out.count("modal run") == 5


def test_a_second_run_without_resume_is_refused(monkeypatch, tmp_path, capsys):
    seen = _capture_run_plan(monkeypatch, tmp_path)
    for name in ("bge-m3.json", "session.json"):
        d = tmp_path / P.EMBED_EXT_DIR
        d.mkdir(exist_ok=True)
        (d / name).write_text("[]" if name == "session.json" else "{}")
        with pytest.raises(SystemExit):
            run_plan.main(["--embed-ext", "--budget-usd", "6.5"])
        assert not seen and "--resume" in capsys.readouterr().err
        assert run_plan.main(["--embed-ext", "--budget-usd", "6.5", "--dry-run"]) == 0  # a dry run is not a purchase
        assert run_plan.main(["--embed-ext", "--budget-usd", "6.5", "--resume"]) == 0 and seen  # resume is allowed
        seen.clear()
        (d / name).unlink(missing_ok=True)
    assert run_plan.main(["--embed-ext", "--budget-usd", "6.5"]) == 0 and seen  # nothing stored: the first run


def _mk(path):
    path.mkdir()
    return path


def _ac12_code():
    import re

    row = next(ln for ln in (ROOT / "docs" / "tasks" / "12-bge-m3-sweep-extension.md").read_text().splitlines() if ln.startswith("| AC-12 |"))
    return re.search(r'\$PY -c "(.*?)"` \|', row).group(1).replace("data/measured/bge_m3_ext/bge-m3.json", "{PATH}")


def _run_ac12(path):
    import subprocess
    import sys

    return subprocess.run([sys.executable, "-I", "-c", _ac12_code().replace("{PATH}", str(path))], capture_output=True, text=True, check=True).stdout.strip()


def test_ac12_command_counts_the_containers_the_builder_keeps(tmp_path):
    meas, ext = _with_containers(tmp_path, lambda c: [c[0], _cut(c[1], "dead", 128, aborted=True), c[1], c[2]])
    assert _run_ac12(ext) == "{'T4': (3, 1, 256)}"  # the aborted container at 128 does not lower the min max-P
    meas, ext2 = _with_containers(_mk(tmp_path / "b"), lambda c: [_cut(c[0], "ok", 128), _cut(c[1], "dead", 64, aborted=True)])
    assert _run_ac12(ext2) == "{'T4': (1, 1, 128)}"
    empty = json.loads(ext.read_text())
    empty["gpus"]["T4"]["containers"] = [{"container_id": "e", "shapes": {"512": {"points": {}}}}]
    ext.write_text(json.dumps(empty))
    assert _run_ac12(ext) == "{'T4': (1, 0, 0)}"  # an empty points dict does not crash
    assert _run_ac12(OLD) == "{'T4': (3, 0, 50), 'L4': (3, 0, 50), 'A10': (3, 0, 50), 'L40S': (5, 0, 50), 'A100-40GB': (5, 0, 50)}"


def _stamps(tmp_path):
    p = tmp_path / P.EMBED_EXT_DIR / "session.json"
    return json.loads(p.read_text()) if p.exists() else None


def test_a_refusal_before_any_booking_leaves_no_stamp(monkeypatch, tmp_path):
    _capture_run_plan(monkeypatch, tmp_path)

    def refuse(plan, budget, **kw):
        raise RuntimeError("preflight: an app is still live")

    monkeypatch.setattr(runner, "run_plan", refuse)
    with pytest.raises(RuntimeError):
        run_plan.main(["--embed-ext", "--budget-usd", "6.5"])
    assert _stamps(tmp_path) is None and not (tmp_path / P.EMBED_EXT_DIR / "session.json").exists()
    monkeypatch.setattr(runner, "run_plan", lambda plan, budget, **kw: (runner.ledger_add(plan.name, 0.1, tmp_path / "spend_ledger.json"), 0.1)[1])
    assert run_plan.main(["--embed-ext", "--budget-usd", "6.5"]) == 0  # the next plain run is allowed
    assert len(_stamps(tmp_path)) == 1
    # a refusal that returns normally with nothing booked (no item fits) is not a start either
    (tmp_path / P.EMBED_EXT_DIR / "session.json").unlink()
    monkeypatch.setattr(runner, "run_plan", lambda plan, budget, **kw: 0.0)
    assert run_plan.main(["--embed-ext", "--budget-usd", "6.5"]) == 0 and _stamps(tmp_path) is None


def test_a_booked_partial_run_that_raises_keeps_its_stamp_and_a_failed_resume_loses_only_its_own(monkeypatch, tmp_path):
    _capture_run_plan(monkeypatch, tmp_path)
    ledger = tmp_path / "spend_ledger.json"

    def partial_then_boom(plan, budget, **kw):
        runner.ledger_add(plan.name, 0.4, ledger)  # a container was bought and booked
        raise runner.A.AbortRule("spread too wide")

    monkeypatch.setattr(runner, "run_plan", partial_then_boom)
    with pytest.raises(runner.A.AbortRule):
        run_plan.main(["--embed-ext", "--budget-usd", "6.5"])
    first = _stamps(tmp_path)
    assert len(first) == 1 and first[0]["resume"] is False  # money was booked: the stamp stays

    def refuse(plan, budget, **kw):
        raise RuntimeError("preflight")

    monkeypatch.setattr(runner, "run_plan", refuse)
    with pytest.raises(RuntimeError):
        run_plan.main(["--embed-ext", "--budget-usd", "6.5", "--resume"])
    assert _stamps(tmp_path) == first  # the resume's element is removed, the earlier one kept
