"""Spec 12: the bge-m3 sweep extension (P <= 256 on every container) and its candidate embedder tables. No Modal."""
import json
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


def test_grids_reach_256_on_every_container_and_container_0_is_the_full_grid():
    full = P.sweep_grids("bge-m3", dense=False)[512]
    keys = P.sweep_grids("bge-m3", dense=False, keys_only=True)[512]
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
    assert all(f"CB_LEDGER={tmp_path / 'spend_ledger.json'}" in c for c in cmds)
    assert OLD.read_bytes() == before
    assert P.EMBED_EXT_DIR == "bge_m3_ext"


def test_embed_ext_runs_alone(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "LEDGER_PATH", tmp_path / "spend_ledger.json")
    for extra in (["--pilot"], ["--gpus", "T4"], ["--no-teardown"], ["--containers", "1"]):
        with pytest.raises(SystemExit):
            run_plan.main(["--embed-ext", "--budget-usd", "15", "--dry-run", *extra])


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
        grid = [p for p in P.sweep_grids("bge-m3", False, keys_only=i > 0)[512] if p <= max_p]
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
