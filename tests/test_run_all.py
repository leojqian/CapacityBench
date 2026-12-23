"""scripts/run_all.sh: the MODES filter for reruns, and earlier logs are never touched."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(tmp_path, **env):
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    calls = tmp_path / "calls.txt"
    fake = bin_ / "inspect"
    fake.write_text(f'#!/usr/bin/env bash\necho "$@" >> "{calls}"\n')
    fake.chmod(0o755)
    models = tmp_path / "models.txt"
    models.write_text("# H5: a vs b\nprov/model-a --max-tokens 10\n")
    e = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", MODELS_FILE=str(models), LOG_DIR=str(tmp_path / "logs"),
             **env)
    r = subprocess.run(["bash", str(ROOT / "scripts/run_all.sh")], env=e, capture_output=True, text=True)
    return r, (calls.read_text().splitlines() if calls.exists() else [])


def test_default_runs_both_modes(tmp_path):
    r, calls = _run(tmp_path)
    assert r.returncode == 0, r.stderr
    assert [c.split()[3] for c in calls] == ["mode=oneshot", "mode=loadtest"]


def test_modes_filter_reruns_one_mode_and_keeps_earlier_logs(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    old = logs / "2026-12-24T00-00-00-00-00_capacitybench_OLD.eval"
    old.write_bytes(b"earlier log")
    r, calls = _run(tmp_path, MODES="loadtest")
    assert r.returncode == 0, r.stderr
    assert len(calls) == 1 and "mode=loadtest" in calls[0] and "--log-dir" in calls[0]
    assert old.read_bytes() == b"earlier log" and sorted(p.name for p in logs.iterdir()) == [old.name]


def test_modes_filter_rejects_unknown_mode(tmp_path):
    r, calls = _run(tmp_path, MODES="oneshot bogus")
    assert r.returncode != 0 and "bogus" in r.stderr and calls == []


def test_every_run_retries_sample_errors_and_keeps_going(tmp_path):
    r, calls = _run(tmp_path)
    assert r.returncode == 0, r.stderr
    for c in calls:
        assert "--retry-on-error=3" in c.split() and "--no-fail-on-error" in c.split()
