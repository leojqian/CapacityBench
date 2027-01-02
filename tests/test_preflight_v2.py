"""scripts/preflight_v2.py (spec 17): each check passes and fails as specified, and no secret is ever printed."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("preflight_v2", ROOT / "scripts/preflight_v2.py")
pf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pf)

SECRET = "sk-test-DO-NOT-PRINT-0123456789abcdef"
TAG_SHA = "a" * 40


def fake_run(apps=(), porcelain="", head=TAG_SHA, tag_sha=TAG_SHA, docker_rc=0, modal_rc=0, calls=None):
    def run(cmd, timeout=60):
        if calls is not None:
            calls.append(cmd)
        if cmd[0] == "docker":
            return docker_rc, ""
        if cmd[0] == "modal":
            return modal_rc, json.dumps(list(apps))
        if "status" in cmd:
            return 0, porcelain
        if "--verify" in cmd:
            return (0, tag_sha + "\n") if tag_sha else (1, "")
        if cmd[-1] == "HEAD":
            return 0, head + "\n"
        raise AssertionError(cmd)
    return run


def env_for(stage):
    return {n: SECRET for n in pf.STAGES[stage]["env"]}


def run_main(capsys, stage="registered", environ=None, **kw):
    run = kw.pop("run", fake_run())
    prefix = "/venv"
    code = pf.main(["--stage", stage, "--tag", "frozen-v2.2"], environ=env_for(stage) if environ is None else environ,
                   run=run, machine=kw.pop("machine", "arm64"), np_version=kw.pop("np_version", "2.4.6"),
                   find_spec=kw.pop("find_spec", lambda n: object()), which=kw.pop("which", lambda n: "/venv/bin/inspect"),
                   prefix=prefix)
    return code, capsys.readouterr().out


def test_all_checks_pass_and_exit_zero(capsys):
    code, out = run_main(capsys)
    assert code == 0, out
    assert "0 failed" in out and "FAIL" not in out


def test_platform_must_be_arm64(capsys):
    assert pf.check_platform("arm64")[0] and not pf.check_platform("x86_64")[0]
    code, out = run_main(capsys, machine="x86_64")
    assert code == 1 and "FAIL platform" in out


def test_numpy_must_equal_the_lock():
    lock = ROOT / "requirements-lock.txt"
    want = pf.lock_version(lock, "numpy")
    assert want == "2.4.6"
    assert pf.check_numpy(want, lock)[0]
    assert not pf.check_numpy("2.4.5", lock)[0] and not pf.check_numpy(None, lock)[0]


def test_tasks_sha256_checked(tmp_path):
    assert pf.check_tasks(ROOT / "data/v2/tasks.jsonl")[0]
    f = tmp_path / "tasks.jsonl"
    f.write_text("{}\n")
    assert not pf.check_tasks(f)[0]
    assert not pf.check_tasks(tmp_path / "absent.jsonl")[0]


def test_env_reports_name_and_length_never_the_value(capsys):
    ok, detail = pf.check_env(["A", "B", "C"], {"A": SECRET, "B": ""})
    assert not ok and SECRET not in detail
    assert f"A set ({len(SECRET)} chars)" in detail and "B MISSING" in detail and "C MISSING" in detail
    env = env_for("secondary")
    del env["MOONSHOT_BASE_URL"]
    code, out = run_main(capsys, stage="secondary", environ=env)
    assert code == 1 and "MOONSHOT_BASE_URL MISSING" in out and SECRET not in out


def test_secondary_stage_needs_google_genai(capsys):
    code, out = run_main(capsys, stage="secondary", find_spec=lambda n: None)
    assert code == 1 and "FAIL modules: missing: google.genai" in out


def test_inspect_must_be_this_environments(capsys):
    code, out = run_main(capsys, which=lambda n: "/other/bin/inspect")
    assert code == 1 and "FAIL inspect" in out
    code, out = run_main(capsys, which=lambda n: None)
    assert code == 1 and "FAIL inspect" in out


def test_docker_checked_only_for_the_python_stage(capsys):
    calls = []
    code, out = run_main(capsys, stage="budget", run=fake_run(docker_rc=1, calls=calls))
    assert code == 0 and not any(c[0] == "docker" for c in calls)
    code, out = run_main(capsys, stage="python", run=fake_run(docker_rc=1))
    assert code == 1 and "FAIL docker" in out
    code, out = run_main(capsys, stage="python", run=fake_run(docker_rc=0))
    assert code == 0 and "PASS docker" in out


def test_modal_stray_apps_fail_and_serving_apps_are_allowed_only_where_needed(capsys):
    vllm = {"App ID": "ap-1", "Description": "capacitybench-vllm", "State": "deployed"}
    other = {"App ID": "ap-2", "Description": "capacitybench-profiling", "State": "deployed"}
    stopped = {"App ID": "ap-3", "Description": "capacitybench-old", "State": "stopped"}
    assert run_main(capsys, stage="registered", run=fake_run(apps=[vllm, stopped]))[0] == 0
    code, out = run_main(capsys, stage="registered", run=fake_run(apps=[vllm, other]))
    assert code == 1 and "stray live apps: capacitybench-profiling" in out
    code, out = run_main(capsys, stage="secondary", run=fake_run(apps=[vllm]))
    assert code == 1 and "stray live apps: capacitybench-vllm" in out
    code, out = run_main(capsys, stage="effort", run=fake_run(modal_rc=1))
    assert code == 1 and "cannot verify" in out


def test_git_tree_clean_and_at_the_tag(capsys):
    assert pf.check_git("frozen-v2.2", fake_run())[0]
    assert pf.check_git("frozen-v2.2", fake_run(porcelain="?? logs-v2/x.eval\n?? logs-v2-variant1/y.eval\n"))[0]
    assert not pf.check_git("frozen-v2.2", fake_run(porcelain=" M models_v2.txt\n"))[0]
    assert not pf.check_git("frozen-v2.2", fake_run(porcelain="?? notes.txt\n"))[0]
    assert not pf.check_git("frozen-v2.2", fake_run(head="b" * 40))[0]
    ok, detail = pf.check_git("frozen-v2.2", fake_run(tag_sha=""))
    assert not ok and "tag frozen-v2.2 not found" in detail
    code, out = run_main(capsys, run=fake_run(porcelain=" M data/v2/tasks.jsonl\n"))
    assert code == 1 and "FAIL git" in out


def test_live_apps_reads_both_field_spellings():
    rows = [{"description": "a", "state": "deployed"}, {"Description": "b", "State": "Stopped"}, {"name": "c"}]
    assert pf.live_apps(rows) == ["a", "c"]
