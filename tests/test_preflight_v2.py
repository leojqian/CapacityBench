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


def fake_run(apps=(), porcelain="", head=TAG_SHA, tag_sha=TAG_SHA, descendant=False, changed=(), diffs=None,
             docker_rc=0, modal_rc=0, calls=None):
    """A stand-in for run_cmd. `changed`: tracked paths that differ from the tag; `diffs`: path -> `git diff` text."""
    def run(cmd, timeout=60):
        if calls is not None:
            calls.append(cmd)
        if cmd[0] == "docker":
            return docker_rc, ""
        if cmd[0] == "modal":
            return modal_rc, json.dumps(list(apps))
        sub = cmd[3:]  # after git -C <root>
        if sub[0] == "status":
            return 0, porcelain
        if "--verify" in sub:
            return (0, tag_sha + "\n") if tag_sha else (1, "")
        if sub == ["rev-parse", "HEAD"]:
            return 0, head + "\n"
        if sub[:2] == ["merge-base", "--is-ancestor"]:
            return (0 if descendant else 1), ""
        if sub[:2] == ["diff", "--name-only"]:
            return 0, "".join(p + "\n" for p in changed)
        if sub[0] == "diff" and "--" in sub:
            return 0, (diffs or {}).get(sub[-1], "")
        raise AssertionError(cmd)
    return run


APPEND_DIFF = ("diff --git a/docs/v2/preregistration.md b/docs/v2/preregistration.md\n--- a/docs/v2/preregistration.md\n"
               "+++ b/docs/v2/preregistration.md\n@@ -1120,2 +1120,3 @@\n | old row |\n+| 2027-01-05 | rerun row |\n")
REMOVE_DIFF = ("diff --git a/docs/v2/preregistration.md b/docs/v2/preregistration.md\n--- a/docs/v2/preregistration.md\n"
               "+++ b/docs/v2/preregistration.md\n@@ -1120,2 +1120,2 @@\n-| old row |\n+| edited row |\n")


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


def test_git_passes_at_the_tag():
    ok, detail = pf.check_git("frozen-v2.2", fake_run())
    assert ok and "at frozen-v2.2" in detail


def test_git_passes_on_a_descendant_with_only_run_records():
    run = fake_run(head="b" * 40, descendant=True,
                   changed=["docs/v2/preregistration.md", "docs/thesis.md", "results/v2/scored_run/run_sheet.md"],
                   diffs={"docs/v2/preregistration.md": APPEND_DIFF, "docs/thesis.md": APPEND_DIFF.replace("| 2027", "- 2027")},
                   porcelain="?? logs-v2/x.eval\n?? logs-v2-secondary/s.eval\n?? logs-v2-variant1/y.eval\n"
                             "?? results/v2/scored_run/cost_1/cost.csv\n")
    ok, detail = pf.check_git("frozen-v2.2", run)
    assert ok, detail
    assert "descendant of frozen-v2.2" in detail


def test_git_fails_when_head_is_not_the_tag_or_a_descendant():
    ok, detail = pf.check_git("frozen-v2.2", fake_run(head="b" * 40, descendant=False))
    assert not ok and "neither frozen-v2.2" in detail
    ok, detail = pf.check_git("frozen-v2.2", fake_run(tag_sha=""))
    assert not ok and "tag frozen-v2.2 not found" in detail


def test_git_fails_naming_a_changed_code_file(capsys):
    ok, detail = pf.check_git("frozen-v2.2", fake_run(head="b" * 40, descendant=True,
                                                     changed=["capacitybench/grade.py", "results/v2/scored_run/x"]))
    assert not ok and "capacitybench/grade.py" in detail and "scored_run" not in detail
    ok, detail = pf.check_git("frozen-v2.2", fake_run(porcelain="?? notes.txt\n"))
    assert not ok and "notes.txt" in detail
    code, out = run_main(capsys, run=fake_run(changed=["data/v2/tasks.jsonl"]))
    assert code == 1 and "FAIL git" in out and "data/v2/tasks.jsonl" in out


def test_git_fails_when_a_prereg_line_is_removed():
    run = fake_run(head="b" * 40, descendant=True, changed=["docs/v2/preregistration.md"],
                   diffs={"docs/v2/preregistration.md": REMOVE_DIFF})
    ok, detail = pf.check_git("frozen-v2.2", run)
    assert not ok and "docs/v2/preregistration.md (a line removed" in detail


def test_git_passes_with_an_untracked_run_sheet():
    ok, detail = pf.check_git("frozen-v2.2", fake_run(porcelain="?? results/v2/scored_run/run_sheet.md\n"))
    assert ok, detail


def test_removed_lines_ignores_the_diff_header():
    assert pf.removed_lines(APPEND_DIFF) == []
    assert pf.removed_lines(REMOVE_DIFF) == ["-| old row |"]


def test_live_apps_reads_both_field_spellings():
    rows = [{"description": "a", "state": "deployed"}, {"Description": "b", "State": "Stopped"}, {"name": "c"}]
    assert pf.live_apps(rows) == ["a", "c"]


def test_git_check_against_a_real_repository(tmp_path):
    import subprocess

    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / "docs/v2").mkdir(parents=True)
    (tmp_path / "docs/v2/preregistration.md").write_text("| a |\n| b |\n")
    (tmp_path / "code.py").write_text("x = 1\n")
    git("add", ".")
    git("commit", "-qm", "base")
    git("tag", "frozen-v2.2")
    check = lambda: pf.check_git("frozen-v2.2", pf.run_cmd, tmp_path)
    assert check()[0]
    (tmp_path / "docs/v2/preregistration.md").write_text("| a |\n| b |\n| rerun row |\n")
    git("commit", "-qam", "append a row after the tag")
    (tmp_path / "results/v2/scored_run").mkdir(parents=True)
    (tmp_path / "results/v2/scored_run/run_sheet.md").write_text("stage 1\n")
    (tmp_path / "logs-v2").mkdir()
    (tmp_path / "logs-v2/x.eval").write_text("log\n")
    ok, detail = check()
    assert ok and "descendant" in detail, detail
    (tmp_path / "docs/v2/preregistration.md").write_text("| a |\n| rerun row |\n")
    ok, detail = check()
    assert not ok and "docs/v2/preregistration.md" in detail
    (tmp_path / "docs/v2/preregistration.md").write_text("| a |\n| b |\n| rerun row |\n")
    (tmp_path / "code.py").write_text("x = 2\n")
    ok, detail = check()
    assert not ok and "code.py" in detail


def _g4_command() -> str:
    """The exact G4 line from the spec's 'G4 command' block."""
    text = (ROOT / "docs/tasks/17-scored-run.md").read_text()
    block = text.split("**G4 command**", 1)[1].split("```bash\n", 1)[1].split("```", 1)[0]
    (line,) = [ln for ln in block.splitlines() if ln.strip()]
    return line


def _run_g4(prereg: Path) -> str:
    import subprocess

    cmd = _g4_command()
    src = 'git show "$RUN_TAG":docs/v2/preregistration.md'
    assert cmd.startswith(src + " | grep ")
    r = subprocess.run(["bash", "-c", 'cat "$PREREG"' + cmd[len(src):]], env={"PREREG": str(prereg), "PATH": "/usr/bin:/bin"},
                       capture_output=True, text=True)
    return r.stdout.strip()


def test_g4_counts_only_a_row_b_and_not_row_a(tmp_path):
    real = (ROOT / "docs/v2/preregistration.md").read_text().splitlines()
    (row_a,) = [ln for ln in real if "(spec 17 row (a);" in ln]
    head = ["## Deviations", "", "| Date | Change | Reason |", "|---|---|---|"]
    row_b = ("| 2027-01-10 | **spec 17 row (b): owner's go-ahead on the scored-run cost.** \"go ahead\" at $3,400. | "
             "Gate G4. |")
    only_a = tmp_path / "a.md"
    only_a.write_text("\n".join(head + [row_a]) + "\n")
    both = tmp_path / "ab.md"
    both.write_text("\n".join(head + [row_a, row_b]) + "\n")
    assert _run_g4(only_a) == "0"
    assert _run_g4(both) == "1"
    assert _run_g4(ROOT / "docs/v2/preregistration.md") == "0"  # no go-ahead is registered yet


def test_git_fails_on_a_log_directory_the_run_does_not_write():
    run = fake_run(head="b" * 40, descendant=True,
                   porcelain="?? logs-v2-pilot/z.eval\n?? logs-v2x/w.eval\n?? logs-v2-secondary/s.eval\n")
    ok, detail = pf.check_git("frozen-v2.2", run)
    assert not ok
    assert "logs-v2-pilot/z.eval" in detail and "logs-v2x/w.eval" in detail and "logs-v2-secondary" not in detail


def test_run_log_dirs_are_exactly_the_log_dirs_the_spec_writes():
    import re

    spec = (ROOT / "docs/tasks/17-scored-run.md").read_text()
    expand = {"$V": ["1", "2"], "$B": ["1", "2", "4", "16"], "$LEVEL": ["low", "high"]}
    written = set()
    for d in re.findall(r"(?:LOG_DIR=|--log-dir )(logs-v2[\w$-]*)", spec):
        var = next((v for v in expand if d.endswith(v)), None)
        written |= {d[: -len(var)] + x for x in expand[var]} if var else {d}
    assert "logs-v2-secondary" in written
    assert written == set(pf.RUN_LOG_DIRS)
