#!/usr/bin/env python3
"""Preflight for the v2 scored run (docs/tasks/17-scored-run.md). Run it, in the environment that will run the
stage, from the repository root, before every stage:

    python scripts/preflight_v2.py --stage registered [--tag frozen-v2.2]

It prints one PASS or FAIL line per check and exits 1 if any check fails, 0 otherwise. It spends nothing: the only
external commands are `git`, `docker info` (python stage only) and `modal app list --json`. An API key variable is
reported by name and length only; its value is never printed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = "data/v2/tasks.jsonl"
TASKS_SHA256 = "24717be88c70c57c813c52175313d6ed12b26dd95c660fce641b1d23d83b1ac7"
LOCK = "requirements-lock.txt"
DEFAULT_TAG = "frozen-v2.2"
# Run records: what the run itself writes after the tag. Its log directories (spec 17's run order; the secondary
# models write to logs-v2-secondary, spec 14) and its run sheet and cost reports may differ from the tag in any way;
# the preregistration and thesis may only gain lines (mid-run Deviations rows and A8 notes). Any other path that
# differs from the tag fails the check, including earlier logs such as logs-v2-pilot.
RUN_LOG_DIRS = ("logs-v2", "logs-v2-secondary", "logs-v2-variant1", "logs-v2-variant2", "logs-v2-arm-pilot",
                "logs-v2-budget-B1", "logs-v2-budget-B2", "logs-v2-budget-B4", "logs-v2-budget-B16",
                "logs-v2-python", "logs-v2-effort-low", "logs-v2-effort-high")
RUN_RECORD_PREFIXES = tuple(d + "/" for d in RUN_LOG_DIRS) + ("results/v2/scored_run/",)
APPEND_ONLY = ("docs/v2/preregistration.md", "docs/thesis.md")
SERVING_APPS = ("capacitybench-vllm", "capacitybench-vllm-big", "capacitybench-vllm-deepseek")
_OPEN_WEIGHT_ENV = tuple(f"{s}_{k}" for s in ("CBGPTOSS", "CBQWEN", "CBGPTOSS120", "CBDEEPSEEK")
                         for k in ("BASE_URL", "API_KEY"))
STAGES = {
    # env: variables that must be set and non-empty; apps: Modal apps allowed to be live (none is required);
    # modules: imports the stage needs beyond the lock; docker: the daemon must answer.
    "registered": dict(env=("ANTHROPIC_API_KEY",) + _OPEN_WEIGHT_ENV, apps=SERVING_APPS, modules=(), docker=False),
    "variants": dict(env=("ANTHROPIC_API_KEY",) + _OPEN_WEIGHT_ENV, apps=SERVING_APPS, modules=(), docker=False),
    "secondary": dict(env=("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY", "MOONSHOT_API_KEY",
                           "MOONSHOT_BASE_URL"), apps=(), modules=("google.genai",), docker=False),
    "budget": dict(env=("ANTHROPIC_API_KEY",), apps=(), modules=(), docker=False),
    "python": dict(env=("ANTHROPIC_API_KEY",), apps=(), modules=(), docker=True),
    "effort": dict(env=("ANTHROPIC_API_KEY", "OPENAI_API_KEY"), apps=(), modules=(), docker=False),
}


def run_cmd(cmd: list[str], timeout: int = 60) -> tuple[int, str]:
    """(return code, stdout). A missing program is 127 and a timeout 124, so a check fails instead of raising."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        return 127, ""
    except subprocess.TimeoutExpired:
        return 124, ""
    return r.returncode, r.stdout


def check_platform(machine: str) -> tuple[bool, str]:
    return machine == "arm64", f"platform.machine() = {machine!r} (need 'arm64': trace hashes match only there)"


def lock_version(lock_path: Path, package: str) -> str | None:
    for line in lock_path.read_text().splitlines():
        m = re.fullmatch(rf"{re.escape(package)}==(\S+)", line.strip())
        if m:
            return m.group(1)
    return None


def check_numpy(installed: str | None, lock_path: Path) -> tuple[bool, str]:
    want = lock_version(lock_path, "numpy")
    return (want is not None and installed == want), f"numpy {installed} (lock: {want})"


def check_tasks(path: Path) -> tuple[bool, str]:
    if not path.is_file():
        return False, f"{path.name} missing"
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    return got == TASKS_SHA256, f"{TASKS} sha256 {got[:12]}... (need {TASKS_SHA256[:12]}...)"


def check_env(names, environ) -> tuple[bool, str]:
    """By name and length only: the value is never part of the detail."""
    parts, ok = [], True
    for n in names:
        v = environ.get(n) or ""
        if v:
            parts.append(f"{n} set ({len(v)} chars)")
        else:
            parts.append(f"{n} MISSING")
            ok = False
    return ok, "; ".join(parts) if parts else "none needed"


def check_modules(names, find_spec=importlib.util.find_spec) -> tuple[bool, str]:
    missing = []
    for n in names:
        try:
            if find_spec(n) is None:
                missing.append(n)
        except ModuleNotFoundError:
            missing.append(n)
    return not missing, ("missing: " + ", ".join(missing)) if missing else ("importable: " + ", ".join(names))


def check_inspect_on_path(which=shutil.which, prefix: str = sys.prefix) -> tuple[bool, str]:
    """run_all.sh calls the `inspect` on PATH: it must be this environment's, or these checks describe the wrong one."""
    found = which("inspect")
    want = Path(prefix) / "bin" / "inspect"
    ok = found is not None and Path(found).resolve() == want.resolve()
    return ok, f"inspect on PATH: {found} (need this environment's {want})"


def check_docker(run=run_cmd) -> tuple[bool, str]:
    rc, _ = run(["docker", "info"], 30)
    return rc == 0, "docker daemon answers" if rc == 0 else f"`docker info` exit {rc}: start Docker Desktop"


def live_apps(rows) -> list[str]:
    """Names of apps that are not stopped, reading the field names scripts/modal_teardown.sh reads."""
    out = []
    for a in rows:
        name = a.get("description") or a.get("Description") or a.get("name") or a.get("Name") or ""
        state = str(a.get("State") or a.get("state") or "")
        if "stopped" not in state.lower():
            out.append(name)
    return out


def check_modal(allowed, run=run_cmd) -> tuple[bool, str]:
    rc, out = run(["modal", "app", "list", "--json"], 60)
    if rc != 0:
        return False, f"`modal app list --json` exit {rc}: cannot verify"
    try:
        rows = json.loads(out or "[]")
    except json.JSONDecodeError:
        return False, "`modal app list --json` did not return JSON: cannot verify"
    live = live_apps(rows)
    stray = [n for n in live if n not in allowed]
    if stray:
        return False, (f"stray live apps: {', '.join(stray)} (scripts/modal_teardown.sh stops capacitybench* apps; "
                       "stop any other with `modal app stop -y <id>`)")
    return True, f"live apps: {', '.join(live) or 'none'}"


def removed_lines(diff: str) -> list[str]:
    """Lines a unified diff removes (inside hunks only, so the `--- a/...` header is not counted)."""
    out, in_hunk = [], False
    for ln in diff.splitlines():
        if ln.startswith("diff --git"):
            in_hunk = False
        elif ln.startswith("@@"):
            in_hunk = True
        elif in_hunk and ln.startswith("-"):
            out.append(ln)
    return out


def check_git(tag: str, run=run_cmd, root: Path = ROOT) -> tuple[bool, str]:
    """HEAD is the tag or a descendant of it, and every path that differs from the tag (committed, staged, unstaged
    or untracked) is a run record: under RUN_RECORD_PREFIXES, or an append-only doc with no line removed."""
    g = ["git", "-C", str(root)]
    rc, tag_sha = run(g + ["rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}"], 60)
    tag_sha = tag_sha.strip()
    if rc != 0 or not tag_sha:
        return False, f"tag {tag} not found"
    rc, head = run(g + ["rev-parse", "HEAD"], 60)
    head = head.strip()
    if rc != 0 or not head:
        return False, "`git rev-parse HEAD` failed"
    if head != tag_sha and run(g + ["merge-base", "--is-ancestor", tag_sha, "HEAD"], 60)[0] != 0:
        return False, f"HEAD {head[:8]} is neither {tag} ({tag_sha[:8]}) nor a descendant of it"
    rc_d, changed = run(g + ["diff", "--name-only", "--no-renames", tag_sha], 60)
    rc_s, status = run(g + ["status", "--porcelain", "--untracked-files=all"], 60)
    if rc_d != 0 or rc_s != 0:
        return False, "`git diff` or `git status` failed"
    paths = {p.strip() for p in changed.splitlines() if p.strip()}
    paths |= {ln[3:].strip().strip('"') for ln in status.splitlines() if ln.startswith("?? ")}
    bad = []
    for p in sorted(paths):
        if p.startswith(RUN_RECORD_PREFIXES):
            continue
        if p in APPEND_ONLY:
            rc, d = run(g + ["diff", tag_sha, "--", p], 60)
            if rc == 0 and not removed_lines(d):
                continue
            bad.append(f"{p} (a line removed or changed since {tag}; only appends are allowed)")
            continue
        bad.append(p)
    if bad:
        return False, "not a run record: " + ", ".join(bad)
    where = f"at {tag}" if head == tag_sha else f"descendant of {tag}"
    return True, f"HEAD {head[:8]} {where}; {len(paths)} path(s) differ from the tag, all run records"


def numpy_version() -> str | None:
    try:
        import numpy
    except ImportError:
        return None
    return numpy.__version__


def main(argv=None, environ=None, run=run_cmd, machine=None, np_version=None, find_spec=importlib.util.find_spec,
         which=shutil.which, prefix=None, root: Path = ROOT) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=sorted(STAGES))
    ap.add_argument("--tag", default=DEFAULT_TAG, help=f"the tag HEAD must be at (default {DEFAULT_TAG})")
    a = ap.parse_args(argv)
    st = STAGES[a.stage]
    environ = os.environ if environ is None else environ
    checks = [
        ("platform", check_platform(machine if machine is not None else platform.machine())),
        ("numpy", check_numpy(np_version if np_version is not None else numpy_version(), root / LOCK)),
        ("inspect", check_inspect_on_path(which, prefix if prefix is not None else sys.prefix)),
        ("tasks", check_tasks(root / TASKS)),
        ("env", check_env(st["env"], environ)),
    ]
    if st["modules"]:
        checks.append(("modules", check_modules(st["modules"], find_spec)))
    if st["docker"]:
        checks.append(("docker", check_docker(run)))
    checks += [("modal", check_modal(st["apps"], run)), ("git", check_git(a.tag, run, root))]
    failed = 0
    for name, (ok, detail) in checks:
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")
    print(f"preflight --stage {a.stage}: {len(checks) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
