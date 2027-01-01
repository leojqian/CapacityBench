"""Development-seed tuning rounds for the v2b generator (plan 2026-12-23 Task 6).

Each round draws a full 96-task set (48 cells x 2) in its own development namespace `dev<N>` (rng seed
1000 + N; a confirmation draw is `dev<N>c`, seed 2000 + N), then computes every R5 metric with
`set_diagnostics` and appends one row to results/v2/tuning/rounds.jsonl. The scored namespace `v2b` is
never drawn here. A round runs only on a clean git tree, so its fingerprint and git head name the exact
generator code and parameters. Diagnostics are set-level only: no task is kept or dropped by a score.

    python -m capacitybench.tune_v2 --round N --note "..." [--confirm] [--workers 14] [--subsecond MODE]

`--subsecond MODE` draws with V2Params(subsecond=True) and MODE as subsecond_mode ("default": the mode decided in
data/v2/subsecond_fit.json); the row records the arm.

`--profiles PATH --profile-set A,B` (development readings only; plan 2026-12-25 Task 5) draws from PATH instead of
data/v2/profiles.json, on the cells of the given profiles (12 per profile, 2 replicates each); the row records both.
Every profile of the set must be in the file actually used, the default one included.

`--replicates N` (spec 10) draws N replicates of every cell (default generate_v2.REPLICATES); the row records it and
the number of error attempts in the generation log; `--confirm` must repeat the round's replicates. `--rerun` (spec 10 step 3, allowed once) re-runs round 10 as
`dev10b` (seed 1011), only if `dev10`'s generation log has an error attempt and with dev10's fingerprint, replicates,
subsecond, profiles and profile set (from its rounds.jsonl row).
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from capacitybench import generate as gen
from capacitybench import generate_v2 as g2
from capacitybench import set_diagnostics as sd
from capacitybench.slots import load_slots

REPO = g2.REPO
TUNING_DIR = Path("results") / "v2" / "tuning"
SCORED_NAMESPACE = "v2b"
SUBSECOND_ARMS = ("default", "poisson", "tick", "gamma")


def sampler_for(subsecond: str | None, profiles_path: Path | None = None):
    """The round's sampler: the v2 sampler with PARAMS, or with the sub-second arm switched on, or reading an
    explicit profiles file."""
    kw = {} if profiles_path is None else {"profiles_path": Path(profiles_path)}
    if subsecond is not None:
        if subsecond not in SUBSECOND_ARMS:
            raise ValueError(f"subsecond arm {subsecond!r} is not one of {SUBSECOND_ARMS}")
        mode = None if subsecond == "default" else subsecond
        kw["params"] = dataclasses.replace(g2.PARAMS, subsecond=True, subsecond_mode=mode)
    return functools.partial(g2.sample_task_v2, **kw) if kw else g2.sample_task_v2


def round_spec(n: int, confirm: bool = False) -> tuple[str, int]:
    """(namespace, rng seed) of development round n, or of its confirmation draw."""
    if n < 1:
        raise ValueError(f"round must be >= 1, got {n}")
    return (f"dev{n}c", 2000 + n) if confirm else (f"dev{n}", 1000 + n)


def fingerprint(root: Path = REPO, subsecond: str | None = None, profiles: str | None = None,
                profile_set: tuple[str, ...] | None = None) -> str:
    """sha256 of the generator code and the v2 profiles file: what a round's parameters are.

    A sub-second round also hashes data/v2/subsecond_fit.json; a round without it keeps its old fingerprint. An
    override hashes the profiles file it uses (instead of data/v2/profiles.json) and the profile set; a round without
    one keeps its old fingerprint."""
    h = hashlib.sha256()
    h.update((Path(root) / "capacitybench" / "generate_v2.py").read_bytes())
    h.update((Path(root) / (profiles or Path("data") / "v2" / "profiles.json")).read_bytes())
    if subsecond is not None:
        h.update((Path(root) / "data" / "v2" / "subsecond_fit.json").read_bytes())
    if profile_set is not None:
        h.update(("profile_set=" + ",".join(profile_set)).encode())
    return h.hexdigest()


def _git_clean(root: Path) -> bool:
    out = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True)
    return out.stdout.strip() == ""


def _git_head(root: Path) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                          check=True).stdout.strip()


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


RERUN_ROUND, RERUN_SPEC = 10, ("dev10b", 1011)  # spec 10 step 3: the one re-run after an error attempt in dev10


def _error_attempts(log_path: Path) -> int:
    return sum(r.get("step") == "error" for r in _rows(log_path))


def run_round(n: int, note: str, confirm: bool = False, workers: int | None = None, root: Path = REPO,
              subsecond: str | None = None, profiles: str | None = None,
              profile_set: tuple[str, ...] | None = None, replicates: int | None = None,
              rerun: bool = False) -> dict:
    root = Path(root)
    pset = tuple(profile_set) if profile_set is not None else g2.PROFILES_V2
    replicates = g2.REPLICATES if replicates is None else replicates
    if profiles is not None and Path(profiles).is_absolute():  # the row records a path relative to the repo root
        profiles = str(Path(profiles).resolve().relative_to(root.resolve()))
    used = profiles or str(Path("data") / "v2" / "profiles.json")
    have = {k for k in json.loads((root / used).read_text()) if not k.startswith("_")}
    if not set(pset) <= have:
        raise SystemExit(f"profiles {sorted(set(pset) - have)} are not in {used}")
    sampler = sampler_for(subsecond, None if profiles is None else root / profiles)
    ns, seed = round_spec(n, confirm)
    if rerun:
        if n != RERUN_ROUND or confirm:
            raise SystemExit(f"--rerun is only for round {RERUN_ROUND}, without --confirm")
        log = root / TUNING_DIR / f"dev{RERUN_ROUND}" / "generation_log.jsonl"
        if not log.exists():
            raise SystemExit(f"--rerun needs {log.relative_to(root)} (the dev{RERUN_ROUND} reading)")
        if _error_attempts(log) == 0:
            raise SystemExit(f"--rerun is allowed only after an error attempt in dev{RERUN_ROUND}; its log has none")
        base = [r for r in _rows(root / TUNING_DIR / "rounds.jsonl") if r.get("namespace") == f"dev{RERUN_ROUND}"]
        if not base:
            raise SystemExit(f"--rerun needs dev{RERUN_ROUND}'s row in {TUNING_DIR}/rounds.jsonl")
        given = profiles is not None or profile_set is not None  # the row records these only when given
        mine = dict(replicates=replicates, subsecond=subsecond, profiles=profiles if given else None,
                    profile_set=list(pset) if given else None)
        theirs = {k: base[0].get(k) for k in mine}
        if mine != theirs:
            raise SystemExit(f"--rerun must repeat dev{RERUN_ROUND}'s settings {theirs}; got {mine}")
        if base[0].get("fingerprint") != fingerprint(root, subsecond, profiles, profile_set):
            raise SystemExit(f"fingerprint differs from dev{RERUN_ROUND}'s; --rerun must use the same generator and parameters")
        ns, seed = RERUN_SPEC
    if ns == SCORED_NAMESPACE:
        raise SystemExit(f"refusing namespace {ns!r}: it is the scored namespace")
    rounds_path = root / TUNING_DIR / "rounds.jsonl"
    rows = _rows(rounds_path)
    if any(r.get("namespace") == ns for r in rows):
        raise SystemExit(f"round {n} ({ns}) already exists in {rounds_path}; every round draws fresh seeds once")
    fp = fingerprint(root, subsecond, profiles, profile_set)
    if confirm:
        base = [r for r in rows if r.get("namespace") == f"dev{n}"]
        if not base:
            raise SystemExit(f"round {n} (dev{n}) has not been run; a confirmation draw repeats an existing round")
        if base[0].get("fingerprint") != fp:
            raise SystemExit(f"fingerprint {fp[:12]} differs from round {n}'s {str(base[0].get('fingerprint'))[:12]}; "
                             f"a confirmation draw must use the same generator and parameters")
        if base[0].get("subsecond") != subsecond:
            raise SystemExit(f"subsecond arm {subsecond!r} differs from round {n}'s {base[0].get('subsecond')!r}")
        theirs = base[0].get("replicates", 2)  # rows before spec 10 have no field; they drew 2 replicates
        if replicates != theirs:
            raise SystemExit(f"replicates {replicates} differs from round {n}'s {theirs}; pass --replicates {theirs}")
    if not _git_clean(root):
        raise SystemExit("uncommitted changes in the git tree: commit the parameters (and the log section) first")
    out_dir = root / TUNING_DIR / ns
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty")
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = workers or os.cpu_count() or 1
    t0 = time.perf_counter()
    gen.generate(g2.main_slots_v2b(replicates=replicates, namespace=ns, profiles=pset), [], seed=seed,
                 out=out_dir / "tasks.jsonl", workers=workers, log_path=out_dir / "generation_log.jsonl", sampler=sampler)
    gen_s = time.perf_counter() - t0
    check_lines: list[str] = []
    # the recorded path is relative to the repo root, never an absolute local path
    rc = gen.check(out_dir / "tasks.jsonl", echo=lambda ln: check_lines.append(ln.replace(f"{root}/", "")))
    # constant_loco (a shortcut-family member of Gamma) needs the cell map of this round's generation log.
    slots = load_slots(out_dir / "generation_log.jsonl", base=g2.V2B_SLOT_BASE, n_slots=len(g2.cells(pset)),
                       replicates=replicates)
    metrics = sd.set_metrics(gen.read_jsonl(out_dir / "tasks.jsonl"), check_rc=rc, workers=workers, slots=slots)
    verdict = sd.r5_verdict(metrics)
    row = {"round": n, "namespace": ns, "seed": seed, "confirm": confirm, "fingerprint": fp,
           "git_head": _git_head(root), "note": note, "subsecond": subsecond, "metrics": metrics,
           "verdict": verdict, "all_pass": all(verdict.values()), "wall_s": round(time.perf_counter() - t0, 1),
           "generate_wall_s": round(gen_s, 1), "workers": workers, "replicates": replicates,
           "error_attempts": _error_attempts(out_dir / "generation_log.jsonl")}
    if rerun:
        row["rerun"] = True
    if profiles is not None or profile_set is not None:
        row.update(profiles=profiles, profile_set=list(pset))
    (out_dir / "diagnostics.json").write_text(json.dumps(
        {"metrics": metrics, "r5": sd.R5, "verdict": verdict, "check": check_lines}, indent=2, sort_keys=True) + "\n")
    rounds_path.parent.mkdir(parents=True, exist_ok=True)
    with open(rounds_path, "a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m capacitybench.tune_v2", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--note", required=True)
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--subsecond", choices=SUBSECOND_ARMS, default=None,
                    help="draw with the sub-second steady layer on (default: the decided mode)")
    ap.add_argument("--profiles", default=None,
                    help="profiles file relative to the repo (default data/v2/profiles.json); development readings")
    ap.add_argument("--profile-set", default=None, help="comma-separated profiles to draw (default generate_v2.PROFILES_V2)")
    ap.add_argument("--replicates", type=int, default=None, help="replicates per cell (default generate_v2.REPLICATES)")
    ap.add_argument("--rerun", action="store_true",
                    help="round 10 only, once: re-run as dev10b (seed 1011) after an error attempt in dev10")
    a = ap.parse_args(argv)
    pset = tuple(a.profile_set.split(",")) if a.profile_set else None
    row = run_round(a.round, a.note, confirm=a.confirm, workers=a.workers, subsecond=a.subsecond,
                    profiles=a.profiles, profile_set=pset, replicates=a.replicates, rerun=a.rerun)
    print("\n".join(sd._table(row["metrics"], row["verdict"])))
    print(f"{row['namespace']}: all_pass={row['all_pass']} wall_s={row['wall_s']}", file=sys.stderr)
    return 0 if row["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
