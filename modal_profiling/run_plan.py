"""CLI: estimate and run the measurement plan.  python -m modal_profiling.run_plan --pilot --budget-usd 1

Nothing here runs unless you omit --dry-run.  Teardown (scripts/modal_teardown.sh) runs at the end.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from modal_profiling import plan as P
from modal_profiling import runner
from modal_profiling import specs as S


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-usd", type=float, required=True, help="per-session hard cap (max 15); the total cap is enforced from the ledger")
    ap.add_argument("--pilot", action="store_true", help="T4 + A100-40GB, primary model, about $2-3")
    ap.add_argument("--session", type=int, default=0, help="full plan only: run packed session N (1-based); 0 lists them")
    ap.add_argument("--gpus", default=",".join(S.DEFAULT_GPUS))
    ap.add_argument("--h100", action="store_true", help="optional: add H100 (about +$8-10)")
    ap.add_argument("--pinned-control", action="store_true", help="optional: one us-east control run (1.75x price)")
    ap.add_argument("--containers", type=int, default=0, help="override containers per GPU (default 5 on A100-40GB/L40S, else 3)")
    ap.add_argument("--cold-samples", type=int, default=10)
    ap.add_argument("--pin-overhead-region", default="", help="optional: pin the O1/O2/O3 and validation classes and CPU drivers to REGION (e.g. us: x1.15); never the sweep or cold-start classes")
    ap.add_argument("--region-exp", action="store_true", help="owner-approved region experiment (use --budget-usd 1): CPU gap probe, then T4 O3 + validation pinned to us-east")
    ap.add_argument("--validate-only", default="", metavar="GPU", help="one tier-1 validation on GPU (e.g. T4): broad region us, CPU driver in the GPU's region; own out dir region_exp")
    ap.add_argument("--gap-driver-region", default="", metavar="REGION", help="CPU gap probe only, driver in REGION (us-east or us-west); writes region_exp/gap_probe_<REGION>.json")
    ap.add_argument("--validate-region", default="us", metavar="REGION", help="with --validate-only: GPU region (default us; us-east pins it, 1.75x)")
    ap.add_argument("--declared-blocking-ms", type=float, default=0.0, help="with --validate-only: use this pre-registered blocking gap instead of the profile's")
    ap.add_argument("--probe", choices=("inputplane", "wait"), default="",
                    help="one Task 6 CPU probe in us-west (input-plane clumping or wait_ms 10/100 blocks); own out dir region_exp")
    ap.add_argument("--embed-ext", action="store_true", help="spec 12: only the bge-m3 sweep (P <= 256) on every GPU, written to "
                    "data/measured/bge_m3_ext/, never data/measured/bge-m3.json; packed into sessions like the full plan")
    ap.add_argument("--resume", action="store_true", help="skip items whose records are complete; the session total (same plan name) carries over from the ledger")
    ap.add_argument("--dry-run", action="store_true", help="print the estimate and commands, run nothing")
    ap.add_argument("--no-teardown", action="store_true")
    ap.add_argument("--b18a", action="store_true", help="the registered B1.8a validation run (blocked until specs.B18A_READY): "
                    "always resumes; run again until it reports the queue empty")
    ap.add_argument("--topup", action="store_true", help="with --b18a: run the stored top-up decision (the owner's go-ahead "
                    "at its printed cost)")
    ap.add_argument("--tierc", action="store_true", help="the tier (c) confirmatory run (blocked until specs.TIERC_READY; "
                    "--dry-run works before): always resumes; run again until it reports the queue empty")
    a = ap.parse_args(argv)
    if not a.embed_ext and os.environ.get(P.EMBED_EXT_ENV):  # a stray export would put the P <= 256 grid into other runs
        ap.error(f"{P.EMBED_EXT_ENV} is set in the environment: it selects the bge-m3 extension grid and only "
                 f"--embed-ext may set it (for its own commands). Unset it and run again")
    if a.embed_ext:  # before the registered modes: --tierc / --b18a return from their own branches
        mode = [f"--{k}" for k in ("tierc", "b18a", "topup") if getattr(a, k)]
        mode += [f"--{k.replace('_', '-')}" for k in B18A_EXCLUSIVE if k != "session" and getattr(a, k) != ap.get_default(k)]
        mode += ["--no-teardown"] * a.no_teardown  # the teardown is part of the guard
        if mode:
            ap.error(f"--embed-ext runs alone: drop {' '.join(mode)}")
        if a.session not in (0, 1):  # one session only: the whole plan is under the $15 session cap
            ap.error(f"--embed-ext is a single session: drop --session {a.session} (it defaults to 1)")
        a.session = 1
        os.environ[P.EMBED_EXT_ENV] = "1"  # the sweep child processes read the larger grid from it
    if a.tierc:
        mode = [f for f, on in (("--b18a", a.b18a), ("--topup", a.topup), ("--resume", a.resume),
                                ("--no-teardown", a.no_teardown)) if on]
        mode += [f"--{k.replace('_', '-')}" for k in B18A_EXCLUSIVE if getattr(a, k) != ap.get_default(k)]
        if mode:
            ap.error(f"--tierc runs alone: drop {' '.join(mode)}")
        return tierc_main(a)
    if a.topup and not a.b18a:
        ap.error("--topup needs --b18a")
    if a.b18a:
        if a.resume:
            ap.error("--b18a always resumes (finished containers are never bought again): drop --resume")
        if a.no_teardown:
            ap.error("--b18a always tears down after each session: drop --no-teardown")
        mode = [f"--{k.replace('_', '-')}" for k in B18A_EXCLUSIVE if getattr(a, k) != ap.get_default(k)]
        if mode:
            ap.error(f"--b18a runs alone: drop {' '.join(mode)}")
        return b18a_main(a)
    gpus = tuple(a.gpus.split(",")) + (("H100",) if a.h100 else ())
    if a.declared_blocking_ms:
        os.environ["CB_DECLARED_BLOCKING_MS"] = str(a.declared_blocking_ms)
    if a.gap_driver_region:  # children inherit the env; the decorator region is read when profile_modal is imported
        os.environ["CB_GAP_DRIVER_REGION"] = S.GAP_DRIVER_REGION = a.gap_driver_region
    probe = {"inputplane": "probe_inputplane", "wait": "waitprobe"}.get(a.probe)
    plan = P.embed_ext_plan() if a.embed_ext else P.probe_plan(probe) if probe else P.Plan(f"gap-{a.gap_driver_region}", [P.Item("gap", "CPU", "none")]) if a.gap_driver_region else P.validate_only_plan(a.validate_only, a.validate_region) if a.validate_only else P.region_exp_plan() if a.region_exp else P.pilot_plan(a.pin_overhead_region) if a.pilot else P.build_plan(
        gpus=gpus, containers=a.containers or None, cold_samples=a.cold_samples, pinned_control=a.pinned_control,
        pin_overhead=a.pin_overhead_region)
    print(f"plan {plan.name}: ${plan.cost_usd():.2f}  by kind {({k: round(v, 2) for k, v in plan.breakdown().items()})}")
    if not (a.pilot or a.region_exp or a.validate_only or a.gap_driver_region or probe):
        sessions = plan.split(S.SESSION_CAP_USD)
        for i, s in enumerate(sessions, 1):
            print(f"  session {i}: ${s.cost_usd():.2f}  {sorted({x.gpu for x in s.items})}")
        if a.session == 0 and not a.dry_run:
            print("choose a session with --session N (each is at most the $15 session cap)")
            return 2
        plan = sessions[max(a.session, 1) - 1]
    prior = 0.0
    out_dir, profiles_path = runner.MEASURED_DIR, runner.PROFILES_PATH
    own_dir = a.region_exp or bool(a.validate_only) or bool(a.gap_driver_region) or bool(probe)
    if a.embed_ext:  # its own measured dir, the shared ledger; nothing is seeded from the baseline files
        out_dir = runner.MEASURED_DIR / P.EMBED_EXT_DIR
        profiles_path = out_dir / "profiles_measured.json"
    elif own_dir:  # own files: the tracked baseline measurements and profiles stay untouched; the ledger stays shared
        out_dir = runner.MEASURED_DIR / S.REGION_EXP_DIR
        profiles_path = out_dir / "profiles_measured.json"
    if a.embed_ext and not a.resume and not a.dry_run:  # a second run would buy a whole new set on a fresh budget
        have = [f for f in ("bge-m3.json", "session.json") if (out_dir / f).exists()]
        if have:
            ap.error(f"--embed-ext: {out_dir} already holds {' and '.join(have)}; run `--embed-ext --resume` (it asks only "
                     "for the missing containers) or move the directory away on purpose")
    full_plan = plan
    if a.resume:
        runner.seed_out_dir(out_dir) if own_dir and not a.embed_ext else None
        plan, prior = runner.resume_plan(plan, out_dir, runner.LEDGER_PATH)
        print(f"resume: {len(plan.items)} items left (${plan.cost_usd():.2f}); session '{plan.name}' already spent ${prior:.4f}; "
              f"${max(0.0, a.budget_usd - prior):.2f} of ${a.budget_usd:.2f} left")
        reserve = sum(S.SWEEP_OVERRUN_RESERVE_S * P.price_per_s(i.gpu, i.region_mult) for i in plan.items if i.kind == "sweep")
        print(f"minimum --budget-usd to run all of it: ${prior + plan.cost_usd():.2f} (estimate) "
              f"or ${prior + plan.cost_usd() + reserve:.2f} with the sweep-overrun reserve")
    if a.embed_ext and a.resume:
        # resume_plan skips a GPU only when it holds the planned count; a partly finished GPU would re-buy all of its
        # containers (the sweep appends `--containers` new ones). Ask for the missing ones only, and take the session's
        # earlier spend off the budget here, because run_plan (resume=False) starts a fresh session total.
        plan = P.Plan(plan.name, _embed_ext_missing(full_plan.items, out_dir))
        a.budget_usd, prior = a.budget_usd - prior, 0.0
        print(f"embed-ext resume: {[(i.gpu, i.count) for i in plan.items]} containers to run (${plan.cost_usd():.2f}); "
              f"budget left ${a.budget_usd:.2f}")
        if not plan.items:
            return 0
    P.BudgetGuard(a.budget_usd, runner.ledger_total() - prior, session_spent_usd=prior).check_estimate(plan)
    if a.dry_run:
        if a.embed_ext:
            print(f"# the {P.EMBED_EXT_ENV}=1 prefix belongs to these commands only: never export it (it selects the P <= 256 grid)")
        for c in runner.combo_commands(plan, a.budget_usd, profiles_path, out_dir, runner.LEDGER_PATH if own_dir or a.embed_ext else None):
            env = {**c["env"], **({P.EMBED_EXT_ENV: "1"} if a.embed_ext else {})}
            print(" ".join(f"{k}={v}" for k, v in env.items()), " ".join(c["argv"]))
        return 0
    kw = dict(out_dir=out_dir, ledger=runner.LEDGER_PATH, profiles_path=profiles_path, seed_from=runner.MEASURED_DIR) if own_dir else \
        dict(out_dir=out_dir, ledger=runner.LEDGER_PATH, profiles_path=profiles_path) if a.embed_ext else {}
    stamp = None
    if a.embed_ext:
        stamp = _stamp_embed_ext(out_dir, a.resume)
        booked_before = runner.ledger_session_total(plan.name, runner.LEDGER_PATH)
    try:
        spent = runner.run_plan(plan, a.budget_usd, teardown=not a.no_teardown, resume=a.resume and not a.embed_ext, **kw)
    except BaseException:
        if stamp is not None and runner.ledger_session_total(plan.name, runner.LEDGER_PATH) == booked_before:
            _unstamp_embed_ext(out_dir, stamp)  # a refusal before any money was booked is not a run
        raise
    if stamp is not None and runner.ledger_session_total(plan.name, runner.LEDGER_PATH) == booked_before:
        _unstamp_embed_ext(out_dir, stamp)
    print(f"reported spend ${spent:.2f}")
    return 0


def _stamp_embed_ext(out_dir, resume: bool) -> dict:
    """Before the first modal command: append this session's UTC start to <out_dir>/session.json, a list of
    {"started_utc": "<ISO-8601 Z>", "mode": "embed-ext", "resume": bool}. Spec 10 compares it with S10's push time
    (profile_modal's sweep entrypoint stamps no session id, and runner.ledger_add writes only session, usd and date)."""
    path = Path(out_dir) / "session.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(path.read_text()) if path.exists() else []
    row = {"started_utc": _utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), "mode": "embed-ext", "resume": bool(resume)}
    _write_stamps(path, rows + [row])
    return row


def _write_stamps(path: Path, rows: list) -> None:
    if not rows:  # nothing left: no file, so a plain run is allowed again
        path.unlink(missing_ok=True)
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=1) + "\n")
    os.replace(tmp, path)


def _unstamp_embed_ext(out_dir, row: dict) -> None:
    """Remove the element this invocation added (the last equal one) when runner.run_plan booked nothing: a refusal
    (preflight, estimate, budget) before any container ran is not a sweep start. Earlier elements stay."""
    path = Path(out_dir) / "session.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    for i in range(len(rows) - 1, -1, -1):
        if rows[i] == row:
            del rows[i]
            break
    _write_stamps(path, rows)


def _embed_ext_missing(items, out_dir) -> list:
    """The embed-ext sweeps still to run: planned containers minus those stored without `aborted` (an aborted container is
    replaced), per GPU. The sweep numbers its containers from 0 each time, so the first resumed container runs the full
    grid again (a superset of what any container needs); the builder uses only the P every container measured."""
    import dataclasses

    path = runner.measurement_path(P.EMBED_EXT_MODEL, out_dir)
    gpus = json.loads(path.read_text()).get("gpus", {}) if path.exists() else {}
    out = []
    for it in items:
        have = sum(not c.get("aborted") for c in gpus.get(it.gpu, {}).get("containers", []))
        if it.count - have > 0:
            out.append(dataclasses.replace(it, count=it.count - have))
    return out


# every mode or plan flag that --b18a refuses (--resume and --no-teardown are refused above; --dry-run applies)
B18A_EXCLUSIVE = ("pilot", "session", "gpus", "h100", "pinned_control", "containers", "cold_samples",
                  "pin_overhead_region", "region_exp", "validate_only", "gap_driver_region", "validate_region",
                  "declared_blocking_ms", "probe")


def _registered_left(plan: P.Plan, out_dir) -> list[P.Item]:
    """The registered plan's items still to run, plus the replacements the recorded containers call for, in run order.
    Records pending analysis are analysed first with the plan family's analyse step, as a live session does at its
    start, on a temporary copy of the family's measured file (analyse_b18a writes), so that file is never changed."""
    import shutil
    import tempfile

    tc = P.registered_family(plan) == S.TIERC_PROTOCOL
    src = runner.measurement_path(S.PRIMARY_MODEL, out_dir)
    with tempfile.TemporaryDirectory() as d:
        if src.exists():
            tmp = runner.measurement_path(S.PRIMARY_MODEL, d)
            shutil.copy2(src, tmp)
            for proto in ((S.TIERC_PROTOCOL, S.TIERC_B4_PROTOCOL) if tc else (S.B18A_PROTOCOL,)):
                runner.analyse_b18a(tmp, require_exact=True, protocol=proto)
        left = [it for it in plan.items if not runner.item_done(it, d)]
        return (runner.tierc_queue if tc else runner.b18a_queue)(left, plan.planned_k, d, set())


def _b18a_left(plan: P.Plan) -> list[P.Item]:
    return _registered_left(plan, runner.MEASURED_DIR)


def b18a_main(a) -> int:
    """run_plan --b18a [--topup]: the B1.8a plan (or the stored top-up) in run order, always resumed, in the measured
    dir. No Plan.split: a session ends when the next item does not fit; run it again for the next session."""
    from modal_profiling import validate as V

    P.BudgetGuard(a.budget_usd)  # refuses a --budget-usd over the session cap
    path = runner.measurement_path(S.PRIMARY_MODEL, runner.MEASURED_DIR)
    doc = json.loads(path.read_text()) if path.exists() else {}
    stop = doc.get(V.STOP_KEY)
    if stop:  # the stop is final: nothing to estimate, nothing may run
        print(f"B1.8a is stopped: reason {stop.get('reason')}, last_index {stop.get('last_index')} "
              f"(recorded in {path.name}); no B1.8a item can run")
        return 1
    if a.topup:
        top = doc.get(V.TOPUP_KEY)
        if not top:
            raise SystemExit("--topup refused: no stored top-up decision; run --b18a until its queue is empty first")
        if not top.get("runs"):
            raise SystemExit(f"--topup refused: the stored top-up decision does not run ({top.get('reason') or top.get('gpus')})")
        print(f"stored top-up decision: ${top['cost_usd']:.2f} (extra_k {top.get('extra_k')}); running it is the "
              "owner's go-ahead at that cost")
        plan = P.b18a_topup_plan(top)
    else:
        plan = P.b18a_plan()
    spent = runner.b18a_spent_usd(runner.LEDGER_PATH, measured=path)
    left = _b18a_left(plan)
    print(f"B1.8a plan {plan.name}: {len(left)} items left, estimate ${sum(i.cost_usd() for i in left):.2f}; "
          f"B1.8a spend so far ${spent:.2f}; headroom ${S.B18A_BUDGET_USD - spent:.2f} under the "
          f"${S.B18A_BUDGET_USD:.0f} cap; session budget ${a.budget_usd:.2f}")
    if a.dry_run:
        return 0
    spent_now = runner.run_plan(plan, a.budget_usd, teardown=True, out_dir=runner.MEASURED_DIR,
                                ledger=runner.LEDGER_PATH)
    left = _b18a_left(plan)
    print(f"reported spend ${spent_now:.2f}; " + (f"{len(left)} B1.8a items left: run again" if left else
                                                  "B1.8a queue empty"))
    return 0


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _stored_stop(path):
    from modal_profiling import validate as V

    return (json.loads(path.read_text()).get(V.STOP_KEY) if path.exists() else None) or None


def tierc_main(a) -> int:
    """run_plan --tierc: the tier (c) plan in run order, always resumed, in its own measured dir (runner.TIERC_DIR) and
    the shared ledger. No Plan.split: a session ends when the next item's minimum budget does not fit; run it again for
    the next session. The dry run works while specs.TIERC_READY is False, so the cost can be registered first."""
    P.BudgetGuard(a.budget_usd)  # refuses a --budget-usd over the session cap
    path = runner.measurement_path(S.PRIMARY_MODEL, runner.TIERC_DIR)
    stop = _stored_stop(path)
    if stop:  # the stop is final: nothing to estimate, nothing may run
        print(f"tier (c) is stopped: reason {stop.get('reason')}, last_index {stop.get('last_index')} "
              f"(recorded in {path.name}); no tier (c) item can run")
        return 1
    plan = P.tierc_plan()
    left = _registered_left(plan, runner.TIERC_DIR)
    pair = sum(i.cost_usd() for i in plan.items if i.protocol == S.TIERC_PROTOCOL)
    spent = runner.tierc_spent_usd(runner.LEDGER_PATH, measured=path)
    print(f"tier (c) plan {plan.name}: planned cost ${plan.cost_usd():.2f} (pair ${pair:.2f}, B = 4 "
          f"${plan.cost_usd() - pair:.2f}); {len(left)} items left, estimate ${sum(i.cost_usd() for i in left):.2f}; "
          f"tier (c) spend so far ${spent:.2f}; headroom ${S.TIERC_BUDGET_USD - spent:.2f} under the "
          f"${S.TIERC_BUDGET_USD:.0f} cap; project total ${runner.ledger_total(runner.LEDGER_PATH):.2f} of "
          f"${S.TOTAL_CAP_USD:.0f}; TIERC_READY {S.TIERC_READY}; session budget ${a.budget_usd:.2f}")
    now = _utcnow()
    lo, hi = S.TIERC_WINDOW_UTC
    if not lo <= now.hour + now.minute / 60 + now.second / 3600 < hi:  # ruling R17: a warning, never a refusal
        print(f"warning: UTC {now:%H:%M} is outside the tier (c) window {int(lo):02d}:{round(lo % 1 * 60):02d}-"
              f"{int(hi):02d}:{round(hi % 1 * 60):02d} UTC (a warning, not a rule)")
    if a.dry_run:
        return 0
    if not S.TIERC_READY:
        print("tier (c) is blocked: specs.TIERC_READY has not been set by the owner; nothing was run or booked")
        return 1
    try:  # before the session lock and the session: a refusal books nothing and tears nothing down (ruling R17)
        runner.preflight_apps()
    except RuntimeError as e:
        print(e)
        return 1
    if sys.platform == "darwin":  # ruling R17: no sleep while this process lives
        subprocess.Popen(["caffeinate", "-dimsu", "-w", str(os.getpid())])
    os.environ["CB_SESSION_ID"] = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())  # every child stamps its records
    spent_now = runner.run_plan(plan, a.budget_usd, teardown=True, out_dir=runner.TIERC_DIR, ledger=runner.LEDGER_PATH,
                                profiles_path=runner.TIERC_PROFILES)
    print(f"reported spend ${spent_now:.2f}")
    stop = _stored_stop(path)
    if stop:
        print(f"tier (c) is stopped: reason {stop.get('reason')}")
        return 1
    left = _registered_left(plan, runner.TIERC_DIR)
    print(f"{len(left)} tier (c) items left: run again" if left else "tier (c) queue empty")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
