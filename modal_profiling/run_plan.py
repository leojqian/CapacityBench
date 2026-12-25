"""CLI: estimate and run the measurement plan.  python -m modal_profiling.run_plan --pilot --budget-usd 1

Nothing here runs unless you omit --dry-run.  Teardown (scripts/modal_teardown.sh) runs at the end.
"""
from __future__ import annotations

import argparse
import os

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
    ap.add_argument("--resume", action="store_true", help="skip items whose records are complete; the session total (same plan name) carries over from the ledger")
    ap.add_argument("--dry-run", action="store_true", help="print the estimate and commands, run nothing")
    ap.add_argument("--no-teardown", action="store_true")
    a = ap.parse_args(argv)
    gpus = tuple(a.gpus.split(",")) + (("H100",) if a.h100 else ())
    if a.declared_blocking_ms:
        os.environ["CB_DECLARED_BLOCKING_MS"] = str(a.declared_blocking_ms)
    if a.gap_driver_region:  # children inherit the env; the decorator region is read when profile_modal is imported
        os.environ["CB_GAP_DRIVER_REGION"] = S.GAP_DRIVER_REGION = a.gap_driver_region
    probe = {"inputplane": "probe_inputplane", "wait": "waitprobe"}.get(a.probe)
    plan = P.probe_plan(probe) if probe else P.Plan(f"gap-{a.gap_driver_region}", [P.Item("gap", "CPU", "none")]) if a.gap_driver_region else P.validate_only_plan(a.validate_only, a.validate_region) if a.validate_only else P.region_exp_plan() if a.region_exp else P.pilot_plan(a.pin_overhead_region) if a.pilot else P.build_plan(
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
    if own_dir:  # own files: the tracked baseline measurements and profiles stay untouched; the ledger stays shared
        out_dir = runner.MEASURED_DIR / S.REGION_EXP_DIR
        profiles_path = out_dir / "profiles_measured.json"
    if a.resume:
        runner.seed_out_dir(out_dir) if own_dir else None
        plan, prior = runner.resume_plan(plan, out_dir, runner.LEDGER_PATH)
        print(f"resume: {len(plan.items)} items left (${plan.cost_usd():.2f}); session '{plan.name}' already spent ${prior:.4f}; "
              f"${max(0.0, a.budget_usd - prior):.2f} of ${a.budget_usd:.2f} left")
        reserve = sum(S.SWEEP_OVERRUN_RESERVE_S * P.price_per_s(i.gpu, i.region_mult) for i in plan.items if i.kind == "sweep")
        print(f"minimum --budget-usd to run all of it: ${prior + plan.cost_usd():.2f} (estimate) "
              f"or ${prior + plan.cost_usd() + reserve:.2f} with the sweep-overrun reserve")
    P.BudgetGuard(a.budget_usd, runner.ledger_total() - prior, session_spent_usd=prior).check_estimate(plan)
    if a.dry_run:
        for c in runner.combo_commands(plan, a.budget_usd, profiles_path, out_dir, runner.LEDGER_PATH if own_dir else None):
            print(" ".join(f"{k}={v}" for k, v in c["env"].items()), " ".join(c["argv"]))
        return 0
    kw = dict(out_dir=out_dir, ledger=runner.LEDGER_PATH, profiles_path=profiles_path, seed_from=runner.MEASURED_DIR) if own_dir else {}
    spent = runner.run_plan(plan, a.budget_usd, teardown=not a.no_teardown, resume=a.resume, **kw)
    print(f"reported spend ${spent:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
