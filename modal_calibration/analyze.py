"""Compare the real Modal replay (data/calibration/run.json) with the simulator (thesis A6).

    python -m modal_calibration.analyze            # project venv; writes results/calibration_numbers.json
"""
from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

from capacitybench.schema import Config, TaskSpec
from capacitybench.sim import _simulate_run, meets
from modal_calibration.calib_task import (
    CALIB_DIR, REPO, measured_result, parse_run, passes, rel_err, same_order, with_cold_start,
)


def _fails(task, r) -> list[str]:
    return sorted(k for k, v in meets(task, r).items() if not v)


def post_burst(p: dict, window_s: float, burst_end_s: float, horizon_s: float) -> dict:
    """Per container: batches after the last burst, last batch time, stop time."""
    rows = []
    cids = {}
    for cid, a, b in p["batch_cids"]:
        cids.setdefault(cid, []).append((a, b))
    starts = dict(zip(p["container_ids"], p["intervals"]))
    for cid, (s, stop) in sorted(starts.items(), key=lambda kv: kv[1][0]):
        bs = cids.get(cid, [])
        after = [x for x in bs if x[0] >= burst_end_s and x[0] < horizon_s]
        last = max((x[1] for x in bs), default=None)
        rows.append({
            "start_s": round(s, 1), "stop_s": None if stop is None else round(stop, 1),
            "n_batches": len(bs), "n_batches_after_last_burst": len(after),
            "last_batch_end_s": None if last is None else round(last, 1),
            "idle_before_stop_s": None if (stop is None or last is None) else round(stop - last, 1),
        })
    return {"window_s": window_s, "burst_end_s": burst_end_s, "containers": rows}


def analyze(calib_dir: Path = CALIB_DIR) -> dict:
    task = TaskSpec.model_validate_json((calib_dir / "calib_task.json").read_text())
    plan = json.loads((calib_dir / "plan.json").read_text())
    run = json.loads((calib_dir / "run.json").read_text())
    seed = int(plan["seed"])
    arr = np.array(plan["arrivals_ms"], dtype=np.float64)
    assert hashlib.sha256(arr.tobytes()).hexdigest() == task.trace_sha256[seed], "trace hash mismatch"

    rtt = float(run["rtt_median_ms"])
    # A "cold" no-op call that took under 3x the warm round trip found a warm container (Modal did
    # not scale it down within the gap); only clearly cold calls enter the cold-start estimate.
    cold_calls = [x for x in run["cold_ms"] if x > 3 * rtt]
    cold_ms = int(round(statistics.median(cold_calls) - rtt))
    task_m = with_cold_start(task, cold_ms)
    horizon = task.traffic.horizon_s
    burst_end = max(s + d for s, d in task.traffic.bursts)

    out = {"seed": seed, "rtt_median_ms": rtt, "rtt_ms": run["rtt_ms"], "cold_calls_ms": run["cold_ms"],
           "cold_start_measured_ms": cold_ms, "cold_start_guess_ms": task.gpus[next(iter(task.gpus))].cold_start_ms,
           "targets": task.targets.model_dump(), "configs": {}}
    for key, cd in plan["configs"].items():
        cfg = Config(**cd)
        p = parse_run(run, key, horizon)
        real = measured_result(task, p["latencies_ms"], p["measured"], p["intervals"], p["batches"], p["end_s"])
        sim_g = _simulate_run(task, cfg, arr).result
        run_m = _simulate_run(task_m, cfg, arr)
        sim_m = run_m.result
        lag = [r["t_send"] - r["t_target"] for r in run["records"] if r["key"] == key]
        out["configs"][key] = {
            "config": cd,
            "real": real.model_dump(), "real_pass": passes(task, real), "real_fails": _fails(task, real),
            "sim_guess": sim_g.model_dump(), "sim_guess_pass": passes(task, sim_g),
            "sim": sim_m.model_dump(), "sim_pass": passes(task_m, sim_m), "sim_fails": _fails(task_m, sim_m),
            "p95_rel_err": rel_err(sim_m.p95_ms, real.p95_ms),
            "cost_rel_err": rel_err(sim_m.cost_usd, real.cost_usd),
            "idle_rel_err": rel_err(sim_m.idle_usd, real.idle_usd),
            "n_failed_calls": sum(1 for r in run["records"] if r["key"] == key and not r.get("ok")),
            "send_lag_ms_max": 1000.0 * max(lag) if lag else None,
            "real_containers": len(p["intervals"]),
            "sim_containers": len(run_m.containers),
            "sim_container_intervals_s": [(round(a / 1000, 1), None if c is None else round(c / 1000, 1))
                                          for a, _, c in run_m.containers],
            "post_burst": post_burst(p, cfg.scaledown_window_s, burst_end, horizon),
        }
    cs = out["configs"]
    out["verdicts_match"] = {k: v["real_pass"] == v["sim_pass"] for k, v in cs.items()}
    out["cost_order_real"] = sorted(cs, key=lambda k: (cs[k]["real"]["cost_usd"], k))
    out["cost_order_sim"] = sorted(cs, key=lambda k: (cs[k]["sim"]["cost_usd"], k))
    out["cost_order_match"] = same_order({k: v["real"]["cost_usd"] for k, v in cs.items()},
                                         {k: v["sim"]["cost_usd"] for k, v in cs.items()})
    out["criterion_held"] = all(out["verdicts_match"].values()) and out["cost_order_match"]
    return out


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:+.1f}%"


def render_tables(res: dict) -> str:
    """The numeric tables of results/calibration.md (the prose is written by hand around them)."""
    tg = res["targets"]
    lines = [
        f"Targets: p95 <= {tg['p95_ms']} ms, served fraction >= {tg['served_frac']}, "
        f"idle spend <= ${tg['idle_budget_usd']} (= {tg['idle_budget_usd'] / 1e-4:.0f} idle container-s at the nominal price).",
        "",
        "| Config | Real verdict | Sim verdict (measured cold start) | Match | Real p95 (ms) | Sim p95 (ms) | p95 rel. error | "
        "Real cost (container-s) | Sim cost (container-s) | Cost rel. error | Real idle (s) | Sim idle (s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k, v in res["configs"].items():
        r, s = v["real"], v["sim"]
        rv = "pass" if v["real_pass"] else "fail (" + ", ".join(v["real_fails"]) + ")"
        sv = "pass" if v["sim_pass"] else "fail (" + ", ".join(v["sim_fails"]) + ")"
        lines.append(
            f"| {k} | {rv} | {sv} | {'yes' if res['verdicts_match'][k] else 'NO'} | {r['p95_ms']:.0f} | {s['p95_ms']:.0f} | "
            f"{_pct(v['p95_rel_err'])} | {r['billed_s']:.1f} | {s['billed_s']:.1f} | {_pct(v['cost_rel_err'])} | "
            f"{r['idle_usd'] / 1e-4:.1f} | {s['idle_usd'] / 1e-4:.1f} |")
    lines += ["", "Rel. error = (sim - real) / real. Cost and idle are container-seconds from t = 0 to the run end "
              "times the same nominal price, so the comparison does not depend on the price.", "",
              "| Config | Sim verdict with the pre-measurement cold-start guess | Sim p95 (ms) | Sim cost (container-s) | "
              "Real containers started | Sim containers started | Failed calls | Max send lag (ms) |",
              "|---|---|---|---|---|---|---|---|"]
    for k, v in res["configs"].items():
        g = v["sim_guess"]
        lag = v["send_lag_ms_max"]
        lines.append(f"| {k} | {'pass' if v['sim_guess_pass'] else 'fail'} | {g['p95_ms']:.0f} | {g['billed_s']:.1f} | "
                     f"{v['real_containers']} | {v['sim_containers']} | {v['n_failed_calls']} | "
                     f"{'n/a' if lag is None else f'{lag:.1f}'} |")
    lines += ["", f"Cost order, real: {' < '.join(res['cost_order_real'])}; simulated: {' < '.join(res['cost_order_sim'])}; "
              f"match: {'yes' if res['cost_order_match'] else 'NO'}."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    res = analyze()
    (REPO / "results").mkdir(exist_ok=True)
    (REPO / "results" / "calibration_tables.md").write_text(render_tables(res))
    path = REPO / "results" / "calibration_numbers.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1, default=str) + "\n")
    for k, v in res["configs"].items():
        print(k, "real", v["real_pass"], v["real_fails"], round(v["real"]["p95_ms"]), round(v["real"]["billed_s"]),
              round(v["real"]["idle_usd"] / 1e-4), "| sim", v["sim_pass"], v["sim_fails"], round(v["sim"]["p95_ms"]),
              round(v["sim"]["billed_s"]), round(v["sim"]["idle_usd"] / 1e-4), "| rel p95", v["p95_rel_err"],
              "cost", v["cost_rel_err"])
    print("rtt", res["rtt_median_ms"], "cold", res["cold_start_measured_ms"], "criterion", res["criterion_held"],
          res["cost_order_real"], res["cost_order_sim"])
