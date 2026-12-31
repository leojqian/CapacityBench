"""Planner F2 fidelity check (docs/tasks/08-planner-fixes.md): does the cold-start fix move planner v2's p95
predictions toward the simulator's?

Runs the same measurements on two temporary git worktrees that differ only by the frozen one-line diff to
capacitybench/analytic.py: "before" (6c39f4b) and "after" (the fix commit on top of it). Each side runs this
script by path with PYTHONPATH set to its own checkout and writes its results to a JSON file, which the driver
reads back. The driver then applies the adoption rule fixed in the spec and writes
results/v2/planner_fixes/f2_check.{json,md}.

- Fidelity check (decisive): the first 20 configs of the feasible head of the base analytic.ranked_v2(task, 1.1)
  for the 45 dev8 rerank tasks and spec 07's 41 devg2 gap tasks, simulated with grade.evaluate on 5 fresh
  analysis-only seeds per task, derive_seed(task_id, "f2check", i).
- Diagnostics (never decisive): queueing_v2 and plan_probe (delta* = 0.0) on the 24 v1 tasks over the whole
  calibrate_v1.MARGINS sweep, graded on the v1 held-out seeds as calibrate_v1 grades them; queueing_v2 on the 86
  tasks above, scored pass x min(1, oracle cost / choice cost) with the oracle re-simulated on the f2check traces.

Analysis only: never simulates the held-out seeds of v2 tasks, namespace devg3 or rng seed 3003.
Usage: python analysis/planner_f2_check.py --after <fix commit> --workers 10 [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results/v2/planner_fixes"
SPEC = "docs/tasks/08-planner-fixes.md"
BASE_COMMIT = "6c39f4b"
ANALYTIC_BEFORE = "c3e69cc21370a02980d154170fa7e70ccb63c03a8aa100e3b72a73a0a457e3b4"
ANALYTIC_AFTER = "0038c79482fb5443f59bbf130a9bb5ad2d962b9108e104f4a2199e1049c17811"
HASHED = ("analytic.py", "sim.py", "grade.py", "search.py")
# besides analytic.py, the before and after commits may differ only in these files (docs and tests, never run here)
ALLOWED_DIFF = {"capacitybench/analytic.py", "docs/tasks/08-planner-fixes.md", "tests/test_analytic.py"}
DEV8 = "results/v2/tuning/dev8/tasks.jsonl"
GAP = "results/v2/planner_gap_check/tasks_gap.jsonl"
V1 = "data/tasks.jsonl"
N_DEV8 = {"rerank-std": 23, "rerank-deep": 22}
N_GAP = 41
MARGIN = 1.1          # the sample's ranking margin, fixed in the spec (= the registered PLANNER_MARGIN)
N_SAMPLE = 20         # configs per task, from the base feasible head
ROLE, N_SEEDS = "f2check", 5
FAIL_MIN = 4          # criterion 1: a changed config fails the p95 target on at least 4 of 5 traces
MIN_CHANGED = 20      # fewer changed configs: reject
FAIL_SHARE_MIN = 0.5


# ---------------------------------------------------------------- the adoption rule (pure)

def abs_log(sim_median_p95: float, pred_p95: float) -> float:
    """|log(simulated median p95 / predicted p95)|; an infinite simulated p95 (drops) gives +inf.
    The prediction is finite and positive by construction (spec: base and fix are both finite)."""
    if not (math.isfinite(pred_p95) and pred_p95 > 0):
        raise ValueError(f"predicted p95 must be finite and positive, got {pred_p95}")
    if math.isinf(sim_median_p95):
        return math.inf
    return abs(math.log(sim_median_p95 / pred_p95))


def fails_p95(sim_p95: list[float], target: float) -> bool:
    """The config fails the p95 target (sim.meets: p95 <= target passes) on at least FAIL_MIN of the traces."""
    return sum(not (p <= target) for p in sim_p95) >= FAIL_MIN


def changed_set(records: list[dict]) -> list[dict]:
    """The sampled configs whose predicted p95 differs between base and fix."""
    return [r for r in records if r["pred_base"] != r["pred_fix"]]


def decide(records: list[dict]) -> dict:
    """The spec's rule over the sample records (each: sim_p95 [5 traces], target, pred_base, pred_fix).
    Adopt iff at least MIN_CHANGED configs changed, at least half of them fail p95 on >= 4 of 5 traces, and the
    median |log(sim median p95 / pred)| over the changed set is strictly lower with the fix (a tie is not lower)."""
    ch = changed_set(records)
    n = len(ch)
    out = {"n_sampled": len(records), "n_changed": n, "fail_share": None, "n_fail": None,
           "median_abs_log_base": None, "median_abs_log_fix": None,
           "criterion_1": None, "criterion_2": None}
    if n:
        sims = [float(np.median(r["sim_p95"])) for r in ch]
        lb = [abs_log(s, r["pred_base"]) for s, r in zip(sims, ch)]
        lf = [abs_log(s, r["pred_fix"]) for s, r in zip(sims, ch)]
        nf = sum(fails_p95(r["sim_p95"], r["target"]) for r in ch)
        out.update(n_fail=nf, fail_share=nf / n, median_abs_log_base=float(np.median(lb)),
                   median_abs_log_fix=float(np.median(lf)))
        out["criterion_1"] = out["fail_share"] >= FAIL_SHARE_MIN
        out["criterion_2"] = out["median_abs_log_fix"] < out["median_abs_log_base"]
    ok = n >= MIN_CHANGED and bool(out["criterion_1"]) and bool(out["criterion_2"])
    out["decision"] = "adopt" if ok else "reject"
    out["reason"] = ("both criteria hold" if ok else
                     f"changed set {n} < {MIN_CHANGED}" if n < MIN_CHANGED else
                     "criterion 1 fails" if not out["criterion_1"] else "criterion 2 fails")
    return out


def feasible_head(task, ranked: list, k: int = N_SAMPLE, margin: float = MARGIN) -> list:
    """The first k (config, prediction) pairs of ranked_v2's feasible head (ranked_v2 puts the predicted-feasible
    configs first, cheapest first, then grid rank)."""
    tg = task.targets
    head = []
    for c, p in ranked:
        if not (margin * p.p95_ms <= tg.p95_ms and p.idle_usd <= tg.idle_budget_usd):
            break
        head.append((c, p))
    return head[:k]


def score(choice: dict, oracle: dict) -> float:
    """pass x min(1, oracle cost / choice cost), as spec 07's gap check scores."""
    if not choice["passed"]:
        return 0.0
    return 1.0 if choice["cost"] <= 0 else min(1.0, oracle["cost"] / choice["cost"])


# ---------------------------------------------------------------- one side (runs inside a checkout)

def _seeds(task_id: str) -> list[int]:
    from capacitybench.schema import derive_seed
    return [derive_seed(task_id, ROLE, i) for i in range(N_SEEDS)]


def _sim(task, c, seeds) -> dict:
    """Full simulations (grade.evaluate, no fail-fast, trace_seed = seed)."""
    from capacitybench import grade
    from capacitybench.sim import meets
    rs = grade.evaluate(task, c, seeds)
    ms = [meets(task, r) for r in rs]
    passes = sum(all(m.values()) for m in ms)
    return {"passes": passes, "passed": passes >= grade.PASS_MIN, "cost": float(np.mean([r.cost_usd for r in rs])),
            "p95": [float(r.p95_ms) for r in rs],
            "unmet": {k: sum(not m[k] for m in ms) for k in ("p95", "served", "idle")}}


def _fidelity_job(task, sample: list[dict] | None) -> dict:
    """One fidelity task on this side: the base sample (drawn here when `sample` is None, the before side) with
    this side's predicted p95, the simulated sample (before side only), and queueing_v2's choice with the oracle,
    both simulated on the f2check traces."""
    from capacitybench import analytic
    from capacitybench.schema import Config
    seeds = _seeds(task.task_id)
    ranked = analytic.ranked_v2(task, MARGIN)
    if sample is None:
        cfgs = [c for c, _ in feasible_head(task, ranked)]
    else:
        cfgs = [Config(**d) for d in sample]
    pred = {c: p for c, p in ranked}
    rows = []
    for c in cfgs:
        p = pred[c]
        if not math.isfinite(p.p95_ms):
            raise SystemExit(f"{task.task_id}: non-finite predicted p95 for a sampled config {c}")
        row = {"config": c.model_dump(), "pred_p95": p.p95_ms}
        if sample is None:
            row["sim_p95"] = _sim(task, c, seeds)["p95"]
        rows.append(row)
    c0, p0 = ranked[0]
    tg = task.targets
    oracle = _sim(task, task.oracle.config, seeds)
    choice = _sim(task, c0, seeds)
    return {"task_id": task.task_id, "scenario": task.scenario, "profile": task.profile,
            "traffic_kind": task.traffic.kind, "base_rps": task.traffic.base_rps, "target_p95": tg.p95_ms,
            "sample": rows,
            "choice": {"config": c0.model_dump(), "pred_p95": p0.p95_ms, "pred_cost": p0.cost_usd,
                       "feasible": MARGIN * p0.p95_ms <= tg.p95_ms and p0.idle_usd <= tg.idle_budget_usd,
                       **choice, "score": score(choice, oracle)},
            "oracle": {"config": task.oracle.config.model_dump(), **oracle}}


def _v1_job(task, margin: float) -> dict:
    """queueing_v2 and plan_probe (delta*) at one margin on one v1 task, graded as calibrate_v1 grades them."""
    from analysis.calibrate_v1 import BUDGET
    from capacitybench import analytic, search
    out = {"task_id": task.task_id, "margin": margin}
    q = analytic.queueing_planner_v2(task, margin)
    hist = search.plan_probe_search(task, search.dev_probe(task), BUDGET, margin)
    pp = search.choose(task, hist, search.DELTA_STAR)
    for arm, c in (("queueing_v2", q), ("plan_probe", pp)):
        g = search.grade_config(task, c)
        out[arm] = {"config": c.model_dump(), "valid": g.valid, "passed": g.passed, "score": g.score}
    return out


def _run(job):
    kind, task, arg = job
    return _fidelity_job(task, arg) if kind == "fid" else _v1_job(task, arg)


def fidelity_tasks(root: Path) -> list:
    from capacitybench.generate import read_jsonl
    dev8 = [t for t in read_jsonl(root / DEV8) if t.profile in N_DEV8]
    got = Counter(t.profile for t in dev8)
    gap = list(read_jsonl(root / GAP))
    if dict(got) != N_DEV8 or len(gap) != N_GAP:
        raise SystemExit(f"task counts {dict(got)} + {len(gap)}; the spec fixes {N_DEV8} + {N_GAP}")
    return dev8 + gap


def side_main(a) -> int:
    root = Path(a.checkout).resolve()
    import capacitybench
    import analysis.calibrate_v1 as cal
    from capacitybench import analytic, search
    from capacitybench.generate import read_jsonl
    for mod in (capacitybench, cal):
        if root not in Path(mod.__file__).resolve().parents:
            raise SystemExit(f"{mod.__name__} resolves to {mod.__file__}, not inside {root}")
    if search.DELTA_STAR != 0.0:
        raise SystemExit(f"DELTA_STAR is {search.DELTA_STAR}; the spec fixes 0.0")
    fid = fidelity_tasks(root)
    v1 = list(read_jsonl(root / V1))
    if a.limit is not None:
        fid, v1 = fid[:a.limit], v1[:a.limit]
    samples = json.loads(Path(a.sample).read_text()) if a.sample else None
    jobs = [("fid", t, samples[t.task_id] if samples is not None else None) for t in fid]
    jobs += [("v1", t, m) for t in v1 for m in cal.MARGINS]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(_run, jobs))
    out = {"checkout_commit": _git(root, "rev-parse", "HEAD"),
           "hashes": {f: _sha(root / "capacitybench" / f) for f in HASHED},
           "task_files": {f: _sha(root / f) for f in (DEV8, GAP, V1)},
           "margins": list(cal.MARGINS), "budget": cal.BUDGET, "delta_star": search.DELTA_STAR,
           "planner_margin": analytic.PLANNER_MARGIN,
           "fidelity": [r for (k, *_), r in zip(jobs, res) if k == "fid"],
           "v1": [r for (k, *_), r in zip(jobs, res) if k == "v1"],
           "wall_s": round(time.perf_counter() - t0, 1)}
    Path(a.out).write_text(json.dumps(out, sort_keys=True) + "\n")
    return 0


# ---------------------------------------------------------------- driver

def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def _run_side(name: str, checkout: Path, tmp: Path, workers: int, limit: int | None,
              sample: Path | None) -> dict:
    out = tmp / f"{name}.json"
    cmd = [sys.executable, str(Path(__file__).resolve()), "--side", "--checkout", str(checkout),
           "--out", str(out), "--workers", str(workers)]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    if sample is not None:
        cmd += ["--sample", str(sample)]
    env = {**os.environ, "PYTHONPATH": str(checkout), "PYTHONDONTWRITEBYTECODE": "1"}
    print(f"[{name}] running in its worktree", file=sys.stderr)
    subprocess.run(cmd, cwd=checkout, env=env, check=True)
    return json.loads(out.read_text())


def combine(before: dict, after: dict) -> dict:
    """Pair the sides: the fidelity records for the rule, and the diagnostics."""
    fb = {r["task_id"]: r for r in before["fidelity"]}
    fa = {r["task_id"]: r for r in after["fidelity"]}
    if list(fb) != list(fa):
        raise SystemExit("the two sides measured different fidelity tasks")
    records, tasks = [], []
    for tid, b in fb.items():
        a = fa[tid]
        if [x["config"] for x in b["sample"]] != [x["config"] for x in a["sample"]]:
            raise SystemExit(f"{tid}: the after side predicted a different sample")
        if b["oracle"] != a["oracle"]:
            raise SystemExit(f"{tid}: the oracle simulated differently on the two sides")
        for xb, xa in zip(b["sample"], a["sample"]):
            records.append({"task_id": tid, "scenario": b["scenario"], "profile": b["profile"],
                            "traffic_kind": b["traffic_kind"], "base_rps": b["base_rps"], "config": xb["config"],
                            "target": b["target_p95"], "pred_base": xb["pred_p95"], "pred_fix": xa["pred_p95"],
                            "sim_p95": xb["sim_p95"]})
        tasks.append({"task_id": tid, "scenario": b["scenario"], "profile": b["profile"],
                      "set": _set_of(b), "oracle": b["oracle"], "before": b["choice"], "after": a["choice"]})
    vb = {(r["task_id"], r["margin"]): r for r in before["v1"]}
    va = {(r["task_id"], r["margin"]): r for r in after["v1"]}
    if list(vb) != list(va):
        raise SystemExit("the two sides measured different v1 rows")
    v1 = [{"task_id": k[0], "margin": k[1], "before": {x: vb[k][x] for x in ("queueing_v2", "plan_probe")},
           "after": {x: va[k][x] for x in ("queueing_v2", "plan_probe")}} for k in vb]
    return {"records": records, "tasks": tasks, "v1": v1}


def _set_of(r: dict) -> str:
    return "devg2-gap" if r["task_id"].startswith("devg2") else f"dev8-{r['profile']}"


def _mean(xs) -> float | None:
    xs = list(xs)
    return float(np.mean(xs)) if xs else None


def _b1(cfg: dict) -> bool:
    return cfg["max_batch_size"] == 1


def summarize(comb: dict, margins: list[float]) -> dict:
    recs, tasks = comb["records"], comb["tasks"]
    rule = decide(recs)
    by = {}
    for key, f in (("set", lambda r: _set_of(r)), ("scenario", lambda r: r["scenario"]),
                   ("traffic_kind", lambda r: r["traffic_kind"])):
        groups = sorted({f(r) for r in recs})
        by[key] = {g: {k: v for k, v in decide([r for r in recs if f(r) == g]).items()
                       if k not in ("decision", "reason")} for g in groups}
    ch = changed_set(recs)
    steady_warm = [r for r in ch if r["scenario"] == "steady" and r["traffic_kind"] == "burst"]
    diag3 = {}
    for name in ["all"] + sorted({t["set"] for t in tasks}):
        sub = [t for t in tasks if name == "all" or t["set"] == name]
        d = {"n_tasks": len(sub), "choice_changed": sum(t["before"]["config"] != t["after"]["config"] for t in sub),
             "oracle_pass_rate": _mean(t["oracle"]["passed"] for t in sub)}
        for side in ("before", "after"):
            d[side] = {"mean_score": _mean(t[side]["score"] for t in sub),
                       "passed": sum(t[side]["passed"] for t in sub),
                       "predicted_feasible": sum(t[side]["feasible"] for t in sub),
                       "batch1_choices": sum(_b1(t[side]["config"]) for t in sub),
                       "failing_traces_by_target": {k: sum(t[side]["unmet"][k] for t in sub)
                                                    for k in ("p95", "served", "idle")}}
        d["by_scenario"] = {s: {side: _mean(t[side]["score"] for t in sub if t["scenario"] == s)
                                for side in ("before", "after")} | {"n_tasks": sum(t["scenario"] == s for t in sub)}
                            for s in sorted({t["scenario"] for t in sub})}
        diag3[name] = d
    v1 = comb["v1"]
    diag2 = {}
    for m in margins:
        rows = [r for r in v1 if r["margin"] == m]
        diag2[str(m)] = {arm: {"n_tasks": len(rows),
                               "changed": sum(r["before"][arm]["config"] != r["after"][arm]["config"] for r in rows),
                               **{side: {"mean_score": _mean(r[side][arm]["score"] for r in rows),
                                         "passed": sum(bool(r[side][arm]["passed"]) for r in rows)}
                                  for side in ("before", "after")}}
                         for arm in ("queueing_v2", "plan_probe")}
    return {"rule": rule, "fidelity_by": by,
            "changed_steady_burst_kind": {"n": len(steady_warm),
                                          "n_fail": sum(fails_p95(r["sim_p95"], r["target"]) for r in steady_warm),
                                          "base_rps": sorted({r["base_rps"] for r in steady_warm})},
            "diag2_v1": diag2, "diag3_queueing_v2": diag3}


def _f(x, nd=4):
    return "n/a" if x is None else ("inf" if isinstance(x, float) and math.isinf(x) else f"{x:.{nd}f}")


def render_md(d: dict) -> str:
    s, r = d["summary"], d["summary"]["rule"]
    L = ["# Planner F2 fidelity check (spec 08)", "",
         f"Before: `{d['commits']['before']}`; after: `{d['commits']['after']}`; limit {d['limit']}. "
         f"Files that differ between the two commits: {', '.join(f'`{x}`' for x in d['diff_files'])}.", "",
         "| file | before sha256 | after sha256 |", "| --- | --- | --- |"]
    L += [f"| `capacitybench/{f}` | `{d['hashes']['before'][f]}` | `{d['hashes']['after'][f]}` |" for f in HASHED]
    L += ["", f"**Decision: {d['decision']}** ({r['reason']}).", "",
          "## Fidelity check (decisive)", "",
          f"Sample: the first {N_SAMPLE} configs of the feasible head of the base `ranked_v2(task, {MARGIN})` on "
          f"{d['n_fidelity_tasks']} tasks, simulated on 5 `{ROLE}` traces each.", "",
          f"- Sampled configs: {r['n_sampled']}; changed set (predicted p95 differs): **{r['n_changed']}** "
          f"(at least {MIN_CHANGED} needed).",
          f"- Criterion 1: {r['n_fail']} of {r['n_changed']} fail the p95 target on at least {FAIL_MIN} of 5 traces: "
          f"share **{_f(r['fail_share'])}** (needs >= {FAIL_SHARE_MIN}): {r['criterion_1']}.",
          f"- Criterion 2: median |log(sim median p95 / pred)| over the changed set: base "
          f"**{_f(r['median_abs_log_base'])}**, fix **{_f(r['median_abs_log_fix'])}** (fix must be lower): "
          f"{r['criterion_2']}.", "",
          "By group (descriptive):", "",
          "| group | sampled | changed | fail share | median abs log base | median abs log fix |",
          "| --- | --- | --- | --- | --- | --- |"]
    for key, groups in s["fidelity_by"].items():
        for g, x in groups.items():
            L.append(f"| {key}: {g} | {x['n_sampled']} | {x['n_changed']} | {_f(x['fail_share'], 3)} | "
                     f"{_f(x['median_abs_log_base'], 3)} | {_f(x['median_abs_log_fix'], 3)} |")
    sw = s["changed_steady_burst_kind"]
    L += ["", f"Changed configs on steady-scenario tasks drawn as burst kind (the spec's known direction of error): "
          f"{sw['n']}, of which {sw['n_fail']} fail p95 on >= 4 of 5; base rps {sw['base_rps']}.", "",
          "## Diagnostic: v1 tasks, held-out seeds (calibrate_v1 grading; plan_probe at delta* = 0.0)", "",
          "| margin | queueing_v2 before | after | changed | plan_probe before | after | changed |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for m, x in s["diag2_v1"].items():
        q, p = x["queueing_v2"], x["plan_probe"]
        L.append(f"| {m} | {_f(q['before']['mean_score'])} ({q['before']['passed']}/{q['n_tasks']}) | "
                 f"{_f(q['after']['mean_score'])} ({q['after']['passed']}/{q['n_tasks']}) | {q['changed']} | "
                 f"{_f(p['before']['mean_score'])} ({p['before']['passed']}/{p['n_tasks']}) | "
                 f"{_f(p['after']['mean_score'])} ({p['after']['passed']}/{p['n_tasks']}) | {p['changed']} |")
    L += ["", f"## Diagnostic: queueing_v2 on the fidelity tasks, `{ROLE}` traces, oracle re-simulated", "",
          "| set | tasks | changed | score before | after | passed before | after | B=1 before | after | "
          "failing traces p95/idle before | after | oracle pass rate |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, x in s["diag3_queueing_v2"].items():
        b, a = x["before"], x["after"]
        fb, fa = b["failing_traces_by_target"], a["failing_traces_by_target"]
        L.append(f"| {name} | {x['n_tasks']} | {x['choice_changed']} | {_f(b['mean_score'])} | "
                 f"{_f(a['mean_score'])} | {b['passed']} | {a['passed']} | {b['batch1_choices']} | "
                 f"{a['batch1_choices']} | {fb['p95']}/{fb['idle']} | {fa['p95']}/{fa['idle']} | "
                 f"{_f(x['oracle_pass_rate'], 3)} |")
    L += ["", "By scenario (mean score before -> after):", ""]
    for name, x in s["diag3_queueing_v2"].items():
        L.append(f"- {name}: " + "; ".join(f"{sc} ({y['n_tasks']}) {_f(y['before'])} -> {_f(y['after'])}"
                                           for sc, y in x["by_scenario"].items()))
    return "\n".join(L) + "\n"


def driver_main(a) -> int:
    before_c = _git(REPO, "rev-parse", f"{BASE_COMMIT}^{{commit}}")
    after_c = _git(REPO, "rev-parse", f"{a.after}^{{commit}}")
    if _git(REPO, "merge-base", "--is-ancestor", before_c, after_c) != "":
        raise SystemExit("unexpected output from merge-base")
    diff_files = _git(REPO, "diff", "--name-only", before_c, after_c).splitlines()
    if "capacitybench/analytic.py" not in diff_files or not set(diff_files) <= ALLOWED_DIFF:
        raise SystemExit(f"before and after differ in {diff_files}; allowed: {sorted(ALLOWED_DIFF)}")
    out_dir = OUT / "smoke" if a.limit is not None else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="f2check-"))
    wts = {"before": tmp / "before", "after": tmp / "after"}
    t0 = time.perf_counter()
    try:
        for name, c in (("before", before_c), ("after", after_c)):
            _git(REPO, "worktree", "add", "-q", "--detach", str(wts[name]), c)
        sides = {}
        sides["before"] = _run_side("before", wts["before"], tmp, a.workers, a.limit, None)
        sample = tmp / "sample.json"
        sample.write_text(json.dumps({r["task_id"]: [x["config"] for x in r["sample"]]
                                      for r in sides["before"]["fidelity"]}))
        sides["after"] = _run_side("after", wts["after"], tmp, a.workers, a.limit, sample)
    finally:
        for w in wts.values():
            if w.exists():
                subprocess.run(["git", "worktree", "remove", "--force", str(w)], cwd=REPO, check=False)
        subprocess.run(["git", "worktree", "prune"], cwd=REPO, check=False)
        shutil.rmtree(tmp, ignore_errors=True)
    b, af = sides["before"], sides["after"]
    if b["checkout_commit"] != before_c or af["checkout_commit"] != after_c:
        raise SystemExit("a side ran on the wrong commit")
    hashes = {"before": b["hashes"], "after": af["hashes"]}
    if hashes["before"]["analytic.py"] != ANALYTIC_BEFORE or hashes["after"]["analytic.py"] != ANALYTIC_AFTER:
        raise SystemExit(f"analytic.py hashes {hashes}; the spec fixes {ANALYTIC_BEFORE} -> {ANALYTIC_AFTER}")
    if any(hashes["before"][f] != hashes["after"][f] for f in HASHED if f != "analytic.py"):
        raise SystemExit(f"the sides differ beyond analytic.py: {hashes}")
    if b["task_files"] != af["task_files"]:
        raise SystemExit("the sides read different task files")
    comb = combine(b, af)
    summ = summarize(comb, b["margins"])
    rule = summ["rule"]
    d = {"spec": SPEC, "commits": {"before": before_c, "after": after_c}, "diff_files": diff_files,
         "hashes": hashes, "task_files_sha256": b["task_files"], "limit": a.limit, "workers": a.workers,
         "margin": MARGIN, "planner_margin": b["planner_margin"], "delta_star": b["delta_star"],
         "seed_role": ROLE, "n_seeds": N_SEEDS, "n_fidelity_tasks": len(comb["tasks"]),
         "decision": rule["decision"], "n_changed": rule["n_changed"], "fail_share": rule["fail_share"],
         "median_abs_log_base": rule["median_abs_log_base"], "median_abs_log_fix": rule["median_abs_log_fix"],
         "side_wall_s": {"before": b["wall_s"], "after": af["wall_s"]},
         "wall_s": round(time.perf_counter() - t0, 1),
         "summary": summ, "records": comb["records"], "tasks": comb["tasks"], "v1": comb["v1"]}
    (out_dir / "f2_check.json").write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
    (out_dir / "f2_check.md").write_text(render_md(d))
    print(f"decision: {d['decision']}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--after", help="the fix commit (the frozen diff applied on top of 6c39f4b)")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None, help="smoke run: the first N tasks of each set, to smoke/")
    ap.add_argument("--side", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--checkout", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    ap.add_argument("--sample", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.side:
        return side_main(a)
    if not a.after:
        ap.error("--after is required")
    return driver_main(a)


if __name__ == "__main__":
    raise SystemExit(main())
