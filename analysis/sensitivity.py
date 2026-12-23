"""Latency-overhead sensitivity: post hoc and NOT pre-registered in v1; in v2 the `--shift-target` run is V2
of docs/v2/preregistration.md.

The Modal calibration (thesis A6) found each batched call adds about 75-105 ms beyond the no-op
round trip, which the simulator does not model. This script adds a fixed per-batch overhead
`delta` ms to every entry of every GPU's latency table, re-solves the oracle on each perturbed task
(`capacitybench.oracle.solve`), and re-grades every logged answer with the grader's own
`grade.grade` (held-out seeds, no fail-fast). Seeds, traffic, targets, grid, prices, cold starts and
trace hashes are unchanged. Delta = 0 must reproduce the frozen oracles and the logged scores
exactly; the CLI stops otherwise.

Usage:
  python analysis/sensitivity.py LOGS [--extra-logs DIR] [--extra-model M] [--tasks data/tasks.jsonl]
                                 [--models-file models.txt]
                                 [--deltas 0 90 45] [--workers 8] [--out results/sensitivity]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacitybench import grade as G  # noqa: E402
from capacitybench.oracle import solve  # noqa: E402
from capacitybench.schema import KNOBS, OracleResult, TaskSpec  # noqa: E402

DELTAS = (0.0, 45.0, 90.0)
EXTRA_MODEL = "anthropic/claude-sonnet-5-5"
ORDER = ("anthropic/claude-opus-5-5", "anthropic/claude-haiku-5-5",
         "openai-api/cbgptoss/gpt-oss-20b", "openai-api/cbqwen/qwen3-30b-a3b")
TOL = 1e-9


def load_models_file(path) -> tuple[tuple[str, ...], tuple[str, str]]:
    """(model order, H5 pair) from a models file: first token of each non-comment, non-blank line,
    as scripts/run_all.sh parses it; the pair from the `# H5:` header via report.read_h5_pair."""
    order = []
    for line in Path(path).read_text().splitlines():
        t = line.split()
        if t and not t[0].startswith("#"):
            order.append(t[0])
    return tuple(order), _report().read_h5_pair(path)


# ---------------------------------------------------------------- perturbation

def perturb(task: TaskSpec, overhead_ms: float, shift_target: bool = False) -> TaskSpec:
    """Copy of `task` with `overhead_ms` added to every latency entry of every GPU; oracle cleared.

    shift_target=True also adds `overhead_ms` to the p95 target (idle budget and served fraction unchanged).
    """
    gpus = {name: g.model_copy(update={"latency_ms": {b: v + overhead_ms for b, v in g.latency_ms.items()}})
            for name, g in task.gpus.items()}
    upd = {"gpus": gpus, "oracle": None}
    if shift_target:
        upd["targets"] = task.targets.model_copy(update={"p95_ms": task.targets.p95_ms + overhead_ms})
    return task.model_copy(update=upd)


def with_oracle(task: TaskSpec, oracle: OracleResult | None) -> TaskSpec:
    return task.model_copy(update={"oracle": oracle})


def per_item_non_increasing(task: TaskSpec) -> bool:
    """latency(b)/b non-increasing in b for every GPU table (the oracle lower bound assumes it)."""
    for g in task.gpus.values():
        sizes = sorted(g.latency_ms)
        per = [g.latency_ms[b] / b for b in sizes]
        if any(per[i + 1] > per[i] for i in range(len(per) - 1)):
            return False
    return True


# ---------------------------------------------------------------- oracle re-solve

def _solve_one(args) -> dict:
    """args = (task, delta, shift[, validate]). validate: also run the re-solved oracle on the task's validation
    seeds (full simulations), the acceptance check every frozen oracle passed (generate.accept step 3)."""
    task, delta, shift, *rest = args
    validate = bool(rest and rest[0])
    p = perturb(task, delta, shift_target=shift)
    exhaustive = not per_item_non_increasing(p)  # pruned bound unsafe: fall back (never triggered so far)
    t0 = time.time()
    res = solve(p, workers=1, exhaustive=exhaustive)
    vp = None
    if validate and res is not None:
        from capacitybench.generate import _evaluate, _trace_ok

        vp = sum(_trace_ok(p, r) for r in _evaluate(p, res.config, p.validation_seeds))
    return dict(task_id=task.task_id, delta=delta, oracle=res, exhaustive=exhaustive, wall_s=time.time() - t0,
                validation_passes=vp)


MIN_VALIDATION_PASSES = 4  # of 5, as in task acceptance


def feasible_ids(solved: dict[str, dict]) -> list[str]:
    """Tasks whose re-solved oracle exists and, when it was validated, passes >= 4 of 5 validation seeds: a
    perturbed task with a weak oracle is treated like an infeasible one (dropped), never graded against."""
    return sorted(t for t, o in solved.items() if o["oracle"] is not None
                  and (o.get("validation_passes") is None or o["validation_passes"] >= MIN_VALIDATION_PASSES))


def solve_all(tasks: list[TaskSpec], delta: float, workers: int, shift: bool = False,
              validate: bool = False) -> dict[str, dict]:
    items = [(t, delta, shift, validate) for t in tasks]
    if workers > 1:
        with Pool(workers) as pool:
            out = pool.map(_solve_one, items, chunksize=1)
    else:
        out = [_solve_one(i) for i in items]
    return {o["task_id"]: o for o in out}


# ---------------------------------------------------------------- re-grading

def regrade(task: TaskSpec, rec: dict) -> dict:
    """Re-grade one logged answer on `task` (which carries its oracle) with the grader's own rules.

    Errored/unscored samples and missing answers score 0 (ruling R25, as in the logged run);
    invalid answers score 0 via grade.grade itself.
    """
    if rec.get("errored") or rec.get("answer") is None:
        return dict(score=0.0, passed=False, valid=False)
    r = G.grade(task, rec["answer"])
    return dict(score=float(r.score), passed=bool(r.passed), valid=bool(r.valid))


def _regrade_group(args) -> list[dict]:
    task, recs = args
    cache: dict = {}
    out = []
    for rec in recs:
        key = (bool(rec.get("errored")), rec.get("answer"))
        if key not in cache:
            cache[key] = regrade(task, rec)
        out.append({**rec, **cache[key]})
    return out


def regrade_all(records: list[dict], tasks: dict[str, TaskSpec], workers: int) -> list[dict]:
    groups: dict[str, list] = {}
    for r in records:
        groups.setdefault(r["task_id"], []).append(r)
    items = [(tasks[tid], recs) for tid, recs in sorted(groups.items())]
    if workers > 1:
        with Pool(workers) as pool:
            res = pool.map(_regrade_group, items, chunksize=1)
    else:
        res = [_regrade_group(i) for i in items]
    return [r for grp in res for r in grp]


# ---------------------------------------------------------------- loading

def _slim(rec: dict, block: str) -> dict:
    return dict(model=rec["model"], mode=rec["mode"], task_id=rec["task_id"], epoch=rec["epoch"],
                logged_score=float(rec["score"]), logged_passed=bool(rec["passed"]),
                errored=bool(rec.get("errored")), answer=rec.get("answer"), block=block)


def load_extra(log_dir, model: str, skipped: list) -> list[dict]:
    """Only complete logs of `model`; other models' logs and unreadable/partial files are skipped."""
    from inspect_ai.log import list_eval_logs, read_eval_log

    from _logs import samples_from_logs

    logs = []
    for info in list_eval_logs(str(log_dir), formats=["eval", "json"]):
        try:
            hdr = read_eval_log(info, header_only=True)
        except Exception as e:  # file still being written
            skipped.append(f"{Path(info.name).name}: unreadable ({type(e).__name__})")
            continue
        if hdr.eval.task != "capacitybench" or hdr.eval.model != model:
            skipped.append(f"{Path(info.name).name}: model {hdr.eval.model} (filtered out)")
            continue
        if hdr.status != "success":
            skipped.append(f"{Path(info.name).name}: {model} status {hdr.status}")
            continue
        lg = read_eval_log(info)
        if lg.samples:
            logs.append(lg)
    return samples_from_logs(logs)


# ---------------------------------------------------------------- statistics

def _report():
    from _logs import report
    return report


def summarize(graded: list[dict], base_pass: dict, delta: float, block: str) -> list[dict]:
    rep = _report()
    rows = []
    for model, mode in sorted({(r["model"], r["mode"]) for r in graded}):
        rs = [r for r in graded if r["model"] == model and r["mode"] == mode]
        recs = [dict(r, passed_f=float(r["passed"])) for r in rs]
        sm = rep.task_means(recs, model, mode, "score")
        pm = rep.task_means(recs, model, mode, "passed_f")
        s, slo, shi = rep.bootstrap_ci(list(sm.values()))
        p, plo, phi = rep.bootstrap_ci(list(pm.values()))
        keys = [k for k, v in base_pass.items() if v and k[0] == model and k[1] == mode]
        now = {(r["model"], r["mode"], r["task_id"], r["epoch"]): r["passed"] for r in rs}
        keys = [k for k in keys if k in now]  # answers on tasks still feasible at this delta
        kept = sum(now[k] for k in keys)
        rows.append(dict(block=block, model=model, mode=mode, delta_ms=delta, n_tasks=len(sm), n_answers=len(rs),
                         pass_rate=p, pass_ci_lo=plo, pass_ci_hi=phi, mean_score=s, score_ci_lo=slo, score_ci_hi=shi,
                         n_base_pass=len(keys), n_base_pass_still_pass=kept,
                         share_base_pass_still_pass=(kept / len(keys)) if keys else None))
    return rows


def paired_h5(graded: list[dict], delta: float, h5=ORDER[:2]) -> list[dict]:
    rep = _report()
    rows = []
    for mode in sorted({r["mode"] for r in graded}):
        a = rep.task_means(graded, h5[0], mode, "score")
        b = rep.task_means(graded, h5[1], mode, "score")
        res = rep._paired(a, b)
        if res is None:
            continue
        n, d, lo, hi, pv = res
        rows.append(dict(hypothesis="H5", mode=mode, delta_ms=delta, model_a=h5[0], model_b=h5[1], n_tasks=n,
                         diff=d, ci_lo=lo, ci_hi=hi, ci_excludes_0=bool(lo > 0 or hi < 0), p_value=pv))
    return rows


def order_holds(summary: list[dict], mode: str, delta: float, order=ORDER) -> tuple[bool, list[str]]:
    m = {r["model"]: r["mean_score"] for r in summary
         if r["mode"] == mode and r["delta_ms"] == delta and r["block"] == "pre-registered"}
    got = sorted([x for x in order if x in m], key=lambda x: -m[x])
    return got == [x for x in order if x in m], got


# ---------------------------------------------------------------- output

PERTASK_COLS = ["block", "model", "mode", "delta_ms", "task_id", "score", "n_epochs"]


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return int(v)
    return f"{v:.6g}" if isinstance(v, float) else v


def write_csv(path: Path, cols: list[str], rows: list[dict]):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([_fmt(r.get(c)) for c in cols])


SUMMARY_COLS = ["block", "model", "mode", "delta_ms", "n_tasks", "n_answers", "pass_rate", "pass_ci_lo", "pass_ci_hi",
                "mean_score", "score_ci_lo", "score_ci_hi", "n_base_pass", "n_base_pass_still_pass",
                "share_base_pass_still_pass"]
PAIRED_COLS = ["hypothesis", "mode", "delta_ms", "model_a", "model_b", "n_tasks", "diff", "ci_lo", "ci_hi",
               "ci_excludes_0", "p_value"]
ORACLE_COLS = (["task_id", "delta_ms", "infeasible", "changed"] + KNOBS
               + ["heldout_cost_usd", "frozen_heldout_cost_usd", "oracle_cost_usd", "heldout_passes", "evaluated",
                  "exhaustive", "wall_s"])


VALIDATION_COLS = ["validation_passes", "validated"]  # appended to ORACLE_COLS only for a validated (v2) run


def oracle_rows(tasks: list[TaskSpec], solved: dict[float, dict]) -> list[dict]:
    rows = []
    for delta, by in sorted(solved.items()):
        ok = set(feasible_ids(by))
        for t in tasks:
            o = by[t.task_id]
            res = o["oracle"]
            row = dict(task_id=t.task_id, delta_ms=delta, infeasible=res is None,
                       validation_passes=o.get("validation_passes"), validated=t.task_id in ok,
                       changed=None if res is None else res.config != t.oracle.config,
                       frozen_heldout_cost_usd=t.oracle.heldout_cost_usd, exhaustive=o["exhaustive"],
                       wall_s=o["wall_s"])
            if res is not None:
                row.update(res.config.model_dump(), heldout_cost_usd=res.heldout_cost_usd,
                           oracle_cost_usd=res.oracle_cost_usd, heldout_passes=res.heldout_passes,
                           evaluated=res.evaluated)
            rows.append(row)
    return rows


def _short(m: str) -> str:
    return m.split("/")[-1]


SHIFTED_INTRO = (
    "Same as above, except that each overhead is also added to the task's p95 target (idle budget, served "
    "fraction, seeds, traffic, grid and prices unchanged). This asks whether the ranking survives a slower world "
    "whose targets were set with the overhead in mind. 0 ms is identical to the first section (same tasks, the "
    "24 frozen oracles and 720 logged scores reproduced there) and is not re-solved; \"still pass\" uses the "
    "logged 0 ms passes.")  # the v1 run's text: shifted_intro(24, 720, zero_resolved=False) returns it unchanged


def shifted_intro(n_tasks: int, n_answers: int, zero_resolved: bool) -> str:
    """Intro of the targets-shifted section, from the actual run: task and answer counts, and whether 0 ms is
    among the shifted deltas (then it is re-solved and checked here, not taken from a first section)."""
    if not zero_resolved:
        return SHIFTED_INTRO.replace("the 24 frozen oracles and 720 logged scores",
                                     f"the {n_tasks} frozen oracles and {n_answers} logged scores")
    return ("Each overhead is added to every entry of every GPU's batch latency table and to the task's p95 target "
            "(idle budget, served fraction, seeds, traffic, grid and prices unchanged); the oracle is re-solved on each "
            "perturbed task and every logged answer is re-graded with `grade.grade` on the same 5 held-out traces (no "
            "fail-fast). This asks whether the ranking survives a slower world whose targets were set with the overhead "
            f"in mind. 0 ms is re-solved and re-graded like the other overheads: it reproduced the {n_tasks} frozen "
            f"oracles and {n_answers} logged scores exactly (the run stops otherwise), and \"still pass\" uses its passes.")


def zero_resolved(shift_target: bool, deltas) -> bool:
    """Whether the targets-shifted run re-solved 0 ms and checked it before every other overhead: 0 must be the
    first delta (membership is not enough: an earlier overhead would have used the logged passes)."""
    return bool(shift_target) and len(deltas) > 0 and deltas[0] == 0.0


def repo_path(path) -> str:
    """`path` relative to the repository root if it lies inside it, else its basename (no local paths in output)."""
    p = Path(path).resolve()
    root = Path(__file__).resolve().parents[1]
    return str(p.relative_to(root)) if p.is_relative_to(root) else p.name


def write_md(path: Path, summary, paired, orows, deltas, wall, notes, shifted: bool = False, order=ORDER, h5=ORDER[:2],
             n_tasks: int = 24, n_answers: int = 720, zero_resolved: bool = False):
    pre = [r for r in summary if r["block"] == "pre-registered"]
    ext = [r for r in summary if r["block"] != "pre-registered"]
    status = ("**Post-hoc sensitivity analysis, not pre-registered.** It was designed after the full run and after the "
              "Modal calibration, and it does not replace the pre-registered results in thesis A9."
              if order == ORDER else  # the v1 models; any other models file is a later (v2) run
              "**Absolute-target sensitivity, not pre-registered.** Only the targets-shifted run (`--shift-target`) "
              "is pre-registered (V2 in `docs/v2/preregistration.md`); this section is not part of it.")
    L_abs = ["# Latency-overhead sensitivity", "", status, "",
         "## What we did", "",
         f"The Modal calibration (thesis A6) measured about 75-105 ms per batched call beyond the no-op round trip, "
         f"on CPU sleep containers; the simulator does not model it, and GPU containers may add a different amount. "
         f"We added a fixed overhead of {', '.join(f'{d:g}' for d in deltas)} ms to every entry of every GPU's batch "
         f"latency table (all else identical: seeds, traffic, targets, grid, prices, cold starts, trace hashes), "
         f"re-solved the oracle on each perturbed task with the same branch-and-bound `solve`, and re-graded every "
         f"logged answer with the grader's own `grade.grade` on the same 5 held-out traces (no fail-fast). "
         f"Score = pass x min(1, new oracle held-out cost / answer held-out cost). Answers that were invalid, missing "
         f"or errored score 0, as in the logged run. 0 ms is the control: it reproduced the frozen oracle for all "
         f"{n_tasks} tasks and every logged score and pass exactly.", ""]
    L = (["## Targets shifted by \u0394", "", shifted_intro(n_tasks, n_answers, zero_resolved), ""]
         if shifted else L_abs)
    h = "###" if shifted else "##"
    L += [f"{h} Oracles", ""]
    for d in deltas:
        rs = [r for r in orows if r["delta_ms"] == d]
        inf = [r["task_id"] for r in rs if r["infeasible"]]
        ch = [r["task_id"] for r in rs if r["changed"]]
        ex = [r["task_id"] for r in rs if r["exhaustive"]]
        weak = [r["task_id"] for r in rs if not r["infeasible"] and r.get("validated") is False]
        L.append(f"- **{d:g} ms:** {len(inf)} of {len(rs)} tasks infeasible (no grid config passes on >= 4 of 5 "
                 f"oracle seeds){': ' + ', '.join(inf) if inf else ''}; {len(ch)} of {len(rs) - len(inf)} feasible "
                 f"oracles changed config{': ' + ', '.join(ch) if ch else ''}."
                 + (f" Exhaustive search used for {', '.join(ex)}." if ex else "")
                 + (f" {len(weak)} feasible oracle(s) pass fewer than 4 of 5 validation seeds and are dropped like "
                    f"infeasible tasks: {', '.join(weak)}." if weak else "")
                 + f" Re-solve wall time {wall[d]:.0f} s.")
    L += ["", "Infeasible tasks are excluded from every score at that overhead (all models alike).", "",
          f"{h} Scores (pre-registered models and modes)", "",
          "Mean over tasks of the per-task mean over 3 epochs; 95% bootstrap CI over tasks (2000 resamples, seed 0), "
          "as in `analysis/report.py`. \"Still pass\" = share of the answers that passed at 0 ms (on tasks still "
          "feasible) that still pass.", "",
          "| model | mode | overhead ms | tasks | pass rate [95% CI] | mean score [95% CI] | still pass |",
          "|---|---|---|---|---|---|---|"]

    def tab(rows):
        out = []
        for r in sorted(rows, key=lambda r: (r["mode"], order.index(r["model"]) if r["model"] in order else 9,
                                              r["model"], r["delta_ms"])):
            sp = "-" if r["share_base_pass_still_pass"] is None else (
                f"{100 * r['share_base_pass_still_pass']:.0f}% ({r['n_base_pass_still_pass']}/{r['n_base_pass']})")
            out.append(f"| {_short(r['model'])} | {r['mode']} | {r['delta_ms']:g} | {r['n_tasks']} | "
                       f"{r['pass_rate']:.3f} [{r['pass_ci_lo']:.3f}, {r['pass_ci_hi']:.3f}] | "
                       f"{r['mean_score']:.3f} [{r['score_ci_lo']:.3f}, {r['score_ci_hi']:.3f}] | {sp} |")
        return out

    L += tab(pre)
    pre_order = ("Opus > Haiku > gpt-oss-20b > Qwen3-30B" if order == ORDER
                 else " > ".join(_short(m) for m in order))
    h5_label = "Opus - Haiku" if h5 == ORDER[:2] else f"{_short(h5[0])} - {_short(h5[1])}"
    L += ["", f"{h} Does the conclusion survive?", ""]
    for mode in sorted({r["mode"] for r in pre}):
        for d in deltas:
            ok, got = order_holds(summary, mode, d, order)
            L.append(f"- {mode}, {d:g} ms: model order by mean score is {' > '.join(_short(m) for m in got)}; "
                     f"the pre-registered order {pre_order} "
                     f"{'holds' if ok else 'does NOT hold'}.")
    L += ["", f"H5 ({h5_label}, paired over tasks, same bootstrap as `report.py`):", "",
          "| mode | overhead ms | tasks | diff | 95% CI | CI excludes 0 |", "|---|---|---|---|---|---|"]
    for r in sorted(paired, key=lambda r: (r["mode"], r["delta_ms"])):
        L.append(f"| {r['mode']} | {r['delta_ms']:g} | {r['n_tasks']} | {r['diff']:+.3f} | "
                 f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | {'yes' if r['ci_excludes_0'] else 'no'} |")
    if ext:
        L += ["", f"{h} Post-freeze addition (not pre-registered, not part of the numbers above)", "",
              "| model | mode | overhead ms | tasks | pass rate [95% CI] | mean score [95% CI] | still pass |",
              "|---|---|---|---|---|---|---|"]
        L += tab(ext)
    if shifted:
        L += [""] + [f"- {n}" for n in notes]
        path.write_text("\n".join(L) + "\n")
        return
    L += ["", "## Caveats", "",
          "- A constant per-batch overhead is one simple model of the calibration gap; real overhead may vary with "
          "batch size, GPU and load. The calibration's overhead was measured on CPU sleep containers.",
          "- The oracle is re-solved per overhead, so scores stay relative to the best config under the same "
          "simulator; the analysis asks whether the ranking survives a slower world, not what real Modal costs."]
    L += [""] + [f"- {n}" for n in notes]
    path.write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs")
    ap.add_argument("--extra-logs", default=None, help="post-freeze logs; only --extra-model is loaded")
    ap.add_argument("--extra-model", default=EXTRA_MODEL)
    ap.add_argument("--tasks", default="data/tasks.jsonl")
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.0, 90.0, 45.0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/sensitivity")
    ap.add_argument("--models-file", default=None,
                    help="model order (file order) and `# H5:` pair; default: the v1 ORDER and Opus vs Haiku")
    ap.add_argument("--variant", type=int, default=0, help="prompt variant the logs must carry when --tasks is v2 content")
    ap.add_argument("--shift-target", action="store_true", help="also add each overhead to the p95 target")
    ap.add_argument("--allow-extra-log", action="append", default=[], metavar="FILE",
                    help="v2: rerun log accepted as a second successful log of its (model, mode), as in v2_report")
    a = ap.parse_args(argv)
    sfx = "_shifted" if a.shift_target else ""
    if a.workers > 8:
        ap.error("at most 8 workers (shared machine)")
    if a.deltas[0] != 0.0 and not a.shift_target:
        ap.error("the first delta must be 0 (the reproduction check)")
    if a.shift_target and 0.0 in a.deltas and a.deltas[0] != 0.0:
        ap.error("with --shift-target, 0 must be the first delta when it is given (the intro text claims it)")
    from _logs import load_samples

    import v2_report  # refuses non-v2 logs when --tasks is a v2 task file; v1 usage is unchanged
    is_v2 = v2_report.require_v2_logs([a.logs] + ([a.extra_logs] if a.extra_logs else []), a.tasks, a.variant,
                                      a.allow_extra_log, a.models_file)
    # v2 (prereg section 3): a re-solved oracle counts only if it passes >= 4 of 5 validation seeds; v1 unchanged
    validate = bool(is_v2)

    order, h5 = load_models_file(a.models_file) if a.models_file else (ORDER, ORDER[:2])

    tasks = [TaskSpec.model_validate_json(ln) for ln in Path(a.tasks).read_text().splitlines() if ln.strip()]
    by_id = {t.task_id: t for t in tasks}
    skipped_pre: list = []
    raw = load_samples(a.logs, skipped_logs=skipped_pre)
    if is_v2:  # the (model, mode)s v2_report admits (shared rule), so V2's inputs match the report's
        raw, adm = v2_report.admit_v2(raw, list(by_id), a.variant, True)
        for r in adm:
            if not r["admitted"]:
                print(f"excluded (admission): {r['model']} {r['mode']}: {r['reason']}", file=sys.stderr)
    records = [_slim(r, "pre-registered") for r in raw]
    if skipped_pre:
        print("pre-registered logs skipped as incomplete:", skipped_pre, file=sys.stderr)
    skipped_extra: list = []
    if a.extra_logs:
        records += [_slim(r, "post-freeze") for r in load_extra(a.extra_logs, a.extra_model, skipped_extra)]
    for s in skipped_extra:
        print("extra log skipped:", s, file=sys.stderr)
    unknown = {r["task_id"] for r in records} - set(by_id)
    if unknown:
        raise SystemExit(f"log samples for unknown tasks: {sorted(unknown)}")
    print(f"{len(records)} answers ({sum(r['block'] == 'pre-registered' for r in records)} pre-registered)",
          file=sys.stderr)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    solved: dict[float, dict] = {}
    wall: dict[float, float] = {}
    summary, paired, pertask = [], [], []
    # 0 ms with shifted targets is the identical task; the absolute run verified its passes equal the logged ones
    base_pass: dict = {(r["model"], r["mode"], r["task_id"], r["epoch"]): r["logged_passed"] for r in records}
    for d in a.deltas:
        t0 = time.time()
        solved[d] = solve_all(tasks, d, a.workers, a.shift_target, validate)
        wall[d] = time.time() - t0
        print(f"delta={d:g}: oracles re-solved in {wall[d]:.0f} s", file=sys.stderr)
        feas = {tid: with_oracle(perturb(by_id[tid], d, shift_target=a.shift_target), solved[d][tid]["oracle"])
                for tid in feasible_ids(solved[d])}
        graded = regrade_all([r for r in records if r["task_id"] in feas], feas, a.workers)
        if d == 0.0:
            bad_orc = [t.task_id for t in tasks if solved[d][t.task_id]["oracle"] is None
                       or solved[d][t.task_id]["oracle"].config != t.oracle.config
                       or abs(solved[d][t.task_id]["oracle"].heldout_cost_usd - t.oracle.heldout_cost_usd) > TOL]
            bad = [r for r in graded if abs(r["score"] - r["logged_score"]) > TOL or r["passed"] != r["logged_passed"]]
            if bad_orc or bad or len(graded) != len(records):
                raise SystemExit(f"Delta = 0 reproduction FAILED: oracles differ on {bad_orc}; "
                                 f"{len(bad)} answers differ, e.g. {bad[:3]}")
            print(f"delta=0 reproduction OK: {len(tasks)}/{len(tasks)} oracles, {len(graded)}/{len(records)} answers",
                  file=sys.stderr)
            base_pass = {(r["model"], r["mode"], r["task_id"], r["epoch"]): r["passed"] for r in graded}
        acc: dict[tuple, list] = {}
        for r in graded:
            acc.setdefault((r["block"], r["model"], r["mode"], r["task_id"]), []).append(r["score"])
        pertask += [dict(block=k[0], model=k[1], mode=k[2], delta_ms=d, task_id=k[3], score=sum(v) / len(v), n_epochs=len(v))
                    for k, v in sorted(acc.items())]
        for block in ("pre-registered", "post-freeze"):
            g = [r for r in graded if r["block"] == block]
            if g:
                summary += summarize(g, base_pass, d, block)
                if block == "pre-registered":
                    paired += paired_h5(g, d, h5)
        # write after every delta so a time-out still leaves the finished deltas on disk
        orows = oracle_rows(tasks, solved)
        write_csv(out / f"sensitivity{sfx}.csv", SUMMARY_COLS, summary)
        write_csv(out / f"paired{sfx}.csv", PAIRED_COLS, paired)
        write_csv(out / f"oracles{sfx}.csv", ORACLE_COLS + (VALIDATION_COLS if validate else []), orows)
        # per-task mean score (over epochs) on the tasks feasible at this delta; read by v2_report for V2
        write_csv(out / f"pertask{sfx}.csv", PERTASK_COLS, pertask)
        notes = [f"Pre-registered logs: `{repo_path(a.logs)}` (later log wins per sample, as in report.py)."]
        if a.extra_logs:
            notes.append(f"Post-freeze logs: only `{a.extra_model}` from `{repo_path(a.extra_logs)}`; skipped: "
                         + ("; ".join(skipped_extra) or "none") + ".")
        done = [x for x in a.deltas if x in solved]
        if len(done) < len(a.deltas):
            notes.append(f"Partial: only overheads {done} ms finished.")
        write_md(out / f"sensitivity{sfx}.md", summary, paired, orows, sorted(done), wall, notes, shifted=a.shift_target,
                 order=order, h5=h5, n_tasks=len(tasks), n_answers=len(records),
                 zero_resolved=zero_resolved(a.shift_target, a.deltas))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
