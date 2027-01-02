"""Spec 15 pre-run amendments to V3 and V4 (docs/tasks/15-prerun-amendments.md; prereg Deviations "spec 15 row (a)",
owner decision of 2027-01-02, made before any v2 model output). `analysis/v2_report.py` is hash-pinned and unchanged:
this script imports its functions and prints the amended confirmatory family beside it.

  - V3 (amended): Opus 5.5 `loadtest` - B*, where B*_i = max(template_probe_i, plan_probe_i) on task i's registered
    held-out grading (plan_probe at search.DELTA_STAR, as v2_report reads it). Test, alpha, family and clustering are
    as registered (`v2_report._paired_line`: cell-cluster t, or the exact cell sign flip under the floor/ceiling rule).
  - V4 (amended): Opus 5.5 `oneshot` - queueing_v2 AND Opus 5.5 `oneshot` - trivial_rule
    (`capacitybench.trivial_rule`), each by the registered paired test. Intersection-union: V4 enters the Holm family
    of three with p = max(p_queueing_v2, p_trivial_rule); it is confirmed only if that p survives Holm and both
    estimates are > 0, significant against prediction only if it survives and both are < 0, otherwise not confirmed.
  - V5 unchanged. Holm across V3-V5 at 0.05, as registered (`v2_report.confirmatory_block`).
  - B* in Amendment C (N0, N2, W2) is the V3 comparator, so W3 and V3's effect size G use the amended B*; Q stays
    queueing_v2. Family 2's serial gate reads this amended family. (Spec 15 ruling R3.)
The blocks run on all tasks and on the without-weak-oracle subset, as registered.

`--stand-in MODE=BASELINE` (dry run only): a baseline's rows stand in for Opus 5.5 in MODE. The output then says
DRY RUN and is not a result.

Usage:
  python analysis/v2_amended.py logs-v2 --tasks data/v2/tasks.jsonl --baselines results/v2/search_baselines.csv \\
      --trivial results/v2/trivial_rule_baselines.csv --slots data/v2/generation_log.jsonl --out results/v2/amended
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

import v2_report as V  # noqa: E402
from capacitybench import generate as gen  # noqa: E402

report = V.report
V3_ARMS = V.V3_ARMS  # ("template_probe", "plan_probe"): B*_i is the larger of the two on task i
V4_ARMS = ("queueing_v2", "trivial_rule")  # both must be beaten (intersection-union)
BSTAR = "max(template_probe, plan_probe)"
TRIVIAL_CSV = "results/v2/trivial_rule_baselines.csv"
OPUS, HAIKU = report.DEFAULT_H5
HEADER = "Amended confirmatory family (spec 15; Holm across V3-V5; V4 enters with its intersection-union p):"
DRY_RUN = "DRY RUN: baseline rows stand in for Opus 5.5 ({}); not a result, no model output was read."


def per_task_max(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    """B*_i = max(a_i, b_i) over the tasks both have."""
    return {t: max(a[t], b[t]) for t in sorted(set(a) & set(b))}


def comparators(base_records: list[dict]) -> dict[str, dict[str, float]]:
    """Per-task comparator scores (reps averaged within each task): B* and each named arm."""
    s = {n: report.task_means(base_records, f"baseline:{n}", "n/a", "score") for n in (*V3_ARMS, *V4_ARMS)}
    s[BSTAR] = per_task_max(s[V3_ARMS[0]], s[V3_ARMS[1]])
    return s


def iut_entry(est_q: float, p_q: float, est_t: float, p_t: float) -> tuple[float, float]:
    """V4's (estimate, p) for the Holm family. p = max of the two registered p-values (intersection-union: both nulls
    must be rejected at the family's level, so no further correction). The estimate carries the verdict's sign rule
    into `v2_report.confirmatory_verdicts`: min of the two if both > 0, max if both < 0, else 0.0 (mixed or zero signs
    can only give "not confirmed")."""
    if any(math.isnan(x) for x in (est_q, p_q, est_t, p_t)):
        return float("nan"), float("nan")
    est = min(est_q, est_t) if est_q > 0 and est_t > 0 else max(est_q, est_t) if est_q < 0 and est_t < 0 else 0.0
    return est, max(p_q, p_t)


def _series(llm: list[dict], model: str | None, mode: str) -> dict[str, float]:
    return report.task_means(llm, model, mode, "score") if model else {}


def point_estimates(records: list[dict], base_records: list[dict], clusters: dict[str, str]) -> dict[str, float]:
    """The amended V3 and V4 point estimates (cell-cluster mean of the per-task difference, the registered estimand):
    keys "V3", "V4 vs queueing_v2", "V4 vs trivial_rule"; nan when an input is missing."""
    llm = [r for r in records if not r["model"].startswith("baseline:")]
    opus = report._match(sorted({r["model"] for r in llm}), OPUS)
    c = comparators(base_records)
    out = {}
    for key, mode, ref in (("V3", "loadtest", c[BSTAR]), *((f"V4 vs {a}", "oneshot", c[a]) for a in V4_ARMS)):
        d = V.paired_diff_dict(_series(llm, opus, mode), ref)
        out[key] = V._cluster_t(d, clusters)[0] if d else float("nan")
    return out


def amended_headlines(records: list[dict], base_records: list[dict], clusters: dict[str, str]) -> dict:
    """The amended V3, V4 (two comparisons and the intersection-union entry) and V5 lines, the Holm block, and
    Family 2 with the amended gate and B*. Returns lines, `confirm` (V3-V5 -> (estimate, p) or None), `v4` (per
    comparison (estimate, p)) and `verdicts`."""
    llm = [r for r in records if not r["model"].startswith("baseline:")]
    models = sorted({r["model"] for r in llm})
    opus, haiku = report._match(models, OPUS), report._match(models, HAIKU)
    c = comparators(base_records)
    L: list[str] = []
    confirm: dict = {"V3": None, "V4": None, "V5": None}
    name = opus or "Opus 5.5"

    lt, os_ = _series(llm, opus, "loadtest"), _series(llm, opus, "oneshot")
    L.append(f"V3 comparator (amended): B*_i = {BSTAR} per task (plan_probe at delta*={V._delta_star():g}); "
             f"means of task means: B*={V._mean(c[BSTAR]):.3f} template_probe={V._mean(c[V3_ARMS[0]]):.3f} "
             f"plan_probe={V._mean(c[V3_ARMS[1]]):.3f} over {len(c[BSTAR])} tasks")
    if lt and c[BSTAR]:
        line, est, p = V._paired_line(f"V3 (amended) {name} loadtest - {BSTAR}", lt, c[BSTAR], clusters)
        L.append(line + V._g_effect("B*", lt, c[BSTAR], clusters))
        confirm["V3"] = (est, p)
    else:
        L.append(f"V3 (amended) {name} loadtest - {BSTAR}: n/a (no Opus loadtest answers or no comparator rows)")

    v4: dict[str, tuple[float, float]] = {}
    for arm in V4_ARMS:
        if os_ and c[arm]:
            line, est, p = V._paired_line(f"V4 (amended) {name} oneshot - {arm}", os_, c[arm], clusters)
            L.append(line + V._g_effect(arm, os_, c[arm], clusters))
            v4[arm] = (est, p)
        else:
            L.append(f"V4 (amended) {name} oneshot - {arm}: n/a (no Opus oneshot answers or no {arm} rows)")
    if len(v4) == len(V4_ARMS):
        est, p = iut_entry(*v4[V4_ARMS[0]], *v4[V4_ARMS[1]])
        confirm["V4"] = (est, p)
        L.append(f"V4 (amended, intersection-union over {' and '.join(V4_ARMS)}): p = max of the two registered p = "
                 f"{p:.4f}; Holm entry estimate {est:+.3f} (min if both > 0, max if both < 0, else 0)")
    else:
        L.append("V4 (amended, intersection-union): missing input")

    if opus and haiku and os_ and _series(llm, haiku, "oneshot"):
        line, est, p = V._paired_line(f"V5 oneshot {opus} - {haiku}", os_, _series(llm, haiku, "oneshot"), clusters)
        L.append(line)
        confirm["V5"] = (est, p)
    else:
        L.append("V5 Opus - Haiku oneshot: n/a (no Opus or Haiku oneshot answers)")

    block = V.confirmatory_block(confirm)
    block[0] = HEADER
    L += block
    verdicts = V.confirmatory_verdicts(confirm)

    # Family 2 (net wins), Amendment C W2 with the amended B* and the amended gate (spec 15 ruling R3)
    _ok, complete, adj = V._holm_family(confirm, V.CONFIRMATORY)
    not_rej = [h for h, _ in V.CONFIRMATORY if not complete or adj[h] >= 0.05]
    gate_note = "amended family incomplete" if not complete else ", ".join(not_rej) + " not rejected"
    w_entries: dict = {}
    w_arms = (("W3", "loadtest", BSTAR), ("W4", "oneshot", "queueing_v2"))
    for h, mode, arm in w_arms:
        ep = V.epoch_scores(llm, opus, mode) if opus else {}
        if c[arm] and ep and set(c[arm]) & set(ep):
            w = V.net_wins(ep, c[arm], clusters)
            w_entries[h] = dict(w, p=V.sign_flip_p(w["omega"], clusters))
    f2 = V.family2_block(w_entries, gate_open=complete and not not_rej, gate_note=gate_note)
    f2[0] = "Amended f" + f2[0][1:] + " The gate reads the amended family above; W3's reference is the amended B*."
    L += f2 + [f"  {h} ({name} {mode} vs {arm}) {V._wtl(w_entries[h])}" for h, mode, arm in w_arms if h in w_entries]
    return dict(lines=L, confirm=confirm, v4=v4, verdicts=verdicts)


# ------------------------------------------------------------------ inputs shared with v2_robust_label

def read_baseline_rows(baselines: str, trivial: str | None, task_ids) -> list[dict]:
    """search_baselines.csv rows at each baseline's registered delta (`filter_baseline_delta`) plus the trivial
    rule's rows (delta 0). A trivial-rule CSV is required by the amended V4."""
    keep = set(task_ids)
    with open(baselines, newline="") as f:
        rows = V.filter_baseline_delta([r for r in csv.DictReader(f) if r["task_id"] in keep], V._delta_star())
    if any(r["baseline"] == "trivial_rule" for r in rows):
        raise SystemExit(f"refusing: {baselines} already has trivial_rule rows; they come from --trivial only")
    if trivial:
        with open(trivial, newline="") as f:
            rows += [r for r in csv.DictReader(f) if r["task_id"] in keep and r["baseline"] == "trivial_rule"]
    return rows


def stand_in_records(rows: list[dict], specs: list[str]) -> list[dict]:
    """Dry run: for each MODE=BASELINE, that baseline's rows as Opus 5.5 records in MODE, each with its config as the
    answer (so the robustness arms can re-grade it)."""
    out = []
    for spec in specs:
        mode, _, name = spec.partition("=")
        if mode not in ("loadtest", "oneshot") or not name:
            raise SystemExit(f"--stand-in takes MODE=BASELINE with MODE loadtest or oneshot; got {spec!r}")
        mine = [r for r in rows if r["baseline"] == name]
        if not mine:
            raise SystemExit(f"--stand-in {spec}: no rows for baseline {name!r}")
        for rec in V.baseline_records(mine):
            cfg = rec.get("config")
            d = json.loads(cfg) if cfg else None
            out.append({**rec, "model": OPUS, "mode": mode, "errored": False,
                        "answer": json.dumps({"config": d.get("config", d)}) if d else None})
    return out


def load_inputs(a) -> tuple[dict, dict[str, str], list[dict], list[dict], list[dict]]:
    """(tasks, clusters, records, baseline rows, baseline records) as v2_report and robustness_arms load them."""
    tasks = {t.task_id: t for t in gen.read_jsonl(a.tasks)}
    _sl, clusters, _full = V.v2_cluster_map(a.slots, tasks, a.tasks, replicates=V.slot_replicates(a.slots, a.tasks))
    brows = read_baseline_rows(a.baselines, a.trivial, tasks)
    records: list[dict] = []
    if a.logs:
        from _logs import load_samples

        V.require_v2_logs(a.logs, a.tasks, 0, a.allow_extra_log, a.models_file)
        records = V.merge_log_dirs([load_samples(d) for d in a.logs])
        records, _adm = V.admit_v2(records, sorted(tasks), 0, V.is_v2_tasks(a.tasks))
        records = [r for r in records if r["task_id"] in tasks]
        models = V.load_models_file(a.models_file or V._ROOT / V.V2_MODELS_FILE)
        records, _secondary = V.split_family(records, models["registered"])
    records += stand_in_records(brows, a.stand_in)
    return tasks, clusters, records, brows, V.baseline_records(brows)


def add_input_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("logs", nargs="*", help="Inspect log directories (v2 logs, admitted as v2_report admits)")
    ap.add_argument("--tasks", default="data/v2/tasks.jsonl")
    ap.add_argument("--baselines", required=True, help="results/v2/search_baselines.csv")
    ap.add_argument("--trivial", default=TRIVIAL_CSV, help="the trivial rule's rows (capacitybench.trivial_rule)")
    ap.add_argument("--slots", required=True)
    ap.add_argument("--allow-extra-log", action="append", default=[], metavar="FILE")
    ap.add_argument("--models-file", default=None)
    ap.add_argument("--stand-in", action="append", default=[], metavar="MODE=BASELINE",
                    help="dry run only: a baseline's rows stand in for Opus 5.5 in MODE")


CSV_COLS = ["subset", "n_tasks", "hypothesis", "comparator", "estimate", "p", "holm_entry_estimate", "holm_entry_p",
            "verdict"]


def _csv_rows(subset: str, n: int, h: dict) -> list[dict]:
    rows = []
    for hyp, comps in (("V3", {BSTAR: h["confirm"]["V3"]}), ("V4", dict(h["v4"])), ("V5", {"Haiku 5.5": h["confirm"]["V5"]})):
        entry = h["confirm"][hyp] or (float("nan"), float("nan"))
        for comp, ep in comps.items():
            est, p = ep or (float("nan"), float("nan"))
            rows.append(dict(subset=subset, n_tasks=n, hypothesis=hyp, comparator=comp, estimate=est, p=p,
                             holm_entry_estimate=entry[0], holm_entry_p=entry[1], verdict=h["verdicts"][hyp]))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_args(ap)
    ap.add_argument("--out", default="results/v2/amended")
    a = ap.parse_args(argv)
    if not a.logs and not a.stand_in:
        ap.error("give log directories, or --stand-in for a dry run")
    tasks, clusters, records, _brows, base = load_inputs(a)
    weak = {t.task_id for t in tasks.values() if t.oracle is not None and t.oracle.heldout_passes < 4}
    subsets = [("all", set(tasks))] + ([("without_weak_oracle", set(tasks) - weak)] if weak else [])
    L = ["# CapacityBench v2: spec 15 amended V3 and V4 (prereg Deviations, spec 15 row (a))"]
    if a.stand_in:
        L.append(DRY_RUN.format(", ".join(a.stand_in)))
    rows = []
    for name, keep in subsets:
        h = amended_headlines([r for r in records if r["task_id"] in keep],
                              [r for r in base if r["task_id"] in keep], clusters)
        L += ["", f"## Amended headlines: {name} ({len(keep)} tasks)"] + h["lines"]
        rows += _csv_rows(name, len(keep), h)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    V._write(out / "amended_confirmatory.csv", CSV_COLS, rows)
    (out / "amended_output.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
