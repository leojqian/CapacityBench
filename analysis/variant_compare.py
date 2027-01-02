"""Prompt-variant comparison (docs/v2/preregistration.md section 6.2). No LLM; reads Inspect logs only.

The subset is 24 replicate-0 tasks chosen by the balanced rule of section 6.2 (`v2_report.subset_ids_v2`): order
the 12 (traffic shape, profile) pairs lexicographically and keep tightness {0.6, 1.0} for an even pair index,
{0.8, 1.5} for an odd one. Cell and replicate come from the accepted generation-log row: cell
`(slot_index - 400) % 48`, replicate `(slot_index - 400) // 48`. One task per selected non-empty cell (its lowest
accepted replicate), so at most 24 distinct clusters (spec 10). Per variant V in --variant-logs and per (model, mode) present and
admitted in both the variant-0 logs and the variant-V logs:
  - variant_diffs.csv: variant-V minus variant-0 mean score over the subset (epochs averaged within each task),
    with a slot-cluster t interval (24 clusters of one task; `v2_report.paired_diff_dict`, `cluster_t_ci`);
  - variant_tau.csv: per mode, Kendall tau-a between the variant-0 and variant-V orderings of those models by
    mean score on the subset (`v2_report.kendall_tau`: a pair ordered the same way counts +1, the opposite way
    -1, a tie in either ordering 0; divided by the number of pairs).
Each log directory is checked as v2_report checks it (harness, task file, variant, one successful log per
(model, mode) unless --allow-extra-log, generate config against --models-file). Admission is v2_report.admit_v2:
the variant-0 logs are admitted on the full 96-task run (the same decision as the main report), a variant run on
its 24 tasks x 3 epochs; excluded ones are listed in variant_admission.csv. Kendall tau is over the registered
models of the models file only.

Usage:
  python analysis/variant_compare.py logs-v2 --variant-logs 1=logs-v2-variant1 2=logs-v2-variant2 \\
      --tasks data/v2/tasks.jsonl --slots data/v2/generation_log.jsonl --out results/v2/variants
It also writes results/v2/variants/subset_tasks.jsonl (the 24 lines of --tasks, unchanged), the `--tasks` file
of the per-variant v2_report runs.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

import numpy as np  # noqa: E402

import v2_report as V  # noqa: E402

report = V.report


def subset_ids(generation_log) -> list[str]:
    """The balanced subset (at most 24 tasks, one per selected non-empty cell), in cell order (v2_report.subset_ids_v2)."""
    return V.subset_ids_v2(generation_log)


def write_subset(tasks_path, generation_log, out_path) -> int:
    ids = set(subset_ids(generation_log))
    lines = [ln for ln in Path(tasks_path).read_text().splitlines() if ln.strip() and json.loads(ln)["task_id"] in ids]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("".join(ln + "\n" for ln in lines))
    return len(lines)


def variant_rows(base: list[dict], variants: dict[int, list[dict]], task_ids, clusters: dict[str, str],
                 registered=None):
    """(diff rows, tau rows); see the module docstring. Kendall tau is over the `registered` models only (all
    models if None or empty), so a secondary model cannot change it."""
    keep = set(task_ids)
    diffs, taus = [], []
    for v in sorted(variants):
        var = variants[v]
        for mode in sorted({r["mode"] for r in base} | {r["mode"] for r in var}):
            models = sorted({r["model"] for r in base if r["mode"] == mode} & {r["model"] for r in var if r["mode"] == mode})
            m0, mv = [], []
            fam = [m for m in models if not registered or m in registered]
            for m in models:
                a = {t: x for t, x in report.task_means(var, m, mode, "score").items() if t in keep}
                b = {t: x for t, x in report.task_means(base, m, mode, "score").items() if t in keep}
                d = V.paired_diff_dict(a, b)
                mean, lo, hi = V.cluster_t_ci(d, clusters)
                diffs.append(dict(variant=v, model=m, mode=mode, n_tasks=len(d), n_clusters=len(V.cluster_means(d, clusters)),
                                  variant_mean=V._mean(a), base_mean=V._mean(b), diff=mean, ci_lo=lo, ci_hi=hi))
                if m in fam:
                    m0.append(V._mean(b))
                    mv.append(V._mean(a))
            taus.append(dict(variant=v, mode=mode, n_models=len(fam),
                             kendall_tau_a=V.kendall_tau(np.array(m0), np.array(mv)) if len(fam) > 1 else float("nan")))
    return diffs, taus


def _load(d, variant: int, tasks_path, allow: set[str], ids: list[str], epochs: int, models: dict):
    """Records of the subset `ids` from admitted (model, mode)s. Variant 0 (logs-v2) is admitted on the full
    96-task run, as in v2_report, so both analyses admit the same arms; a variant run on its 24 tasks."""
    from _logs import load_samples

    refused = V.check_logs([d], variant, False, tasks_path, allow_extra=allow, models=models)
    if refused:
        raise SystemExit(f"refusing {d} (variant {variant}):\n  " + "\n  ".join(refused))
    kept, adm = V.admit_v2(load_samples(d), ids, variant, True, epochs)
    return [r for r in kept if r["task_id"] in set(ids)], [dict(variant=variant, **r) for r in adm]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base_logs", help="variant-0 log directory (logs-v2)")
    ap.add_argument("--variant-logs", nargs="+", required=True, metavar="V=DIR")
    ap.add_argument("--tasks", default="data/v2/tasks.jsonl")
    ap.add_argument("--slots", default="data/v2/generation_log.jsonl")
    ap.add_argument("--allow-extra-log", action="append", default=[], metavar="FILE")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--models-file", default=V.V2_MODELS_FILE)
    ap.add_argument("--out", default="results/v2/variants")
    a = ap.parse_args(argv)
    spec = {}
    for s in a.variant_logs:
        k, sep, d = s.partition("=")
        if not sep or not k.isdigit() or int(k) == 0:
            ap.error(f"--variant-logs takes V=DIR with V >= 1, got {s!r}")
        spec[int(k)] = d
    from capacitybench import generate_v2 as g2
    from capacitybench import slots as S

    try:
        ids = subset_ids(a.slots)
        sl = S.load_slots(a.slots, base=g2.V2B_SLOT_BASE, n_slots=g2.N_CELLS,  # the v2b cell map (section 6.2)
                          replicates=g2.REPLICATES)
    except ValueError as e:  # a log from another design
        raise SystemExit(f"refusing --slots: {e}")
    clusters = {t: S.cluster_of(t, sl) for t in ids}
    if not ids or len(set(clusters.values())) != len(ids):
        raise SystemExit(f"the variant subset must be one task per selected non-empty cell (section 6.2 rule, at "
                         f"most 24); found {len(ids)} tasks in {len(set(clusters.values()))} clusters")
    allow = set(a.allow_extra_log)
    models = V.load_models_file(a.models_file)
    base, adm = _load(a.base_logs, 0, a.tasks, allow, ids, a.epochs, models)
    variants = {}
    for v, d in sorted(spec.items()):
        variants[v], av = _load(d, v, a.tasks, allow, ids, a.epochs, models)
        adm += av
    fam = set(models["registered"])  # tau over the registered models only (S3); diffs for every admitted model
    diffs, taus = variant_rows(base, variants, ids, clusters, registered=fam)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_subset(a.tasks, a.slots, out / "subset_tasks.jsonl")
    V._write(out / "variant_diffs.csv", ["variant", "model", "mode", "n_tasks", "n_clusters", "variant_mean",
                                         "base_mean", "diff", "ci_lo", "ci_hi"], diffs)
    V._write(out / "variant_tau.csv", ["variant", "mode", "n_models", "kendall_tau_a"], taus)
    V._write(out / "variant_admission.csv", ["variant", "model", "mode", "n_expected", "n_present", "n_infra_errors",
                                             "n_model_errors", "infra_error_rate", "admitted", "reason"], adm)
    with open(out / "variant_tau.csv", newline="") as f:
        for r in csv.DictReader(f):
            print(f"variant {r['variant']} {r['mode']}: Kendall tau-a vs variant 0 = {r['kendall_tau_a']} "
                  f"(n_models={r['n_models']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
