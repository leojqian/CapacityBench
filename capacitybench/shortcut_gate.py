"""The pre-registered shortcut family S and its gate statistic Gamma (docs/v2/preregistration.md section 3.1, F1-F4).

Pure functions, no simulation and no LLM. `analysis/v2_report.py` (the scored-set gate) and
`capacitybench/set_diagnostics.py` (the development-draw R5 gate) both import from here, so there is one
definition of the family and of Gamma."""
from __future__ import annotations

import math

import numpy as np

GATE_LIMIT = 0.60  # F2: Gamma <= 0.60
# F1: the family S, in registered order. member -> sources tried in order: ("task", key) reads
# TaskSpec.baselines[key] (zero-call baselines graded at generation), ("csv", name) reads the baselines CSV.
SHORTCUT_FAMILY = (
    ("naive", (("task", "naive"),)),
    ("over_provision", (("task", "over"),)),
    ("heuristic", (("task", "heuristic"),)),
    ("random", (("task", "random"),)),
    ("fixed_template", (("csv", "fixed_template"),)),
    ("reference_rule", (("csv", "reference_rule"),)),
    ("template_probe", (("csv", "template_probe"),)),
    ("template_probe_long", (("csv", "template_probe_long"),)),
    ("constant_loco", (("csv", "constant_loco"), ("csv", "constant"))),
)
MEMBERS = tuple(m for m, _ in SHORTCUT_FAMILY)


def task_baseline_scores(tasks: dict) -> dict[str, dict[str, float]]:
    """F1 zero-call members graded at generation (TaskSpec.baselines, held-out seeds, the task's oracle):
    naive, over, heuristic (`score`) and random (`mean_score` over its registered draws). `tasks`: id -> task."""
    out: dict[str, dict[str, float]] = {"naive": {}, "over": {}, "heuristic": {}, "random": {}}
    for tid, t in tasks.items():
        b = getattr(t, "baselines", None) or {}
        for k in ("naive", "over", "heuristic"):
            if k in b and b[k].get("score") is not None:
                out[k][tid] = float(b[k]["score"])
        if "random" in b and b["random"].get("mean_score") is not None:
            out["random"][tid] = float(b["random"]["mean_score"])
    return out


def family_means(scores: dict[str, dict[str, float]], task_ids) -> dict[str, float]:
    """member -> set-level mean of task scores over `task_ids`, for the members present in `scores`."""
    ids = sorted(task_ids)
    return {m: float(np.mean([scores[m][t] for t in ids])) for m in scores if ids}


def gamma_of(scores: dict[str, dict[str, float]], task_ids) -> tuple[float, str | None]:
    """F2: (Gamma, F*) = the maximum set-level mean over the present members and its arg-max (first in
    `scores` order on a tie). (nan, None) when no member is present."""
    means = family_means(scores, task_ids)
    if not means:
        return float("nan"), None
    fstar = max(means, key=means.get)
    return means[fstar], fstar


def gate_passes(gamma: float, missing) -> bool:
    """F2 and F1: Gamma <= GATE_LIMIT, and no member of S skipped (a skipped member blocks any pass)."""
    return bool(not missing and not math.isnan(gamma) and gamma <= GATE_LIMIT)
