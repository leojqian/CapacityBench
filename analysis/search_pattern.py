"""Search-pattern statistic for loadtest samples (Task 10).

Per sample: the ordered valid load_test configs, the share of consecutive pairs differing in exactly
one knob, calls used, and whether the submitted config was one of the tested configs.

Usage: python analysis/search_pattern.py logs/ [--tasks data/tasks.jsonl] [--out results/]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capacitybench import grade as G  # noqa: E402
from capacitybench.schema import KNOBS, Config, TaskSpec  # noqa: E402


def n_differing(a: Config, b: Config) -> int:
    return sum(getattr(a, k) != getattr(b, k) for k in KNOBS)


def sample_stats(configs: list[Config], submitted: Config | None) -> dict:
    pairs = list(zip(configs, configs[1:]))
    return dict(
        calls=len(configs), pairs=len(pairs),
        one_knob_pairs=sum(n_differing(a, b) == 1 for a, b in pairs),
        submitted_tested=None if submitted is None else submitted in configs,
    )


def aggregate(label: str, stats: list[dict]) -> dict:
    pairs = sum(s["pairs"] for s in stats)
    one = sum(s["one_knob_pairs"] for s in stats)
    sub = [s for s in stats if s["submitted_tested"] is not None]
    n = len(stats)
    return dict(
        model=label, n_samples=n, n_with_valid_submission=len(sub),
        mean_calls=sum(s["calls"] for s in stats) / n if n else None,
        pairs=pairs, one_knob_pairs=one, one_knob_share=one / pairs if pairs else None,
        share_submitted_tested=sum(s["submitted_tested"] for s in sub) / len(sub) if sub else None,
        share_submitted_untested=sum(not s["submitted_tested"] for s in sub) / len(sub) if sub else None,
    )


COLS = ["model", "n_samples", "n_with_valid_submission", "mean_calls", "pairs", "one_knob_pairs",
        "one_knob_share", "share_submitted_tested", "share_submitted_untested"]


def _cfg(d) -> Config | None:
    try:
        return Config.model_validate(d)
    except Exception:
        return None


def collect(records: list[dict], tasks: dict[str, TaskSpec]) -> list[tuple[str, dict]]:
    out = []
    for r in records:
        if r["mode"] != "loadtest":
            continue
        cfgs = [c for c in (_cfg(d) for d in r["tool_configs"]) if c is not None]
        sub = None
        if r["answer"] is not None:
            try:
                sub = G.parse_answer(r["answer"], tasks[r["task_id"]]).config
            except G.AnswerError:
                sub = None
        out.append((r["model"], sample_stats(cfgs, sub)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs")
    ap.add_argument("--tasks", default="data/tasks.jsonl")
    ap.add_argument("--out", default="results")
    ap.add_argument("--extra-logs", default=None)
    a = ap.parse_args(argv)
    from _logs import load_samples

    skipped = []
    recs = load_samples(a.logs, skipped_logs=skipped)
    if a.extra_logs:
        extra = load_samples(a.extra_logs, skipped_logs=skipped)
        for r in extra:
            r["model"] += " (post-freeze)"
        recs += extra
    tasks = {t.task_id: t for t in (TaskSpec.model_validate_json(l)
                                    for l in Path(a.tasks).read_text().splitlines() if l.strip())}
    per = collect(recs, tasks)
    models = sorted({m for m, _ in per})
    rows = [aggregate(m, [s for mm, s in per if mm == m]) for m in models]
    rows.append(aggregate("POOLED", [s for _, s in per]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f4 = lambda v: "" if v is None else (f"{v:.4f}" if isinstance(v, float) else v)
    with open(out / "search_pattern.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for r in rows:
            w.writerow([f4(r[c]) for c in COLS])
    pct = lambda v: "-" if v is None else f"{100 * v:.0f}%"
    lines = ["# Search pattern in loadtest mode", "",
             "Valid `load_test` calls only (errors did not consume budget). One-knob share = consecutive call pairs "
             "differing in exactly one of the 7 knobs, pooled over pairs. Submitted-config shares are over samples "
             "with a valid submitted config.", "",
             "| model | samples | mean calls | pairs | one-knob share | submitted was tested | submitted never tested |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['n_samples']} | {f4(r['mean_calls'])} | {r['pairs']} | "
                     f"{pct(r['one_knob_share'])} | {pct(r['share_submitted_tested'])} | {pct(r['share_submitted_untested'])} |")
    if skipped:
        lines += ["", "Incomplete logs excluded: " + "; ".join(f"{m} {md} ({st})" for m, md, st in skipped) + "."]
    (out / "search_pattern.md").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
