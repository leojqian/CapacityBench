"""Fresh-trace robustness re-grading (no LLM; fail_fast=False, because this is grading).

Scope: every scored log answer with a parseable config (every model, mode and epoch; invalid, missing or
errored answers have no config, score 0 already, and are skipped and counted) and every baseline CSV row
(every baseline, rep and delta). Each config is re-simulated on `n` fresh traces with seeds
`derive_seed(task_id, "robust", i)`, which are disjoint from the task's dev, oracle, validation and held-out
seeds. Identical (task_id, config) pairs are simulated once and the result is shared.

Reported per row: the share of fresh traces on which every target is met (`pass_rate`), the verdict on the
first 5 under pass rules 3/5, 4/5 and 5/5, the 50-trace verdict `pass_fresh` (pass_rate >= 0.8, the same
4/5 fraction as the held-out rule), and `flip` = the held-out 5-trace verdict (`passed`, carried from the
log record or the baseline row) differs from `pass_fresh`. The pass-flip rate is printed per source.

Inputs (either or both):
  --baselines CSV   columns: task_id plus either a `config` JSON column or the seven knob columns
                    (gpu, max_batch_size, wait_ms, min_containers, buffer_containers, max_containers,
                    scaledown_window_s). Any other columns (name, rep, ...) are copied through.
  --logs DIR        Inspect log directory; each scored sample's parsed answer is re-graded.

Usage:
  python analysis/robust_regrade.py --tasks data/v2/tasks.jsonl --baselines results/v2/search_baselines.csv \
      [--logs logs/] [--n 50] [--workers 8] [--allow-extra-log FILE ...] --out results/v2/robust.csv
On v2 content, the logs pass v2_report's checks (one successful log per (model, mode) unless named with
--allow-extra-log, generate config against models_v2.txt) and only the (model, mode)s v2_report admits are
re-graded (v2_report.admit_v2).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from capacitybench.grade import AnswerError, evaluate, parse_answer  # noqa: E402
from capacitybench.schema import KNOBS, Config, TaskSpec, derive_seed  # noqa: E402
from capacitybench.sim import meets  # noqa: E402

ROLE = "robust"
RULES = (3, 4, 5)
FRESH_PASS_RATE = 0.8  # a 50-trace pass: the same 4/5 fraction as the held-out rule


def robust_seeds(task_id: str, n: int) -> list[int]:
    return [derive_seed(task_id, ROLE, i) for i in range(n)]


def regrade(task: TaskSpec, config: Config, n: int = 50) -> dict:
    """Pass rate over n fresh traces plus the first-5 verdict under 3/5, 4/5 and 5/5."""
    res = evaluate(task, config, robust_seeds(task.task_id, n), fail_fast=False)
    ok = [all(meets(task, r).values()) for r in res]
    first5 = sum(ok[:5])
    n_pass = sum(ok)
    return {
        "n": n,
        "n_pass": n_pass,
        "pass_rate": n_pass / n if n else float("nan"),
        "first5_passes": first5,
        "pass_3of5": first5 >= 3,
        "pass_4of5": first5 >= 4,
        "pass_5of5": first5 >= 5,
        "mean_cost_usd": float(np.mean([r.cost_usd for r in res])) if res else float("nan"),
    }


def _row_config(row: dict) -> Config | None:
    """The row's config, or None if it has none (empty `config` and no knob columns)."""
    if row.get("config"):
        d = json.loads(row["config"])
        return Config.model_validate(d.get("config", d))
    if all(row.get(k) not in (None, "") for k in KNOBS):
        return Config.model_validate({k: row[k] for k in KNOBS})
    return None


def _b(x) -> bool:
    return x if isinstance(x, bool) else str(x).strip().lower() in ("true", "1")


def read_baselines(path: str) -> list[dict]:
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        if "passed" not in (rd.fieldnames or []):
            raise ValueError(f"{path}: no `passed` column (found: {', '.join(rd.fieldnames or []) or 'none'})")
        return [dict(r) for r in rd]


def read_log_answers(log_dir: str, tasks: dict[str, TaskSpec], skipped: list | None = None, admit=None) -> list[dict]:
    """Scored answers with a parseable config; the others (no answer, errored, invalid) go to `skipped`.
    `admit` (v2: v2_report.admit_v2) drops the (model, mode)s that v2_report excludes, before anything else."""
    import _logs  # lazy: needs inspect_ai

    out = []
    recs = _logs.load_samples(log_dir)
    for rec in (admit(recs) if admit else recs):
        if rec["task_id"] not in tasks:
            continue
        try:
            if rec.get("answer") is None:
                raise AnswerError("no answer")
            cfg = parse_answer(rec["answer"], tasks[rec["task_id"]]).config
        except AnswerError:  # invalid answers score 0 already; there is no config to re-grade
            if skipped is not None:
                skipped.append(rec)
            continue
        out.append({"task_id": rec["task_id"], "model": rec["model"], "mode": rec["mode"],
                    "epoch": rec["epoch"], "passed": bool(rec["passed"]), "config": cfg.model_dump_json()})
    return out


def _job(args):
    task, config, n = args
    return regrade(task, config, n)


def regrade_rows(rows: list[dict], tasks: dict[str, TaskSpec], n: int, workers: int = 1) -> list[dict]:
    """Re-grade each row's config on n fresh traces, once per distinct (task_id, config); adds the 50-trace
    verdict `pass_fresh` and `flip` (held-out `passed` != `pass_fresh`)."""
    keys = [(r["task_id"], _row_config(r)) for r in rows]
    uniq = list(dict.fromkeys(keys))
    jobs = [(tasks[t], c, n) for t, c in uniq]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            res = list(pool.map(_job, jobs))
    else:
        res = [_job(j) for j in jobs]
    memo = dict(zip(uniq, res))
    out = []
    for r, k in zip(rows, keys):
        g = memo[k]
        fresh = g["pass_rate"] >= FRESH_PASS_RATE
        out.append({**r, **g, "pass_fresh": fresh, "flip": _b(r["passed"]) != fresh})
    return out


def flip_rate(rows: list[dict]) -> float:
    return sum(bool(r["flip"]) for r in rows) / len(rows) if rows else float("nan")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python analysis/robust_regrade.py")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--baselines")
    ap.add_argument("--logs")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="re-grade only the first N answers (smoke test)")
    ap.add_argument("--variant", type=int, default=0, help="prompt variant the logs must carry when --tasks is v2 content")
    ap.add_argument("--allow-extra-log", action="append", default=[], metavar="FILE",
                    help="v2: rerun log accepted as a second successful log of its (model, mode), as in v2_report")
    ap.add_argument("--models-file", default=None, help="v2: models file the logs' generate configs must match "
                                                        "(default models_v2.txt)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not (a.baselines or a.logs):
        ap.error("give --baselines and/or --logs")
    with open(a.tasks) as f:
        tasks = {t.task_id: t for t in (TaskSpec.model_validate_json(l) for l in f if l.strip())}
    admit = None
    if a.logs:
        import v2_report  # lazy: heavy; refuses non-v2 logs when --tasks is a v2 task file
        if v2_report.require_v2_logs([a.logs], a.tasks, a.variant, a.allow_extra_log, a.models_file):
            def admit(recs):  # the (model, mode)s v2_report admits (shared rule), listed on stderr
                kept, adm = v2_report.admit_v2(recs, list(tasks), a.variant, True)
                for r in adm:
                    if not r["admitted"]:
                        print(f"excluded (admission): {r['model']} {r['mode']}: {r['reason']}", file=sys.stderr)
                return kept
    rows: list[dict] = []
    skipped_answers: list = []
    if a.baselines:
        rows += [{"source": "baseline", **r} for r in read_baselines(a.baselines)]
    if a.logs:
        rows += [{"source": "log", **r} for r in read_log_answers(a.logs, tasks, skipped_answers, admit)]
    rows = [r for r in rows if r["task_id"] in tasks]
    no_config = [r for r in rows if _row_config(r) is None]
    rows = [r for r in rows if _row_config(r) is not None][: a.limit]
    out = regrade_rows(rows, tasks, a.n, a.workers)
    fields = list(dict.fromkeys(k for r in out for k in r))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    n_uniq = len({(r["task_id"], _row_config(r)) for r in rows})
    print(f"re-graded {len(out)} answers ({n_uniq} distinct task-config pairs) on {a.n} fresh traces each; "
          f"skipped {len(skipped_answers)} log answers without a config (invalid, missing or errored) and "
          f"{len(no_config)} baseline rows without a config")
    for src in sorted({r["source"] for r in out}):
        rs = [r for r in out if r["source"] == src]
        print(f"{src}: pass-flip rate (5-trace held-out vs pass_rate >= {FRESH_PASS_RATE:g} on {a.n} fresh traces) "
              f"= {flip_rate(rs):.4f} ({sum(bool(r['flip']) for r in rs)} of {len(rs)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
