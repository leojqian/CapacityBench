"""Result IO and the plan driver. No Modal import: subprocess and clock are injectable for tests."""
from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from modal_profiling import abort as A
from modal_profiling import plan as P
from modal_profiling import specs as S

ROOT = Path(__file__).resolve().parent.parent
MEASURED_DIR = ROOT / "data" / "measured"
COST_RE = re.compile(r"CB_COST_USD=([0-9.]+)")
LEDGER_PATH = MEASURED_DIR / "spend_ledger.json"
PINNED_DIR = MEASURED_DIR / "pinned"


def ledger_total(path: Path | str = LEDGER_PATH) -> float:
    p = Path(path)
    return float(json.loads(p.read_text())["total_usd"]) if p.exists() else 0.0


def ledger_add(session: str, usd: float, path: Path | str = LEDGER_PATH) -> float:
    """Append a session's reported spend; the running total feeds the $50 rule."""
    p = Path(path)
    doc = json.loads(p.read_text()) if p.exists() else {"total_usd": 0.0, "sessions": []}
    doc["sessions"].append({"session": session, "usd": round(usd, 4), "date": time.strftime("%Y-%m-%d")})
    doc["total_usd"] = round(sum(x["usd"] for x in doc["sessions"]), 4)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1))
    return doc["total_usd"]


def measurement_path(model_key: str, out_dir: Path | str = MEASURED_DIR) -> Path:
    return Path(out_dir) / f"{model_key}.json"


def merge_measurement(path: Path | str, model_key: str, gpu: str, section: str, payload) -> None:
    """Read-merge-write under an exclusive file lock so one process per GPU can share <model>.json.

    section: "containers" / "cold_starts" / "validation" extend a list; "overhead" replaces a dict.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(".lock")
    with open(lock, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        doc = json.loads(path.read_text()) if path.exists() else {}
        m = S.MODELS[model_key]
        doc.setdefault("model", model_key)
        doc.setdefault("hf_id", m["hf_id"])
        doc.setdefault("revision", m["revision"])
        doc.setdefault("dtype", "float16")
        doc.setdefault("software", S.SOFTWARE)
        doc.setdefault("resources", {"cpu": S.CPU_CORES, "memory_mib": S.MEMORY_MIB})
        doc["date"] = time.strftime("%Y-%m-%d")
        g = doc.setdefault("gpus", {}).setdefault(gpu, {"gpu": gpu})
        if section in ("containers", "cold_starts", "validation"):
            g.setdefault(section, []).extend(payload)
        elif section == "overhead":
            g["overhead"] = payload
        else:
            raise ValueError(section)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=1))
        os.replace(tmp, path)


def combo_commands(plan: P.Plan, budget_usd: float) -> list[dict]:
    """One `modal run` command per plan item. Per-item budget = 1.5 x its estimate, capped by the session budget."""
    cmds = []
    for it in plan.items:
        combo_budget = round(min(budget_usd, 1.5 * it.cost_usd() + 0.05), 4)
        out_dir = str(PINNED_DIR if it.region else MEASURED_DIR)
        env = {"CB_GPU": it.gpu, "CB_MODEL": it.model, **({"CB_REGION": it.region} if it.region else {})}
        argv = ["modal", "run", f"modal_profiling/profile_modal.py::{it.kind}", "--budget-usd", str(combo_budget),
                "--out-dir", out_dir]
        if it.kind == "sweep":
            argv += ["--containers", str(it.count)] + (["--dense"] if it.dense else [])
        if it.kind == "cold":
            argv += ["--samples", str(it.count)]
        cmds.append({"item": it, "env": env, "argv": argv})
    return cmds


def post_checks(item: P.Item, out_dir: Path | str = MEASURED_DIR) -> None:
    """Abort rules that read the files a finished item wrote."""
    path = measurement_path(item.model, PINNED_DIR if item.region else out_dir)
    if not path.exists():
        return
    doc = json.loads(path.read_text())
    g = doc.get("gpus", {}).get(item.gpu, {})
    if item.kind == "o3" and g.get("overhead"):
        oh = g["overhead"]
        A.check_overhead(oh["o1_median_ms"], oh.get("o1_iqr_ms", 0.0))
    if item.kind == "sweep":
        A.check_spread([c for c in g.get("containers", []) if not c.get("aborted")], item.gpu)
    if item.kind == "validate":
        failed = [gpu for gpu, d in doc.get("gpus", {}).items()
                  if any(not v.get("ok", True) for v in d.get("validation", []))]
        A.check_validation(failed)


def run_plan(plan: P.Plan, budget_usd: float, run=subprocess.run, teardown=True, log=print,
             out_dir: Path | str = MEASURED_DIR, ledger: Path | str | None = None) -> float:
    """Check the estimate, run each item, charge the reported cost, apply the abort rules.

    The session budget is capped at $15 and the ledger enforces $50 in total. scripts/modal_teardown.sh always
    runs at the end (also after an abort); a failing teardown raises AbortRule.
    Returns this session's reported spend.
    """
    ledger = Path(ledger) if ledger else Path(out_dir) / "spend_ledger.json"
    guard = P.BudgetGuard(budget_usd, prior_total_usd=ledger_total(ledger))
    guard.check_estimate(plan)
    log(f"plan '{plan.name}': estimated ${plan.cost_usd():.2f} of ${budget_usd:.2f}; prior total ${guard.prior_total_usd:.2f}")
    try:
        for c in combo_commands(plan, budget_usd):
            it = c["item"]
            if guard.remaining_usd() <= 0:
                raise P.BudgetExceeded("budget exhausted")
            log(f"run {it.kind} {it.gpu} {it.model}")
            timeout = S.A100_SCHEDULE_TIMEOUT_S + 7200 if it.gpu.startswith("A100") else None
            try:
                res = run(c["argv"], env={**os.environ, **c["env"]}, capture_output=True, text=True, cwd=ROOT,
                          **({"timeout": timeout} if timeout else {}))
            except subprocess.TimeoutExpired:
                A.check_scheduled(it.gpu, False)
                raise
            out = (res.stdout or "") + (res.stderr or "")
            m = COST_RE.findall(out)
            reported = float(m[-1]) if m else it.cost_usd()  # no report: assume the estimate
            guard.charge(it.gpu, reported / P.price_per_s(it.gpu, it.region_mult), it.region_mult)
            if res.returncode != 0:
                A.check_scheduled(it.gpu, False)
                raise RuntimeError(f"{it.kind} {it.gpu} {it.model} failed (rc={res.returncode})")
            post_checks(it, out_dir)
    finally:
        ledger_add(plan.name, guard.spent_usd, ledger)
        if teardown:
            td = run(["bash", str(ROOT / "scripts" / "modal_teardown.sh")], capture_output=True, text=True, cwd=ROOT)
            A.check_teardown(td.returncode, (td.stdout or "") + (td.stderr or ""))
    return guard.spent_usd
