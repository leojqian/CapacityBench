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
TIERC_DIR = MEASURED_DIR / S.TIERC_DIR  # tier (c): its own measured file, never the B1.8a one
TIERC_PROFILES = ROOT / S.TIERC_PROFILES  # the rebuilt profile (registered sha256); tier (c) never builds profiles


def ledger_total(path: Path | str | None = None) -> float:
    p = Path(path if path is not None else LEDGER_PATH)  # read at call time, so tests can point it at a temp ledger
    return float(json.loads(p.read_text())["total_usd"]) if p.exists() else 0.0


def ledger_add(session: str, usd: float, path: Path | str = LEDGER_PATH) -> float:
    """Append spend under a file lock; the running total feeds the total-cap rule (specs.TOTAL_CAP_USD). Every spending path calls this.
    Atomic like merge_measurement: a temp file in the same directory, then os.replace, so an interruption, kill or full
    disk mid-write leaves the previous ledger intact."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p.with_suffix(".lock"), "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        doc = json.loads(p.read_text()) if p.exists() else {"total_usd": 0.0, "sessions": []}
        doc["sessions"].append({"session": session, "usd": round(usd, 4), "date": time.strftime("%Y-%m-%d")})
        doc["total_usd"] = round(sum(x["usd"] for x in doc["sessions"]), 4)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=1))
        os.replace(tmp, p)
    return doc["total_usd"]


def ledger_session_total(name: str, path: Path | str = LEDGER_PATH) -> float:
    p = Path(path)
    if not p.exists():
        return 0.0
    return sum(x["usd"] for x in json.loads(p.read_text())["sessions"] if x["session"] == name)


def item_done(it: P.Item, out_dir: Path | str = MEASURED_DIR) -> bool:
    """Is this plan item's record already in the measured file, complete enough to skip on --resume?"""
    if it.kind == "gap":
        p = Path(out_dir) / gap_file()
        return p.exists() and len(json.loads(p.read_text()).get("cells", [])) >= S.GAP_CELLS
    if it.kind in ("probe_inputplane", "waitprobe"):
        return (Path(out_dir) / (S.INPUTPLANE_FILE if it.kind == "probe_inputplane" else S.WAITPROBE_FILE)).exists()
    path = measurement_path(it.model, Path(out_dir) / "pinned" if it.region else out_dir)
    if not path.exists():
        return False
    g = json.loads(path.read_text()).get("gpus", {}).get(it.gpu, {})
    if it.kind == "o3":
        oh = g.get("overhead") or {}
        if it.pin and (oh.get("o3") or {}).get("pinned_region") != it.pin:
            return False  # an unpinned (or other-region) O3 does not answer a pinned step
        return "o1_modal" in oh and bool((oh.get("o3") or {}).get("verdict"))  # needs the in-Modal O1 (and a finished O3)
    if it.kind == "sweep":
        return len(g.get("containers", [])) >= it.count  # an aborted container is kept and counts as done
    if it.kind == "cold":
        return len(g.get("cold_starts", [])) >= it.count
    if it.b18a or it.kind == "tierc":  # the container it names has its own protocol's 660 s load phases recorded
        loads = {v.get("load") for v in g.get("validation", []) if v.get("protocol") == it.protocol  # (a stored
                 and v.get("container_index") == it.container_index and v.get("duration_s") == S.B18A_PHASE_S}
        return set(_item_loads(it)) <= loads  # exclusion record counts)
    if it.kind == "validate":
        val = [v for v in g.get("validation", []) if not it.pin or v.get("pinned_region") == it.pin]
        return len(val) >= len(S.VALIDATION_LOADS)
    return False


def resume_plan(plan: P.Plan, out_dir: Path | str, ledger: Path | str) -> tuple[P.Plan, float]:
    """The plan without finished items, and what this session (same plan name) already spent in the ledger."""
    left = [it for it in plan.items if not item_done(it, out_dir)]
    return P.Plan(plan.name, left, plan.planned_k), ledger_session_total(plan.name, ledger)


def record_spend(kind: str, gpu: str, model: str, usd: float, out_dir: Path | str, session: str | None = None,
                 ledger: Path | str | None = None) -> None:
    """Entrypoint side: when run by hand (not by the driver), log this run's spend to the ledger itself. Ruling L-4: a
    manual B1.8a run passes session "b18a" and the ledger its cap check read, so b18a_spent_usd counts it."""
    if os.environ.get("CB_DRIVER") != "1":
        ledger_add(session or f"manual-{kind}-{gpu}-{model}", usd, ledger or Path(out_dir) / "spend_ledger.json")


def check_model_record(rec: dict, model_key: str) -> None:
    """A container must report the model it actually measured; env vars do not reach containers by themselves."""
    m = S.MODELS[model_key]
    if (rec.get("model_key"), rec.get("hf_id"), rec.get("revision")) != (model_key, m["hf_id"], m["revision"]):
        raise ValueError(f"container measured {rec.get('model_key')} but {model_key} was requested")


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


PROFILES_PATH = ROOT / "data" / "v2" / "profiles_measured.json"
SCHEDULE_MARKER = "CB_SCHEDULE_TIMEOUT=1"
PREEMPTION_MARKER = "Container terminated due to preemption"  # Modal's line when it takes a GPU back (spec 04)
GAP_FILE = "gap_probe.json"


def gap_file() -> str:
    """gap_probe.json for the default us-east driver, gap_probe_<region>.json otherwise (never overwrites the baseline)."""
    return GAP_FILE if S.GAP_DRIVER_REGION == "us-east" else f"gap_probe_{S.GAP_DRIVER_REGION}.json"
S_SKIP_NAME = "skipped_steps.json"


def _item_loads(it: P.Item) -> tuple:
    """The load phases a B1.8a or tier (c) item records: one for a tier (c) B = 4 item, both otherwise."""
    return (S.TIERC_B4_LOAD,) if it.protocol == S.TIERC_B4_PROTOCOL else S.VALIDATION_LOADS


def item_command(it: P.Item, budget: float, profiles_path: Path | str = PROFILES_PATH,
                 base_dir: Path | str = MEASURED_DIR, ledger: Path | str | None = None) -> dict:
    out_dir = str(Path(base_dir) / "pinned" if it.region else base_dir)
    env = {"CB_DRIVER": "1"} if it.kind in P.CPU_KINDS else {"CB_GPU": it.gpu, "CB_MODEL": it.model, "CB_DRIVER": "1", **({"CB_REGION": it.region} if it.region else {}),
           **({"CB_OVERHEAD_REGION": it.pin} if it.pin else {})}
    if it.kind == "tierc":  # the shared ledger (the total cap and the tierc session read it), never out_dir's
        ledger = Path(ledger) if ledger else LEDGER_PATH
        if ledger.resolve() == (Path(out_dir) / "spend_ledger.json").resolve():
            if Path(out_dir).resolve() == MEASURED_DIR.resolve():  # the ledger is right: the out dir is not
                raise ValueError(f"tier (c) writes to its own out dir ({TIERC_DIR}), never the out dir {out_dir}, "
                                 "the B1.8a measured directory")
            raise ValueError(f"tier (c) books to the shared ledger, not {ledger}")
        if os.environ.get("CB_SESSION_ID"):
            env["CB_SESSION_ID"] = os.environ["CB_SESSION_ID"]
    if ledger:  # shared ledger when the run writes to its own out dir (region experiment)
        env["CB_LEDGER"] = str(ledger)
    argv = ["modal", "run", f"modal_profiling/profile_modal.py::{it.kind}", "--budget-usd", str(round(budget, 4)),
            "--out-dir", out_dir]
    if it.kind == "sweep":
        argv += ["--containers", str(it.count)] + (["--dense"] if it.dense else [])
    if it.kind == "cold":
        argv += ["--samples", str(it.count)]
    if it.kind == "validate":
        argv += ["--profiles", str(profiles_path)]
    if it.b18a:
        argv += ["--container-index", str(it.container_index)]
    if it.kind == "tierc":  # always the rebuilt profile (the entrypoint checks its sha256)
        argv += ["--profiles", str(TIERC_PROFILES), "--container-index", str(it.container_index),
                 "--variant", "b4" if it.protocol == S.TIERC_B4_PROTOCOL else "pair", "--first-load", str(it.first_load)]
    return {"item": it, "env": env, "argv": argv}


def item_budget(it: P.Item, session_budget: float, remaining: float | None = None) -> float:
    """1.5 x the item's estimate, never more than the session budget or what the session has left. A tier (c) item
    gets at least tierc_min_budget_usd, so its wall limit covers its child (ruling R18)."""
    b = 1.5 * it.cost_usd() + 0.05
    b = min(session_budget, max(b, tierc_min_budget_usd(it)) if it.kind == "tierc" else b)
    if remaining is None:
        return b
    if it.kind == "sweep":  # hold back deadline overrun (2 x 300 s of GPU time) so the session cap stays hard
        remaining -= S.SWEEP_OVERRUN_RESERVE_S * P.price_per_s(it.gpu, it.region_mult)
    return min(b, max(0.0, remaining))


def combo_commands(plan: P.Plan, budget_usd: float, profiles_path: Path | str = PROFILES_PATH,
                   base_dir: Path | str = MEASURED_DIR, ledger: Path | str | None = None) -> list[dict]:
    """The commands as planned up front (dry run); run_plan recomputes each budget from what is left."""
    return [item_command(it, item_budget(it, budget_usd), profiles_path, base_dir, ledger) for it in plan.items]


def seed_out_dir(out_dir: Path | str, from_dir: Path | str = MEASURED_DIR) -> None:
    """Copy the baseline measurement files into a separate out dir (never the other way), so a run there can build
    and validate against the baseline sweeps without touching the tracked baseline files."""
    import shutil

    out_dir, from_dir = Path(out_dir), Path(from_dir)
    if out_dir.resolve() == from_dir.resolve():
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in from_dir.glob("*.json"):
        if f.name not in ("spend_ledger.json", S_SKIP_NAME) and not (out_dir / f.name).exists():
            shutil.copy2(f, out_dir / f.name)


def build_validation_profiles(gpu: str, out_dir: Path | str, profiles_path: Path | str) -> None:
    """Build the profile file in-process from the measured records before a validate step (no stale or missing file)."""
    from modal_profiling import build_profiles as BP

    out = BP.build_all(Path(out_dir))  # every measured GPU: the file must never shrink to the GPU being validated
    if gpu not in out.get("rerank-std", {}).get("gpus", {}):
        why = out.get("rerank-std", {}).get("skipped_gpus", {}).get(gpu, "no measured record")
        raise RuntimeError(f"cannot validate {gpu}: no rerank-std table could be built from {out_dir} ({why})")
    Path(profiles_path).parent.mkdir(parents=True, exist_ok=True)
    Path(profiles_path).write_text(json.dumps(out, indent=1) + "\n")


def post_checks(item: P.Item, out_dir: Path | str = MEASURED_DIR) -> None:
    """Abort rules that read the files a finished item wrote."""
    if item.kind in P.CPU_KINDS:
        return
    path = measurement_path(item.model, Path(out_dir) / "pinned" if item.region else out_dir)
    if not path.exists():
        return
    doc = json.loads(path.read_text())
    g = doc.get("gpus", {}).get(item.gpu, {})
    if item.kind == "o3" and g.get("overhead"):
        oh = g["overhead"]
        A.check_overhead(oh["o1_median_ms"], oh.get("o1_iqr_ms", 0.0), pinned=bool(item.pin))
    if item.kind == "sweep":
        A.check_spread([c for c in g.get("containers", []) if not c.get("aborted")], item.gpu)
    if item.kind == "tierc":  # tier (c): the run-time step and its stops; never r, no NONEQUIV abort, no top-up
        tierc_stop_checks(path)
        return
    if item.kind == "validate":  # B1.8a states per condition and GPU; only NONEQUIV on 2+ GPUs aborts
        if item.b18a:  # (check_validation_analysis skips B1.8a records)
            b18a_stop_checks(path)
            return
        A.check_validation_analysis(item.gpu, g.get("validation", [])[-len(S.VALIDATION_LOADS):])  # legacy runs only
        _b18a_verdict_checks(path, doc)


def b18a_stop_checks(path: Path | str) -> None:
    """The B1.8a stop checks on the measured file: analyse what is pending (analyse_b18a), then the analysis-error stop
    and the 2-GPU NONEQUIV abort, each recorded as a stop (record_b18a_stop) before A.AbortRule is raised. post_checks
    runs them after every B1.8a item, and run_plan at the start of a B1.8a session, so records stored by a session
    that crashed before its post_checks are checked before anything is bought."""
    path = Path(path)
    analyse_b18a(path, require_exact=True)  # addendum 3: pilot records live in the pilot file
    _b18a_verdict_checks(path, json.loads(path.read_text()))


def _b18a_verdict_checks(path: Path, doc: dict) -> None:
    from modal_profiling import validate as V

    session = [{**e, "gpu": gpu} for gpu, x in doc.get("gpus", {}).items() for e in x.get("validation", [])
               if e.get("protocol") == S.B18A_PROTOCOL]
    try:
        A.check_analysis_errors(session)
    except A.AbortRule:
        record_b18a_stop(path, {"reason": "analysis_errors", "containers": A.analysis_error_containers(session)})
        raise
    cv = V.condition_verdicts(doc)
    print(json.dumps({k: {f: c[f] for f in ("state", "state_reason", "k", "planned_k", "verdict", "mean_log_ratio",
                                           "interval", "noneq_interval", "excluded_reasons")}
                      for k, c in cv.items()}, indent=1))
    noneq = sorted({c["gpu"] for c in cv.values() if c["state"] == "NONEQUIV"})
    try:
        A.check_validation(noneq)
    except A.AbortRule:  # the 2-GPU NONEQUIV abort stops the session: no top-up can run after it
        record_b18a_stop(path, {"reason": "nonequiv_abort", "gpus": noneq})
        raise


def record_b18a_stop(path: Path | str, stop: dict, protocol: str = S.B18A_PROTOCOL) -> None:
    """Write the B1.8a stop record (validate.STOP_KEY) into the measured file, under its lock: the analysis-error
    stop, the 2-GPU NONEQUIV abort, the runtime-failure stop, and the $60 budget stop of the launch command (reason
    "budget") all use it. It stores `last_index`, each GPU's last B1.8a container_index at the
    stop: condition_verdicts judges a stopped doc only on the containers up to it, so a container recorded later never
    counts. From then on every condition short of its planned k is FAIL ("stopped_short"), one awaiting a top-up FAIL
    ("stopped_awaiting_topup"), and run_plan refuses every B1.8a item. The first stop stands: a later call keeps it.
    `protocol`: whose records `last_index` is taken over (tier (c): the pair records only, never B = 4)."""
    from modal_profiling import validate as V

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        doc = json.loads(path.read_text()) if path.exists() else {}  # a budget stop can precede any record
        if doc.get(V.STOP_KEY):
            return
        last = {}
        for gpu, g in doc.get("gpus", {}).items():
            idx = [e["container_index"] for e in g.get("validation", [])
                   if e.get("protocol") == protocol and isinstance(e.get("container_index"), int)]
            if idx:
                last[gpu] = max(idx)
        doc[V.STOP_KEY] = {**stop, "last_index": last}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=1))
        os.replace(tmp, path)


def record_b18a_topup(path: Path | str, decision: dict) -> None:
    """Store the B1.8a top-up decision (validate.topup_plan's result) under validate.TOPUP_KEY in the measured file,
    under its lock. The decision is made once: if one is already stored, it stands and `decision` is dropped."""
    from modal_profiling import validate as V

    path = Path(path)
    with open(path.with_suffix(".lock"), "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        doc = json.loads(path.read_text())
        if doc.get(V.TOPUP_KEY):
            return
        doc[V.TOPUP_KEY] = decision
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=1))
        os.replace(tmp, path)


B18A_SESSIONS = ("b18a", "b18a-topup")  # the ledger session names of B1.8a spend (plan.b18a_plan, b18a_topup_plan)


B18A_PILOT_FILE = "b18a_pilot.json"  # addendum 3: the pilot's records, moved unchanged out of the primary file


def b18a_stored_usd(measured: Path | str) -> float:
    """Booked cost (plan.b18a_item(...).cost_usd()) of every B1.8a container with stored phase records in the primary
    measured file and in the pilot file next to it (B18A_PILOT_FILE, addendum 3), each container of each file once.
    Exclusion stubs (record_b18a_exclusion: no phase data, no "where") count 0."""
    total = 0.0
    for p in (Path(measured), Path(measured).parent / B18A_PILOT_FILE):
        doc = json.loads(p.read_text()) if p.exists() else {}
        seen = {(gpu, e["container_index"]) for gpu, g in doc.get("gpus", {}).items() for e in g.get("validation", [])
                if e.get("protocol") == S.B18A_PROTOCOL and isinstance(e.get("container_index"), int) and "where" in e}
        total += sum(P.b18a_item(gpu, ci).cost_usd() for gpu, ci in sorted(seen))
    return total


def b18a_spent_usd(ledger: Path | str, session_spent: float = 0.0, measured: Path | str | None = None) -> float:
    """Billed B1.8a spend: the larger of the ledger totals of the B1.8a sessions and the booked cost of the containers
    stored in the primary measured file (b18a_stored_usd; `measured` defaults to the one next to the ledger), plus
    `session_spent`, this session's spend since it read them. The stored sum covers a session killed before its
    ledger write (SIGKILL, power loss), up to the item in flight."""
    led = sum(ledger_session_total(n, ledger) for n in B18A_SESSIONS)
    m = measured if measured is not None else measurement_path(S.PRIMARY_MODEL, Path(ledger).parent)
    return max(led, b18a_stored_usd(m)) + float(session_spent)


def b18a_budget_ok(it: P.Item, spent_usd: float) -> bool:
    """Does the item's booked cost (price sheet, 1700 billed seconds) keep billed B1.8a spend within the $60 cap?"""
    return spent_usd + it.cost_usd() <= S.B18A_BUDGET_USD


def tierc_stored_usd(measured: Path | str) -> float:
    """Booked cost (plan.tierc_item / tierc_b4_item(...).cost_usd()) of every tier (c) container, pair and B = 4,
    with stored phase records ("where") in the tier (c) measured file, each plan.tierc_id once. Exclusion stubs count 0."""
    p = Path(measured)
    doc = json.loads(p.read_text()) if p.exists() else {}
    seen = {(e["protocol"], gpu, e["container_index"]) for gpu, g in doc.get("gpus", {}).items()
            for e in g.get("validation", []) if e.get("protocol") in (S.TIERC_PROTOCOL, S.TIERC_B4_PROTOCOL)
            and isinstance(e.get("container_index"), int) and "where" in e}
    return sum((P.tierc_b4_item(gpu, ci) if proto == S.TIERC_B4_PROTOCOL else P.tierc_item(gpu, ci)).cost_usd()
               for proto, gpu, ci in sorted(seen))


def tierc_spent_usd(ledger: Path | str, session_spent: float = 0.0, measured: Path | str | None = None) -> float:
    """Billed tier (c) spend, as b18a_spent_usd: the larger of the ledger's "tierc" session total and the booked cost
    of the stored tier (c) containers (`measured` defaults to TIERC_DIR's file), plus `session_spent`."""
    m = measured if measured is not None else measurement_path(S.PRIMARY_MODEL, TIERC_DIR)
    return max(ledger_session_total(S.TIERC_SESSION, ledger), tierc_stored_usd(m)) + float(session_spent)


def tierc_budget_ok(it: P.Item, spent_usd: float) -> bool:
    """Does the item's booked cost keep billed tier (c) spend within the $77 cap (B = 4 items count; ruling R12)?"""
    return spent_usd + it.cost_usd() <= S.TIERC_BUDGET_USD


def _refuse_after_b18a_stop(out_dir: Path | str, protocol: str = S.B18A_PROTOCOL) -> None:
    """No B1.8a item runs once the measured file holds a stop record (validate.STOP_KEY): the stop is final.
    `protocol` names whose measured file it is in the message (tier (c): its own dir, S.TIERC_PROTOCOL)."""
    from modal_profiling import validate as V

    path = measurement_path(S.PRIMARY_MODEL, out_dir)
    stop = json.loads(path.read_text()).get(V.STOP_KEY) if path.exists() else None
    if stop:
        raise RuntimeError(f"{protocol} is stopped ({stop.get('reason')}, recorded in {path.name}): no {protocol} item "
                           "may run")


def _wall_rate(it: P.Item) -> float:
    """Worst-case spend rate: GPU price at the item's region multiplier + the CPU driver (1.75x when pinned)."""
    rate = 0.0
    if it.kind not in P.CPU_KINDS:
        rate += P.price_per_s(it.gpu, it.region_mult)
    if it.kind in ("o3", "validate", "tierc") + P.CPU_KINDS:
        rate += P.driver_price_per_s() * (S.REGION_MULT_PINNED if (it.pin or it.region or it.kind in P.CPU_KINDS) else 1.0)
    return rate


def item_wall_limit_s(it: P.Item, budget: float) -> float:
    """Wall-clock limit for one child: the queue allowance (not billed) + the budget at the worst-case spend rate."""
    queue = 2 * S.A100_SCHEDULE_TIMEOUT_S if it.kind == "sweep" else S.SCHEDULE_TIMEOUT_S
    return queue + budget / _wall_rate(it)


def b18a_min_budget_usd(it: P.Item) -> float:
    """Smallest item budget whose wall limit still covers the B1.8a child: the probe (under the queue allowance), the
    CPU driver's own start, and the driver's Modal timeout, plus a fixed margin (specs.B18A_WALL_MARGIN_S), so Modal's
    timeout always fires before the wall limit. It decides only whether an item launches, never what it is billed."""
    return (S.B18A_DRIVER_START_S + S.B18A_DRIVER_TIMEOUT_S + S.B18A_WALL_MARGIN_S) * _wall_rate(it)


def tierc_min_budget_usd(it: P.Item) -> float:
    """b18a_min_budget_usd for a tier (c) item: the B = 4 item's driver has its own, shorter Modal timeout."""
    t = S.TIERC_B4_DRIVER_TIMEOUT_S if it.protocol == S.TIERC_B4_PROTOCOL else S.B18A_DRIVER_TIMEOUT_S
    return (S.B18A_DRIVER_START_S + t + S.B18A_WALL_MARGIN_S) * _wall_rate(it)


def _min_budget_usd(it: P.Item) -> float:
    """The minimum budget of a registered item: tierc_min_budget_usd for tier (c), b18a_min_budget_usd for B1.8a."""
    return tierc_min_budget_usd(it) if it.kind == "tierc" else b18a_min_budget_usd(it)


def record_b18a_exclusion(it: P.Item, reason: str, detail: str, out_dir: Path | str) -> None:
    """A B1.8a container that recorded no load phase (schedule timeout, crash): one excluded record per load, so the
    container counts as run (item_done) and excluded with a registered cause, and its replacement is scheduled."""
    if reason not in S.B18A_REASONS:
        raise ValueError(f"{reason!r} is not a registered exclusion cause {S.B18A_REASONS}")
    recs = [{"protocol": it.protocol, "container_index": it.container_index, "run_index": it.container_index,
             "load": ld, "duration_s": S.B18A_PHASE_S, "pinned_region": it.pin or None, "ok": None, "excluded": True,
             "reason": reason, "detail": detail, "date": time.strftime("%Y-%m-%d")} for ld in _item_loads(it)]
    if it.kind == "tierc":  # ruling R21: no live-sim key on a tier (c) record
        for r in recs:
            del r["ok"]
    merge_measurement(measurement_path(it.model, out_dir), it.model, it.gpu, "validation", recs)


def _b18a_host(e: dict) -> str:
    return ",".join(((e.get("where") or {}).get("fixed") or {}).get("container_ids") or [])


def analyse_b18a(path: Path | str, require_exact: bool = False, protocol: str = S.B18A_PROTOCOL) -> int:
    """Run the B1.8 analysis (validate.apply_b18) on every B1.8a record still pending it, under the file lock, after
    the child has exited: the entrypoint stores B1.8a runs unanalysed so the GPU container is not kept up (and billed,
    scaledown_window 300 s) while the paired bootstrap runs. Each record is analysed with the other load phase of its
    container (same GPU and container_index), on which its PIT is cross-fitted. An analysis error is stored as
    `b18_error`, as the entrypoint did. Before that, a record whose host's nvidia-smi name (host.fp_before.name) is
    not its GPU (validate.gpu_name_matches) is excluded with reason wrong_gpu, so its r is never computed and the
    container is replaced once; a record without the name is flagged (`gpu_name_missing`) and analysed. Likewise a
    record whose batch sizes do not sum to the requests the client sent (`n`; and `requests`, when stored, holds n rows) is excluded
    with reason count_mismatch (deviation 2026-12-26), together with its container's other unanalysed load phase (same
    container_index and host); a stored analysis error on such a record is kept as `superseded_b18_error`, so the
    analysis-error stop does not count it. Exact records (addendum 3, validate.is_exact) are reconciled by their rows
    only (duplicate executions make the batches hold more than n, and are kept); a phase of one served by more than
    one container (`container_ids`) is excluded with reason container_change, with its sibling phase.
    A run whose probe and phases were served by more than one container (`where.fixed.container_ids`) is excluded
    with reason container_change too. require_exact (the runner's primary file): a pending record, or any B1.8a
    record with batches, without exact attribution raises. Returns the number
    of records analysed or excluded.

    protocol S.TIERC_PROTOCOL or S.TIERC_B4_PROTOCOL: the same exclusions on that protocol's records, then a GPU
    region other than us-west (reason region), and no r: a record is pending until it has a `tierc_check`, and its
    step is tierc.check_record (exact attribution and the clock check); an error is stored as `b18_error` alone.
    validate.apply_b18 is never called on a tier (c) record (ruling R6)."""
    from modal_profiling import validate as V

    if protocol not in (S.B18A_PROTOCOL, S.TIERC_PROTOCOL, S.TIERC_B4_PROTOCOL):
        raise ValueError(f"{protocol!r} is not B1.8a or a tier (c) protocol")
    is_tc = protocol != S.B18A_PROTOCOL
    done = "tierc_check" if is_tc else "paired"
    path = Path(path)
    if not path.exists():
        return 0
    n = 0
    with open(path.with_suffix(".lock"), "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        doc = json.loads(path.read_text())
        for gpu, g in doc.get("gpus", {}).items():  # count_mismatch, wrong_gpu: decided before r, like every cause
            pending = [e for e in g.get("validation", [])
                       if e.get("protocol") == protocol and not e.get("excluded") and done not in e]
            stored = [e for e in g.get("validation", []) if e.get("protocol") == protocol and "batches" in e]
            if require_exact and any(not V.is_exact(e) for e in pending + stored):
                raise RuntimeError(f"{gpu}: a {protocol} record in {path.name} lacks exact attribution "
                                   "(addendum 3)" + ("" if is_tc else ": pilot records belong in the pilot file"))
            moved = set()  # (container_index, host) of a phase served by two containers (exact records)
            for e in pending:
                run_ids = ((e.get("where") or {}).get("fixed") or {}).get("container_ids") or []
                if V.is_exact(e) and len(e.get("container_ids") or []) > 1:
                    e.update(excluded=True, reason="container_change",
                             detail=f"served by containers {e['container_ids']}: batch ids and clocks do not continue")
                    moved.add((e.get("container_index"), _b18a_host(e)))
                elif V.is_exact(e) and len(run_ids) > 1:  # probe and phases on different containers: the GPU check,
                    e.update(excluded=True, reason="container_change",  # cal_ms and start-up table describe another
                             detail=f"the run (probe and both phases) was served by containers {run_ids}")
                    moved.add((e.get("container_index"), _b18a_host(e)))
            for e in pending:
                if not e.get("excluded") and (e.get("container_index"), _b18a_host(e)) in moved:
                    e.update(excluded=True, reason="container_change",
                             detail="the other load phase of this container was served by more than one container")
            bad = set()  # (container_index, host) of a phase whose counts do not reconcile: the whole container goes
            for e in pending:
                sent = e.get("n")
                if sent is None or "batches" not in e or e.get("excluded"):
                    continue
                served = sum(int(b[2]) for b in e["batches"])
                rows = len(e["requests"]) if "requests" in e else sent  # records without rows: batches only
                if V.is_exact(e):
                    served = sent  # duplicates are kept and reported (validate.exact_line), never a mismatch
                if served != sent or rows != sent:
                    e.update(excluded=True, reason="count_mismatch",
                             detail=f"the container's batches hold {served} requests and the client stored "
                                    f"{rows} rows; the client sent {sent}")
                    bad.add((e.get("container_index"), _b18a_host(e)))
            for e in pending:  # the container's other unanalysed load phase: excluded with it, never analysed
                if not e.get("excluded") and (e.get("container_index"), _b18a_host(e)) in bad:
                    e.update(excluded=True, reason="count_mismatch",
                             detail="the other load phase of this container does not reconcile its request counts")
            for e in pending:
                if e.get("reason") in ("count_mismatch", "container_change"):
                    if "b18_error" in e:
                        e["superseded_b18_error"] = e.pop("b18_error")
                    n += 1
            for e in pending:
                if e.get("excluded") or "b18_error" in e:
                    continue
                name = ((e.get("host") or {}).get("fp_before") or {}).get("name")
                if not name:
                    e["gpu_name_missing"] = True
                elif not V.gpu_name_matches(gpu, name):
                    e.update(excluded=True, reason="wrong_gpu", detail=f"nvidia-smi name {name!r}, planned {gpu}")
                    n += 1
            for e in pending if is_tc else ():  # B1.8a reads the region in validate.b18a_containers; tier (c)
                if not e.get("excluded") and "b18_error" not in e and V._run_region(e) != S.B18A_REGION:  # stores it
                    e.update(excluded=True, reason="region", detail=f"recorded GPU region {V._run_region(e)}")
                    n += 1
        for g in doc.get("gpus", {}).values():
            # a load phase is keyed by container_index and host (a resumed container reruns on a new host, its stale
            # partial phase staying stored); two records of one key are never resolved silently
            phases = {}
            for e in g.get("validation", []):
                if e.get("protocol") == protocol and not e.get("excluded") and e.get("container_index") is not None:
                    key = (e["container_index"], _b18a_host(e), e.get("load"))
                    if key in phases:
                        raise ValueError(f"two {protocol} records of container {key[0]} load {key[2]} on host "
                                         f"{key[1] or '(none)'} in {path}")
                    phases[key] = e
            for e in g.get("validation", []):
                if (e.get("protocol") != protocol or e.get("excluded") or done in e or "b18_error" in e):
                    continue
                if is_tc:  # the run-time step only: attribution and the clock check, never r
                    from modal_profiling import tierc as TC

                    try:
                        TC.check_record(e)
                    except Exception as ex:  # never lose a paid record; counted by check_analysis_errors
                        e["b18_error"] = repr(ex)
                    n += 1
                    continue
                other = next((phases.get((e.get("container_index"), _b18a_host(e), ld)) for ld in S.VALIDATION_LOADS
                              if ld != e.get("load") and e.get("container_index") is not None), None)
                try:
                    V.apply_b18(e, other=other)  # the PIT is cross-fitted on the container's other load phase
                except Exception as ex:  # never lose a paid record: no paired result, counted by check_analysis_errors
                    e["ok_point"], e["ok"], e["b18_error"] = e.get("ok_point", e.get("ok")), None, repr(ex)
                n += 1
        if n:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(doc, indent=1))
            os.replace(tmp, path)
    return n


def tierc_stop_checks(path: Path | str) -> None:
    """The tier (c) stop checks on its measured file: the run-time step for both protocols (analyse_b18a, exact
    attribution required), a count per GPU of usable, excluded, error and pending containers (never r), then the
    analysis-error stop over the pair records only, recorded as a stop before A.AbortRule is raised. There is no
    NONEQUIV abort and no top-up (ruling R6), and B = 4 errors never stop the run."""
    path = Path(path)
    if not path.exists():
        return
    from modal_profiling import tierc as TC
    from modal_profiling import validate as V

    for proto in (S.TIERC_PROTOCOL, S.TIERC_B4_PROTOCOL):
        analyse_b18a(path, True, proto)
    doc = json.loads(path.read_text())
    counts = {}
    for proto in (S.TIERC_PROTOCOL, S.TIERC_B4_PROTOCOL):
        view = TC.b18a_view(doc, proto)
        counts[proto] = {}
        for gpu in view.get("gpus", {}):
            st = [c["status"] for c in V.b18a_containers(view, gpu).values()]
            if st:
                counts[proto][gpu] = {k: st.count(k) for k in ("usable", "excluded", "error", "pending")}
    print(json.dumps(counts))
    session = [{**e, "gpu": gpu} for gpu, x in doc.get("gpus", {}).items() for e in x.get("validation", [])
               if e.get("protocol") == S.TIERC_PROTOCOL]
    try:
        A.check_analysis_errors(session)
    except A.AbortRule:
        record_b18a_stop(path, {"reason": "analysis_errors", "containers": A.analysis_error_containers(session)},
                         protocol=S.TIERC_PROTOCOL)
        raise


def record_tierc_owner_stop(path: Path | str, note: str) -> None:
    """Ruling R7: the owner ends a tier (c) run that no recorded stop ended (abandoned, or an unrecorded error), so the
    analysis can run; the unfinished GPUs are then stopped_short. Refuses if a stop is already stored."""
    from modal_profiling import validate as V

    if not note.strip():
        raise ValueError("an owner stop needs a note saying why")
    path = Path(path)
    stop = json.loads(path.read_text()).get(V.STOP_KEY) if path.exists() else None
    if stop:
        raise RuntimeError(f"tier (c) is already stopped (reason {stop.get('reason')}); the first stop stands")
    record_b18a_stop(path, {"reason": "owner", "note": note}, protocol=S.TIERC_PROTOCOL)
    if (json.loads(path.read_text())[V.STOP_KEY] or {}).get("note") != note:  # another stop won the race
        raise RuntimeError("another stop was recorded first; the first stop stands")


def analyse_b18a_pit(path: Path | str) -> int:
    """The B1.8a cross-fitted PITs over the whole measurement file (validate.b18a_pits: each container's PIT draws
    use the phase drift law of the other containers), once the plan has run; rerunning recomputes the same values.
    The PIT never decides (the p95 TOST does). Returns the number of PITs computed."""
    from modal_profiling import validate as V

    path = Path(path)
    if not path.exists():
        return 0
    with open(path.with_suffix(".lock"), "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        doc = json.loads(path.read_text())
        n = V.b18a_pits(doc)
        if n:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(doc, indent=1))
            os.replace(tmp, path)
    return n


def b18a_queue(queue: list[P.Item], planned_k: dict, out_dir: Path | str, tried: set) -> list[P.Item]:
    """The remaining B1.8a items plus every replacement the recorded containers call for that has not run (or been
    tried in this session), in run order (plan.b18a_key). A GPU's replacements are held back until every one of its
    planned containers is done, wherever it sits in the whole plan (a later Plan.split session included), so they run
    after all of them and container_index keeps increasing in run order."""
    path = measurement_path(S.PRIMARY_MODEL, out_dir)
    doc = json.loads(path.read_text()) if path.exists() else {}
    have = {(i.gpu, i.container_index) for i in queue} | tried
    ready = {g: all(item_done(P.b18a_item(g, j), out_dir) for j in range(n)) for g, n in planned_k.items()}
    new = [i for i in P.b18a_replacements(doc, planned_k)
           if ready[i.gpu] and (i.gpu, i.container_index) not in have and not item_done(i, out_dir)]
    new += [i for i in P.b18a_topup_replacements(doc)  # a top-up's replacements: after that GPU's top-up items
            if _topup_ready(doc, i.gpu, out_dir) and (i.gpu, i.container_index) not in have
            and not item_done(i, out_dir)]
    return sorted(queue + new, key=P.b18a_key)


def tierc_queue(queue: list[P.Item], planned_k: dict, out_dir: Path | str, tried: set) -> list[P.Item]:
    """b18a_queue for tier (c): the remaining items plus every pair replacement (plan.tierc_replacements) that has not
    run or been tried in this session, keyed by plan.tierc_id (a pair and a B = 4 item share gpu and index), in run
    order (plan.tierc_key). A GPU's replacements are held back until all its planned pair items are done."""
    path = measurement_path(S.PRIMARY_MODEL, out_dir)
    doc = json.loads(path.read_text()) if path.exists() else {}
    have = {P.tierc_id(i) for i in queue} | tried
    ready = {g: all(item_done(P.tierc_item(g, j), out_dir) for j in range(n)) for g, n in planned_k.items()}
    new = [i for i in P.tierc_replacements(doc, planned_k)
           if ready[i.gpu] and P.tierc_id(i) not in have and not item_done(i, out_dir)]
    return sorted(queue + new, key=P.tierc_key)


PREFLIGHT_TIMEOUT_S = 60  # `modal app list --json` at preflight; no answer in time is a refusal


def preflight_apps(run=subprocess.run) -> None:
    """Ruling R17: refuse to start a tier (c) session while any capacitybench app is live (its teardown would kill
    that app). run_plan.tierc_main calls it before the session lock and _run_session, so a refusal books nothing.
    A listing that fails, times out, or is not a JSON list of apps refuses too: an unverified listing counts as live."""
    advice = ("nothing was run or booked; check that no other session is running, then run "
              "scripts/modal_teardown.sh, then check `modal app list`")
    try:
        lst = run(["modal", "app", "list", "--json"], capture_output=True, text=True, cwd=ROOT,
                  timeout=PREFLIGHT_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"tier (c) preflight: `modal app list --json` did not answer within {PREFLIGHT_TIMEOUT_S} s: "
                           f"{advice}") from None
    if lst.returncode != 0:
        raise RuntimeError(f"tier (c) preflight: `modal app list --json` failed (rc={lst.returncode}): "
                           f"{_tail(_text(lst.stderr))}: {advice}")
    try:
        apps = json.loads(lst.stdout or "")
    except ValueError as e:
        raise RuntimeError(f"tier (c) preflight: could not read `modal app list --json`: {e}: {advice}") from None
    if not isinstance(apps, list) or not all(isinstance(x, dict) for x in apps):
        raise RuntimeError(f"tier (c) preflight: `modal app list --json` is not a list of apps: {advice}")
    try:
        A.check_apps_stopped(lst.stdout)
    except A.AbortRule:
        raise RuntimeError(f"tier (c) preflight: a capacitybench app is live (`modal app list --json` shows it not "
                           f"stopped): {advice}") from None


def _topup_ready(doc: dict, gpu: str, out_dir: Path | str) -> bool:
    """Every top-up item of `gpu` in the stored top-up decision (validate.TOPUP_KEY) is done."""
    from modal_profiling import validate as V

    r = doc[V.TOPUP_KEY]["gpus"][gpu]
    s = r["start_index"]
    return all(item_done(P.b18a_item(gpu, j), out_dir) for j in range(s, s + r["extra_k"]))


def _decide_b18a_topup(out_dir: Path | str, spent_usd: float, log=print) -> None:
    """Once the queue is empty and there is no stop: make the top-up decision (validate.topup_plan, at the billed B1.8a
    spend) and store it when it is decided. A stored decision is never made again."""
    from modal_profiling import validate as V

    path = measurement_path(S.PRIMARY_MODEL, out_dir)
    doc = json.loads(path.read_text()) if path.exists() else {}
    if not doc or doc.get(V.STOP_KEY) or doc.get(V.TOPUP_KEY):
        return
    top = V.topup_plan(doc, None, None, spent_usd)
    if not top["decided"]:
        return
    record_b18a_topup(path, top)
    if top["runs"]:
        log(f"B1.8a top-up decided: ${top['cost_usd']:.2f} (extra_k {top['extra_k']}); running it needs the owner's "
            "go-ahead: run_plan --b18a --topup")
    else:
        log(f"B1.8a top-up decided: none runs (extra_k {top['extra_k']}, cost ${top['cost_usd']:.2f})")


def save_log(out_dir: Path | str, plan_name: str, it: P.Item, text: str) -> Path:
    """Full stdout+stderr of a child, success or failure: <out_dir>/logs/<plan>-<kind>-<gpu>-<n>.log (never overwritten)."""
    d = Path(out_dir) / "logs"
    d.mkdir(parents=True, exist_ok=True)
    n = 1
    while (d / f"{plan_name}-{it.kind}-{it.gpu}-{n}.log").exists():
        n += 1
    p = d / f"{plan_name}-{it.kind}-{it.gpu}-{n}.log"
    p.write_text(text)
    return p


def _text(x) -> str:
    return x.decode(errors="replace") if isinstance(x, bytes) else (x or "")


def record_skip(out_dir: Path | str, it: P.Item, reason: str) -> None:
    path = Path(out_dir) / "skipped_steps.json"
    doc = json.loads(path.read_text()) if path.exists() else []
    doc.append({"kind": it.kind, "gpu": it.gpu, "model": it.model, "reason": reason, "date": time.strftime("%Y-%m-%d")})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1))


def _tail(text: str, n: int = 600) -> str:
    return text.strip()[-n:]


def run_child(argv, stop_on=None, **kw):
    """subprocess.run, which run_plan uses for every child. With `stop_on` (a registered item, spec 04) the child runs
    in its own process group, its stdout and stderr are read as they arrive (undecodable bytes replaced; a reader that
    fails leaves a note in that stream's text), and the group is killed at the first line that starts with `stop_on`
    (whitespace trimmed; Modal's line goes on "... preemption. Your Function will be restarted ..."); the result's
    `stopped` is then True. On the timeout or an interruption the group is killed and the exception raised, as in
    subprocess.run (TimeoutExpired with the output read so far)."""
    if stop_on is None:
        return subprocess.run(argv, **kw)
    import signal
    import threading

    timeout = kw.pop("timeout", None)
    kw.pop("capture_output", None)
    p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
                         errors="replace", **kw)
    out, err, hit = [], [], threading.Event()

    def kill():  # the child and anything it started (its own session, so the terminal's Ctrl-C never reaches it)
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        p.wait()

    def pump(stream, buf, name):
        try:
            for line in stream:
                buf.append(line)
                if line.strip().startswith(stop_on):
                    hit.set()
        except Exception as e:  # never silent: the note reaches the saved log; keep draining so the child never blocks
            buf.append(f"\n[run_child: reading the child's {name} failed: {e!r}]\n")
            try:
                while stream.buffer.read(65536):
                    pass
            except Exception:
                pass

    pumps = [threading.Thread(target=pump, args=a, daemon=True)
             for a in ((p.stdout, out, "stdout"), (p.stderr, err, "stderr"))]
    try:
        for t in pumps:
            t.start()
        deadline = None if timeout is None else time.monotonic() + timeout
        while not hit.is_set() and p.poll() is None:
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(argv, timeout)
            hit.wait(0.1)
        if hit.is_set():
            kill()
        p.wait()
        for t in pumps:  # killed: 5 s for what is in the pipes; exited: the output, within the wall limit
            t.join(5 if hit.is_set() else None if deadline is None else max(0.0, deadline - time.monotonic()))
        if not hit.is_set() and any(t.is_alive() for t in pumps):  # exited, but its pipes are still open
            raise subprocess.TimeoutExpired(argv, timeout)
    except BaseException as e:
        kill()
        for t in pumps:
            if t.ident is not None:  # started
                t.join(5)
        if isinstance(e, subprocess.TimeoutExpired):
            e.stdout, e.stderr = "".join(out), "".join(err)
        raise
    res = subprocess.CompletedProcess(argv, p.returncode, "".join(out), "".join(err))
    res.stopped = hit.is_set()
    return res


def _item_apps_live(it: P.Item, run, what: str) -> list:
    """Ids of the item's apps not stopped in `modal app list --json`, matched by their exact name (profile_modal.py:
    capacitybench-profile-<gpu>-<model>), never another capacitybench app. A listing that fails, times out or is not a
    list of apps raises AbortRule (as preflight_apps refuses one): the app's state is then unknown."""
    name = f"capacitybench-profile-{it.gpu.lower()}-{it.model}"
    why = f"{what}: the app of {it.gpu} {it.model} may still be running, stop it with `modal app stop -y`"
    try:
        lst = run(["modal", "app", "list", "--json"], capture_output=True, text=True, cwd=ROOT,
                  timeout=PREFLIGHT_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise A.AbortRule(f"{why}: `modal app list --json` did not answer within {PREFLIGHT_TIMEOUT_S} s") from None
    if lst.returncode != 0:
        raise A.AbortRule(f"{why}: `modal app list --json` failed (rc={lst.returncode}): {_tail(_text(lst.stderr))}")
    try:
        apps = json.loads(lst.stdout or "")
    except ValueError as e:
        raise A.AbortRule(f"{why}: could not read `modal app list --json`: {e}") from None
    if not isinstance(apps, list) or not all(isinstance(x, dict) for x in apps):
        raise A.AbortRule(f"{why}: `modal app list --json` is not a list of apps")
    return [a.get("App ID") or a.get("app_id") for a in apps
            if (a.get("description") or a.get("Description") or a.get("name") or "") == name
            and not any(w in str(a.get("State") or a.get("state") or "").lower() for w in ("stopped", "stopping"))]


def stop_item_app(it: P.Item, run) -> list:
    """`modal app stop -y` the item's live app(s) (_item_apps_live), each call within PREFLIGHT_TIMEOUT_S, then list
    again to confirm none is still running; return the ids stopped. Any failure raises AbortRule, which ends the
    session (its teardown and app check still run) before more GPU time is bought."""
    ids = _item_apps_live(it, run, "preemption stop")
    for i in ids:
        try:
            r = run(["modal", "app", "stop", "-y", i], capture_output=True, text=True, cwd=ROOT,
                    timeout=PREFLIGHT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise A.AbortRule(f"preemption stop: `modal app stop -y {i}` did not answer within "
                              f"{PREFLIGHT_TIMEOUT_S} s; the app may still be running") from None
        if r.returncode != 0:
            raise A.AbortRule(f"preemption stop: `modal app stop -y {i}` failed (rc={r.returncode}): "
                              f"{_tail(_text(r.stderr))}; the app may still be running")
    left = _item_apps_live(it, run, "preemption stop check")
    if left:
        raise A.AbortRule(f"preemption stop: {it.gpu} {it.model} app(s) {left} still running after "
                          "`modal app stop -y`; stop them by hand")
    return ids


def run_plan(plan: P.Plan, budget_usd: float, run=run_child, teardown=True, log=print,
             out_dir: Path | str = MEASURED_DIR, ledger: Path | str | None = None,
             profiles_path: Path | str | None = None, resume: bool = False, seed_from: Path | str | None = None) -> float:
    """Check the estimate, run each item, charge the reported cost, apply the abort rules.

    The session budget is capped at $15 and the ledger enforces specs.TOTAL_CAP_USD in total. Each item's budget is cut to what the
    session has left. scripts/modal_teardown.sh always runs at the end; afterwards our own `modal app list --json`
    check must show no running capacitybench app. Returns this session's reported spend.
    """
    if not S.TIERC_READY and any(it.kind == "tierc" for it in plan.items):
        raise RuntimeError("tier (c) items are blocked: specs.TIERC_READY has not been set by the owner; nothing was "
                           "run or booked")
    if not S.B18A_READY and any(it.kind == "validate" for it in plan.items):
        raise RuntimeError("validate items are blocked: the B1.8a execution prerequisites (preregistration B1.8a "
                           "addendum 2, item 7) are implemented, but specs.B18A_READY has not been set by the owner")
    if S.B18A_READY and any(it.kind == "validate" and not it.b18a for it in plan.items):
        raise RuntimeError("legacy (non-B1.8a) validate items are refused once specs.B18A_READY is True: only the "
                           "registered B1.8a protocol may spend on validation")
    if not plan.planned_k:
        return _run_session(plan, budget_usd, run, teardown, log, out_dir, ledger, profiles_path, resume, seed_from)
    lock = _b18a_session_lock(out_dir)  # Ruling L-3: one B1.8a session at a time, held through the teardown
    try:
        restore = _session_signals()  # SIGTERM / SIGHUP raise, so booking, the ledger write and teardown still run
        try:
            return _run_session(plan, budget_usd, run, teardown, log, out_dir, ledger, profiles_path, resume, seed_from)
        finally:
            restore()
    finally:
        lock.close()


def _ignore_session_signals():
    """Ignore SIGTERM and SIGHUP (the teardown's duration; its children inherit the ignored disposition); return a
    function that restores the handlers in place before. Main thread only: elsewhere nothing changes."""
    import signal
    import threading

    if threading.current_thread() is not threading.main_thread():
        return lambda: None
    prev = {s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGTERM, signal.SIGHUP)}

    def restore():
        for s, h in prev.items():
            signal.signal(s, h if h is not None else signal.SIG_DFL)
    return restore


class SessionInterrupted(KeyboardInterrupt):
    """SIGTERM or SIGHUP (a closed terminal) during a B1.8a session, raised like Ctrl-C."""


def _session_signals():
    """Install SIGTERM and SIGHUP handlers that raise SessionInterrupted once (a second signal is ignored, so the
    booking, the ledger write and the teardown can finish); return a function that restores the previous handlers.
    Main thread only: elsewhere Python cannot install handlers, and nothing changes."""
    import signal
    import threading

    if threading.current_thread() is not threading.main_thread():
        return lambda: None
    fired = []

    def handler(signum, frame):
        if fired:
            return
        fired.append(signum)
        raise SessionInterrupted(f"{signal.Signals(signum).name} during the B1.8a session")

    prev = {s: signal.signal(s, handler) for s in (signal.SIGTERM, signal.SIGHUP)}

    def restore():
        for s, h in prev.items():
            signal.signal(s, h if h is not None else signal.SIG_DFL)
    return restore


def _b18a_session_lock(out_dir: Path | str):
    """Ruling L-3: take the exclusive, non-blocking B1.8a session lock (<measured>.session.lock, apart from the
    per-write .lock that merge_measurement and record_b18a_stop take) and return its open file; closing it releases
    the lock. A second concurrent session refuses here, before any spend or ledger write. Only sessions on the same
    measured dir are covered (a worktree with its own data/measured is not)."""
    p = measurement_path(S.PRIMARY_MODEL, out_dir).with_suffix(".session.lock")
    p.parent.mkdir(parents=True, exist_ok=True)
    f = open(p, "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        raise RuntimeError(f"another B1.8a session holds {p.name}: wait for it to finish; nothing was run or booked")
    return f


def _run_session(plan: P.Plan, budget_usd: float, run, teardown, log, out_dir, ledger, profiles_path, resume,
                 seed_from) -> float:
    """run_plan's body, after the readiness checks (and, for B1.8a and tier (c), under the session lock). A registered
    plan (plan.registered_family) runs through the B1.8a machinery; tier (c) dispatches to its own spend, cap, queue
    and stop checks, records a total_cap stop when the project cap ends it (ruling R23), and never reaches the B1.8a
    tail (PITs, top-up, verdicts)."""
    ledger = Path(ledger) if ledger else Path(out_dir) / "spend_ledger.json"
    if seed_from:
        seed_out_dir(out_dir, seed_from)
    tc = any(it.kind == "tierc" for it in plan.items)  # a plan with a tier (c) item holds nothing else (it raises)
    fam = P.registered_family(plan) if tc else S.B18A_PROTOCOL if any(it.b18a for it in plan.items) else None
    if fam:
        _refuse_after_b18a_stop(out_dir, fam)
    profiles_path = profiles_path or (PROFILES_PATH if Path(out_dir) == MEASURED_DIR else Path(out_dir) / "profiles_measured.json")
    session_prior = 0.0
    if plan.planned_k:  # B1.8a, tier (c): a finished container is never bought again, whatever `resume` says
        plan = P.Plan(plan.name, [it for it in plan.items if not (it.registered and item_done(it, out_dir))],
                      plan.planned_k)
    if resume:  # skip finished items; the session total (cap) includes what the ledger already holds under this name
        plan, session_prior = resume_plan(plan, out_dir, ledger)
        log(f"resume: {len(plan.items)} items left, session '{plan.name}' already spent ${session_prior:.4f}")
    guard = P.BudgetGuard(budget_usd, prior_total_usd=ledger_total(ledger) - session_prior, session_spent_usd=session_prior)
    spent_fn, cap, label = ((tierc_spent_usd, S.TIERC_BUDGET_USD, "tier (c)") if tc
                            else (b18a_spent_usd, S.B18A_BUDGET_USD, "B1.8a"))
    b18a_prior = (spent_fn(ledger, measured=measurement_path(S.PRIMARY_MODEL, out_dir)) if plan.planned_k
                  else 0.0)  # read once: the session lock bars other writers, and this session's rows add session spend
    if plan.planned_k:  # registered: no whole-plan estimate; each item must fit its cap and what the session has left
        log(f"plan '{plan.name}': {len(plan.items)} items left, estimate ${plan.cost_usd():.2f}; session cap "
            f"${budget_usd:.2f}; {label} spend ${b18a_prior:.2f}, headroom ${cap - b18a_prior:.2f} of "
            f"${cap:.0f}; prior total ${guard.prior_total_usd:.2f}")
    else:
        guard.check_estimate(plan)
        log(f"plan '{plan.name}': estimated ${plan.cost_usd():.2f} of ${budget_usd:.2f}; prior total ${guard.prior_total_usd:.2f}")
    queue, tried, failures = list(plan.items), set(), []
    if plan.planned_k:  # registered: analyse what a crashed session left and run its stop checks, then its replacements
        mpath = measurement_path(S.PRIMARY_MODEL, out_dir)
        if mpath.exists():  # a crash before post_checks: the stops apply before anything is bought
            (tierc_stop_checks if tc else b18a_stop_checks)(mpath)  # analyse_b18a first
        _refuse_after_b18a_stop(out_dir, fam)
    booked = [0.0, 0]  # this session's spend already in the ledger, and its rows

    def book(usd: float) -> None:  # every charge reaches the ledger when it is made: a killed process loses nothing booked
        ledger_add(plan.name, usd, ledger)
        booked[0] += usd
        booked[1] += 1

    try:
        while True:
            if plan.planned_k:
                queue = (tierc_queue if tc else b18a_queue)(queue, plan.planned_k, out_dir, tried)
            if not queue:
                if plan.planned_k and not tc:  # every container is in: the PITs with the leave-one-container-out drift law
                    analyse_b18a_pit(measurement_path(S.PRIMARY_MODEL, out_dir))
                    _decide_b18a_topup(out_dir, b18a_prior + guard.spent_usd - guard.session_spent_at_start, log)
                break
            it = queue.pop(0)
            if it.registered:
                _refuse_after_b18a_stop(out_dir, fam)
                tried.add(P.tierc_id(it) if tc else (it.gpu, it.container_index))
                spent = b18a_prior + guard.spent_usd - guard.session_spent_at_start
                lab = f"{it.protocol} {it.gpu} container {it.container_index}" if tc else \
                    f"validate {it.gpu} container {it.container_index}"
                if not (tierc_budget_ok if tc else b18a_budget_ok)(it, spent):  # the cap, before the session check
                    record_b18a_stop(measurement_path(it.model, out_dir),
                                     {"reason": "budget", "gpu": it.gpu, "container_index": it.container_index,
                                      **({"protocol": it.protocol} if tc else {}),
                                      "spent_usd": spent, "item_usd": it.cost_usd(), "cap_usd": cap},
                                     protocol=S.TIERC_PROTOCOL if tc else S.B18A_PROTOCOL)
                    raise P.BudgetExceeded(f"{label} {it.gpu} container {it.container_index}: "
                                           f"${spent:.2f} spent + ${it.cost_usd():.2f} would pass the ${cap:.0f} "
                                           f"{label} cap; recorded as a budget stop")
                need = _min_budget_usd(it)  # the wall limit must cover the timeout
                if need > guard.remaining_usd():  # run order: the session ends here, the next starts with this item
                    total_left = S.TOTAL_CAP_USD - guard.prior_total_usd - guard.spent_usd
                    if tc and total_left < need:  # ruling R23: the project cap ends the run, as a stop
                        record_b18a_stop(measurement_path(it.model, out_dir),
                                         {"reason": "total_cap", "gpu": it.gpu, "container_index": it.container_index,
                                          "protocol": it.protocol, "total_left_usd": total_left, "need_usd": need},
                                         protocol=S.TIERC_PROTOCOL)
                        why = "the project total cap binds; recorded as a total_cap stop"
                    else:
                        why = ("the project total cap binds; no further B1.8a session can run" if total_left < need
                               else "run again for the next session")
                    log(f"END of session at {lab}: needs ${need:.2f} > "
                        f"${guard.remaining_usd():.2f} left (session ${guard.budget_usd - guard.spent_usd:.2f}, "
                        f"total cap ${total_left:.2f}); {why}")
                    break
            if guard.remaining_usd() <= 0:
                raise P.BudgetExceeded("budget exhausted")
            # hard cap: fixed-cost steps that do not fit in what is left are skipped (and recorded), not launched
            need = _min_budget_usd(it) if it.registered else it.cost_usd()  # the wall limit must cover the timeout
            if it.kind in ("o3", "cold", "validate", "tierc") and need > guard.remaining_usd():
                msg = (f"insufficient budget: {'needs' if it.registered else 'estimate'} ${need:.2f} > "
                       f"${guard.remaining_usd():.2f} left in the session")
                log(f"SKIP {it.kind} {it.gpu}: {msg}")
                record_skip(out_dir, it, msg)
                continue
            if it.kind == "sweep" and item_budget(it, budget_usd, guard.remaining_usd()) <= 0:
                record_skip(out_dir, it, "insufficient budget after the deadline-overrun reserve")
                continue
            if it.kind == "validate":
                try:
                    build_validation_profiles(it.gpu, out_dir, profiles_path)
                except (RuntimeError, ValueError, KeyError) as e:  # not fatal: record why, go on so the next GPU still gets measured
                    log(f"SKIP validate {it.gpu}: {e}")
                    record_skip(out_dir, it, str(e))
                    continue
            c = item_command(it, item_budget(it, budget_usd, guard.remaining_usd()), profiles_path, out_dir, ledger)
            log(f"run {it.kind} {it.gpu} {it.model} (budget ${c['argv'][c['argv'].index('--budget-usd') + 1]})")
            budget_i = float(c["argv"][c["argv"].index("--budget-usd") + 1])
            t0 = time.monotonic()
            try:  # the wall limit includes queue time, so one step can never run (and bill) past its budget unnoticed
                res = run(c["argv"], env={**os.environ, **c["env"], **({"PYTHONUNBUFFERED": "1"} if it.registered else {})},
                          capture_output=True, text=True, cwd=ROOT,
                          timeout=item_wall_limit_s(it, budget_i),
                          **({"stop_on": PREEMPTION_MARKER} if it.registered else {}))  # spec 04: read as it runs
            except BaseException as e:  # timeout, Ctrl-C etc.: the child's spend is unknown, book the item's budget (worst case)
                guard.charge_usd(budget_i)
                try:
                    book(budget_i)
                except Exception:  # never mask the interruption; the final booking writes what is missing
                    pass
                save_log(out_dir, plan.name, it, f"[{type(e).__name__}] {e}\n--- stdout\n{_text(getattr(e, 'stdout', None))}\n--- stderr\n{_text(getattr(e, 'stderr', None))}")
                raise
            elapsed = time.monotonic() - t0
            preempted = bool(getattr(res, "stopped", False))  # Modal took the GPU back: run_child stopped the child
            out = (res.stdout or "") + (res.stderr or "")
            if preempted:  # spec 04: wall time (queue included) to the kill, at the worst-case rate
                reported = min(budget_i, elapsed * _wall_rate(it))
            else:
                m = COST_RE.findall(out)
                reported = float(m[-1]) if m else budget_i  # unknown cost (no cost line): the worst case, as above
            guard.charge_usd(reported)  # the entrypoint already priced GPU seconds, region multiplier and CPU drivers
            book(reported)  # before the log: nothing between the child's end and its booking can lose it
            note = f"stopped on preemption: the line '{PREEMPTION_MARKER}' after {elapsed:.1f} s\n" if preempted else ""
            save_log(out_dir, plan.name, it, f"rc={res.returncode}\n{note}--- stdout\n{res.stdout or ''}\n--- stderr\n{res.stderr or ''}")
            if preempted:  # exclude it (replaced once), stop and check its app, then go on with the next item
                done = item_done(it, out_dir)
                if not done:
                    record_b18a_exclusion(it, "container_change", f"stopped on preemption after {elapsed:.0f} s: "
                                          f"{_tail(out)}", out_dir)
                    log(f"EXCLUDED {lab}: container_change")
                t1 = time.monotonic()
                try:  # a stop that fails or cannot be confirmed raises AbortRule: the session ends here
                    ids = stop_item_app(it, run)
                finally:  # the app-stop interval, at the same rate, within the item's budget
                    extra = min(budget_i - reported, (time.monotonic() - t1) * _wall_rate(it))
                    if extra > 0:
                        guard.charge_usd(extra)
                        try:
                            book(extra)
                        except Exception:  # never mask the stop's error; the final booking writes what is missing
                            pass
                log(f"PREEMPTED {lab} after {elapsed:.0f} s: booked ${reported + max(extra, 0.0):.4f}; "
                    f"stopped apps {ids}" + ("; its records were stored before, they stand" if done else ""))
                if not done:
                    continue
            if it.registered and res.returncode != 0 and not item_done(it, out_dir):  # classified by its evidence
                detail = f"failed at runtime (rc={res.returncode}): {_tail(out)}"
                if S.B18A_WRONG_GPU_MARKER in out:  # the probe's host is another GPU: a host property, not a failure
                    host = out.split(S.B18A_WRONG_GPU_MARKER, 1)[1].partition("\n")[0]
                    record_b18a_exclusion(it, "wrong_gpu", host, out_dir)  # replaced once; never in `failures`
                    log(f"EXCLUDED {lab}: wrong_gpu {host}")
                    continue
                if S.B18A_MODEL_MARKER in out:  # the container measured another model: a plan stop, not a container property
                    raise RuntimeError(f"{label} {lab}: model record mismatch; "
                                       f"nothing recorded, fix the image or model pin and --resume: {detail}")
                if SCHEDULE_MARKER in out:
                    why = ("schedule_timeout", "not scheduled within the schedule limit")
                elif S.B18A_PHASE_MARKER in out:  # some phase data, not recorded
                    why = ("incomplete_trace", detail)
                elif S.B18A_PROBE_MARKER in out:  # the GPU container answered (region known), no phase finished
                    why = ("did_not_start", detail)
                else:  # nothing reached a GPU: not a property of the container (token, network, image, code): stop
                    raise RuntimeError(f"{label} {lab} failed with no probe, "
                                       f"region or GPU evidence; nothing recorded, fix it and --resume: {detail}")
                record_b18a_exclusion(it, *why, out_dir)  # an excluded container, replaced once (addendum item 4)
                log(f"EXCLUDED {lab}: {why[0]}")
                if why[0] in ("did_not_start", "incomplete_trace"):
                    failures.append([it.gpu, it.container_index, it.protocol] if tc else [it.gpu, it.container_index])
                    if len(failures) >= S.B18A_RUNTIME_FAILURE_STOP:  # systematic, not a host property: stop
                        record_b18a_stop(measurement_path(it.model, out_dir),
                                         {"reason": "runtime_failures", "containers": failures},
                                         protocol=S.TIERC_PROTOCOL if tc else S.B18A_PROTOCOL)
                        raise A.AbortRule(f"{label}: {len(failures)} containers failed at runtime in this session "
                                          f"({failures}); fix the cause before more runs")
                continue
            if it.registered and res.returncode != 0:  # its records were stored before the failure: they stand, analysed below
                log(f"{lab}: rc={res.returncode} after its records were stored")
            else:
                if SCHEDULE_MARKER in out:
                    A.check_scheduled(it.gpu, False)
                if res.returncode != 0 and it.kind == "validate":  # not fatal: record why, keep measuring
                    log(f"SKIP validate {it.gpu}: failed at runtime (rc={res.returncode})")
                    record_skip(out_dir, it, f"failed at runtime (rc={res.returncode}): {_tail(out)}")
                    continue
                if res.returncode != 0:
                    raise RuntimeError(f"{it.kind} {it.gpu} {it.model} failed (rc={res.returncode}): {_tail(out)}")
            if guard.spent_usd > guard.budget_usd:
                raise P.BudgetExceeded(f"spent ${guard.spent_usd:.4f} exceeds budget ${guard.budget_usd:.2f}")
            post_checks(it, out_dir)
    finally:
        try:
            rest = guard.spent_usd - guard.session_spent_at_start - booked[0]  # only what is not booked yet
            if abs(rest) > 1e-9 or not booked[1]:
                ledger_add(plan.name, rest, ledger)
        finally:
            if teardown:
                held = _ignore_session_signals()  # a signal now must not kill the teardown or skip its check
                try:
                    td = run(["bash", str(ROOT / "scripts" / "modal_teardown.sh")], capture_output=True, text=True,
                             cwd=ROOT)
                    A.check_teardown(td.returncode, (td.stdout or "") + (td.stderr or ""))
                    lst = run(["modal", "app", "list", "--json"], capture_output=True, text=True, cwd=ROOT)
                    A.check_apps_stopped(lst.stdout or "")
                finally:
                    held()
    return guard.spent_usd


def main(argv=None) -> int:
    """python -m modal_profiling.runner --tierc-owner-stop NOTE: record the owner's tier (c) stop (ruling R7)."""
    import argparse

    ap = argparse.ArgumentParser(prog="python -m modal_profiling.runner")
    ap.add_argument("--tierc-owner-stop", metavar="NOTE", required=True,
                    help="record a tier (c) stop with reason owner and this note; refused if a stop exists")
    a = ap.parse_args(argv)
    path = measurement_path(S.PRIMARY_MODEL, TIERC_DIR)
    record_tierc_owner_stop(path, a.tierc_owner_stop)
    print(f"tier (c) stopped: reason owner, recorded in {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
