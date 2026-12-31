"""Spec 10's decision rule (docs/tasks/10-frozen-v2.md, the RULE-BEGIN ... RULE-END block): profile settings,
non-degeneracy N1-N5 with one GPU removal, the fourth profile behind the S10 time anchor, the rebuild check, and the
replicate rule. Tables are read, never edited. No Modal, no simulation, no draw.

env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD python analysis/profile_settings.py \
    --rebuilt data/v2/profiles_rebuilt.json --ext data/v2/profiles_embed_ext.json \
    --ext-source data/measured/bge_m3_ext/bge-m3.json --measured-dir data/measured --s10 <S10 sha> \
    --choice results/v2/profile_choice.json --profiles-out data/v2/profiles_v2b.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from capacitybench import generate_v2 as g2  # noqa: E402
from modal_profiling import build_profiles  # noqa: E402
from modal_profiling import specs as S  # noqa: E402

REPO = g2.REPO

# ------------------------------------------------------------------ constants (the block's RULE-CONSTANTS line)
UTIL = 0.7  # generate_v2._need's utilisation
CONTAINERS_MIN, CONTAINERS_MAX = min(g2.V2_MAX_CONTAINERS), max(g2.V2_MAX_CONTAINERS)
RATE_LO_CAP = g2.ONOFF_PEAK_RPS[1]
RATE_HI_CAP = g2.PARAMS.rate_cap_rps
BATCH_KEYS = S.BATCH_KEYS  # the keys curve_to_table writes
MENU_ROUND_MS = 50
RATE_ROUND_RPS = Decimal("0.1")
EMBED_K = build_profiles.EMBED_EXT_KS
REMOVAL_MAX = 1
EMPTY_BOUND = 2
FILL_FLOOR = 1 / 8
R_ALLOWED = (2, 3)
RULE_CONSTANTS = {
    "util": UTIL, "containers_min": CONTAINERS_MIN, "containers_max": CONTAINERS_MAX, "rate_lo_cap": RATE_LO_CAP,
    "rate_hi_cap": RATE_HI_CAP, "batch_keys": BATCH_KEYS, "menu_round_ms": MENU_ROUND_MS,
    "rate_round_rps": float(RATE_ROUND_RPS), "rounding": ROUND_HALF_UP, "embed_k": EMBED_K, "removal_max": REMOVAL_MAX,
    "empty_bound": EMPTY_BOUND, "fill_floor": FILL_FLOOR, "R_allowed": R_ALLOWED,
}

FULL_MENU = S.DEFAULT_GPUS  # T4, L4, A10, L40S, A100-40GB
REFERENCES = ("rerank-std", "rerank-deep")  # first wins a tie
FIXED = ("rerank-std", "rerank-deep", "rerank-qwen3-std")
FALLBACK = "rerank-qwen3-deep"
CRITERIA = ("N1", "N2", "N3", "N4", "N5")
TIERC_ESTABLISHED = ("T4", "L4", "A10")  # tier (c): established on rerank-std (data/v2/tierc_results.json claims)
ACTIVITY = "repos/{owner}/{repo}/activity?ref=refs/heads/v2-integrate&per_page=100"
ACTIVITY_TRIES = 3
ULID = re.compile(r"ta-[0-9A-HJKMNP-TV-Z]{26}")
CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


class RebuildMismatch(RuntimeError):
    """The rebuilt candidates differ from profiles_embed_ext.json and no anchor fallback applies: the chain stops."""


# ------------------------------------------------------------------ rounding and medians
def round_menu(x: float) -> int:
    return int((Decimal(str(x)) / MENU_ROUND_MS).quantize(Decimal(1), ROUND_HALF_UP)) * MENU_ROUND_MS


def round_rate(x: float) -> float:
    return float(Decimal(str(x)).quantize(RATE_ROUND_RPS, ROUND_HALF_UP))


def median(xs) -> float:
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


# ------------------------------------------------------------------ one profile's tables
class Profile:
    """A profile entry of a profiles file: latency tables on their keys, the gap median, nb, k and tokens."""

    def __init__(self, name: str, path: Path):
        self.name, self.path = name, Path(path)
        raw = json.loads(self.path.read_text())[name]
        self.tables = {g: {int(b): float(v) for b, v in d["latency_ms"].items()} for g, d in raw["gpus"].items()}
        gm = raw.get("gap_model")
        self.gap = float(gm["median_ms"]) if gm else 0.0
        self.nb = g2.nonblocking_overhead_ms(name, self.path)
        prov = raw["provenance"]
        self.model, self.k, self.tokens = prov["model"], int(prov["k_per_request"]), int(prov["tokens_per_pair"])

    def workload(self) -> str:
        return f"k={self.k} x {self.tokens} tokens"

    def t(self, g: str, b: int) -> float:
        return self.tables[g][b] + self.gap

    def keys(self, g: str) -> list[int]:
        return sorted(self.tables[g])

    def max_batch(self, g: str) -> int:
        return max(self.tables[g])

    def mu(self, g: str, b: int) -> float:
        return 1000 * b / self.t(g, b)

    def b_max(self, g: str, target: float) -> int | None:
        ok = [b for b in self.keys(g) if self.t(g, b) <= target]
        return max(ok) if ok else None

    def feasible(self, g: str, target: float) -> bool:
        return g in self.tables and 1 in self.tables[g] and self.t(g, 1) <= target


def anchors(p: Profile, menu) -> tuple[float, float]:
    """Medians over the GPUs of `menu` that have a table (a missing GPU fails N2 and N5 and is removed)."""
    have = [g for g in menu if g in p.tables]
    e = median([p.t(g, 1) + p.nb for g in have])
    c = median([max(p.mu(g, b) for b in p.keys(g)) for g in have])
    return e, c


def reference_anchors(rebuilt: Path) -> dict[str, tuple[float, float]]:
    return {r: anchors(Profile(r, rebuilt), FULL_MENU) for r in REFERENCES}


def settings(p: Profile, menu, refs: dict) -> dict:
    e, c = anchors(p, menu)
    ref = min(REFERENCES, key=lambda r: (abs(math.log(e / refs[r][0])), REFERENCES.index(r)))
    reg = g2.PROFILE_SETTINGS[ref]
    lo, hi = reg["rate_rps"]
    return {"e": e, "c": c, "ref": ref, "menu": [round_menu(v * e / refs[ref][0]) for v in reg["p95_targets_ms"]],
            "rate": [round_rate(lo * c / refs[ref][1]), round_rate(hi * c / refs[ref][1])]}


# ------------------------------------------------------------------ N5: the builder's containers
def builder_containers(gpu_doc: dict, drop_aborted: bool) -> list[dict]:
    """build_profile's filter (a container with at least one measured point at any token shape), and for a spec 12
    candidate (build_embed_ext) without the containers flagged `aborted`."""
    conts = gpu_doc.get("containers", [])
    if drop_aborted:
        conts = [c for c in conts if not c.get("aborted")]
    return [c for c in conts if any(s.get("points") for s in c.get("shapes", {}).values())]


def min_pairs(measured: dict | None, gpu: str, tokens: int, drop_aborted: bool) -> int | None:
    """The smallest pair count every kept container measured (aggregate_curve's common points); None if missing."""
    if measured is None or gpu not in measured.get("gpus", {}):
        return None
    curve = build_profiles.aggregate_curve(builder_containers(measured["gpus"][gpu], drop_aborted), tokens)
    return min(curve) if curve else None


def checks(p: Profile, menu, s: dict, measured: dict | None, drop_aborted: bool) -> dict:
    nb, (lo, hi), targets = p.nb, s["rate"], s["menu"]
    have = [g for g in menu if g in p.tables]
    failing: dict[str, list[str]] = {}
    if not all(any(p.feasible(g, v - nb) and p.b_max(g, v - nb) < p.max_batch(g) for g in have) for v in targets):
        failing["N1"] = []
    n2 = [g for g in menu if not p.feasible(g, targets[-1] - nb)]
    if n2:
        failing["N2"] = n2
    if not (lo <= RATE_LO_CAP and hi <= RATE_HI_CAP):
        failing["N3"] = []
    mid = targets[1] - nb
    need = {g: math.ceil(hi / (UTIL * p.mu(g, p.b_max(g, mid)))) for g in have if p.feasible(g, mid)}
    if not (any(v > CONTAINERS_MIN for v in need.values()) and any(v <= CONTAINERS_MAX for v in need.values())):
        failing["N4"] = []
    minp = {g: min_pairs(measured, g, p.tokens, drop_aborted) for g in menu}
    n5 = [g for g in menu if g not in p.tables or p.max_batch(g) < max(BATCH_KEYS) or minp[g] is None or minp[g] > p.k]
    if n5:
        failing["N5"] = n5
    return {"need": need, "minp": minp, "failing": failing}


def _stage(stage: str, menu, s: dict, ch: dict) -> dict:
    return {"stage": stage, "M": list(menu), "e": round(s["e"], 2), "c": round(s["c"], 3), "ref": s["ref"],
            "menu": s["menu"], "rate": s["rate"], "need": ch["need"], "minp": ch["minp"], "failing": ch["failing"]}


def evaluate(p: Profile, refs: dict, measured: dict | None, drop_aborted: bool) -> dict:
    """Stage records (full, and removed if one GPU was removed), exclude, fails and the verdict."""
    menu = list(FULL_MENU)
    if not any(g in p.tables for g in menu):  # no table at all: nothing to anchor on
        return {"stages": [], "exclude": [], "fails": ["N2", "N5"], "verdict": "degenerate",
                "settings": {"menu": None, "rate": None, "exclude": [], "workload": p.workload()}}
    s = settings(p, menu, refs)
    ch = checks(p, menu, s, measured, drop_aborted)
    stages = [_stage("full", menu, s, ch)]
    remove = [g for g in menu if g in set(ch["failing"].get("N2", [])) | set(ch["failing"].get("N5", []))]
    exclude: list[str] = []
    if ch["failing"] and len(remove) == REMOVAL_MAX:
        exclude = remove
        menu = [g for g in menu if g not in remove]
        s = settings(p, menu, refs)
        ch = checks(p, menu, s, measured, drop_aborted)
        stages.append(_stage("removed", menu, s, ch))
    fails = sorted(ch["failing"])
    return {"stages": stages, "exclude": exclude, "fails": fails,
            "verdict": "non-degenerate" if not fails else "degenerate",
            "settings": {"menu": s["menu"], "rate": s["rate"], "exclude": exclude, "workload": p.workload()}}


def expect_fields(profile: str, rec: dict, stage: str) -> dict[str, str]:
    """A stage of `rec` as the key=value fields of its RULE-EXPECT line."""
    j = ",".join
    if stage == "result":
        return {"exclude": j(rec["exclude"]), "fails": j(rec["fails"]), "verdict": rec["verdict"]}
    st = next(x for x in rec["stages"] if x["stage"] == stage)
    fail = [k if not v else f"{k}:{'+'.join(v)}" for k, v in sorted(st["failing"].items())]
    return {"M": j(st["M"]), "e": str(st["e"]), "c": str(st["c"]), "ref": st["ref"], "menu": j(map(str, st["menu"])),
            "rate": j(map(str, st["rate"])), "need": j(f"{g}:{v}" for g, v in st["need"].items()),
            "minp": j(f"{g}:{v}" for g, v in st["minp"].items()), "failing": j(fail)}


# ------------------------------------------------------------------ the time anchor
def _ts(iso: str) -> float:
    return dt.datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def ulid_time(container_id: str) -> float:
    """The first 10 ULID characters after `ta-`, read as a millisecond UTC time, in epoch seconds."""
    return sum(CROCKFORD.index(ch) * 32 ** (9 - i) for i, ch in enumerate(container_id[3:13])) / 1000


def session_stamps(ext_dir: Path) -> list[float | None]:
    """Every element's `started_utc` in <ext_dir>/session.json as UTC epoch seconds (None for an element without
    one); [] when the file is missing or is not a list."""
    path = Path(ext_dir) / "session.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    if not isinstance(rows, list):
        return []
    return [_ts(r["started_utc"]) if isinstance(r, dict) and r.get("started_utc") else None for r in rows]


def fetch_activity() -> list[dict]:
    """The complete activity listing of refs/heads/v2-integrate (gh api --paginate). A failed call is retried."""
    for i in range(ACTIVITY_TRIES):
        r = subprocess.run(["gh", "api", "--paginate", ACTIVITY, "--jq", ".[] | tojson"], capture_output=True,
                           text=True, cwd=REPO)
        if r.returncode == 0:
            return [json.loads(line) for line in r.stdout.splitlines() if line.strip()]
        time.sleep(2 ** i)
    raise RuntimeError(f"gh api {ACTIVITY} failed {ACTIVITY_TRIES} times: {r.stderr.strip()}")


def time_anchor(s10: str, ext: Path, ext_source: Path, events: list[dict]) -> dict:
    """The s10_anchor record. fallback: the first of (a) sweep data missing, (d) no S10 event, (b) container time,
    (c) session stamp that holds, else None ((b) and (c) need t_S10, so (d) is checked before them)."""
    ext, ext_source = Path(ext), Path(ext_source)
    hits = sorted((_ts(e["timestamp"]), i) for i, e in enumerate(events) if e.get("after") == s10)
    push_time = hits[0][0] if hits else None
    rec = {"s10": s10, "s10_push_time": push_time, "push_record": events[hits[0][1]] if hits else None,
           "earliest_container_time": None, "session_stamp": session_stamps(ext_source.parent), "fallback": None}
    if not (ext.exists() and ext_source.exists()):
        rec["fallback"] = "sweep data missing"
        return rec
    sweep = json.loads(ext_source.read_text())
    ids = [c.get("container_id") for g in sweep.get("gpus", {}).values()
           for c in g.get("containers", []) + g.get("cold_starts", [])]
    valid = [i for i in ids if isinstance(i, str) and ULID.fullmatch(i)]
    rec["earliest_container_time"] = min(map(ulid_time, valid)) if valid else None
    if push_time is None:
        rec["fallback"] = "no S10 event"
    elif not ids or len(valid) < len(ids) or rec["earliest_container_time"] <= push_time:
        rec["fallback"] = "container time"
    elif not rec["session_stamp"] or any(x is None or x <= push_time for x in rec["session_stamp"]):
        rec["fallback"] = "session stamp"
    return rec


# ------------------------------------------------------------------ the rebuild check
def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rebuild_check(measured_dir: Path, ext: Path, ext_source: Path) -> bool:
    """build_embed_ext's entries, after a JSON round trip, equal profiles_embed_ext.json's; _meta is not compared,
    except that its source_sha256 must be the sweep file's sha256."""
    built = json.loads(json.dumps(build_profiles.build_embed_ext(Path(measured_dir), Path(ext_source))))
    shipped = json.loads(Path(ext).read_text())
    names = sorted({n for n in built if n != "_meta"} | {n for n in shipped if n != "_meta"})
    return (all(built.get(n) == shipped.get(n) for n in names)
            and shipped.get("_meta", {}).get("source_sha256") == _sha(ext_source))


# ------------------------------------------------------------------ properties (reported, never acted on)
def properties(p: Profile, settings_p: dict) -> dict:
    menu = [g for g in FULL_MENU if g in p.tables and g not in settings_p["exclude"]]
    gpus = g2.load_v2_profiles(p.path)[p.name]
    gpus = {g: gpus[g] for g in menu}
    (lo, hi), targets, prm = settings_p["rate"], settings_p["menu"], g2.PARAMS
    b1 = g2._anchors(p.name, gpus)[1]
    a, b = prm.low_rate_mult[0] * b1, prm.low_rate_mult[1] * b1
    sub_lo = g2.SUBSECOND_BANDS[0][0]
    return {
        "low_rate_clip": min(1.0, max(0.0, math.log(lo / a) / math.log(b / a))),
        "burst_peak": [max(g2.ONOFF_PEAK_RPS[0], lo), min(g2.ONOFF_PEAK_RPS[1], hi)],
        "subsecond_share": min(1.0, max(0.0, math.log(hi / sub_lo) / math.log(hi / lo))) if hi > sub_lo else 0.0,
        "tight_gpus": [g for g in menu if p.feasible(g, targets[0] - p.nb)],
        "tierc_feasible": {str(v): [g for g in TIERC_ESTABLISHED if g in menu and p.feasible(g, v - p.nb)]
                           for v in targets},
    }


# ------------------------------------------------------------------ the choice
def _shown(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def _load(path: Path) -> dict | None:
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def choose(rebuilt: Path, ext: Path, ext_source: Path, measured_dir: Path, s10: str, events: list[dict]):
    """(profile_choice record, profiles_v2b document). Raises RebuildMismatch when the chain must stop."""
    rebuilt, ext, ext_source, measured_dir = map(Path, (rebuilt, ext, ext_source, measured_dir))
    refs = reference_anchors(rebuilt)
    candidates = {}
    for name in (*FIXED, FALLBACK):
        p = Profile(name, rebuilt)
        candidates[name] = evaluate(p, refs, _load(measured_dir / f"{p.model}.json"), drop_aborted=False)
    anchor = time_anchor(s10, ext, ext_source, events)
    have_ext = ext.exists() and ext_source.exists()
    rebuild_equal = None
    chosen = None
    if have_ext:
        rebuild_equal = rebuild_check(measured_dir, ext, ext_source)
        if not rebuild_equal and anchor["fallback"] is None:
            raise RebuildMismatch("a rebuilt embed-bge-m3-k<k> entry differs from profiles_embed_ext.json "
                                  "(or _meta.source_sha256 is not the sweep file's): the owner decides")
        shipped, sweep = json.loads(ext.read_text()), json.loads(ext_source.read_text())
        for k in EMBED_K:
            name = f"embed-bge-m3-k{k}"
            if name not in shipped:
                candidates[name] = {"missing": True, "verdict": "degenerate"}
                continue
            candidates[name] = evaluate(Profile(name, ext), refs, sweep, drop_aborted=True)
            if chosen is None and anchor["fallback"] is None and candidates[name]["verdict"] == "non-degenerate":
                chosen = name
    if chosen is None:
        chosen = FALLBACK
    P = [*FIXED, chosen]
    src = {p: (ext if p.startswith("embed-bge-m3-k") else rebuilt) for p in P}
    sett = {p: candidates[p]["settings"] for p in P}
    choice = {
        "P": P, "chosen": chosen,
        "candidates": {n: {k: v for k, v in c.items() if k != "settings"} for n, c in candidates.items()},
        "settings": sett,
        "ext_source_sha256": _sha(ext_source) if ext_source.exists() else None,
        "ext_sha256": _sha(ext) if ext.exists() else None,
        "measured_sha256": {f: (_sha(measured_dir / f) if (measured_dir / f).exists() else None)
                            for f in ("bge-m3.json", "bge-reranker-v2-m3.json")},
        "provenance_rebuild_equal": rebuild_equal,
        "s10_anchor": anchor,
        "properties": {},
    }
    props = {p: properties(Profile(p, src[p]), sett[p]) for p in P}
    for key in ("low_rate_clip", "burst_peak", "subsecond_share", "tight_gpus", "tierc_feasible"):
        choice["properties"][key] = {p: props[p][key] for p in P}
    docs = {path: json.loads(path.read_text()) for path in set(src.values())}
    profiles = {"_meta": {"rule": "docs/tasks/10-frozen-v2.md (spec 10 decision rule)", "s10": s10,
                          "sources": {p: _shown(src[p]) for p in P},
                          "sha256": {_shown(path): _sha(path) for path in sorted(set(src.values()))}}}
    for p in P:
        profiles[p] = docs[src[p]][p]
    return choice, profiles


def choose_replicates(cell_fill) -> int:
    """R = 2 if the sum over cells of (1 - max(f_c, 1/8))^2 is at most 2, else 3."""
    return R_ALLOWED[0] if sum((1 - max(f, FILL_FLOOR)) ** 2 for f in cell_fill) <= EMPTY_BOUND else R_ALLOWED[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rebuilt", required=True)
    ap.add_argument("--ext", required=True)
    ap.add_argument("--ext-source", required=True)
    ap.add_argument("--measured-dir", required=True)
    ap.add_argument("--s10", required=True)
    ap.add_argument("--choice", required=True)
    ap.add_argument("--profiles-out", required=True)
    a = ap.parse_args(argv)
    try:
        choice, profiles = choose(a.rebuilt, a.ext, a.ext_source, a.measured_dir, a.s10, fetch_activity())
    except RebuildMismatch as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 2
    Path(a.choice).write_text(json.dumps(choice, indent=1) + "\n")
    Path(a.profiles_out).write_text(json.dumps(profiles, indent=1) + "\n")
    print(f"P = {choice['P']}; fallback = {choice['s10_anchor']['fallback']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
