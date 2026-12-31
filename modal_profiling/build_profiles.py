"""Turn data/measured/<model>.json into v2 profiles (data/v2/profiles_measured.json). No Modal import.

python -m modal_profiling.build_profiles --fold-overhead auto
python -m modal_profiling.build_profiles --inrun data/measured/bge-reranker-v2-m3.json  (rerank-std from B1.8a; D2-D3)
One request = one query + k passages, so a batch of B requests is B*k pairs per forward pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np

from capacitybench.generate_v2 import V2_REARM_MS
from modal_profiling import plan as P
from modal_profiling import specs as S

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "v2" / "profiles_measured.json"

# name -> (model, tokens, k). Embedder: k = passages per ingestion request.
DEFAULT_PROFILES = {
    "rerank-std": ("bge-reranker-v2-m3", 256, 20),
    "rerank-deep": ("bge-reranker-v2-m3", 512, 50),
    "rerank-qwen3-std": ("qwen3-reranker-0.6b", 256, 20),
    "rerank-qwen3-deep": ("qwen3-reranker-0.6b", 512, 50),
    "embed-bge-m3": ("bge-m3", 512, 1),  # one 512-token passage per call (ingestion traffic)
}


def pav(values: list[float], weights: list[float] | None = None) -> list[float]:
    """Pool-adjacent-violators: closest non-decreasing sequence in (weighted) least squares; unit weights by default."""
    blocks: list[list[float]] = []  # [mean, weight, count]
    for v, w in zip(values, [1.0] * len(values) if weights is None else weights):
        blocks.append([float(v), float(w), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m2, w2, c2 = blocks.pop()
            m1, w1, c1 = blocks.pop()
            blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    out: list[float] = []
    for m, _, c in blocks:
        out += [m] * c
    return out


def container_curve(container: dict, tokens: int, layer: str = "handler", stat: str = "median") -> dict[int, float]:
    shape = container["shapes"].get(str(tokens), {})
    return {int(p): float(v[layer][stat]) for p, v in shape.get("points", {}).items() if layer in v}


def aggregate_curve(containers: list[dict], tokens: int, how: str = "median") -> dict[int, float]:
    """Per pairs-per-forward value across containers: median of per-container medians, p90s, or the slowest.

    Only pairs counts measured by every container are used: dense-pass points exist on one container, and mixing
    container sets per point would bias the curve (PAV would then pool the steps).
    """
    stat = "p90" if how == "p90" else "median"
    per: dict[int, list[float]] = {}
    for c in containers:
        for p, v in container_curve(c, tokens, stat=stat).items():
            per.setdefault(p, []).append(v)
    agg = max if how == "slowest" else statistics.median
    return {p: agg(vs) for p, vs in sorted(per.items()) if len(vs) == len(containers)}


def common_pmax(containers: list[dict], tokens: int) -> int:
    """Largest P measured by every container (conservative: the profile never extrapolates)."""
    maxes = [max(container_curve(c, tokens), default=0) for c in containers]
    return min(maxes) if maxes else 0


def curve_to_table(curve: dict[int, float], k: int, pmax: int) -> dict[int, float]:
    """Latency per batch size B (keys 1,2,4,.. with B*k <= pmax): PAV on the P-curve, then linear interpolation."""
    ps = sorted(curve)
    ys = pav([curve[p] for p in ps])
    keys = [b for b in S.BATCH_KEYS if b * k <= pmax]
    return {b: float(np.interp(b * k, ps, ys)) for b in keys}


def flag_outliers(containers: list[dict], tokens: int, k: int) -> list[dict]:
    """Container whose median at B=16 (P=16*k) is >25% off the median of the others. Reported, never dropped."""
    ref = 16 * k
    vals = {c.get("container_id", i): container_curve(c, tokens).get(ref) for i, c in enumerate(containers)}
    flags = []
    for cid, v in vals.items():
        others = [w for o, w in vals.items() if o != cid and w is not None]
        if v is None or not others:
            continue
        rel = v / statistics.median(others) - 1
        if abs(rel) > S.OUTLIER_FRAC:
            flags.append({"container_id": cid, "rel_dev": rel, "at_pairs": ref})
    return flags


def interp_error(containers: list[dict], tokens: int, k: int) -> dict | None:
    """Worst relative error of the 6-key interpolation vs every B=1..32 measured on a dense container."""
    for c in containers:
        cur = container_curve(c, tokens)
        dense = {b: cur[b * k] for b in range(1, 33) if b * k in cur}
        if len(dense) == 32:
            keys = {b: dense[b] for b in S.BATCH_KEYS}
            ks = sorted(keys)
            worst, at = 0.0, None
            for b, truth in dense.items():
                est = float(np.interp(b, ks, [keys[x] for x in ks]))
                err = abs(est - truth) / truth
                if err > worst:
                    worst, at = err, b
            return {"max_rel_error": worst, "at_batch": at, "container_id": c.get("container_id")}
    return None


def decide_overhead(mode: str, gpu_doc: dict, overhead: dict | None = None) -> dict:
    """Split the per-call overhead for --fold-overhead auto|always|never.

    blocking_ms: serialises with the GPU, so it goes into the latency table (and cuts simulated capacity, correctly).
    nonblocking_ms: overlaps execution; it is NOT added to the table. It is exposed so a later render/grader change
    can subtract it from the graded p95 target. blocking + nonblocking = the O1 median overhead.
    auto uses O3's measured blocking fraction (an inconclusive O3 without an estimate folds everything).
    """
    oh = gpu_doc.get("overhead") or overhead or {}
    o1 = float(oh.get("o1_median_ms", 0.0))
    if mode == "never":
        return {"blocking_ms": 0.0, "nonblocking_ms": o1, "reason": "forced never", "o1_ms": o1}
    if o1 <= 0:
        raise ValueError("no overhead measurement (O1) for this GPU; run the o3 mode or pass --fold-overhead never")
    if mode == "always":
        return {"blocking_ms": o1, "nonblocking_ms": 0.0, "reason": "forced always", "o1_ms": o1}
    o3 = oh.get("o3")
    if not o3:
        raise ValueError("no O3 result for this GPU; run the o3 mode or choose --fold-overhead always|never")
    if "blocking_ms" in o3:
        if o3["blocking_ms"] is None:
            raise ValueError(f"O3 verdict '{o3.get('verdict')}' has no blocking estimate (not saturated); rerun the o3 mode")
        blk = max(float(o3["blocking_ms"]), 0.0)  # unclipped in-container gap
        return {"blocking_ms": blk, "nonblocking_ms": max(0.0, o1 - blk), "nonblocking_unclipped_ms": o1 - blk,
                "reason": f"O3 {o3.get('verdict')}: measured blocking part", "o1_ms": o1}
    verdict = o3.get("verdict")
    if verdict == "overlaps":
        return {"blocking_ms": 0.0, "nonblocking_ms": o1, "reason": "O3: overhead overlaps execution", "o1_ms": o1}
    if verdict in ("blocks", "inconclusive"):
        return {"blocking_ms": o1, "nonblocking_ms": 0.0, "reason": f"O3 {verdict}: folded", "o1_ms": o1}
    raise ValueError("unreadable O3 verdict")


T975_DF4 = 2.776445  # Student t 0.975 quantile, 4 degrees of freedom (standard t table, e.g. NIST/SEMATECH e-Handbook 1.3.6.7.2)
OVERHEAD_SEED_KEY = ("overhead", "stability", 0)  # derive_seed(*key): the report-only bootstrap stream
OVERHEAD_BOOTSTRAP_B = 10000


def nonblocking_estimate(gpus: dict) -> dict:
    """The pooled non-blocking overhead from the stored O1/O3 values (gpus: GPU -> measurement doc with "overhead").

    Per GPU: O1 median minus the O3 blocking gap, NOT clipped. pooled_ms is their mean. Each GPU has one O1 and one
    O3 container, so no per-GPU interval can be estimated and separability is not established (Ruling P7-1). Both
    pooled intervals resample GPUs, not containers: under the pooled model each GPU's value is one draw of
    constant + container noise. ci95_ms is the t interval (df = n - 1); ci95_bootstrap_ms (report only) is a seeded
    percentile bootstrap of the mean, which under-covers at n = 5.
    """
    from capacitybench.schema import derive_seed

    per, n_o1, n_o3, skipped = {}, {}, {}, {}
    for gpu, gdoc in gpus.items():
        oh = gdoc.get("overhead") or {}
        o3 = oh.get("o3") or {}
        if not oh.get("o1_median_ms") or o3.get("blocking_ms") is None:
            skipped[gpu] = "no O1 median or no O3 blocking estimate"
            continue
        per[gpu] = float(oh["o1_median_ms"]) - float(o3["blocking_ms"])
        n_o1[gpu] = len((oh.get("o1_modal") or {}).get("container_ids", []))
        n_o3[gpu] = len((o3.get("where") or {}).get("o3_container_ids", []))
    v = np.array(list(per.values()))
    if len(v) == 0:
        raise ValueError("no GPU has both an O1 median and an O3 blocking estimate")
    pooled = float(v.mean())
    ci = None
    if len(v) == 5:  # the only df with a hard-coded quantile (no scipy)
        half = T975_DF4 * float(v.std(ddof=1)) / math.sqrt(len(v))
        ci = [pooled - half, pooled + half]
    rng = np.random.default_rng(derive_seed(*OVERHEAD_SEED_KEY))
    means = v[rng.integers(0, len(v), size=(OVERHEAD_BOOTSTRAP_B, len(v)))].mean(axis=1)
    boot = [float(x) for x in np.percentile(means, [2.5, 97.5])]
    return {
        "per_gpu_unclipped_ms": per,
        "per_gpu_ci95_ms": {g: None for g in per},
        "n_o1_containers": n_o1,
        "n_o3_containers": n_o3,
        "pooled_ms": pooled,
        "ci95_ms": ci,
        "ci95_method": f"mean +- t(0.975, df={len(v) - 1}) * sd(ddof=1) / sqrt({len(v)}) over the per-GPU values",
        "ci95_bootstrap_ms": boot,
        "bootstrap": {"seed_key": list(OVERHEAD_SEED_KEY), "B": OVERHEAD_BOOTSTRAP_B,
                      "method": "percentile 2.5/97.5 of the mean of the per-GPU values resampled with replacement",
                      "report_only": True},
        "resampling_unit": "GPU, not container: each GPU's value is one O1 container median minus one O3 container "
                           "gap, treated as constant + container noise under the pooled model",
        "separable": False,
        "separable_note": "not established: per-GPU intervals not estimable from 1 container each",
        "skipped_gpus": skipped,
    }


def shipped_nonblocking_ms(pooled_ms: float) -> float:
    """The profile-level value: the pooled mean clipped at 0, rounded up to 0.1 ms (the generator's resolution)."""
    return math.ceil(round(max(pooled_ms, 0.0) * 10, 6)) / 10


def cold_start_ms(gpu_doc: dict) -> int:
    samples = [s["cold_ms"] for s in gpu_doc.get("cold_starts", []) if "cold_ms" in s]
    if not samples:
        raise ValueError("no cold-start samples")
    return int(round(statistics.median(samples)))


def build_profile(meas: dict, tokens: int, k: int, fold_mode: str = "auto", overhead_by_gpu: dict | None = None,
                  only_gpus: set | None = None, skip_unusable: bool = False) -> dict:
    """skip_unusable: a GPU whose overhead cannot be decided is listed under skipped_gpus instead of raising, so one
    unsaturated or unmeasured GPU never drops the others from the merged file."""
    gpus, sens, skipped = {}, {}, {}
    for gpu, gdoc in meas["gpus"].items():
        if only_gpus is not None and gpu not in only_gpus:
            continue
        # aborted containers keep their measured points (flagged in provenance); the common-P rule limits the table
        conts = [c for c in gdoc.get("containers", []) if any(s.get("points") for s in c.get("shapes", {}).values())]
        if not conts:
            skipped[gpu] = "no complete container"
            continue
        pmax = common_pmax(conts, tokens)
        med = aggregate_curve(conts, tokens, "median")
        if not med:
            skipped[gpu] = f"no points for tokens={tokens}"
            continue
        base = curve_to_table(med, k, pmax)
        if not base:
            skipped[gpu] = f"B=1 needs {k} pairs, measured up to {pmax}"
            continue
        try:
            ovh = decide_overhead(fold_mode, gdoc, (overhead_by_gpu or {}).get(gpu))
        except (ValueError, RuntimeError, KeyError) as e:
            if not skip_unusable:
                raise
            skipped[gpu] = f"overhead: {e}"
            continue
        add = ovh["blocking_ms"]
        table = {b: v + add for b, v in base.items()}
        assert all(table[a] <= table[b] for a, b in zip(list(table), list(table)[1:])), "table not monotone"
        per_item = [table[b] / b for b in table]
        gpus[gpu] = {
            "name": gpu,
            "price_per_s": P.price_per_s(gpu),
            "cold_start_ms": cold_start_ms(gdoc),
            "max_batch": max(table),
            # exposed only; render/generator are not changed here. Subtract nonblocking_ms from the graded target.
            "overhead_blocking_ms": ovh["blocking_ms"],
            "overhead_nonblocking_ms": ovh["nonblocking_ms"],
            # O1 median minus the O3 gap, not clipped (Task 7): the pooled profile-level value is their mean
            "overhead_nonblocking_unclipped_ms": ovh.get("nonblocking_unclipped_ms", ovh["nonblocking_ms"]),
            "latency_ms": {str(b): round(v, 3) for b, v in table.items()},
            "provenance": {
                "measured": True,
                "overhead_mode": fold_mode,
                "overhead_folded": ovh["blocking_ms"] > 0,
                "overhead_reason": ovh["reason"],
                "overhead_ms": ovh["o1_ms"],
                "blocking_exceeds_o1": ovh["blocking_ms"] > ovh["o1_ms"],
                "region_mismatch": bool(((gdoc.get("overhead") or (overhead_by_gpu or {}).get(gpu) or {}).get("o3") or {}).get("region_mismatch")),
                "overhead_blocking_ms": ovh["blocking_ms"],
                "overhead_nonblocking_ms": ovh["nonblocking_ms"],
                "n_containers": len(conts),
                "aborted_containers": [c.get("container_id") for c in conts if c.get("aborted")],
                "container_ids": [c.get("container_id") for c in conts],
                "gpu_names": sorted({c.get("gpu_name") for c in conts if c.get("gpu_name")}),
                "regions": sorted({c.get("region") for c in conts if c.get("region")}),
                "max_pairs_measured": pmax,
                "per_item_latency_non_increasing": all(a >= b - 1e-9 for a, b in zip(per_item, per_item[1:])),
                "outlier_containers": flag_outliers(conts, tokens, k),
                "interp_error": interp_error(conts, tokens, k),
                "o3": (gdoc.get("overhead") or (overhead_by_gpu or {}).get(gpu) or {}).get("o3"),
            },
        }
        sens[gpu] = {}
        for how in ("p90", "slowest"):
            cur = aggregate_curve(conts, tokens, how)
            t = curve_to_table(cur, k, pmax)
            sens[gpu][how] = {str(b): round(v + add, 3) for b, v in t.items()}
    return {
        "provenance": {
            "model": meas["model"], "hf_id": meas["hf_id"], "revision": meas["revision"], "date": meas["date"],
            "tokens_per_pair": tokens, "k_per_request": k, "dtype": meas["dtype"],
            "software": meas["software"], "resources": meas["resources"],
            "rule": "batch of B requests = B*k pairs per forward; median across containers; PAV monotone; linear in pairs",
        },
        "gpus": gpus,
        "sensitivity": sens,
        "skipped_gpus": skipped,
    }


def _overhead_by_gpu(meas_dir: Path) -> dict:
    prim = Path(meas_dir) / f"{S.PRIMARY_MODEL}.json"  # O1/O3 are measured once per GPU, on the primary model
    if not prim.exists():
        return {}
    return {g: d["overhead"] for g, d in json.loads(prim.read_text()).get("gpus", {}).items() if d.get("overhead")}


def _build_with_pooled_nonblocking(meas: dict, tokens: int, k: int, fold_mode: str, overhead_by_gpu: dict,
                                   only_gpus: set | None = None) -> dict:
    out = build_profile(meas, tokens, k, fold_mode, overhead_by_gpu, only_gpus, skip_unusable=True)
    unclipped = [g["overhead_nonblocking_unclipped_ms"] for g in out["gpus"].values()]
    if unclipped:  # Task 7: one pooled constant for every GPU, clipped at 0 only here
        out["nonblocking_overhead_ms"] = shipped_nonblocking_ms(float(np.mean(unclipped)))
    return out


def _meta(fold_mode: str, **extra) -> dict:  # extra may replace source_dir
    return {
        "built": time.strftime("%Y-%m-%d"),
        "price_formula": "GPU list + 2 cores x 0.0000131 + 8 GiB x 0.00000222 per second",
        "fold_overhead_mode": fold_mode,
        "sensitivity_note": "'sensitivity' holds p90 and slowest-container tables (overhead added as in the main table); not graded data",
        "source_dir": "data/measured",
        **extra,
    }


def build_all(meas_dir: Path, profiles: dict | None = None, fold_mode: str = "auto", only_gpus: set | None = None) -> dict:
    profiles = profiles or DEFAULT_PROFILES
    out = {"_meta": _meta(fold_mode)}
    cache: dict[str, dict] = {}
    overhead_by_gpu = _overhead_by_gpu(meas_dir)
    for name, (model, tokens, k) in profiles.items():
        if model not in cache:
            path = Path(meas_dir) / f"{model}.json"
            cache[model] = json.loads(path.read_text()) if path.exists() else {}
        if not cache[model]:
            continue
        out[name] = _build_with_pooled_nonblocking(cache[model], tokens, k, fold_mode, overhead_by_gpu, only_gpus)
    return out


EMBED_EXT_KS = (1, 2, 4, 8)  # passages per call: the candidate embedding profiles of spec 12
EMBED_EXT_PATH = ROOT / "data" / "measured" / P.EMBED_EXT_DIR / "bge-m3.json"
EMBED_EXT_OUT = ROOT / "data" / "v2" / "profiles_embed_ext.json"


def build_embed_ext(meas_dir: Path, ext_path: Path = EMBED_EXT_PATH, ks=EMBED_EXT_KS, fold_mode: str = "auto") -> dict:
    """Candidate embedder profiles `embed-bge-m3-k<k>` (512 tokens, k passages per call) from the bge-m3 sweep at P <= 256.

    Same code path as the shipped `embed-bge-m3`: build_profile with the same overhead (O1/O3 from the primary model's
    file in meas_dir) and the same pooled non-blocking constant, except that containers flagged `aborted` are dropped first (listed in `_meta`). Cold starts are not re-measured by the extension: a GPU
    with none in ext_path takes them from meas_dir/bge-m3.json (same model, revision and image).
    """
    meas = json.loads(Path(ext_path).read_text())
    old = Path(meas_dir) / "bge-m3.json"
    old_gpus = json.loads(old.read_text()).get("gpus", {}) if old.exists() else {}
    for gpu, gdoc in meas["gpus"].items():
        if not gdoc.get("cold_starts"):
            gdoc["cold_starts"] = old_gpus.get(gpu, {}).get("cold_starts", [])
    ob = _overhead_by_gpu(meas_dir)
    ext = Path(ext_path)
    try:  # the actual file, repo-relative when inside the repo (no local absolute path in a committed file)
        shown = str(ext.resolve().relative_to(ROOT))
    except ValueError:
        shown = str(ext)
    dropped = {}
    for gpu, gdoc in meas["gpus"].items():  # a container that hit its deadline would cap the GPU's common P: the replacement decides
        conts = gdoc.get("containers", [])
        if any(c.get("aborted") for c in conts):
            dropped[gpu] = [c.get("container_id") for c in conts if c.get("aborted")]
            gdoc["containers"] = [c for c in conts if not c.get("aborted")]
    out = {"_meta": _meta(fold_mode, source_dir=shown, dropped_aborted=dropped, source_sha256=hashlib.sha256(ext.read_bytes()).hexdigest(),
                          extension="bge-m3 sweep at P <= 256 (spec 12); cold starts from the 2026-12-25 bge-m3 run")}
    for k in ks:
        out[f"embed-bge-m3-k{k}"] = _build_with_pooled_nonblocking(meas, 512, k, fold_mode, ob)
    return out


INRUN_PROFILE = "rerank-std"
REARM_PROBE_PATH = ROOT / "data" / "measured" / "rearm_probe_design4.json"


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rearm_lookup_ms(probe: dict) -> dict[str, float]:
    """Design 4's per-W re-arm extra: delta(W) - delta(0) - W from the probe's per-W median delays (D1)."""
    d = {int(w): float(v["median"]) for w, v in probe["delta_by_wait"].items()}
    return {str(w): d[w] - d[0] - w for w in sorted(d) if w != 0}


def build_inrun(measured: Path, sweep: Path, probe: Path = REARM_PROBE_PATH, rearm_ms: float = V2_REARM_MS,
                wait_ms: float = S.VALIDATION_WAIT_MS) -> dict:
    """The profiles file at `sweep` with rerank-std's latency_ms, overhead_blocking_ms and overhead_nonblocking_ms
    (= o1_gpu - g_gpu(1) at 0.1 ms; the unclipped field dropped) per GPU, gap_model, nonblocking_overhead_ms and
    provenance.inrun replaced by the in-run rebuild (inrun_rebuild.rebuild); every other
    profile and field is kept as read. Raises, building nothing, on any estimator error or a GPU the rebuild lacks."""
    from modal_profiling import inrun_rebuild as IR

    base = json.loads(Path(sweep).read_text())
    prof = base[INRUN_PROFILE]
    sw = IR.sweep_handler(base, INRUN_PROFILE)
    res = IR.rebuild(json.loads(Path(measured).read_text()), rearm_ms=rearm_ms, wait_ms=wait_ms, sweep=sw)
    missing = sorted(set(prof["gpus"]) - set(res["gpus"]))
    if missing:
        raise ValueError(f"{INRUN_PROFILE}: no in-run rebuild for {missing}; nothing is written")
    for gpu, g in prof["gpus"].items():
        r = res["gpus"][gpu]
        g["latency_ms"] = {str(b): round(v, 3) for b, v in sorted(r["latency_ms"].items())}
        g["overhead_blocking_ms"] = r["overhead_blocking_ms"]
        g["overhead_nonblocking_ms"] = round(r["o1_minus_g1"], 1)  # o1_gpu - g_gpu(1): the v2b accounting
        g.pop("overhead_nonblocking_unclipped_ms", None)
    prof["gap_model"] = res["gap_model"]
    prof["nonblocking_overhead_ms"] = res["nonblocking_overhead_ms"]
    per_gpu = ("gamma", "g16", "g1", "offset", "o1", "o1_minus_g1", "h_ms", "n_containers_per_key", "h_over_b_rises",
               "pava_changed_h_prime", "gc16", "container_slopes")
    prof.setdefault("provenance", {})["inrun"] = {
        "rule": IR.INRUN_RULE, "rule_text": IR.INRUN_RULE_TEXT,
        "measured_sha256": _sha256(measured), "probe_sha256": _sha256(probe),
        "rearm_ms": rearm_ms, "wait_ms": wait_ms,
        "rearm_lookup_ms": rearm_lookup_ms(json.loads(Path(probe).read_text())),
        "key_floor": res["key_floor"], "g_common": res["g_common"],
        "sweep_h_ms": {g: {str(b): v for b, v in sorted(t.items())} for g, t in sorted(sw.items())},
        "h32_unvalidated": True,
        "gpus": {g: {k: ({str(b): v for b, v in r[k].items()} if isinstance(r[k], dict) else r[k]) for k in per_gpu}
                 for g, r in res["gpus"].items()},
        "checks": res["checks"], "host_sd": res["host_sd"],
        "stale_fields": ["sensitivity"],
        "stale_note": "sensitivity holds the sweep-era p90 and slowest-container tables; not rebuilt, not graded",
    }
    return base


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--measured-dir", default=str(ROOT / "data" / "measured"))
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--fold-overhead", choices=["auto", "always", "never"], default="auto")
    ap.add_argument("--embed-ext", action="store_true", help="candidate embed-bge-m3-k1/2/4/8 tables from --ext-measured (spec 12); --out defaults to data/v2/profiles_embed_ext.json")
    ap.add_argument("--ext-measured", default=str(EMBED_EXT_PATH), help="--embed-ext: the bge-m3 sweep file")
    ap.add_argument("--inrun", metavar="MEASURED_JSON", help="rebuild rerank-std from this B1.8a measurement file")
    ap.add_argument("--sweep", metavar="PROFILES_JSON", default=str(OUT_PATH),
                    help="--inrun: the profiles file read (rerank-std's pre-rebuild sweep table); "
                         "--out gets it rebuilt")
    ap.add_argument("--probe", default=str(REARM_PROBE_PATH), help="--inrun: the re-arm probe file (provenance)")
    a = ap.parse_args(argv)
    if a.embed_ext:
        dest = Path(a.out) if a.out != str(OUT_PATH) else EMBED_EXT_OUT  # never the default profiles file
        out = build_embed_ext(Path(a.measured_dir), Path(a.ext_measured), fold_mode=a.fold_overhead)
        dest.write_text(json.dumps(out, indent=1) + "\n")
        print(f"wrote {dest}: {[k for k in out if k != '_meta']}")
        return 0
    if a.inrun:
        out = build_inrun(Path(a.inrun), Path(a.sweep), Path(a.probe))
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
        print(f"wrote {a.out}: {INRUN_PROFILE} rebuilt from {a.inrun}")
        return 0
    out = build_all(Path(a.measured_dir), fold_mode=a.fold_overhead)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {a.out}: {[k for k in out if k != '_meta']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
