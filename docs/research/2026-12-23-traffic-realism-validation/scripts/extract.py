"""Per-window arrival statistics for CapacityBench synthetic traffic (dev seeds only) and real traces.

Usage:
  python -I extract.py <dl_dir> <worktree> <out_dir> [dev6_tasks.jsonl]

  <dl_dir>: folder of downloaded public traces (see README.md). <worktree>: a CapacityBench checkout; it is put on
  sys.path and its data/v2/tasks.jsonl is read. dev6_tasks.jsonl: the dev6 task file (default
  <worktree>/results/v2/tuning/dev6/tasks.jsonl); the DEV6_SNAPSHOT environment variable overrides it.

Writes <out_dir>/windows.jsonl: one row per (source, stream, window, W) with the statistics below, and
<out_dir>/gaps.jsonl: every internal inter-arrival gap >= 1 s, tagged with the window's row id.

Window statistics (x = sorted arrival times in [0, W) seconds, relative to window start):
  n, rate = n / W, iat_cv (needs n >= 3), idc_{1,10,60} = var/mean of bin counts, gaps = internal IATs,
  share_ge{12,30,60} = fraction of internal IATs >= X, n_ge12 = number of internal IATs >= 12 s,
  idle_ge12_frac = total length of internal gaps >= 12 s / W, max_gap_edges (counts window edges),
  peak1 / peak10 = busiest 1-s / 10-s bin over the mean bin, lag1 = lag-1 autocorrelation of 1-s counts.
Real windows are non-overlapping and aligned to the stream's first arrival; empty windows are dropped.
300-s real windows are the two halves of each sampled 600-s window.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
import sys
from collections import defaultdict

import numpy as np

DL, WT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
DEV6 = sys.argv[4] if len(sys.argv) > 4 else f"{WT}/results/v2/tuning/dev6/tasks.jsonl"
sys.path.insert(0, WT)
RNG = np.random.default_rng(20261223)  # analysis-only sampling of real windows
NAN = float("nan")
# stats that need sub-3-s resolution; set to NaN for Mooncake (timestamps quantised to 3 s)
FINE_STATS = ("iat_cv", "idc_1", "peak1", "lag1", "share_ge12", "share_ge30", "share_ge60")


def wstats(x: np.ndarray, W: int) -> tuple[dict, np.ndarray]:
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    iat = np.diff(x)
    r = {"n": n, "rate": n / W}
    r["iat_cv"] = float(iat.std() / iat.mean()) if n >= 3 and iat.mean() > 0 else NAN
    c = {}
    for b in (1, 10, 60):
        nb = W // b
        cb = np.bincount(np.minimum((x // b).astype(np.int64), nb - 1), minlength=nb)[:nb].astype(float)
        c[b] = cb
        r[f"idc_{b}"] = float(cb.var() / cb.mean())
    for g in (12, 30, 60):
        r[f"share_ge{g}"] = float((iat >= g).mean()) if len(iat) else NAN
    r["n_ge12"] = int((iat >= 12).sum())
    r["n_ge30"] = int((iat >= 30).sum())
    r["idle_ge12_frac"] = float(iat[iat >= 12].sum() / W)
    r["max_gap_edges"] = float(np.diff(np.concatenate([[0.0], x, [float(W)]])).max())
    r["peak1"] = float(c[1].max() / c[1].mean())
    r["peak10"] = float(c[10].max() / c[10].mean())
    r["peak60"] = float(c[60].max() / c[60].mean())
    r["trough60"] = float(c[60].min() / c[60].mean())
    a, b2 = c[1][:-1], c[1][1:]
    r["lag1"] = float(np.corrcoef(a, b2)[0, 1]) if a.std() > 0 and b2.std() > 0 else NAN
    return r, iat[iat >= 1.0]


rows: list[dict] = []
gaps: list[dict] = []


def emit(meta: dict, x: np.ndarray, W: int, coarse: bool = False) -> None:
    if len(x) == 0:
        return
    r, g = wstats(x, W)
    if coarse:
        for k in FINE_STATS:
            r[k] = NAN
    rid = len(rows)
    rows.append({"id": rid, "W": W, **meta, **r})
    gaps.append({"id": rid, "gaps": [round(float(v), 3) for v in g]})


def real_windows(t: np.ndarray, meta: dict, max_windows: int | None = None, coarse: bool = False) -> None:
    """All non-empty aligned 600-s windows of a stream (optionally a seeded sample), plus their 300-s halves."""
    t = np.sort(t)
    t = t - t[0]
    nw = int(t[-1] // 600)
    k = (t // 600).astype(np.int64)
    ks = np.unique(k[k < nw])
    if max_windows is not None and len(ks) > max_windows:
        ks = np.sort(RNG.choice(ks, size=max_windows, replace=False))
    lo_idx = np.searchsorted(t, ks * 600.0)
    hi_idx = np.searchsorted(t, (ks + 1) * 600.0)
    for kk, a, b in zip(ks, lo_idx, hi_idx):
        x = t[a:b] - kk * 600.0
        emit({**meta, "win": int(kk)}, x, 600, coarse)
        for h in (0, 1):
            xh = x[(x >= 300 * h) & (x < 300 * (h + 1))] - 300 * h
            emit({**meta, "win": int(kk) * 2 + h}, xh, 300, coarse)


_day_cache: dict[str, int] = {}


def ts_seconds(s: str) -> float:
    d = s[:10]
    day = _day_cache.get(d)
    if day is None:
        day = _day_cache[d] = dt.date.fromisoformat(d).toordinal()
    tp = s[11:].split("+")[0]
    h, m, sec = tp.split(":")
    return day * 86400.0 + int(h) * 3600 + int(m) * 60 + float(sec)


def read_ts_csv(path: str) -> np.ndarray:
    with open(path) as f:
        next(f)
        return np.array([ts_seconds(line.split(",", 1)[0]) for line in f])


def az24_sample(path: str, meta: dict, k_windows: int) -> None:
    """Seek-sample 600-s windows from a time-sorted 1-week CSV without reading the whole file."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        f.readline()
        t0 = ts_seconds(f.readline().decode().split(",", 1)[0])
        f.seek(size - 4096)
        t_end = ts_seconds(f.readlines()[-1].decode().split(",", 1)[0])
        nw = int((t_end - t0) // 600)
        offs = np.sort(RNG.uniform(0, size * 0.995, size=k_windows * 2))
        seen = set()
        for off in offs:
            if len(seen) >= k_windows:
                break
            f.seek(int(off))
            f.readline()
            line = f.readline()
            if not line:
                continue
            tf = ts_seconds(line.decode().split(",", 1)[0])
            kk = int(np.ceil((tf - t0) / 600.0))
            if kk in seen or kk >= nw:
                continue
            seen.add(kk)
            lo, hi = t0 + kk * 600.0, t0 + (kk + 1) * 600.0
            xs = [tf] if tf >= lo else []
            for line in f:
                v = ts_seconds(line.decode().split(",", 1)[0])
                if v >= hi:
                    break
                if v >= lo:
                    xs.append(v)
            x = np.array(xs) - lo
            emit({**meta, "win": kk}, x, 600)
            for h in (0, 1):
                xh = x[(x >= 300 * h) & (x < 300 * (h + 1))] - 300 * h
                emit({**meta, "win": kk * 2 + h}, xh, 300)
    print(meta["stream"], "sampled", len(seen), "of", nw, "windows", flush=True)


# ---------------------------------------------------------------- real traces
for fn, nm in [("AzureLLMInferenceTrace_code.csv", "azure2023_code"), ("AzureLLMInferenceTrace_conv.csv", "azure2023_conv")]:
    real_windows(read_ts_csv(f"{DL}/{fn}"), {"src": "real", "family": "Azure LLM 2023", "stream": nm})
    print(nm, "done", flush=True)

for fn, nm in [("az24_code.csv", "azure2024_code"), ("az24_conv.csv", "azure2024_conv")]:
    az24_sample(f"{DL}/{fn}", {"src": "real", "family": "Azure LLM 2024", "stream": nm}, k_windows=150)

for fn, nm in [("mooncake_conv.jsonl", "mooncake_conv"), ("mooncake_tool.jsonl", "mooncake_tool")]:
    t = np.array([json.loads(l)["timestamp"] for l in open(f"{DL}/{fn}")], float) / 1000.0
    real_windows(t, {"src": "real", "family": "Mooncake (3-s quantised)", "stream": nm}, coarse=True)
print("mooncake done", flush=True)

# BurstGPT: integer-second timestamps; dequantised with U[0,1) jitter (seeded) so 1-s stats are not tie artefacts.
bg = defaultdict(list)
with open(f"{DL}/BurstGPT_1.csv") as f:
    for r in csv.DictReader(f):
        bg[f"burstgpt_{r['Model']}_{r['Log Type'].split()[0].lower()}"].append(float(r["Timestamp"]))
for nm, ts in sorted(bg.items()):
    t = np.array(ts) + RNG.uniform(0, 1, size=len(ts))
    real_windows(t, {"src": "real", "family": "BurstGPT", "stream": nm}, max_windows=250)
print("burstgpt done", flush=True)

# Azure Functions 2021: per (app, func) stream; arrival = end_timestamp - duration.
af = defaultdict(list)
with open(f"{DL}/af2021/AzureFunctionsInvocationTraceForTwoWeeksJan2021.txt") as f:
    next(f)
    for line in f:
        a, fu, e, d = line.rstrip("\n").split(",")
        af[(a, fu)].append(float(e) - float(d))
n_af = 0
for (a, fu), ts in sorted(af.items()):
    t = np.array(ts)
    if len(t) < 2 or t.max() - t.min() < 600:
        continue
    n_af += 1
    real_windows(t, {"src": "real", "family": "Azure Functions 2021", "stream": f"af_{a[:8]}_{fu[:8]}"}, max_windows=20)
print("af2021 done, functions used:", n_af, flush=True)

# ---------------------------------------------------------------- synthetic traces (dev seeds only)
from capacitybench.schema import TrafficSpec, derive_seed  # noqa: E402
from capacitybench.traffic import arrivals  # noqa: E402

# dev6 is still being written by the round-6 run; read a snapshot (argument 4 or DEV6_SNAPSHOT) so the result is reproducible.
for path, setname in [(os.environ.get("DEV6_SNAPSHOT", DEV6), "dev6 (v2b round 6)"),
                      (f"{WT}/data/v2/tasks.jsonl", "data/v2 (Amendment A)")]:
    for line in open(path):
        task = json.loads(line)
        seed = derive_seed(task["task_id"], "dev", 0)
        assert seed == task["dev_seed"], task["task_id"]
        spec = TrafficSpec(**task["traffic"])
        a = arrivals(spec, seed, warmup_s=60) / 1000.0
        H = spec.horizon_s
        x = a[(a >= 0) & (a < H)]
        emit({"src": "synthetic", "family": setname, "stream": task["task_id"], "shape": spec.kind,
              "profile": task["profile"], "base_rps": spec.base_rps, "peak_rps": spec.peak_rps,
              "n_bursts": len(spec.bursts), "win": 0}, x, H)
    print(setname, "done", flush=True)

os.makedirs(OUT, exist_ok=True)
with open(f"{OUT}/windows.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
with open(f"{OUT}/gaps.jsonl", "w") as f:
    for g in gaps:
        f.write(json.dumps(g) + "\n")
print("rows", len(rows))
