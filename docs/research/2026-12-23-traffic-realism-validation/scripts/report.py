"""Markdown tables from extract.py output. Usage: python report.py <out_dir>  (writes <out_dir>/tables.md)."""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

OUT = sys.argv[1]
rows = [json.loads(l) for l in open(f"{OUT}/windows.jsonl")]
gapmap = {g["id"]: np.array(g["gaps"]) for g in (json.loads(l) for l in open(f"{OUT}/gaps.jsonl"))}
CLASSES = ["<1", "1-10", "10-100", ">100"]
SYN = {600: "dev6 (v2b round 6)", 300: "data/v2 (Amendment A)"}
# (key, label, transform for W1: "log" = log10, "raw")
STATS = [("iat_cv", "inter-arrival CV", "log"), ("idc_1", "IDC 1 s", "log"), ("idc_10", "IDC 10 s", "log"),
         ("idc_60", "IDC 60 s", "log"), ("share_ge12", "share of IATs >= 12 s", "raw"),
         ("share_ge30", "share of IATs >= 30 s", "raw"), ("share_ge60", "share of IATs >= 60 s", "raw"),
         ("n_ge12", "gaps >= 12 s per window", "raw"), ("idle_ge12_frac", "time in gaps >= 12 s (frac)", "raw"),
         ("peak1", "peak-1s / mean", "log"), ("peak10", "peak-10s / mean", "log"),
         ("peak60", "peak-60s / mean", "log"), ("trough60", "min-60s / mean", "raw"),
         ("lag1", "lag-1 autocorr, 1-s counts", "raw")]


def cls(r: float) -> str:
    return "<1" if r < 1 else "1-10" if r < 10 else "10-100" if r < 100 else ">100"


for r in rows:
    r["cls"] = cls(r["rate"])


def vals(rs, k):
    v = np.array([r[k] for r in rs], dtype=float)
    return v[np.isfinite(v)]


def tf(v, how):
    return np.log10(np.maximum(v, 1e-3)) if how == "log" else v


def w1(a, b):
    """1-Wasserstein distance between two empirical 1-D distributions (= integral |F_a - F_b|)."""
    if len(a) == 0 or len(b) == 0:
        return math.nan
    a, b = np.sort(a), np.sort(b)
    allv = np.sort(np.concatenate([a, b]))
    d = np.diff(allv)
    fa = np.searchsorted(a, allv[:-1], side="right") / len(a)
    fb = np.searchsorted(b, allv[:-1], side="right") / len(b)
    return float(np.sum(np.abs(fa - fb) * d))


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    if abs(x) >= 1000:
        return f"{x:.0f}"
    if abs(x) >= 100:
        return f"{x:.0f}"
    if abs(x) >= 10:
        return f"{x:.1f}"
    if x != 0 and abs(x) < 0.01:
        return f"{x:.1e}"
    return f"{x:.{nd}f}"


def q(v, p):
    return float(np.quantile(v, p)) if len(v) else math.nan


L: list[str] = []
P = L.append

# ---------------------------------------------------------------- window counts
for W in (600, 300):
    P(f"\n### Window counts, W = {W} s (non-empty windows)\n")
    fams = sorted({r["family"] for r in rows if r["W"] == W}, key=lambda f: (f in SYN.values(), f))
    P("| family | " + " | ".join(CLASSES) + " | total |")
    P("|---|" + "---|" * (len(CLASSES) + 1))
    for fam in fams:
        c = Counter(r["cls"] for r in rows if r["W"] == W and r["family"] == fam)
        P(f"| {fam} | " + " | ".join(str(c.get(k, 0)) for k in CLASSES) + f" | {sum(c.values())} |")


def comparison(W: int, real_filter=lambda r: True, title_extra=""):
    syn = [r for r in rows if r["W"] == W and r["family"] == SYN[W]]
    real = [r for r in rows if r["W"] == W and r["src"] == "real" and real_filter(r)]
    P(f"\n### {SYN[W]} vs real, W = {W} s{title_extra}\n")
    P("Cells: median [p5, p95]. `in` = share of synthetic windows inside the pooled real [p5, p95]. W1 is on log10 "
      "for CV, IDC and peak ratios, raw otherwise. `real-real W1` = the largest W1 between two real families that "
      "each have >= 10 windows in the class (a yardstick for how far apart real sources already are).\n")
    for c in CLASSES:
        s = [r for r in syn if r["cls"] == c]
        re_ = [r for r in real if r["cls"] == c]
        if not s:
            continue
        P(f"\n**Rate class {c} req/s** — synthetic n = {len(s)}, real n = {len(re_)}"
          + (" (real families: " + ", ".join(f"{k} {v}" for k, v in Counter(r['family'] for r in re_).most_common())
             + ")" if re_ else "") + "\n")
        P("| statistic | real | synthetic | in | W1 | real-real W1 | verdict |")
        P("|---|---|---|---|---|---|---|")
        fam_groups = defaultdict(list)
        for r in re_:
            fam_groups[r["family"]].append(r)
        for k, lab, how in STATS:
            rv, sv = vals(re_, k), vals(s, k)
            if len(sv) == 0:
                continue
            if len(rv) < 10:
                P(f"| {lab} | – (n={len(rv)}) | {fmt(q(sv, .5))} [{fmt(q(sv, .05))}, {fmt(q(sv, .95))}] | – | – | – "
                  f"| not represented |")
                continue
            lo, hi = q(rv, .05), q(rv, .95)
            inside = float(((sv >= lo - 1e-12) & (sv <= hi + 1e-12)).mean())
            d = w1(tf(rv, how), tf(sv, how))
            rr = [w1(tf(vals(a, k), how), tf(vals(b, k), how))
                  for (fa, a), (fb, b) in combinations(fam_groups.items(), 2)
                  if len(vals(a, k)) >= 10 and len(vals(b, k)) >= 10]
            verdict = "inside" if inside >= 0.8 else "partly outside" if inside >= 0.2 else "outside"
            P(f"| {lab} | {fmt(q(rv, .5))} [{fmt(lo)}, {fmt(hi)}] | {fmt(q(sv, .5))} [{fmt(q(sv, .05))}, "
              f"{fmt(q(sv, .95))}] | {inside:.2f} | {fmt(d)} | {fmt(max(rr)) if rr else '–'} | {verdict} |")


comparison(600)
comparison(300)
comparison(600, lambda r: r["n"] >= 20, " — sensitivity: real windows with >= 20 requests only")

# ---------------------------------------------------------------- synthetic by shape
for W in (600, 300):
    P(f"\n### {SYN[W]}: medians by shape and rate class (W = {W} s)\n")
    keys = ["iat_cv", "idc_1", "idc_10", "idc_60", "n_ge12", "idle_ge12_frac", "peak1", "peak10", "peak60", "trough60", "lag1"]
    P("| shape | class | n | " + " | ".join(keys) + " |")
    P("|---|---|---|" + "---|" * len(keys))
    for shape in ("steady", "diurnal", "burst"):
        for c in CLASSES:
            s = [r for r in rows if r["W"] == W and r["family"] == SYN[W] and r.get("shape") == shape and r["cls"] == c]
            if s:
                P(f"| {shape} | {c} | {len(s)} | " + " | ".join(fmt(q(vals(s, k), .5)) for k in keys) + " |")

# ---------------------------------------------------------------- real by family
for W in (600,):
    P(f"\n### Real: medians by family and rate class (W = {W} s)\n")
    keys = ["iat_cv", "idc_1", "idc_10", "idc_60", "n_ge12", "idle_ge12_frac", "peak1", "peak10", "peak60", "trough60", "lag1"]
    P("| family | class | n | " + " | ".join(keys) + " |")
    P("|---|---|---|" + "---|" * len(keys))
    for fam in sorted({r["family"] for r in rows if r["src"] == "real"}):
        for c in CLASSES:
            s = [r for r in rows if r["W"] == W and r["family"] == fam and r["cls"] == c]
            if s:
                P(f"| {fam} | {c} | {len(s)} | " + " | ".join(fmt(q(vals(s, k), .5)) for k in keys) + " |")

# ---------------------------------------------------------------- joint: rate x gap prevalence
EDGES = [0, 0.1, 1, 3, 10, 30, 100, 300, 1e9]
ELAB = ["<0.1", "0.1-1", "1-3", "3-10", "10-30", "30-100", "100-300", ">=300"]


def rbin(r):
    return ELAB[int(np.searchsorted(EDGES, r, side="right")) - 1]


for W in (600, 300):
    P(f"\n### Joint distribution: window rate x number of gaps >= 12 s (W = {W} s)\n")
    P("Cells: windows with 0 / 1 / 2-3 / >= 4 internal gaps >= 12 s; then the share with >= 1 gap >= 12 s and with "
      ">= 1 gap >= 30 s.\n")
    P("| rate (req/s) | real: 0 / 1 / 2-3 / 4+ | real >=1 gap12 | real >=1 gap30 | synthetic: 0 / 1 / 2-3 / 4+ "
      "| synthetic >=1 gap12 | synthetic >=1 gap30 | synthetic shapes with gap12 |")
    P("|---|---|---|---|---|---|---|---|")
    for b in ELAB:
        re_ = [r for r in rows if r["W"] == W and r["src"] == "real" and rbin(r["rate"]) == b]
        s = [r for r in rows if r["W"] == W and r["family"] == SYN[W] and rbin(r["rate"]) == b]
        if not re_ and not s:
            continue

        def buckets(rs):
            n = np.array([r["n_ge12"] for r in rs])
            return f"{(n == 0).sum()} / {(n == 1).sum()} / {((n >= 2) & (n <= 3)).sum()} / {(n >= 4).sum()}"

        def share(rs, k):
            return f"{np.mean([r[k] >= 1 for r in rs]):.2f}" if rs else "–"
        sh = Counter(r["shape"] for r in s if r["n_ge12"] >= 1)
        P(f"| {b} | {buckets(re_) if re_ else '–'} | {share(re_, 'n_ge12')} | {share(re_, 'n_ge30')} | "
          f"{buckets(s) if s else '–'} | {share(s, 'n_ge12')} | {share(s, 'n_ge30')} | "
          f"{', '.join(f'{k} {v}' for k, v in sh.items()) or '–'} |")

# ---------------------------------------------------------------- gap length distribution (>= 12 s), pooled
for W in (600, 300):
    P(f"\n### Idle-gap lengths >= 12 s, pooled per rate class (W = {W} s)\n")
    P("| class | source | windows | gaps >= 12 s | p25 | p50 | p75 | p90 | max | gaps >= 1 s: share >= 12 s |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for c in CLASSES:
        for lab, sel in (("real", lambda r: r["src"] == "real"), ("synthetic", lambda r: r["family"] == SYN[W])):
            rs = [r for r in rows if r["W"] == W and r["cls"] == c and sel(r) and math.isfinite(r["share_ge12"])]
            if not rs:
                continue
            g = np.concatenate([gapmap[r["id"]] for r in rs]) if rs else np.array([])
            g12 = g[g >= 12]
            if len(g12):
                qs = " | ".join(fmt(q(g12, p)) for p in (.25, .5, .75, .9, 1.0))
            else:
                qs = " | ".join(["–"] * 5)
            P(f"| {c} | {lab} | {len(rs)} | {len(g12)} | {qs} | {fmt(len(g12) / len(g) if len(g) else math.nan)} |")

# ---------------------------------------------------------------- the key check
P("\n### High-rate windows paired with long gaps\n")
P("| W | source | windows with rate >= 10 | of which >= 1 gap >= 12 s | >= 1 gap >= 30 s | median gaps >= 12 s (those) |")
P("|---|---|---|---|---|---|")
for W in (600, 300):
    for lab, sel in (("real", lambda r: r["src"] == "real"), (SYN[W], lambda r: r["family"] == SYN[W])):
        rs = [r for r in rows if r["W"] == W and r["rate"] >= 10 and sel(r)]
        g = [r for r in rs if r["n_ge12"] >= 1]
        P(f"| {W} | {lab} | {len(rs)} | {len(g)} ({len(g) / max(len(rs), 1):.0%}) | "
          f"{sum(r['n_ge30'] >= 1 for r in rs)} | {fmt(float(np.median([r['n_ge12'] for r in g]))) if g else '–'} |")
P("\nSynthetic windows with rate >= 10 req/s and >= 1 gap >= 12 s:\n")
P("| W | task | shape | base rps | peak rps | bursts | window rate | gaps >= 12 s | time in gaps >= 12 s |")
P("|---|---|---|---|---|---|---|---|---|")
for W in (600, 300):
    for r in sorted((r for r in rows if r["W"] == W and r["family"] == SYN[W] and r["rate"] >= 10 and r["n_ge12"] >= 1),
                    key=lambda r: -r["rate"]):
        P(f"| {W} | {r['stream']} | {r['shape']} | {r['base_rps']} | {r['peak_rps']} | {r['n_bursts']} | "
          f"{fmt(r['rate'])} | {r['n_ge12']} | {r['idle_ge12_frac']:.2f} |")
# real 1-10 with gaps
P("\nReal windows at 1-10 req/s with >= 1 gap >= 12 s, by family (W = 600):\n")
P("| family | windows 1-10 | with gap >= 12 s |")
P("|---|---|---|")
for fam in sorted({r["family"] for r in rows if r["src"] == "real"}):
    rs = [r for r in rows if r["W"] == 600 and r["family"] == fam and r["cls"] == "1-10"]
    if rs:
        P(f"| {fam} | {len(rs)} | {sum(r['n_ge12'] >= 1 for r in rs)} |")

# ---------------------------------------------------------------- per-shape inside fractions
for W in (600, 300):
    P(f"\n### Share of synthetic windows inside the real [p5, p95], by shape (W = {W} s)\n")
    keys = [k for k, _, _ in STATS]
    P("| class | shape | n | " + " | ".join(keys) + " |")
    P("|---|---|---|" + "---|" * len(keys))
    for c in CLASSES:
        re_ = [r for r in rows if r["W"] == W and r["src"] == "real" and r["cls"] == c]
        if len(re_) < 10:
            continue
        for shape in ("steady", "diurnal", "burst"):
            s = [r for r in rows if r["W"] == W and r["family"] == SYN[W] and r.get("shape") == shape and r["cls"] == c]
            if not s:
                continue
            cells = []
            for k in keys:
                rv, sv = vals(re_, k), vals(s, k)
                if len(rv) < 10 or len(sv) == 0:
                    cells.append("–")
                    continue
                lo, hi = q(rv, .05), q(rv, .95)
                cells.append(f"{((sv >= lo - 1e-12) & (sv <= hi + 1e-12)).mean():.2f}")
            P(f"| {c} | {shape} | {len(s)} | " + " | ".join(cells) + " |")

# ---------------------------------------------------------------- window rate distribution per family
P("\n### Window mean rate (req/s) by family, W = 600 s: quantiles p5 / p25 / p50 / p75 / p95 / max\n")
P("| family | windows | p5 | p25 | p50 | p75 | p95 | max |")
P("|---|---|---|---|---|---|---|---|")
for fam in sorted({r["family"] for r in rows if r["W"] == 600}, key=lambda f: (f in SYN.values(), f)):
    v = vals([r for r in rows if r["W"] == 600 and r["family"] == fam], "rate")
    P(f"| {fam} | {len(v)} | " + " | ".join(fmt(q(v, p)) for p in (.05, .25, .5, .75, .95, 1.0)) + " |")
v = vals([r for r in rows if r["W"] == 300 and r["family"] == SYN[300]], "rate")
P(f"| {SYN[300]} (W = 300) | {len(v)} | " + " | ".join(fmt(q(v, p)) for p in (.05, .25, .5, .75, .95, 1.0)) + " |")

# ---------------------------------------------------------------- slow rate swing: real week vs synthetic diurnal
P("\n### Rate swing: real (across a week of 600-s windows) vs synthetic diurnal (inside one trace)\n")
P("| source | what | p95 / p5 of 600-s window rates | max / min |")
P("|---|---|---|---|")
for st in ("azure2024_code", "azure2024_conv"):
    v = vals([r for r in rows if r["W"] == 600 and r["stream"] == st], "rate")
    P(f"| {st} | 150 sampled windows over 7 days | {q(v, .95) / q(v, .05):.2f} | {v.max() / v.min():.2f} |")
for W in (600, 300):
    d = [r for r in rows if r["W"] == W and r["family"] == SYN[W] and r.get("shape") == "diurnal"]
    ratio = np.array([r["peak_rps"] / max(r["base_rps"], 1e-9) for r in d])
    P(f"| {SYN[W]} diurnal | peak_rps / base_rps inside one {W}-s trace, n = {len(d)} | median {np.median(ratio):.1f}, "
      f"p5 {q(ratio, .05):.1f}, p95 {q(ratio, .95):.1f} | {ratio.max():.1f} |")

# ---------------------------------------------------------------- gap-length W1
P("\n### W1 between pooled gap-length distributions (gaps >= 12 s, log10 seconds)\n")
P("| W | synthetic (burst windows) vs | real class | W1 | synthetic median | real median |")
P("|---|---|---|---|---|---|")
for W in (600, 300):
    sg = np.concatenate([gapmap[r["id"]] for r in rows if r["W"] == W and r["family"] == SYN[W] and r.get("shape") == "burst"])
    sg = sg[sg >= 12]
    for c in ("<1", "1-10"):
        rg = np.concatenate([gapmap[r["id"]] for r in rows if r["W"] == W and r["src"] == "real" and r["cls"] == c
                             and r.get("family") != "Mooncake (3-s quantised)"])
        rg = rg[rg >= 12]
        P(f"| {W} | {len(sg)} gaps | {c} ({len(rg)} gaps) | {w1(np.log10(rg), np.log10(sg)):.3f} | "
          f"{np.median(sg):.1f} | {np.median(rg):.1f} |")

open(f"{OUT}/tables.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
