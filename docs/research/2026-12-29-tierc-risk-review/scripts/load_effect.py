"""Input-level: within-container handler and gap at the same batch size, load 0.8 vs 0.5. No end-to-end ratio."""
import json, sys, numpy as np
from collections import defaultdict
from modal_profiling import inrun_rebuild as IR
doc = json.load(open(sys.argv[1]))
rows = IR.batch_rows(doc)
h = defaultdict(list); gp = defaultdict(list); sizes = defaultdict(list)
for r in rows:
    h[(r["gpu"], r["container"], r["load"], r["b"])].append(r["handler_ms"])
    if r["load"] == 0.8: sizes[r["gpu"]].append(r["b"])
    if r["kind"] == IR.PARTIAL: gp[(r["gpu"], r["container"], r["load"], r["b"])].append(r["gap_ms"])
for gpu in sorted({k[0] for k in h}):
    lr, lg, w = [], [], []
    per_c = defaultdict(list)
    for (g, c, ld, b), v in h.items():
        if g != gpu or ld != 0.5: continue
        v8 = h.get((g, c, 0.8, b), [])
        if len(v) >= 5 and len(v8) >= 5:
            x = np.log(np.median(v8) / np.median(v)); lr.append(x); w.append(min(len(v), len(v8))); per_c[c].append(x)
        g5, g8 = gp.get((g, c, 0.5, b), []), gp.get((g, c, 0.8, b), [])
        if len(g5) >= 5 and len(g8) >= 5: lg.append(np.median(g8) - np.median(g5))
    s = np.array(sizes[gpu])
    cm = {c: round(float(np.exp(np.median(v))) - 1, 4) for c, v in sorted(per_c.items())}
    print(f"{gpu:10s} handler 0.8/0.5 same (container,b): median {np.exp(np.median(lr))-1:+.2%} weighted mean {np.exp(np.average(lr, weights=w))-1:+.2%} "
          f"n_cells {len(lr)} | per container {cm} | gap diff median {np.median(lg) if lg else float('nan'):+.1f} ms (n {len(lg)}) | "
          f"load-0.8 batches b>7: {np.mean(s>7):.0%}, mean b {s.mean():.1f}")
