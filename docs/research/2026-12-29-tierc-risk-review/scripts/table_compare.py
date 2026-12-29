"""Compare the cross-load fold's table (fit at load 0.5, R5 extrapolation) with the full-data table, key by key. Tables only."""
import json, sys
from modal_profiling import inrun_rebuild as IR
doc = json.load(open(sys.argv[1])); prof = json.load(open(sys.argv[2]))
sweep = IR.sweep_handler(prof)
full = IR.rebuild(doc, sweep=sweep)
cross = IR.rebuild(doc, select=lambda g, c, ld, s: ld == 0.5, sweep=sweep, extrapolate_top=True)
for gpu in sorted(full["gpus"]):
    F, C = full["gpus"][gpu], cross["gpus"][gpu]
    lf = {int(k): v for k, v in F["latency_ms"].items()}; lc = {int(k): v for k, v in C["latency_ms"].items()}
    ks = [k for k in (1, 2, 4, 6, 8, 10, 12, 14, 16) if k in lf and k in lc]
    print(f"{gpu:10s} top_key {C.get('top_key')} | h' cross/full: " + " ".join(f"{k}:{lc[k]/lf[k]-1:+.1%}" for k in ks))
print("g_common full", round(full["g_common"], 2), "cross", round(cross["g_common"], 2), "| nb full", full["nonblocking_overhead_ms"], "cross", cross["nonblocking_overhead_ms"])
