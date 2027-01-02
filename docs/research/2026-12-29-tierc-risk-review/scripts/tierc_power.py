import json, math, sys, numpy as np
sys.path.insert(0, ".")
from modal_profiling.validate import t_ppf
a = json.load(open("data/v2/rebuild_tiers.json"))
K = {"T4": 12, "L4": 12, "A10": 12, "L40S": 6, "A100-40GB": 6}
lo, hi = math.log(0.9), math.log(1.1)
rng = np.random.default_rng(20261229)
def p_pass(bias, sd, k, n=40000):
    x = rng.normal(bias, sd, size=(n, k)); m = x.mean(1); se = x.std(1, ddof=1) / math.sqrt(k); c = t_ppf(0.95, k - 1)
    return float(np.mean((m - c * se > lo) & (m + c * se < hi)))
loco = a["b"]["loco"]["conditions"]; cross = a["b"]["cross_load"]["conditions"]
for label, sdmult, a10_override in (("LOCO bias, LOCO sd", 1.0, None), ("LOCO bias, sd x1.5", 1.5, None),
                                    ("A10@0.8 at cross-load -5.5%, LOCO sd", 1.0, True), ("A10@0.8 at -5.5%, sd x1.5", 1.5, True)):
    tot, worst = 1.0, []
    for cond, v in sorted(loco.items()):
        gpu = cond.split(" ")[0]; bias = v["mean_log_ratio"]; sd = (v["between_run_sd"] or 0.03) * sdmult
        if a10_override and cond == "A10 load=0.8": bias = cross["A10 load=0.8"]["mean_log_ratio"]
        p = p_pass(bias, sd, K[gpu]); tot *= p; worst.append((round(p, 3), cond, round(math.exp(bias) - 1, 3), round(sd, 3)))
    worst.sort()
    print(f"{label:38s} P(all 10 pass) = {tot:.2f}; weakest: {worst[:3]}")
