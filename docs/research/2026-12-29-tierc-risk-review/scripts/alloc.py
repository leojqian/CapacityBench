import json, math, sys, numpy as np
from modal_profiling.validate import t_ppf
a = json.load(open("data/v2/rebuild_tiers.json")); loco = a["b"]["loco"]["conditions"]; ta = a["a"]["conditions"]
cross = a["b"]["cross_load"]["conditions"]
print("between-container SD (log r): condition  tierA  LOCO")
for c in sorted(loco): print(f"  {c:20s} {ta[c]['between_run_sd']:.3f}  {loco[c]['between_run_sd']:.3f}")
price = {"T4": 0.60, "L4": 0.83, "A10": 1.10, "L40S": 2.22, "A100-40GB": 2.44}  # $ per container, scaled from option A's $67
lo, hi = math.log(0.9), math.log(1.1); rng = np.random.default_rng(7)
def p(b, sd, k, n=40000):
    x = rng.normal(b, sd, (n, k)); m = x.mean(1); se = x.std(1, ddof=1) / math.sqrt(k); c = t_ppf(0.95, k - 1)
    return float(np.mean((m - c * se > lo) & (m + c * se < hi)))
for name, K in (("A 12/12/12/6/6", dict(T4=12, L4=12, A10=12, L40S=6, **{"A100-40GB": 6})),
                ("A' 12/12/12/9/9", dict(T4=12, L4=12, A10=12, L40S=9, **{"A100-40GB": 9})),
                ("A'' 12/12/15/12/12", dict(T4=12, L4=12, A10=15, L40S=12, **{"A100-40GB": 12})),
                ("all 12", dict(T4=12, L4=12, A10=12, L40S=12, **{"A100-40GB": 12}))):
    cost = 1.15 * sum(price[g] * k for g, k in K.items())
    out = []
    for pess in (False, True):
        tot = 1.0
        for c, v in loco.items():
            g = c.split(" ")[0]; b = v["mean_log_ratio"]
            if pess and c == "A10 load=0.8": b = cross[c]["mean_log_ratio"]
            tot *= p(b, v["between_run_sd"], K[g])
        out.append(tot)
    print(f"{name:22s} ~${cost:5.0f}  P(all pass) LOCO-bias {out[0]:.2f} | A10@0.8 at -5.5% {out[1]:.2f}")
