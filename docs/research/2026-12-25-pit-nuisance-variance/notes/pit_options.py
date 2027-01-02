import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script folder from sys.path
import numpy as np
import pit_nuisance_sim as P
rng = P.rng
TAU = 0.02
N = P.N

# Berger-Boos grid of AD 96th percentiles (alpha - beta = 0.04) under omitted drift
s_grid = np.arange(0, 0.0601, 0.0025)
m_grid = np.arange(0, 0.0601, 0.0025)
crit = np.zeros((len(m_grid), len(s_grid)))
for a, m in enumerate(m_grid):
    for b, s in enumerate(s_grid):
        yA, yB, _ = P.draw(TAU, m, s, R=1500)
        crit[a, b] = np.quantile(P.ad(P.u_omit(yA, yB, TAU)), 0.96)

def wh_chi2(k, z):
    return k * (1 - 2/(9*k) + z*np.sqrt(2/(9*k)))**3

def bb_reject(stat, Dm):
    n = Dm.shape[1]
    mbar = Dm.mean(1); S2 = Dm.var(1, ddof=1)
    sU = np.sqrt(np.maximum((n-1)*S2 / wh_chi2(n-1, -2.5758) - 0.003**2, 0))  # 99.5% upper
    mU = np.abs(mbar) + 3.04*np.sqrt(S2/n)                                       # 99.5% two-sided
    ia = np.minimum(np.ceil(mU/0.0025).astype(int), len(m_grid)-1)
    ib = np.minimum(np.ceil(sU/0.0025).astype(int), len(s_grid)-1)
    return stat > crit[ia, ib]

# bootstrap-sized critical value for LOO predictive at the null (random drift)
yA, yB, Dm = P.draw(TAU, 0, 0.013, R=8000)
loo_crit_rand = np.quantile(P.ad(P.u_loo(yA, yB, Dm, TAU)), 0.95)
yA, yB, Dm = P.draw(TAU, 0.013, 0.004, R=8000)
loo_crit_sys = np.quantile(P.ad(P.u_loo(yA, yB, Dm, TAU)), 0.95)
print(f"LOO bootstrap 95th pct: random-drift null {loo_crit_rand:.2f}, systematic null {loo_crit_sys:.2f}")

scen = [
  ("H0 random drift (mu 0, s 1.3%)",      dict(mu=0.0,   s=0.013)),
  ("H0 systematic (mu 1.3%, s 0.4%)",     dict(mu=0.013, s=0.004)),
  ("H0 larger drift (mu 0, s 2.6%)",      dict(mu=0.0,   s=0.026)),
  ("Alt: spread 25% too narrow",          dict(mu=0.0,   s=0.013, tau_true=TAU/0.75)),
  ("Alt: spread 40% too narrow",          dict(mu=0.0,   s=0.013, tau_true=TAU/0.6)),
  ("Alt: spread 25% too wide",            dict(mu=0.0,   s=0.013, tau_true=TAU*0.75)),
  ("Alt: level bias +2% (in margin)",     dict(mu=0.0,   s=0.013, bias=0.02)),
  ("Alt: level bias +5%",                 dict(mu=0.0,   s=0.013, bias=0.05)),
]
print(f"{'scenario':38s} {'omit/2.49':>9s} {'omit/10.96':>10s} {'BB':>6s} {'LOO/2.49':>9s} {'LOO/boot':>9s} {'LOO split':>9s}")
for name, kw in scen:
    yA, yB, Dm = P.draw(TAU, kw['mu'], kw['s'], bias=kw.get('bias', 0.0), tau_true=kw.get('tau_true'))
    so = P.ad(P.u_omit(yA, yB, TAU))
    ul = P.u_loo(yA, yB, Dm, TAU)
    sl = P.ad(ul)
    split = (P.ad(ul[:, :N]) > 3.103) | (P.ad(ul[:, N:]) > 3.103)  # AD 2.5% crit ~ 3.07? use 2.857 = 2.5%? see note
    print(f"{name:38s} {P.rate(so,2.492):9.3f} {P.rate(so,10.96):10.3f} {np.mean(bb_reject(so,Dm)):6.3f} {P.rate(sl,2.492):9.3f} {P.rate(sl,loo_crit_rand):9.3f} {np.mean(split):9.3f}")
