import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script folder from sys.path
import numpy as np
import pit_nuisance_sim as P
TAU = 0.02; N = P.N

def z_loo(yA, yB, Dm, tau, eta=0.003):
    tot = Dm.sum(1, keepdims=True); tot2 = (Dm**2).sum(1, keepdims=True)
    m = (tot - Dm)/(N-1); var = ((tot2 - Dm**2) - (N-1)*m**2)/(N-2)
    sd = np.sqrt(tau**2 + np.maximum(var - eta**2, 0))
    return (yA + m)/sd, (yB - m)/sd   # standardised residuals = Phi^-1(PIT)

def disp_stat(zA, zB):
    # location-free: pooled within-load variance of Phi^-1(u), each load centred on its own mean
    v = (((zA - zA.mean(1, keepdims=True))**2).sum(1) + ((zB - zB.mean(1, keepdims=True))**2).sum(1)) / (2*(N-1))
    return np.abs(np.log(v))   # two-sided

yA, yB, Dm = P.draw(TAU, 0, 0.013, R=20000)
c_r = np.quantile(disp_stat(*z_loo(yA, yB, Dm, TAU)), 0.95)
yA, yB, Dm = P.draw(TAU, 0.013, 0.004, R=20000)
c_s = np.quantile(disp_stat(*z_loo(yA, yB, Dm, TAU)), 0.95)
c = max(c_r, c_s)
print(f"dispersion crit (95%): random null {c_r:.3f}, systematic null {c_s:.3f}; using {c:.3f}")
scen = [
  ("H0 random drift (mu 0, s 1.3%)",  dict(mu=0.0, s=0.013)),
  ("H0 systematic (mu 1.3%, s 0.4%)", dict(mu=0.013, s=0.004)),
  ("H0 larger drift (mu 0, s 2.6%)",  dict(mu=0.0, s=0.026)),
  ("Alt: spread 25% too narrow",      dict(mu=0.0, s=0.013, tau_true=TAU/0.75)),
  ("Alt: spread 40% too narrow",      dict(mu=0.0, s=0.013, tau_true=TAU/0.6)),
  ("Alt: spread 25% too wide",        dict(mu=0.0, s=0.013, tau_true=TAU*0.75)),
  ("Alt: level bias +2% (in margin)", dict(mu=0.0, s=0.013, bias=0.02)),
  ("Alt: level bias +5%",             dict(mu=0.0, s=0.013, bias=0.05)),
]
for name, kw in scen:
    yA, yB, Dm = P.draw(TAU, kw['mu'], kw['s'], bias=kw.get('bias', 0.0), tau_true=kw.get('tau_true'))
    print(f"{name:36s} {np.mean(disp_stat(*z_loo(yA, yB, Dm, TAU)) > c):.3f}")
