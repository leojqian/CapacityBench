import numpy as np
from math import erf, sqrt, log
rng=np.random.default_rng(0)
Phi=np.vectorize(lambda z:0.5*(1+erf(z/sqrt(2))))
n=64
for a in (0.05,0.10):
    print("DKW eps n=64 alpha",a, sqrt(log(2/a)/(2*n)), " one-sided", sqrt(log(1/a)/(2*n)))
# KS critical approx (asymptotic 1.358/sqrt(n))
print("KS crit asym 0.05", 1.358/sqrt(n))
def ks(u):
    u=np.sort(u); i=np.arange(1,len(u)+1)
    return max((i/len(u)-u).max(), (u-(i-1)/len(u)).max())
# null distribution of KS and W1 by MC
null_ks=np.array([ks(rng.random(n)) for _ in range(20000)]); c=np.quantile(null_ks,0.95)
print("MC KS crit 0.95",c)
for sig in (0.02,0.05,0.1,0.3):
  for b in (0.01,0.02,0.03,0.10):
    # true latency lognormal(0,sig); model predicts lognormal scaled by 1/(1+b) -> PIT u=Phi((log x + log(1+b))/sig)
    sup=float(np.max(np.abs(Phi(np.linspace(-4,4,2001)+np.log(1+b)/sig)-Phi(np.linspace(-4,4,2001)))))
    rej=np.mean([ks(Phi(rng.standard_normal(n)+np.log(1+b)/sig))>c for _ in range(2000)])
    print(f"sigma={sig} bias={b}: sup PIT distortion={sup:.3f}, KS rejection rate n=64={rej:.2f}")
