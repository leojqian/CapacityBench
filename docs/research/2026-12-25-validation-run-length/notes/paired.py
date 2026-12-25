import numpy as np
def soj(a,s):
    N=len(a); w=np.zeros(N)
    for i in range(1,N): w[i]=max(0.0,w[i-1]+s[i-1]-a[i])
    return w+s
p95=lambda x: np.percentile(x,95,method="inverted_cdf")
rng=np.random.default_rng(1)
for rho in [0.5,0.7]:
  for n in [600,9000]:
    up=[];pr=[];sysv=[]
    for _ in range(300):
        warm=1000
        a=rng.exponential(1/rho,n+warm)
        s_sys=rng.lognormal(-0.005,0.1,n+warm)   # "real" service: CV 10%
        s_mod=np.ones(n+warm)                     # model: deterministic mean
        ys=p95(soj(a,s_sys)[warm:])
        ym_paired=p95(soj(a,s_mod)[warm:])
        a2=rng.exponential(1/rho,n+warm)
        ym_indep=p95(soj(a2,s_mod)[warm:])
        sysv.append(ys); pr.append(np.log(ys/ym_paired)); up.append(np.log(ys/ym_indep))
    print(f"rho={rho} n={n}: SD log p95 sys={np.std(np.log(sysv)):.3f}  SD log ratio unpaired={np.std(up):.3f}  paired(trace-driven)={np.std(pr):.3f}  mean paired log ratio={np.mean(pr):+.3f}")
