import numpy as np
def sojourn(n, rho, kind, rng, warm=2000):
    N=n+warm
    a=rng.exponential(1/rho, N)  # mean service 1
    s=rng.exponential(1.0,N) if kind=="M" else np.ones(N)
    w=np.empty(N); w[0]=0
    for i in range(1,N):
        w[i]=max(0.0,w[i-1]+s[i-1]-a[i])
    return (w+s)[warm:]
rng=np.random.default_rng(0)
print("kind rho n  relSD(p95)  90%halfwidth%  n_for_pm5pct(90%)")
for kind in ["M","D"]:
  for rho in [0.3,0.5,0.7]:
    big=sojourn(400000,rho,kind,rng); true=np.percentile(big,95,method="inverted_cdf")
    for n in [600,3000,15000]:
        est=[np.percentile(sojourn(n,rho,kind,rng),95,method="inverted_cdf") for _ in range(300)]
        rsd=np.std(est)/true
        hw=1.645*rsd
        nreq=n*(hw/0.05)**2
        print(kind,rho,n,round(rsd,4),round(100*hw,1),int(nreq))
