# Illustrative only: how min/max slack vs share-of-violations rules scale with run length.
import numpy as np, sys
SIG=float(sys.argv[1])
rng=np.random.default_rng(0)
def run(T, rate=10, sigma=SIG, margin=1.5, ppm=0.0, R=2000):
    n=int(T*rate); res=[]
    for _ in range(R):
        t=np.sort(rng.uniform(0,T,n))
        drift=ppm*1e-6*t*1e3   # ms
        eps=rng.normal(0,sigma,n)  # timestamp jitter, ms
        a=rng.exponential(margin,n); b=rng.exponential(margin,n)
        L=drift+eps-a; U=drift+eps+b
        slack=U.min()-L.max()
        # skew-fitted: choose (theta,delta) minimising violations; approx by detrending with true-ish LS fit on midpoints
        mid=(L+U)/2; X=np.vstack([np.ones(n),t]).T; c=np.linalg.lstsq(X,mid,rcond=None)[0]
        Lr=L-X@c; Ur=U-X@c
        # share of batches whose interval misses the fitted offset by >2 ms
        viol=np.mean((Lr>2.0)|(Ur<-2.0))
        res.append((slack, viol))
    r=np.array(res)
    return (r[:,0]<-2).mean(), np.median(r[:,0]), np.quantile(r[:,1],0.99)
for ppm in (0,10,30):
    for T in (60,120,600):
        p,med,q=run(T,ppm=ppm)
        print(f"ppm={ppm:>2} T={T:>3}s  P(slack<-2ms)={p:.3f}  median slack={med:+.2f} ms  99th pct share(>2ms off fit)={q:.4f}")
