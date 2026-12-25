import numpy as np
exec(open('sim.py').read().split('REAL=')[0])
def gated(lam,rng,d,dk,H,sp=3e-4):
    a=np.cumsum(rng.exponential(1/lam,int(lam*H*1.2)+100)); out=np.empty_like(a); i=0; n=len(a); busy_until=-1.0
    D=rng.gamma(dk,d/dk,n)  # cycle lengths
    j=0
    while i<n:
        if a[i]>=busy_until:   # idle: release immediately, start cycle
            out[i]=a[i]; busy_until=a[i]+D[j]; j+=1; i+=1
        else:                  # release all that arrived before busy_until, at busy_until
            k=np.searchsorted(a,busy_until,'left'); out[i:k]=busy_until; busy_until=busy_until+D[j]; j+=1; i=k
    # tiny in-batch spreading so ties become sub-ms gaps
    out=out+np.cumsum(rng.exponential(sp,n))*0+rng.exponential(sp,n); return np.sort(out)
def tick(lam,rng,P,jit,H,sp=3e-4):
    a=np.cumsum(rng.exponential(1/lam,int(lam*H*1.2)+100)); nt=int(H/P*1.3)+10
    tk=np.cumsum(P*rng.gamma(1/jit**2,jit**2,nt)) if jit>0 else np.arange(1,nt+1)*P
    r=tk[np.searchsorted(tk,a)]; return np.sort(r+rng.exponential(sp,len(r)))
print("real Az24 10-100 median: cv 1.66 i0.01 2.44 i0.1 2.01 i1 1.46 i10 4.26 i60 9.97 lag1 0.30 g1 -0.12 f1ms 0.35 | bands 10-25:cv1.15 f.14; 50-100: cv1.83 f.40")
for P,j in [(0.02,0.5),(0.02,1.0)]:
    run(f'tick P={P*1e3:.0f}ms jit={j} +OU(.25,20)',lambda l,r,H: tick(l,r,P,j,H),sig2lam=.25)
for d,k in [(0.02,2),(0.03,1),(0.04,2)]:
    run(f'gated d={d*1e3:.0f}ms k={k} +OU(.25,20)',lambda l,r,H: gated(l,r,d,k,H),sig2lam=.25)
