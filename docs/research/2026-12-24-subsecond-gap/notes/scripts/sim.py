import numpy as np
W=600.0
def stats(t):
    t=np.sort(t); t=t[(t>=0)&(t<W)]; g=np.diff(t); o={'cv':g.std()/g.mean()}
    for b in [0.01,0.1,1,10,60]:
        c=np.bincount((t//b).astype(int),minlength=int(W/b))[:int(W/b)]; o[f'i{b}']=c.var()/c.mean()
    c=np.bincount(t.astype(int),minlength=600)[:600]-len(t)/600; o['lag1']=(c[1:]*c[:-1]).sum()/(c*c).sum()
    gg=g-g.mean(); o['g1']=(gg[1:]*gg[:-1]).sum()/(gg*gg).sum(); o['f1ms']=(g<1e-3).mean(); return o
def warp(s,lam,rng,sig2lam,tau,dt=0.05):
    # s: arrivals of a unit-mean-rate-lam process on operational time; map through lognormal-OU intensity
    if sig2lam==0: return s
    sig=np.sqrt(sig2lam/lam); n=int(1.3*W/dt)+10; a=np.exp(-dt/tau); x=np.empty(n); x[0]=rng.standard_normal()
    e=rng.standard_normal(n)*np.sqrt(1-a*a)
    for i in range(1,n): x[i]=a*x[i-1]+e[i]
    m=np.exp(sig*x-sig*sig/2); L=np.concatenate([[0],np.cumsum(m*dt)]); T=np.arange(n+1)*dt
    return np.interp(s,L,T)
def gamma_renewal(lam,rng,k,H):
    g=rng.gamma(k,1/(lam*k),int(lam*H*1.2)+100); return np.cumsum(g)
def clustered(lam,rng,q,ck,spread,H):
    # cluster centres: Gamma(ck) renewal; sizes geometric mean 1/(1-q); member offsets cumulative Exp(spread)
    mN=1/(1-q); cr=lam/mN; c=np.cumsum(rng.gamma(ck,1/(cr*ck),int(cr*H*1.2)+100))
    N=rng.geometric(1-q,len(c)); rep=np.repeat(c,N); first=np.repeat(np.cumsum(N)-N,N); j=np.arange(len(rep))-first
    off=rng.exponential(spread,len(rep)); off[j==0]=0
    # cumulative offsets within a cluster
    cs=np.cumsum(off); base=np.repeat(cs[np.cumsum(N)-N],N); return rep+cs-base
def hawkes(lam,rng,n,beta,H):
    mu=lam*(1-n); imm=np.sort(rng.uniform(0,H,rng.poisson(mu*H))); ev=[imm]; cur=imm
    while len(cur):
        k=rng.poisson(n,len(cur)); ch=np.repeat(cur,k)+rng.exponential(1/beta,k.sum()); ev.append(ch); cur=ch
    return np.sort(np.concatenate(ev))
def run(name,gen,lams=(20,50,80),sig2lam=0,tau=20,reps=4):
    for lam in lams:
        rs=[]
        for r in range(reps):
            rng=np.random.default_rng(1000*lam+r); s=gen(lam,rng,W*1.25)-60  # 60 s warm-up shift
            rs.append(stats(warp(s+60,lam,rng,sig2lam,tau)-60 if sig2lam else s))
        print(f"{name:34s} lam {lam:3d} "+" ".join(f"{k} {np.median([x[k] for x in rs]):6.2f}" for k in rs[0]))
REAL="real Az24 10-100 median: cv 1.66 i0.01 2.44 i0.1 2.01 i1 1.46 i10 4.26 i60 9.97 lag1 0.30 g1 -0.12 f1ms 0.35"
print(REAL)
run('poisson',lambda l,r,H: gamma_renewal(l,r,1.0,H))
run('gamma k=0.36 (vLLM burst.)',lambda l,r,H: gamma_renewal(l,r,0.36,H))
run('gamma k=0.36 + OU(s2l=.30,tau20)',lambda l,r,H: gamma_renewal(l,r,0.36,H),sig2lam=.30)
run('cluster q=.4 ck=1 sp=.4ms',lambda l,r,H: clustered(l,r,.4,1.0,4e-4,H))
run('cluster q=.4 ck=2 sp=.4ms',lambda l,r,H: clustered(l,r,.4,2.0,4e-4,H))
run('cluster q=.4 ck=2 +OU(.30,20)',lambda l,r,H: clustered(l,r,.4,2.0,4e-4,H),sig2lam=.30)
run('cluster q=.5 ck=2.5 +OU(.30,20)',lambda l,r,H: clustered(l,r,.5,2.5,4e-4,H),sig2lam=.30)
run('cluster q=.5 ck=1 +OU(.30,20)',lambda l,r,H: clustered(l,r,.5,1.0,4e-4,H),sig2lam=.30)
run('hawkes n=.4 1/b=2ms +OU(.30,20)',lambda l,r,H: hawkes(l,r,.4,500,H),sig2lam=.30)
