import numpy as np, os, sys, argparse
ap=argparse.ArgumentParser(description='Azure LLM 2024 sub-second statistics')
ap.add_argument('--trace-dir',required=True,help='directory holding az24_code.csv and az24_conv.csv')
args=ap.parse_args()
rng=np.random.default_rng(1)
def parse(line):
    d=int(line[8:10]); h=int(line[11:13]); m=int(line[14:16]); s=float(line[17:line.index("+",17)])
    return d*86400+h*3600+m*60+s
def stats(t,W=600.0):
    t=np.sort(t); t=t-t[0]; t=t[t<W]; g=np.diff(t); out={}
    out['rate']=len(t)/W; out['cv']=g.std()/g.mean()
    for b in [0.01,0.1,1,10,60]:
        c=np.bincount((t//b).astype(int),minlength=int(W/b))[:int(W/b)]; out[f'idc{b}']=c.var()/c.mean()
    c=np.bincount(t.astype(int),minlength=600)[:600]; c=c-c.mean(); out['lag1c']=(c[1:]*c[:-1]).sum()/(c*c).sum()
    gg=g-g.mean(); out['lag1g']=(gg[1:]*gg[:-1]).sum()/(gg*gg).sum()
    mg=g.mean(); out['f_lt1ms']=(g<1e-3).mean(); out['f_lt0.1m']=(g<0.1*mg).mean()
    out['q50/m']=np.median(g)/mg; out['q99/m']=np.quantile(g,0.99)/mg; out['max/m']=g.max()/mg
    return out
res=[]
for fn in ['code','conv']:
    p=os.path.join(args.trace_dir,f'az24_{fn}.csv'); sz=os.path.getsize(p)
    with open(p,'rb') as f:
        tries=0
        while sum(r['src']==fn for r in res)<40 and tries<400:
            tries+=1; f.seek(int(rng.integers(1000,sz-6_000_000))); f.readline()
            buf=f.read(6_000_000).decode().split('\n')[:-1]
            ts=np.array([parse(l) for l in buf if l[:4]=='2024'])
            ts=ts[ts>=ts[0]]  # same day handling ok within week
            if ts[-1]-ts[0]<600: continue
            w=ts[ts<ts[0]+600]
            r=stats(w); 
            if 10<=r['rate']<=100: r['src']=fn; res.append(r)
keys=[k for k in res[0] if k!='src']
print('n',len(res))
for k in keys:
    v=np.array([r[k] for r in res]); print(f"{k:10s} med {np.median(v):8.4f}  p5 {np.quantile(v,.05):8.4f} p95 {np.quantile(v,.95):8.4f}")
rate=np.array([r['rate'] for r in res])
for k in ['cv','idc1','idc10','idc60','f_lt1ms']:
    v=np.array([r[k] for r in res]); print(k,'spearman vs rate',round(float(np.corrcoef(np.argsort(np.argsort(rate)),np.argsort(np.argsort(v)))[0,1]),2))
# rate tertiles
for lo,hi in [(10,25),(25,50),(50,100)]:
    m=(rate>=lo)&(rate<hi); 
    if m.sum(): print(lo,hi,m.sum(),{k:round(float(np.median([r[k] for r,mm in zip(res,m) if mm])),3) for k in ['cv','idc0.1','idc1','idc10','idc60','lag1g','f_lt1ms']})
