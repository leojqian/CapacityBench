import numpy as np, os, argparse
ap=argparse.ArgumentParser(description='Azure LLM 2024 sub-second statistics')
ap.add_argument('--trace-dir',required=True,help='directory holding az24_code.csv and az24_conv.csv')
args=ap.parse_args()
rng=np.random.default_rng(2)
def parse(l): return int(l[8:10])*86400+int(l[11:13])*3600+int(l[14:16])*60+float(l[17:l.index("+",17)])
for fn in ['code','conv']:
    p=os.path.join(args.trace_dir,f'az24_{fn}.csv'); sz=os.path.getsize(p)
    pc=np.zeros(400); n=0; hs=[]
    with open(p,'rb') as f:
        got=0
        while got<6:
            f.seek(int(rng.integers(1000,sz-6_000_000))); f.readline()
            ts=np.array([parse(l) for l in f.read(6_000_000).decode().split('\n')[:-1] if l[:4]=='2024'])
            w=ts[ts<ts[0]+600]; r=len(w)/600
            if not (30<=r<=100): continue
            got+=1; g=np.diff(w)
            small=g[g<1e-3]; big=g[g>=1e-3]
            print(fn,f"rate {r:.1f} n<1ms {len(small)/len(g):.2f} small-gap us quantiles",np.round(np.quantile(small,[.1,.5,.9])*1e6,1),
                  "big-gap ms q10/50/90",np.round(np.quantile(big,[.1,.5,.9])*1e3,1), "frac gaps<5ms",round((g<5e-3).mean(),3), "1-5ms",round(((g>=1e-3)&(g<5e-3)).mean(),3))
            # pair-correlation: differences between arrivals up to 400 ms, 1ms bins
            for k in range(1,60):
                d=w[k:]-w[:-k]; d=d[d<0.4]; pc+=np.bincount((d*1000).astype(int),minlength=400)[:400]
            n+=len(w)*r
            # cluster sizes: runs of gaps <1ms
            brk=np.concatenate([[True],g>=1e-3]); idx=np.flatnonzero(brk); sizes=np.diff(np.append(idx,len(w)))
            hs.append(np.bincount(sizes,minlength=8)[1:8]/len(sizes))
    pc/= (n/1000)  # normalized pair density (1 = Poisson)
    print(fn,'pair-corr g(ms) 0..20:',np.round(pc[:20],2)); print(fn,'g at 20..200 step 10:',np.round([pc[i:i+10].mean() for i in range(20,200,10)],2))
    print(fn,'cluster size dist (1..7):',np.round(np.mean(hs,0),3))
