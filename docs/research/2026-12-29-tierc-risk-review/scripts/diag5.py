import json, sys, numpy as np, math
sys.path.insert(0, '.')
from modal_profiling import validate as V
prof=json.load(open('data/v2/profiles_rebuilt.json'))['rerank-std']
gc=prof['gap_model']['median_ms']; nb=prof['nonblocking_overhead_ms']
NS=12; DUR=660; WU=60
for g in ['T4','L4','A10','L40S','A100-40GB']:
    lat={int(k):v for k,v in prof['gpus'][g]['latency_ms'].items() if int(k)<=16}
    for L in (0.5,0.8):
        rate=L*16/((lat[16]+gc)/1000)
        arrs=[V.poisson_arrivals(rate,DUR,1000+i) for i in range(NS)]
        keeps=[np.asarray(a)>=WU for a in arrs]
        def p(W,f=1.0,extra16=0.0):
            t={b:v*f+gc+(extra16 if b==16 else 0) for b,v in lat.items()}
            sims=V.simulate_many(arrs,t,16,W,nb,rearm=True,rearm_ms=61.3)
            return np.array([V.p95(s[:len(a)][k]) for s,a,k in zip(sims,arrs,keeps)])
        b10=p(10); b20=p(20); up=p(20,1.02); dn=p(20,0.98); fs=p(20,1.0,20.0)
        el=np.mean(np.log(up/b20))/math.log(1.02); eld=np.mean(np.log(b20/dn))/math.log(1/0.98)
        print(f"{g:10s} L{L} rate {rate:6.2f} p95 W10 {np.mean(b10):7.0f} W20 {np.mean(b20):7.0f} (W20/W10 {np.mean(np.log(b20/b10)):+.3f}) "
              f"elast(+2%) {el:4.2f} elast(-2%) {eld:4.2f} seedSD(log p95) {np.std(np.log(b20),ddof=1):.3f} +20ms@16: {np.mean(np.log(fs/b20)):+.3f}")
