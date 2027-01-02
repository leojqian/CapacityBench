import json, numpy as np, math
d=json.load(open('data/v2/rebuild_tiers.json'))
A=d['a']['conditions']; LO=d['b']['loco']['conditions']
G=['T4','L4','A10','L40S','A100-40GB']
TQ={1:6.314,2:2.920,3:2.353,4:2.132,5:2.015,7:1.895,9:1.833,11:1.796,13:1.771,15:1.753,17:1.740}
EL={('T4',0.5):1.64,('T4',0.8):3.7,('L4',0.5):1.6,('L4',0.8):3.6,('A10',0.5):1.2,('A10',0.8):2.76,('L40S',0.5):1.12,('L40S',0.8):1.53,('A100-40GB',0.5):0.93,('A100-40GB',0.8):1.2}
lo,hi=math.log(0.9),math.log(1.1)
COST={'T4':0.61,'L4':0.83,'A10':1.11,'L40S':2.23,'A100-40GB':2.45}  # approx $/container, scaled to option A = $58.3 before +15%
def sim(K, sigma_day=0.01, center='loco', sd_infl=1.0, struct=None, N=60000, seed=0):
    rng=np.random.default_rng(seed); struct=struct or {}
    allp=np.ones(N,bool); per={}; perfail={}; gpu_ok={}
    for g in G:
        tab=rng.normal(0,1,N); day=rng.normal(0,sigma_day,N); gok=np.ones(N,bool)
        for L in (0.5,0.8):
            key=f'{g} load={L}'
            mu=(LO[key]['mean_log_ratio'] if center=='loco' else 0.0)+struct.get((g,L),0.0)
            se_tab=LO[key]['se']
            sd=A[key]['between_run_sd']*sd_infl; k=K[g]
            beta=mu+se_tab*tab+EL[(g,L)]*day
            m=rng.normal(beta, sd/math.sqrt(k)); s=sd*np.sqrt(rng.chisquare(k-1,N)/(k-1))
            hw=TQ[k-1]*s/math.sqrt(k)
            ok=(m-hw>lo)&(m+hw<hi); fail=(m+hw<lo)|(m-hw>hi)
            per[(g,L)]=ok.mean(); perfail[(g,L)]=fail.mean(); gok&=ok
        gpu_ok[g]=gok.mean(); allp&=gok
    cost=sum(K[g]*2*0+K[g]*COST[g] for g in G)*1.15
    return allp.mean(), per, perfail, gpu_ok, cost
opts={'A 12/12/12/6/6':dict(zip(G,[12,12,12,6,6])),'B 10/10/10/4/4':dict(zip(G,[10,10,10,4,4])),
      'A-realloc 16/16/16/4/4':dict(zip(G,[16,16,16,4,4])),'14/14/16/4/4':dict(zip(G,[14,14,16,4,4]))}
for sd in (0.0,0.01,0.02):
  print(f'\n== day drift SD {sd:.0%} in service time; table-level error = LOCO se; centre = LOCO mean; L40S/A100 0.8 fill-start -0.03')
  for name,K in opts.items():
    p,per,pf,gk,c=sim(K,sigma_day=sd,struct={('L40S',0.8):-0.03,('A100-40GB',0.8):-0.03})
    print(f'{name:24s} ${c:5.1f} P(all)={p:.2f} perGPU '+' '.join(f'{g}:{v:.2f}' for g,v in gk.items())+ '  P(fail) T4/L4/A10@0.8: '+'/'.join(f"{pf[(g,0.8)]:.2f}" for g in ['T4','L4','A10']))
print('\n== design-like (bias 0, no table error)')
for name,K in opts.items():
    p,per,pf,gk,c=sim(K,sigma_day=0,center='zero'); 
    print(f'{name:24s} P(all)={p:.2f} perGPU '+' '.join(f'{g}:{v:.2f}' for g,v in gk.items()))
print('\n== load-0.5 conditions only, option A, day drift 1%')
p,per,pf,gk,c=sim(opts['A 12/12/12/6/6'],sigma_day=0.01,struct={('L40S',0.8):-0.03,('A100-40GB',0.8):-0.03})
print({f'{g} {L}':round(v,2) for (g,L),v in per.items()})
import numpy as np
print('P(all five load-0.5 pass) approx (indep):', round(float(np.prod([per[(g,0.5)] for g in G])),2))
