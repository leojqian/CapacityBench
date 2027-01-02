import json, numpy as np, math
TQ={11:1.7959,5:2.0150}
d=json.load(open('data/v2/rebuild_tiers.json'))
A=d['a']['conditions']; LO=d['b']['loco']['conditions']
G=['T4','L4','A10','L40S','A100-40GB']; K={'T4':12,'L4':12,'A10':12,'L40S':6,'A100-40GB':6}
# elasticity of p95 to service time in the tier (c) regime (diag5, W=20, graded-rate)
EL={('T4',0.5):1.64,('T4',0.8):3.7,('L4',0.5):1.6,('L4',0.8):3.6,('A10',0.5):1.2,('A10',0.8):2.76,('L40S',0.5):1.12,('L40S',0.8):1.53,('A100-40GB',0.5):0.93,('A100-40GB',0.8):1.2}
lo,hi=math.log(0.9),math.log(1.1)
rng=np.random.default_rng(0)
def sim(sd_infl=1.0, sigma_day=0.0, table_err=True, struct=None, N=40000):
    struct=struct or {}
    conds=[(g,L) for g in G for L in (0.5,0.8)]
    passes=np.ones(N,bool); per={}
    day={g:rng.normal(0,sigma_day,N) for g in G}
    tab={g:rng.normal(0,1,N) for g in G}  # table level error shared across loads (z)
    for g,L in conds:
        key=f'{g} load={L}'
        sd=A[key]['between_run_sd']*sd_infl
        se_tab=max(A[key]['se'], LO[key]['se']) if table_err else 0.0
        k=K[g]
        beta=struct.get((g,L),0.0)+se_tab*tab[g]+EL[(g,L)]*day[g]
        m=rng.normal(beta, sd/math.sqrt(k))
        s=sd*np.sqrt(rng.chisquare(k-1,N)/(k-1))
        hw=TQ[k-1]*s/math.sqrt(k)
        ok=(m-hw>lo)&(m+hw<hi)
        per[(g,L)]=ok.mean(); passes&=ok
    return passes.mean(), per
for label,kw in [
  ('no table err, no day (design-like)',dict(table_err=False)),
  ('table err only',dict()),
  ('table err, SD x1.2',dict(sd_infl=1.2)),
  ('table err + day drift 1%',dict(sigma_day=0.01)),
  ('table err + day drift 2%',dict(sigma_day=0.02)),
  ('table err + day 1% + fill-start -0.03 on L40S/A100 0.8',dict(sigma_day=0.01,struct={('L40S',0.8):-0.03,('A100-40GB',0.8):-0.04})),
  ('table err + day 2% + SDx1.2 + fill-start',dict(sigma_day=0.02,sd_infl=1.2,struct={('L40S',0.8):-0.03,('A100-40GB',0.8):-0.04})),
]:
    p,per=sim(**kw)
    worst=sorted(per.items(), key=lambda x:x[1])[:4]
    print(f'{label:55s} P(all pass)={p:.2f}  worst: '+', '.join(f'{g} {L}: {v:.2f}' for (g,L),v in worst))
