import csv, json, sys, numpy as np
sys.path.insert(0, '.')  # run from the repo root; sys.path.insert(0, '.')  # run from the repo root
from capacitybench.schema import TaskSpec, Config, OracleResult, KNOBS, GRID
from capacitybench.grade import grade
from capacitybench.sim import simulate, meets
from capacitybench.traffic import arrivals
from sensitivity import perturb
ts={t.task_id:t for t in (TaskSpec.model_validate_json(l) for l in open('data/tasks.jsonl') if l.strip())}
rows=[r for r in csv.DictReader(open('results/sensitivity/oracles_shifted.csv')) if float(r['delta_ms'])==45]
def g(t,cfg): return grade(t, json.dumps({"config":cfg})).score
def template(t):
    arr=arrivals(t.traffic,t.dev_seed); best=None
    for gpu in ("L4","A100-40GB"):
        for mn in (0,1,2,4):
            c=dict(gpu=gpu,max_batch_size=32,wait_ms=0,min_containers=mn,buffer_containers=0,max_containers=4,scaledown_window_s=10)
            r=simulate(t,Config(**c),arr)
            if all(meets(t,r).values()) and (best is None or r.cost_usd<best[0]): best=(r.cost_usd,c)
    return best[1] if best else None
def bump(cfg):
    c=dict(cfg); mins=GRID["min_containers"]; i=mins.index(c["min_containers"])
    if i+1<len(mins): c["min_containers"]=mins[i+1]
    if c["max_containers"]<c["min_containers"]: c["max_containers"]=8
    return c
D1=[];D2=[];out=[]
for r in rows:
    if r['infeasible']=='1': continue
    t=ts[r['task_id']]
    p=perturb(t,45.0,shift_target=True)
    o=OracleResult(config=Config(**{k:(r[k] if k=='gpu' else int(r[k])) for k in KNOBS}), oracle_cost_usd=float(r['oracle_cost_usd']),
                   heldout_cost_usd=float(r['heldout_cost_usd']), heldout_passes=int(r['heldout_passes']), evaluated=int(r['evaluated']))
    p=p.model_copy(update={"oracle":o})
    A=t.oracle.config.model_dump(); B=bump(A); C=template(t)
    a0,a45=g(t,A),g(p,A); b0,b45=g(t,B),g(p,B)
    c0,c45=(g(t,C),g(p,C)) if C else (0,0)
    D1.append((a0-b0)-(a45-b45)); D2.append((c0-b0)-(c45-b45))
    out.append((t.task_id,round(a0,2),round(a45,2),round(b0,2),round(b45,2),round(c0,2),round(c45,2)))
for o in out: print(o)
print("n",len(D1))
print("oracle-config vs oracle+1 min: gap0 %.3f gap45 %.3f D %.3f"%(np.mean([o[1]-o[3] for o in out]),np.mean([o[2]-o[4] for o in out]),np.mean(D1)))
print("template vs oracle+1 min:      gap0 %.3f gap45 %.3f D %.3f"%(np.mean([o[5]-o[3] for o in out]),np.mean([o[6]-o[4] for o in out]),np.mean(D2)))
