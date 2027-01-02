import json, collections, time, sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '.')  # run from the repo root
from capacitybench.schema import TaskSpec, Config
from capacitybench.grade import grade
from capacitybench.sim import simulate, meets
from capacitybench.traffic import arrivals
PATH=sys.argv[1]
ts=[TaskSpec.model_validate_json(l) for l in open(PATH) if l.strip()]
KN=["gpu","max_batch_size","wait_ms","min_containers","buffer_containers","max_containers","scaledown_window_s"]
def fam(t):
    out=[]
    for gpu in ("L4","A100-40GB"):
        for mn in (0,1,2,4):
            out.append((gpu,32,0,mn,0,4,10))
    return out
def run(i):
    t=ts[i]; arr=arrivals(t.traffic,t.dev_seed)
    best=None
    for cfg in fam(t):
        c=Config(**dict(zip(KN,cfg)))
        r=simulate(t,c,arr)
        m=meets(t,r)
        if all(m.values()):
            # margin: require p95 <= 0.9 target  (variant)
            if best is None or r.cost_usd<best[0]: best=(r.cost_usd,cfg,r.p95_ms)
    if best is None: return 0.0,False,None
    g=grade(t,json.dumps({"config":dict(zip(KN,best[1]))}))
    return g.score,g.passed,best[1]
if __name__=="__main__":
    with ProcessPoolExecutor(8) as ex: res=list(ex.map(run,range(len(ts))))
    print(PATH, "n",len(ts),"mean %.3f pass %.3f none %d"%(sum(r[0] for r in res)/len(ts), sum(r[1] for r in res)/len(ts), sum(r[2] is None for r in res)))
    by=collections.defaultdict(list)
    for t,r in zip(ts,res): by[t.scenario].append(r[0])
    print({k:round(sum(v)/len(v),3) for k,v in by.items()})
