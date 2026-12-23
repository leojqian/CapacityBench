import json, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '.')  # run from the repo root
from capacitybench.schema import TaskSpec, Config
from capacitybench.grade import grade
from capacitybench.sim import simulate
from capacitybench.traffic import arrivals
ts=[TaskSpec.model_validate_json(l) for l in open('data/v2/tasks.jsonl') if l.strip()]
KN=["gpu","max_batch_size","wait_ms","min_containers","buffer_containers","max_containers","scaledown_window_s"]
FAM=[(g,32,0,mn,0,4,10) for g in ("L4","A100-40GB") for mn in (0,1,2,4)]
def run(i):
    t=ts[i]; arr=arrivals(t.traffic,t.dev_seed); tg=t.targets
    dev=[(cfg,simulate(t,Config(**dict(zip(KN,cfg))),arr)) for cfg in FAM]
    held={cfg:grade(t,json.dumps({"config":dict(zip(KN,cfg))})).score for cfg in FAM}
    out={}
    for d in (0.0,0.1):
        ok=[(r.cost_usd,cfg) for cfg,r in dev if r.p95_ms<=(1-d)*tg.p95_ms and r.idle_usd<=(1-d)*tg.idle_budget_usd and r.served_frac>=tg.served_frac]
        out[d]=held[min(ok)[1]] if ok else 0.0
    out["hindsight"]=max(held.values())
    return out
if __name__=="__main__":
    with ProcessPoolExecutor(8) as ex: res=list(ex.map(run,range(len(ts))))
    for k in (0.0,0.1,"hindsight"): print(k, "%.3f"%np.mean([r[k] for r in res]))
