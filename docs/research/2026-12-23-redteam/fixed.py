import json, collections, time, sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '.')  # run from the repo root
from capacitybench.schema import TaskSpec, Config
from capacitybench.grade import grade
ts=[TaskSpec.model_validate_json(l) for l in open('data/v2/tasks.jsonl') if l.strip()]
KN=["gpu","max_batch_size","wait_ms","min_containers","buffer_containers","max_containers","scaledown_window_s"]
def g(args):
    i,cfg=args
    r=grade(ts[i], json.dumps({"config":dict(zip(KN,cfg))}))
    return r.score, r.passed
if __name__=="__main__":
    c=collections.Counter(tuple(getattr(t.oracle.config,k) for k in KN) for t in ts)
    cands=[k for k,_ in c.most_common(12)]
    # rule: gpu by profile
    jobs=[]
    for cfg in cands:
        for i in range(len(ts)): jobs.append((i,cfg))
    for i,t in enumerate(ts):
        gpu="A100-40GB" if t.profile=="rerank-large" else "L4"
        for mn in (0,1,2):
            jobs.append((i,(gpu,32,0,mn,0,4,10)))
    t0=time.time()
    with ProcessPoolExecutor(8) as ex: res=list(ex.map(g,jobs,chunksize=8))
    print("time",time.time()-t0)
    R=dict(zip([(j[0],j[1]) for j in jobs],res))
    for cfg in cands:
        s=[R[(i,cfg)][0] for i in range(len(ts))]; p=[R[(i,cfg)][1] for i in range(len(ts))]
        print(cfg, "mean %.3f pass %.2f"%(sum(s)/96,sum(p)/96))
    for mn in (0,1,2):
        s=[R[(i,("A100-40GB" if t.profile=="rerank-large" else "L4",32,0,mn,0,4,10))][0] for i,t in enumerate(ts)]
        print("profile rule min",mn,"%.3f"%(sum(s)/96))
    # oracle-of-family: best over min in {0,1,2} per task (upper bound of rule picking min)
    best=[max(R[(i,("A100-40GB" if t.profile=="rerank-large" else "L4",32,0,mn,0,4,10))][0] for mn in (0,1,2)) for i,t in enumerate(ts)]
    print("best-of-3 min per task %.3f"%(sum(best)/96))
    json.dump({f"{i}|{json.dumps(k)}":v for (i,k),v in R.items()}, open('fixed.json','w'))
