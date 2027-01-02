import pickle, json, sys, numpy as np, math, time
sys.path.insert(0, '.')
from modal_profiling import inrun_rebuild as IR, validate as V, specs as S
from capacitybench.schema import GapModel
doc = json.load(open('data/measured/bge-reranker-v2-m3.json'))
prof=json.load(open('data/v2/profiles_rebuilt.json'))['rerank-std']
gm=GapModel(**prof['gap_model']); nb=prof['nonblocking_overhead_ms']
phases = IR._phases(doc)
res={}
t=time.time()
for gpu, ci, host, load, session, e in phases:
    lat={int(k):v for k,v in prof['gpus'][gpu]['latency_ms'].items()}
    ob=prof['gpus'][gpu]['overhead_blocking_ms']
    out=[]
    for f in (1.0, 1.03):
        r=V.end_to_end_check(e, {b:v*f for b,v in lat.items()}, ob, gm, accounting='v2b', max_batch=S.VALIDATION_BATCH, wait_ms=S.VALIDATION_WAIT_MS, rearm_ms=61.3, nonblocking_ms=nb)
        out.append(r['log_ratio'])
    res.setdefault((gpu,load),[]).append(out)
for k,v in sorted(res.items()):
    v=np.array(v); print(k, 'base %.4f'%v[:,0].mean(), 'h*1.03 shift %.4f'%(v[:,1]-v[:,0]).mean(), 'elasticity %.2f'%((v[:,1]-v[:,0]).mean()/math.log(1.03)))
print('secs',time.time()-t)
