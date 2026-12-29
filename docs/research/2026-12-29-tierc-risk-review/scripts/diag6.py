import pickle, json, sys, numpy as np, math
sys.path.insert(0, '.')
from modal_profiling import inrun_rebuild as IR, validate as V, specs as S
from capacitybench.schema import GapModel
doc = json.load(open('data/measured/bge-reranker-v2-m3.json'))
rows, phases = pickle.load(open('rows.pkl','rb'))
sweep = IR.sweep_handler(json.load(open('data/v2/profiles_measured.json')))
full = IR.estimate(rows, phases, sweep=sweep)
xl = IR.estimate([r for r in rows if r['load']==0.5], [p for p in phases if p['load']==0.5], sweep=sweep, extrapolate_top=True)
ph = [p for p in IR._phases(doc) if p[3]==0.8]
def run(gpu, table, fit):
    gm=GapModel(**fit['gap_model']); out=[]
    for g,ci,host,load,s,e in ph:
        if g!=gpu: continue
        r=V.end_to_end_check(e, table, fit['gpus'][gpu]['overhead_blocking_ms'], gm, accounting='v2b', max_batch=16, wait_ms=10, rearm_ms=61.3, nonblocking_ms=fit['nonblocking_overhead_ms'])
        out.append(r['log_ratio'])
    return np.mean(out)
for gpu in ['T4','L4','A10','L40S','A100-40GB']:
    F={int(k):v for k,v in full['gpus'][gpu]['latency_ms'].items()}
    X={int(k):v for k,v in xl['gpus'][gpu]['latency_ms'].items()}
    top=xl['gpus'][gpu]['top_key']
    I=lambda t,b: IR.sweep_interp(t,b)
    keys=sorted(set(range(1,17))|{32})
    Fi={b:I(F,b) for b in keys}; Xi={b:I(X,b) for b in keys}
    lowX={b:(Xi[b] if b<=top else Fi[b]*Xi[top]/Fi[top]) for b in keys}  # xl at <=top, full shape above, anchored
    lowX_noanchor={b:(Xi[b] if b<=top else Fi[b]) for b in keys}
    highX={b:(Fi[b] if b<=top else Xi[b]) for b in keys}
    print(gpu, 'top',top, 'full %.4f'%run(gpu,Fi,full), 'xl %.4f'%run(gpu,Xi,xl), 'xl<=top+full>top %.4f'%run(gpu,lowX_noanchor,full), 'full<=top+xl>top %.4f'%run(gpu,highX,full))
