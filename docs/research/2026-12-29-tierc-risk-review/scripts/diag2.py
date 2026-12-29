import pickle, numpy as np, math, collections
rows, phases = pickle.load(open('rows.pkl','rb'))
busy = [r for r in rows if r['first_ms'] is not None and r['first_ms']<0]
G=['T4','L4','A10','L40S','A100-40GB']
print("== paired handler log-ratio (load0.8/load0.5), same container same b, cells>=5 each")
for g in G:
    cell=collections.defaultdict(list)
    for r in busy:
        if r['gpu']==g: cell[(r['container'],r['b'],r['load'])].append(r['handler_ms'])
    diffs=collections.defaultdict(list)
    for (c,b,l),v in cell.items():
        if l==0.5 and len(v)>=5 and len(cell.get((c,b,0.8),[]))>=5:
            diffs[b].append(math.log(np.median(cell[(c,b,0.8)])/np.median(v)))
    allv=[x for v in diffs.values() for x in v]
    print(g, 'n_cells',len(allv),'mean %.4f median %.4f'%(np.mean(allv),np.median(allv)) if allv else '', {b:round(float(np.mean(v)),3) for b,v in sorted(diffs.items())})
print("== per-container mean paired diff (A10, T4, L40S)")
for g in ['A10','T4','L40S','L4','A100-40GB']:
    cell=collections.defaultdict(list)
    for r in busy:
        if r['gpu']==g: cell[(r['container'],r['b'],r['load'])].append(r['handler_ms'])
    per=collections.defaultdict(list)
    for (c,b,l),v in cell.items():
        if l==0.5 and len(v)>=5 and len(cell.get((c,b,0.8),[]))>=5:
            per[c].append(math.log(np.median(cell[(c,b,0.8)])/np.median(v)))
    print(g,{c:(round(float(np.mean(v)),3),len(v)) for c,v in sorted(per.items())})
print("== batch size distribution (all post-warmup batches with predecessor) by load")
for g in G:
    for l in (0.5,0.8):
        bs=[r['b'] for r in rows if r['gpu']==g and r['load']==l]
        bs=np.array(bs)
        print(g,l,'n',len(bs),'mean b %.2f'%bs.mean(),'p50',np.percentile(bs,50),'p90',np.percentile(bs,90),'share b=16 %.3f'%(bs==16).mean(), 'share b>=8 %.3f'%(bs>=8).mean())
print("== kinds by load")
for g in G:
    for l in (0.5,0.8):
        k=collections.Counter(r['kind'] for r in rows if r['gpu']==g and r['load']==l)
        print(g,l,dict(k))
