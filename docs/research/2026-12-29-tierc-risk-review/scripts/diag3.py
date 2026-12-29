import pickle, json, sys, numpy as np, math
sys.path.insert(0, '.')
from modal_profiling import inrun_rebuild as IR
rows, phases = pickle.load(open('rows.pkl','rb'))
sweep = IR.sweep_handler(json.load(open('data/v2/profiles_measured.json')))
full = IR.estimate(rows, phases, sweep=sweep)
r5=[r for r in rows if r['load']==0.5]; p5=[p for p in phases if p['load']==0.5]
xl = IR.estimate(r5, p5, sweep=sweep, extrapolate_top=True)
# also a 0.8-only fit for comparison
r8=[r for r in rows if r['load']==0.8]; p8=[p for p in phases if p['load']==0.8]
try:
    f8 = IR.estimate(r8, p8, sweep=sweep, extrapolate_top=True)
except Exception as e:
    f8=None; print('f8 err',e)
print('g_common full %.2f xl %.2f f8 %s'%(full['g_common'],xl['g_common'], f8 and round(f8['g_common'],2)))
print('nb full',full['nonblocking_overhead_ms'],'xl',xl['nonblocking_overhead_ms'], 'f8', f8 and f8['nonblocking_overhead_ms'])
print('scale full %.4f xl %.4f'%(full['gap_model']['scale'],xl['gap_model']['scale']))
for g in ['T4','L4','A10','L40S','A100-40GB']:
    F,X=full['gpus'][g],xl['gpus'][g]
    print(f"\n{g}: gamma full {F['gamma']:.3f} xl {X['gamma']:.3f}; g1 full {F['g1']:.1f} xl {X['g1']:.1f}; offset full {F['offset']:.1f} xl {X['offset']:.1f}; top xl {X['top_key']}")
    if f8: 
        E=f8['gpus'][g]; print(f"   f8: gamma {E['gamma']:.3f} g1 {E['g1']:.1f} offset {E['offset']:.1f} top {E['top_key']}")
    ks=[1,2,4,6,7,8,10,12,14,16]
    I=lambda t,b: IR.sweep_interp({int(k):v for k,v in t.items() if int(k)<=16}, b)
    print('   b    : '+' '.join(f'{b:>7d}' for b in ks))
    print('   h full: '+' '.join(f"{I(F['h_ms'],b):7.1f}" for b in ks))
    print('   h xl  : '+' '.join(f"{I(X['h_ms'],b):7.1f}" for b in ks))
    if f8: print('   h f8  : '+' '.join(f"{I(f8['gpus'][g]['h_ms'],b):7.1f}" for b in ks))
    print('   h xl/full log: '+' '.join(f"{math.log(I(X['h_ms'],b)/I(F['h_ms'],b)):+7.3f}" for b in ks))
    print("   h' xl/full log: "+' '.join(f"{math.log(I(X['latency_ms'],b)/I(F['latency_ms'],b)):+7.3f}" for b in ks))
    print('   n_cont/key full:', F['n_containers_per_key'])
