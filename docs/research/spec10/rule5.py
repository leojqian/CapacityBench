# Independent recomputation of the rev 5 RULE block (Decimal rounding, removal, N1-N5 incl. measured batch-1).
import json, math, sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
R=str(Path(__file__).resolve().parents[3])
sys.path.insert(0,R)
from capacitybench.traffic import load_profiles
from capacitybench.schema import interp_latency
from capacitybench import generate_v2 as g2
PR=Path(R+'/data/v2/profiles_rebuilt.json')
INTEGER_B = '--keys' not in sys.argv
def rmenu(x): return int((Decimal(str(x))/50).quantize(Decimal(1),ROUND_HALF_UP))*50
def rrate(x): return float(Decimal(str(x)).quantize(Decimal('0.1'),ROUND_HALF_UP))
def med(x):
    x=sorted(x); n=len(x); return x[n//2] if n%2 else (x[n//2-1]+x[n//2])/2
MEAS={'rerank-std':('bge-reranker-v2-m3',256),'rerank-deep':('bge-reranker-v2-m3',512),
      'rerank-qwen3-std':('qwen3-reranker-0.6b',256),'rerank-qwen3-deep':('qwen3-reranker-0.6b',512),
      'embed-bge-m3':('bge-m3',512)}
def common_min_p(model,tokens,gpu):
    m=json.load(open(f'{R}/data/measured/{model}.json'))
    cs=[c for c in m['gpus'][gpu]['containers'] if any(s.get('points') for s in c.get('shapes',{}).values())]
    sets=[set(map(int,c['shapes'].get(str(tokens),{}).get('points',{}))) for c in cs]
    com=set.intersection(*sets) if sets else set()
    return min(com) if com else None
class Prof:
    def __init__(s,name,path=PR):
        s.name=name; s.path=path; s.T=load_profiles(path)[name]; s.raw=json.load(open(path))[name]
        gm=s.raw.get('gap_model'); s.gap=gm['median_ms'] if gm else 0.0
        s.nb=g2.nonblocking_overhead_ms(name,path); s.k=s.raw['provenance']['k_per_request']; s.tok=s.raw['provenance']['tokens_per_pair']
    def t(s,G,b): return interp_latency(s.T[G],b)+s.gap
    def bs(s,G):
        return range(1,s.T[G].max_batch+1) if INTEGER_B else sorted(int(k) for k in s.T[G].latency_ms)
    def mu(s,G,b): return 1000*b/s.t(G,b)
    def bmax(s,G,T):
        ok=[b for b in s.bs(G) if s.t(G,b)<=T]; return max(ok) if ok else None
def anchors(p,M):
    e=med([p.t(G,1)+p.nb for G in M]); c=med([max(p.mu(G,b) for b in p.bs(G)) for G in M]); return e,c
REGS={'rerank-std':((200,350,500),(5.0,40.0)),'rerank-deep':((500,750,1000),(2.0,10.0))}
ALL=['T4','L4','A10','L40S','A100-40GB']
REF={r:anchors(Prof(r),ALL) for r in REGS}
def settings(p,M):
    e,c=anchors(p,M)
    ref=min(REGS,key=lambda r:(abs(math.log(e/REF[r][0])), r!='rerank-std'))
    m,(lo,hi)=REGS[ref]
    menu=tuple(rmenu(v*e/REF[ref][0]) for v in m); rate=(rrate(lo*c/REF[ref][1]),rrate(hi*c/REF[ref][1]))
    return dict(e=round(e,2),c=round(c,3),ref=ref,menu=menu,rate=rate)
def checks(p,M,s):
    nb=p.nb; menu=s['menu']; lo,hi=s['rate']
    have=[G for G in M if G in p.T]
    n1=all(any(p.bmax(G,v-nb) is not None and p.bmax(G,v-nb)<p.T[G].max_batch for G in have) for v in menu)
    n2f=[G for G in M if G not in p.T or p.bmax(G,menu[-1]-nb) is None]
    n3=lo<=9 and hi<=90
    need={G:math.ceil(hi/(0.7*p.mu(G,p.bmax(G,menu[1]-nb)))) for G in have if p.bmax(G,menu[1]-nb) is not None}
    n4=any(v>4 for v in need.values()) and any(v<=32 for v in need.values())
    mp={G:common_min_p(*MEAS[p.name],G) if p.path==PR else None for G in M}
    n5f=[G for G in M if G not in p.T or p.T[G].max_batch<32 or (mp[G] is None or mp[G]>p.k)]
    return dict(N1=n1,N2_fail=n2f,N3=n3,N4=n4,need=need,N5_fail=n5f,minP=mp)
def evaluate(name):
    p=Prof(name); M=list(ALL); out=[]
    s=settings(p,M); ch=checks(p,M,s); out.append((tuple(M),s,ch))
    rem=sorted(set(ch['N2_fail'])|set(ch['N5_fail']))
    fails=[k for k in ('N1','N3','N4') if not ch[k]]+(['N2'] if ch['N2_fail'] else [])+(['N5'] if ch['N5_fail'] else [])
    if not fails: return out,'non-degenerate',[]
    if len(rem)>1 or not rem: return out,'degenerate',fails
    M=[G for G in M if G not in rem]; s=settings(p,M); ch=checks(p,M,s); out.append((tuple(M),s,ch))
    fails2=[k for k in ('N1','N3','N4') if not ch[k]]+(['N2'] if ch['N2_fail'] else [])+(['N5'] if ch['N5_fail'] else [])
    return out,('non-degenerate' if not fails2 else 'degenerate'),(rem,fails2)
print('INTEGER_B',INTEGER_B,'REF',{r:(round(a,3),round(b,4)) for r,(a,b) in REF.items()})
for n in ['rerank-std','rerank-deep','rerank-qwen3-std','rerank-qwen3-deep','embed-bge-m3']:
    out,v,f=evaluate(n)
    print('==',n,v,f)
    for M,s,ch in out: print('  ',M,s,ch)
