import numpy as np
from scipy import stats
m=np.log(1.10)
for k in [3,4,5,6,8,11]:
    t=stats.t.ppf(0.95,k-1)
    print(k, round(t,3), "max s at mean0 for pass:", round(m*np.sqrt(k)/t,4))
rng=np.random.default_rng(0)
for sigma in [0.03,0.05,0.08,0.10]:
    out=[]
    for k in [3,5,11]:
        x=rng.normal(0,sigma,(200000,k)); mu=x.mean(1); s=x.std(1,ddof=1); t=stats.t.ppf(0.95,k-1)
        lo=mu-t*s/np.sqrt(k); hi=mu+t*s/np.sqrt(k)
        p=((lo>-m)&(hi<m)).mean(); ne=((lo>m)|(hi<-m)).mean()
        out.append((k,round(p,3),round(ne,5)))
    print("sigma",sigma,out)
