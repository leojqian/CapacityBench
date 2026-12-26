import numpy as np
from scipy import stats
rng = np.random.default_rng(12345)
N = 20000; C = 27; M = 200
def ks_p(u): return stats.kstest(u, 'uniform').pvalue
def ad_p(u):
    # Anderson-Darling vs U(0,1): use scipy.stats.anderson_ksamp? use cramervonmises & goodness via simulated crit
    u = np.clip(np.sort(u),1e-12,1-1e-12); n=len(u); i=np.arange(1,n+1)
    return -n-np.mean((2*i-1)*(np.log(u)+np.log(1-u[::-1])))
# simulate AD critical value for n=54 and 27
def ad_crit(n, a=0.05, R=200000):
    u = rng.random((R,n)); u.sort(1); i=np.arange(1,n+1); u=np.clip(u,1e-12,1-1e-12)
    A = -n-np.mean((2*i-1)*(np.log(u)+np.log(1-u[:,::-1])),1)
    return np.quantile(A,1-a)
adc54 = ad_crit(54); adc27=ad_crit(27)
print("AD 5%% crit n=54 %.3f n=27 %.3f"%(adc54,adc27))
def gen(rho, scale=1.0, discrete=False, shared=0.0):
    # rho: within-container correlation of latent z across 2 loads
    # scale: z multiplied by scale (scale<1 => u pulled to 0.5; >1 => U-shape)
    # shared: correlation of latent z across ALL runs (common component, e.g. shared seeds)
    g = rng.standard_normal(); 
    c = rng.standard_normal(C)
    e = rng.standard_normal((C,2))
    a = np.sqrt(max(rho-shared,0)); b=np.sqrt(1-max(rho,shared))
    z = np.sqrt(shared)*g + a*c[:,None] + b*e
    u = stats.norm.cdf(scale*z)
    if discrete:
        # PIT from M sims: rank of observation among M draws, randomized ties -> u=(r+V)/(M+1); nonrandomized -> r/M
        r = rng.binomial(M, u)  # number of sims below obs
        u_nr = r/M
        u = u_nr
    return u
def run(label, **kw):
    rk=ra=rc=0
    for _ in range(N):
        u = gen(**kw)
        p = stats.kstest(u.ravel(),'uniform').pvalue
        rk += p<0.05
        x=u.ravel(); x=np.clip(np.sort(x),1e-12,1-1e-12); n=54; i=np.arange(1,n+1)
        A=-n-np.mean((2*i-1)*(np.log(x)+np.log(1-x[::-1]))); ra += A>adc54
        # cluster-level: one PIT per container = mean of 2 u? use first load only (27 values)
        rc += stats.kstest(u[:,0],'uniform').pvalue<0.05
    print("%-42s KS54 %.3f  AD54 %.3f  KS27(one load) %.3f"%(label,rk/N,ra/N,rc/N))
run("iid continuous", rho=0.0)
run("iid, 200-rep nonrandomized PIT", rho=0.0, discrete=True)
for rho in (0.3,0.5,0.8,1.0): run("pair corr rho=%.1f"%rho, rho=rho)
for s in (0.8,0.9,1.1,1.25): run("scale %.2f (iid)"%s, rho=0.0, scale=s)
for sh in (0.05,0.1,0.2): run("common component corr=%.2f"%sh, rho=sh, shared=sh)
run("pair rho=0.5 + common 0.1", rho=0.5, shared=0.1)
print("MC SE at p=0.05: N=500 %.4f N=1000 %.4f N=2000 %.4f N=5000 %.4f N=10000 %.4f"%tuple(np.sqrt(0.05*0.95/n) for n in (500,1000,2000,5000,10000)))
