import numpy as np
from scipy.stats import rankdata, spearmanr, pearsonr, fisher_exact
rng=np.random.default_rng(1)
def auc(y,s):
    r=rankdata(s); n1=y.sum(); n0=len(y)-n1
    return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
a7=np.array([.5837,.7188,.5238,.6238,.3162,.4725,.3563,.675,.615,.6175])
a32=np.array([.8879,.8103,.6121,.4914,.3103,.5259,.4828,.8103,.7845,.9224])
print("Spearman 7B vs 32B deciles:",spearmanr(a7,a32)); print("Pearson:",pearsonr(a7,a32))
def sim(n_c,n_e,rho,nsim=20000):
    y=np.r_[np.zeros(n_c),np.ones(n_e)].astype(int); N=n_c+n_e
    out=np.empty((nsim,10))
    for s in range(nsim):
        # per-item random effect (correlated deciles) + AR(1) noise across deciles; null: no label effect
        base=rng.standard_normal((N,1))*np.sqrt(rho)
        e=rng.standard_normal((N,10))
        ar=np.empty_like(e); ar[:,0]=e[:,0]
        for d in range(1,10): ar[:,d]=0.5*ar[:,d-1]+np.sqrt(1-.25)*e[:,d]
        x=base+np.sqrt(1-rho)*ar
        out[s]=[auc(y,x[:,d]) for d in range(10)]
    return out
for (nc,ne,lab) in [(20,40,'7B 20c/40e'),(58,2,'32B 58c/2e')]:
    for rho in [0.0,0.5]:
        o=sim(nc,ne,rho,5000)
        rng_span=o.max(1)-o.min(1)
        print(f"{lab} rho={rho}: null SD per-decile AUROC={o.std(0).mean():.3f}; null P(max-min span>= obs)=",
              np.mean(rng_span >= (a7.max()-a7.min() if ne==40 else a32.max()-a32.min())).round(3),
              " P(min decile<=obs min)=",np.mean(o.min(1)<= (a7.min() if ne==40 else a32.min())).round(3))
# null for correlation between two independent null profiles (7B-like and 32B-like)
o7=sim(20,40,0.5,3000); o32=sim(58,2,0.5,3000)
cors=np.array([spearmanr(o7[i],o32[i])[0] for i in range(3000)])
print("null P(Spearman >= obs) for two independent null profiles (shared item effect rho=.5):",np.mean(cors>=spearmanr(a7,a32)[0]).round(3))
# 32B exact AUROC granularity
print("32B AUROC granularity 1/116; 0.3103*116 =",0.3103*116,"; 7B 0.3162*800=",0.3162*800)
# Exp 30 / 31 Fisher tests
print("Exp30 K=4 3/60 vs K=32 1/60:",fisher_exact([[3,57],[1,59]]))
print("Exp30 K=16 1/60 vs Exp31 eps0 K=16 6/30:",fisher_exact([[1,59],[6,24]]))
from scipy.stats import binomtest
print("Exp30 K=4 3/60 vs chance 1/7:",binomtest(3,60,1/7).pvalue, " vs 0.1:",binomtest(3,60,0.1).pvalue)
# Exp 33 AUROC CI (20 correct/40 err) Hanley-McNeil
def hm(A,n1,n0):
    q1=A/(2-A); q2=2*A*A/(1+A)
    return np.sqrt((A*(1-A)+(n1-1)*(q1-A*A)+(n0-1)*(q2-A*A))/(n1*n0))
for A in [0.7425,0.675,0.4525,0.7488,0.6288,0.7188]:
    se=hm(A,40,20); print(f"AUROC {A}: SE={se:.3f}, 95%CI=({A-1.96*se:.3f},{A+1.96*se:.3f})")
for A in [0.8966,0.9052,0.8879,0.3103,0.9224]:
    se=hm(A,2,58); print(f"32B AUROC {A}: SE={se:.3f}, 95%CI=({A-1.96*se:.3f},{min(1,A+1.96*se):.3f})")
