import numpy as np
exec(open('preexp5_J.py').read().split("def toR")[0])
rng=np.random.default_rng(3)
def run_null(T,trials=500):
    l=[];c=[]
    for _ in range(trials):
        P=[(rng.normal(size=(T+1,2))+1j*rng.normal(size=(T+1,2))) for _ in range(4)]
        pairs=[(P[0][:T],P[1][:T]),(P[1][:T],P[2][:T]),(P[2][:T],P[3][:T]),(P[3][:T],P[0][1:T+1])]
        Us=[];w=[];nus=[]
        for a,b in pairs:
            Tm,r2=fit(a,b);U,nu=polar(Tm);Us.append(U);w.append(r2);nus.append(nu)
        l.append(lam0(Us,w)); c.append((np.mean(w)>.5)&(np.mean(nus)<.3)&(lam0(Us,w)>.05))
    return np.mean(l),np.percentile(l,95),np.mean(c)
for T in [7,32,128]:
    print("uncorrelated null, samples/edge=",T," mean lam0, p95, 3-gate FP rate:",run_null(T))
