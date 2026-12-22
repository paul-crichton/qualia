"""Third and last measure: the same shared-strength idea, using only far-apart electrode pairs (blur cannot link them).
F(tau) = mean covariance of changes over far pairs / mean variance of a channel's change. PASS, set before running, across 10 simulated people per case:
 (a) no coupling, and no coupling + slowed rhythms, both give F within +-0.05 of zero on average; (b) medium and strong coupling are each told apart
 from none in >= 9 of 10; (c) the TIME at which F reaches half its plateau orders strong < medium in >= 8 of 10 (that is what gathering time needs)."""
import numpy as np, sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,"research/programmes/D_dawn")
from d1_measure import pos,local,S
from d1_envelope import logpow,FS
TAUS=np.array([.25,.5,1,2,5,10,20,40.])
def F(e,far):
    out=[]
    for t in TAUS: k=int(t*FS); D=e[:,k:]-e[:,:-k]; C=np.cov(D); out.append(C[far].mean()/np.diag(C).mean())
    return np.array(out)
def half(f): pl=f[4:].mean(); i=np.where(f>pl/2)[0]; return TAUS[i[0]] if pl>.02 and len(i) else np.nan
def one(a):
    case,k,leak,seed=a; rng=np.random.default_rng(seed); names=open("research/runs/D1_gathering/names.txt").read().split()[:62]; P=np.array([pos(c) for c in names]); d=np.linalg.norm(P[:,None]-P[None],axis=-1)
    fs=125; n=300*fs; N=62; dt=1/fs; M=np.exp(-(d/.35)**2); M/=M.sum(1,keepdims=True); far=d>1.0
    x=np.zeros(N); A=np.zeros((N,n)); z=np.sqrt(2*.15*dt)*rng.normal(size=(n,N))
    for t in range(n): x=x+dt*(k*(x.mean()-x)-leak*x)+z[t]; A[:,t]=x
    ph=np.cumsum(2*np.pi*10*dt+np.sqrt(2*3*dt)*rng.normal(size=(N,n)),1); E=M@(np.exp(A)*np.cos(ph))+np.cumsum(rng.normal(size=n))*.02+.05*rng.normal(size=(N,n))
    f=F(logpow(local(E,P),fs,8,12,1.),far); tr=S(A[:,::fs//FS],FS,TAUS); return case,f,half(f),half(tr)
if __name__=="__main__":
    cases=[("none",0,.1),("none, slowed",0,.03),("medium",2,.1),("strong",30,.1)]
    with ProcessPoolExecutor(5) as ex: R=list(ex.map(one,[(c,k,l,100*i+s) for i,(c,k,l) in enumerate(cases) for s in range(10)]))
    print("F at tau (mean of 10) ",*["%5g"%t for t in TAUS]); g={}
    for c,_,_ in cases:
        f=np.array([r[1] for r in R if r[0]==c]); h=np.array([r[2] for r in R if r[0]==c]); ht=np.array([r[3] for r in R if r[0]==c]); g[c]=(f[:,4:].mean(1),h)
        print("%-22s"%c,*["%5.2f"%v for v in f.mean(0)],"| plateau per person %.2f to %.2f | half-time median %.2g (truth %.2g)"%(g[c][0].min(),g[c][0].max(),np.nanmedian(h) if np.isfinite(h).any() else np.nan,np.nanmedian(ht) if np.isfinite(ht).any() else np.nan))
    nul=max(g["none"][0].max(),g["none, slowed"][0].max())
    print("(a)",all(abs(g[c][0].mean())<=.05 for c in ("none","none, slowed")),"| (b) medium %d/10, strong %d/10 above every uncoupled case"%((g["medium"][0]>nul).sum(),(g["strong"][0]>nul).sum()),"| (c) strong faster than medium in %d/10"%(g["strong"][1]<g["medium"][1]).sum())
