"""How many shared frames does a system have? Claim: it depends on how long you look, N(tau) = number of Laplacian eigenvalues below 1/tau.
Check against noisy units that pull each other into line: which units have moved TOGETHER over a window tau?"""
import numpy as np
rng=np.random.default_rng(0); m=12; n=2*m; R=200; dt=.1; D=.02; k=.1; taus=[.3,1,3,10,30,100,300,1000]
def net(bridge): K=np.full((n,n),bridge); K[:m,:m]=K[m:,m:]=k; np.fill_diagonal(K,0); return K
nets={"one brain":net(.1),"split brain (thin bridge)":net(.002),"two people talking":net(.0001),"two strangers":net(0.)}
def predicted(K,tau): return int((np.linalg.eigvalsh(np.diag(K.sum(1))-K)<1/tau).sum())
def observed(K):
    th=np.zeros((R,n))
    def go(th,steps):
        for _ in range(steps):
            s,c=np.sin(th),np.cos(th); th=th+dt*(c*(s@K)-s*(c@K))+np.sqrt(2*D*dt)*rng.normal(size=th.shape)
        return th
    th=go(th,200); t0=th.copy(); out=[]; done=0
    for tau in taus:
        st=int(round(tau/dt)); th=go(th,st-done); done=st; C=np.corrcoef((th-t0).T)>.5
        lab=np.arange(n)
        for _ in range(n): lab=np.array([lab[C[i]].min() for i in range(n)])
        out.append(len(set(lab)))
    return out
print("%-28s"%"window (time units)",*["%5g"%t for t in taus])
for name,K in nets.items(): print("%-28s"%(name+": theory"),*["%5d"%predicted(K,t) for t in taus]); print("%-28s"%"   simulated",*["%5d"%v for v in observed(K)])
print("\nimpossible loop: units in a ring whose links are off by a total of 120 degrees")
for N in (3,6,12):
    h=np.zeros(N); h[0]=np.radians(120); th=rng.normal(0,.1,N)
    for _ in range(20000): d=np.roll(th,-1)-th-h; th=th+.05*(np.sin(d)-np.roll(np.sin(d),1))
    d=np.degrees((np.roll(th,-1)-th-h+np.pi)%(2*np.pi)-np.pi)
    H=np.zeros((N,N),complex)
    for i in range(N): j=(i+1)%N; H[i,j]-=np.exp(-1j*h[i]); H[j,i]-=np.exp(1j*h[i]); H[i,i]+=1; H[j,j]+=1
    print("ring of %2d: each link bends %5.1f deg (theory %5.1f); strain, lowest eigenvalue %.3f (theory %.3f)"%(N,np.abs(d).mean(),120/N,np.linalg.eigvalsh(H)[0],2-2*np.cos(np.radians(120)/N)))
