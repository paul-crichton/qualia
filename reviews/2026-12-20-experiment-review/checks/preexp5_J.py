import numpy as np
rng=np.random.default_rng(0)
def U2(a,t,p,l):
    c,s=np.cos(t/2),np.sin(t/2)
    return np.exp(1j*a)*np.array([[np.exp(1j*p)*c, np.exp(1j*l)*s],[-np.exp(-1j*l)*s, np.exp(-1j*p)*c]])
F=U2(0,0.35,0.2,-0.1); B=U2(np.pi,-0.35,-0.2,0.1)
def fit(xu,xv):
    G=xu.T@xu.conj(); C=xv.T@xu.conj(); T=C@np.linalg.inv(G)
    pred=(T@xu.T).T; return T, max(0,1-np.sum(abs(xv-pred)**2)/np.sum(abs(xv)**2))
def polar(T):
    W,s,Vh=np.linalg.svd(T); U=W@Vh; nu=min(1,np.linalg.norm(T/(np.linalg.norm(T)/np.sqrt(2))-U)/np.sqrt(2)); return U,nu
def lam0(Us,w):
    L=np.zeros((8,8),complex)
    for i in range(4):
        u,v=i,(i+1)%4;U=Us[i]
        L[u*2:u*2+2,u*2:u*2+2]+=w[i]*np.eye(2);L[v*2:v*2+2,v*2:v*2+2]+=w[i]*np.eye(2)
        L[v*2:v*2+2,u*2:u*2+2]-=w[i]*U;L[u*2:u*2+2,v*2:v*2+2]-=w[i]*U.conj().T
    return np.linalg.eigvalsh(L)[0]
def toR(z): return np.stack([z[:,0].real,z[:,0].imag,z[:,1].real,z[:,1].imag],1)
def toC(r): return np.stack([r[:,0]+1j*r[:,1], r[:,2]+1j*r[:,3]],1)
T=96
for mode in ["identity basis (as Pre-Exp5 effectively)","random SO(4) mixing of the 4 real coords"]:
    res=[]
    for trial in range(20):
        s0=np.array([0.7071,0.7071j]); P=[[],[],[],[]]
        for t in range(T+1):
            s1=F@s0;s2=F@s1;s3=F@s2
            for k,s in enumerate([s0,s1,s2,s3]): P[k].append(s)
            nx=B@s3+0.08*(rng.normal(size=2)+1j*rng.normal(size=2)); s0=nx/np.linalg.norm(nx)
        P=[np.array(p) for p in P]
        O=np.eye(4) if mode.startswith("identity") else np.linalg.qr(rng.normal(size=(4,4)))[0]
        P=[toC(toR(p)@O) for p in P]
        pairs=[(P[0][:T],P[1][:T]),(P[1][:T],P[2][:T]),(P[2][:T],P[3][:T]),(P[3][:T],P[0][1:T+1])]
        Us=[];w=[];nus=[]
        for a,b in pairs:
            Tm,r2=fit(a,b);U,nu=polar(Tm);Us.append(U);w.append(r2);nus.append(nu)
        H=Us[3]@Us[2]@Us[1]@Us[0]
        res.append((np.mean(w),np.mean(nus),lam0(Us,w),2-np.trace(H).real))
    r=np.array(res); print(f"{mode:45s} R2={r[:,0].mean():.3f} NonU={r[:,1].mean():.3f} lam0={r[:,2].mean():.3f} C={r[:,3].mean():.3f} (true C=3.722) pass3gates={(r[:,0]>.5)&(r[:,1]<.3)&(r[:,2]>.05)}".replace("\n",""))
