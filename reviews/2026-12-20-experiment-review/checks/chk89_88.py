import numpy as np, math
from scipy.stats import rankdata
from scipy.linalg import expm
from scipy.optimize import least_squares

def auroc(y, s):
    y=np.array(y); s=np.array(s); r=rankdata(s); n1=y.sum(); n0=len(y)-n1
    return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0)

def rand_so3(rng):
    A=rng.standard_normal((3,3)); Q,R=np.linalg.qr(A); Q=Q@np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q)<0: Q[:,0]*=-1
    return Q
def aa(rng,ang):
    ax=rng.standard_normal(3); ax/=np.linalg.norm(ax)+1e-12
    K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]])
    return np.eye(3)+math.sin(ang)*K+(1-math.cos(ang))*(K@K)

def run89(mode="edge", lie=(0.8,2.5), noise=0.02, seed=8901, agg="median"):
    rng=np.random.default_rng(seed); n=10
    all_e=[(u,v) for u in range(n) for v in range(u+1,n)]; edges=all_e[:30]; es=set(edges)
    tris=[(u,v,w) for u in range(n) for v in range(u+1,n) for w in range(v+1,n) if (u,v) in es and (v,w) in es and (u,w) in es]
    out={}
    for nb in (1,2,3):
        ys,ss=[],[]; hits=0
        for _ in range(50):
            g=[rand_so3(rng) for _ in range(n)]
            U={}
            byz=set(rng.choice(len(edges),size=nb,replace=False).tolist())
            for ei,(u,v) in enumerate(edges):
                m=aa(rng,noise)@g[v]@g[u].T
                if ei in byz: m=aa(rng,float(rng.uniform(*lie)))@m
                U[(u,v)]=m; U[(v,u)]=m.T
            sc=[]
            for ei,(u,v) in enumerate(edges):
                c=[3-np.trace(U[(cc,a)]@U[(b,cc)]@U[(a,b)]) for (a,b,cc) in tris if u in (a,b,cc) and v in (a,b,cc)]
                sc.append(float(np.median(c)) if agg=="median" else float(np.mean(c)))
                ys.append(int(ei in byz)); ss.append(sc[-1])
            if set(np.argsort(-np.array(sc))[:nb].tolist())==byz: hits+=1
        out[nb]=(round(auroc(ys,ss),5), hits/50)
    return out, len(tris)
print("Exp89 reproduce:", run89())
print("Exp89 mean-agg :", run89(agg="mean"))
print("Exp89 small lies 0.05-0.2 rad:", run89(lie=(0.05,0.2)))
# degree structure
n=10; edges=[(u,v) for u in range(n) for v in range(u+1,n)][:30]
deg=np.zeros(n,int)
for u,v in edges: deg[u]+=1; deg[v]+=1
print("node degrees:", deg.tolist())

# ---- Exp 88: unconstrained 16-param linear RNN vs 12-param sl2 fit by least squares
gen=np.array([[[0.08,0],[0,-0.08]],[[-0.08,0],[0,0.08]],[[0,0.10],[-0.10,0]],[[0,0.08],[0.08,0]]])
Mt=np.stack([expm(g) for g in gen])
rng=np.random.default_rng(8801)
def data(B,L):
    toks=rng.integers(0,4,size=(B,L)); M=np.tile(np.eye(2),(B,1,1))
    for t in range(L): M=np.einsum('bij,bjk->bik',Mt[toks[:,t]],M)
    return toks, M[:,:,0]
Xtr,ytr=data(4000,8)
def roll(Ms,toks):
    v=np.tile(np.array([1.0,0.0]),(toks.shape[0],1))
    for t in range(toks.shape[1]): v=np.einsum('bij,bj->bi',Ms[toks[:,t]],v)
    return v
def free_mats(p): return p.reshape(4,2,2)
def sl2_mats(p):
    p=p.reshape(4,3); return np.stack([expm(np.array([[a,b],[c,-a]])) for a,b,c in p])
r_free=least_squares(lambda p:(roll(free_mats(p),Xtr)-ytr).ravel(), np.tile(np.eye(2).ravel(),4)+0.01*np.random.default_rng(0).standard_normal(16))
r_sl2=least_squares(lambda p:(roll(sl2_mats(p),Xtr)-ytr).ravel(), 0.05*np.random.default_rng(1).standard_normal(12))
for H in (8,64,256):
    Xte,yte=data(400,H)
    for name,M in (("free16",free_mats(r_free.x)),("sl2_12",sl2_mats(r_sl2.x))):
        p=roll(M,Xte); r2=1-((p-yte)**2).sum()/((yte-yte.mean(0))**2).sum()
        print(f"Exp88 H={H} {name}: R2={r2:.6f} |y|={np.linalg.norm(yte,axis=1).mean():.3f} detdev={np.abs(np.linalg.det(M)-1).max():.2e}")
