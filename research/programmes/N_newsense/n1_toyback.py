"""Tiny networks with a KNOWN answer, driven by the same n1_run.py as E2B. Kinds: SHARED (one heading behind everything), HEADS (naming has three unconnected habits), FLAT (nothing built in), PLANE (matching is a flat 2-D code, so an impossible triangle must stay bent)"""
import copy, numpy as np
from n1w_toy import MLP
SE="ABCDEF"; J={s:i for i,s in enumerate(SE)}
def slot(s,a): j=np.array([J[x] for x in s]); a=np.radians(np.asarray(a,float)); X=np.zeros((len(j),18)); r=np.arange(len(j)); X[r,3*j]=np.cos(a); X[r,3*j+1]=np.sin(a); X[r,3*j+2]=1; return X,j
class Lin:
    """one 2x2 map per sense"""
    def __init__(s,rng): s.p=[rng.normal(size=(6,2,2))]; s.m=[0*s.p[0]]; s.v=[0*s.p[0]]; s.g=[0*s.p[0]]; s.t=0
    def f(s,X): j=X[:,2::3].argmax(1); r=np.arange(len(X)); x=np.stack([X[r,3*j],X[r,3*j+1]],1); return np.einsum("nab,nb->na",s.p[0][j],x),(j,x)
    def b(s,c,go): np.add.at(s.g[0],c[0],go[:,:,None]*c[1][:,None])
    step=MLP.step
class Toy:
    base=None
    def __init__(s,kind,H=192,k=32): s.kind=kind; s.H=H; s.k=k
    def new(s,seed):
        r=np.random.default_rng([seed,len(s.kind),3]); k,H=s.k,s.H
        if s.kind=="FLAT": s.n={"f":MLP(38,2*H,5,r)}
        elif s.kind=="PLANE": s.n={"e":Lin(r),"r":MLP(2,H,4,r)}
        else: s.n={"e":MLP(18,H,k,r)}; s.n.update({"r":MLP(k,H,4,r)} if s.kind=="SHARED" else {"h%d"%j:MLP(3,H,4,r) for j in range(6)})
    def _match(s,X,back=None):
        xa,_=slot([x["link"][0] for x in X],[x["src"] for x in X]); xb,_=slot([x["link"][1] for x in X for _ in range(4)],[o for x in X for o in x["shown"]]); n=len(X)
        if s.kind=="FLAT":
            o,c=s.n["f"].f(np.concatenate([np.repeat(xa,4,0),xb,np.tile([1.,0.],(4*n,1))],1)); z=o[:,0].reshape(n,4)
            def bk(g): G=np.zeros_like(o); G[:,0]=g.ravel(); s.n["f"].b(c,G)
        else:
            ea,ca=s.n["e"].f(xa); eb,cb=s.n["e"].f(xb); E=eb.reshape(n,4,-1); z=np.einsum("nk,nik->ni",ea,E)
            def bk(g): s.n["e"].b(ca,np.einsum("ni,nik->nk",g,E)); s.n["e"].b(cb,(g[:,:,None]*ea[:,None]).reshape(4*n,-1))
        return z,bk
    def _name(s,X):
        x,j=slot([q["sense"] for q in X],[q["src"] for q in X]); n=len(X)
        if s.kind=="FLAT":
            o,c=s.n["f"].f(np.concatenate([x,np.zeros((n,18)),np.tile([0.,1.],(n,1))],1))
            def bk(g): G=np.zeros_like(o); G[:,1:]=g; s.n["f"].b(c,G)
            return o[:,1:],bk
        if s.kind=="HEADS":
            z=np.zeros((n,4)); C={}
            for i in set(j): m=j==i; z[m],C[i]=s.n["h%d"%i].f(x[m][:,3*i:3*i+3])
            return z,lambda g:[s.n["h%d"%i].b(C[i],g[j==i]) for i in C]
        e,c=s.n["e"].f(x); o,c2=s.n["r"].f(e); return o,lambda g:s.n["e"].b(c,s.n["r"].b(c2,g))
    def step(s,match,name):
        L=0.
        for X,f in ((match,s._match),(name,s._name)):
            if not X: continue
            z,bk=f(X); y=np.array([x["ans"] for x in X]); r=np.arange(len(y)); p=np.exp(z-z.max(1,keepdims=True)); p/=p.sum(1,keepdims=True); L-=np.log(p[r,y]+1e-12).mean(); p[r,y]-=1; bk(p/len(y))
        [m.step() for m in s.n.values()]; return L
    def answer(s,X,shuffle=None):
        if shuffle is not None: X=[{**x,"src":int(shuffle.integers(360))} for x in X]
        return (s._name if "sense" in X[0] else s._match)(X)[0].argmax(1)
    def save(s): return copy.deepcopy(s.n)
    def load(s,w):
        s.n=copy.deepcopy(w)
        for m in s.n.values(): m.m=[0*v for v in m.p]; m.v=[0*v for v in m.p]; m.t=0
    def ordinary(s): return None
    def dump(s,w,path): pass
