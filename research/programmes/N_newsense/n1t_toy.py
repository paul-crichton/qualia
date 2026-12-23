"""N1t: tiny networks on the impossible triangle. Protocol: research/protocols/N1t_toy_triangle.md.  python n1t_toy.py [--check]"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import n1_score as S
LEFT=np.radians(120); PAIR=[(0,1),(1,2),(2,0)]; KS=[2,3,4,6,16,64]; STEPS=6000; AT=sorted({int(round(10**x)) for x in np.linspace(1,np.log10(STEPS),24)})
u=lambda a:np.stack([np.cos(a),np.sin(a)],-1)
def batch(rng,n,links,left):
    """angles: source, four options (>=30 deg apart), right option; the right option sits at source + the link's offset"""
    l=links[rng.integers(len(links),size=n)]; t=rng.uniform(-np.pi,np.pi,n); goal=t+np.where(l==2,left,0.)
    o=np.empty((n,4)); o[:,0]=goal; todo=np.arange(n)
    while len(todo):                                    # draw the other three until all gaps are >= 30 degrees
        o[todo,1:]=rng.uniform(-np.pi,np.pi,(len(todo),3)); d=np.abs(S.wrap(o[todo][:,:,None]-o[todo][:,None])); d[:,range(4),range(4)]=9; todo=todo[d.min((1,2))<np.radians(30)]
    k=rng.integers(4,size=n); r=np.arange(n); o[r,0],o[r,k]=o[r,k].copy(),o[r,0].copy(); return l,t,goal,o,k
class Net:
    def __init__(s,k,mlp,scale,rng,H=64):
        s.mlp=mlp; s.k=k; s.p={"W":rng.normal(size=(3,k,H if mlp else 2))*scale/np.sqrt(k)}
        if mlp: s.p["A"]=rng.normal(size=(3,H,2)); s.p["b"]=rng.uniform(-1,1,(3,H)); s.p["W"]/=np.sqrt(H)
        s.m={a:np.zeros_like(v) for a,v in s.p.items()}; s.v={a:np.zeros_like(v) for a,v in s.p.items()}; s.t=0
    def enc(s,q,x):                                     # q: sense per row, x: rows x 2
        if not s.mlp: return np.einsum("nkj,nj->nk",s.p["W"][q],x),None
        h=np.tanh(np.einsum("nhj,nj->nh",s.p["A"][q],x)+s.p["b"][q]); return np.einsum("nkh,nh->nk",s.p["W"][q],h),h
    def back(s,g,q,x,h,ge):
        np.add.at(g["W"],q,ge[:,:,None]*(x if h is None else h)[:,None])
        if h is not None: gh=np.einsum("nk,nkh->nh",ge,s.p["W"][q])*(1-h*h); np.add.at(g["A"],q,gh[:,:,None]*x[:,None]); np.add.at(g["b"],q,gh)
    def scores(s,l,t,o):
        P=np.array(PAIR); a=P[l,0]; b=np.repeat(P[l,1],4); xa=u(t); xb=u(o.ravel()); ea,ha=s.enc(a,xa); eb,hb=s.enc(b,xb); return np.einsum("nk,nik->ni",ea,eb.reshape(len(t),4,-1)),(a,b,xa,xb,ea,eb,ha,hb)
    def grad(s,l,t,o,k):
        z,(a,b,xa,xb,ea,eb,ha,hb)=s.scores(l,t,o); n=len(t); q=np.exp(z-z.max(1,keepdims=True)); q/=q.sum(1,keepdims=True); loss=-np.log(q[np.arange(n),k]+1e-12).mean(); d=q; d[np.arange(n),k]-=1; d/=n
        g={c:np.zeros_like(v) for c,v in s.p.items()}; s.back(g,a,xa,ha,np.einsum("ni,nik->nk",d,eb.reshape(n,4,-1))); s.back(g,b,xb,hb,(d[:,:,None]*ea[:,None]).reshape(4*n,-1)); return loss,g
    def step(s,g,lr=3e-3):
        s.t+=1
        for c in s.p: s.m[c]=.9*s.m[c]+.1*g[c]; s.v[c]=.999*s.v[c]+.001*g[c]**2; s.p[c]-=lr*(s.m[c]/(1-.9**s.t))/(np.sqrt(s.v[c]/(1-.999**s.t))+1e-8)
def look(net,seed,left,links):
    """accuracy and displacement (degrees, positive = toward closing the loop) on each link"""
    r=np.random.default_rng(seed); out=[]
    for j in links: l,t,goal,o,k=batch(r,240,np.array([j]),left); c=net.scores(l,t,o)[0].argmax(1); d,kp=S.fit(S.loglik(S.wrap(-(o-goal[:,None])),c).sum(0)); out.append((float((c==k).mean()),float(d),float(kp)))
    return out
def one(a):
    k,mlp,scale,seed,cond=a; rng=np.random.default_rng([seed,k,int(mlp),int(scale*100)]); net=Net(k,mlp,scale,rng); left=LEFT if cond=="IMPOSSIBLE" else 0.; links=np.array([0,1] if cond=="LINKED" else [0,1,2]); cur=[]
    for st in range(1,STEPS+1):
        _,g=net.grad(*[x for i,x in enumerate(batch(rng,128,links,left)) if i!=2]); net.step(g)
        if st in AT: cur.append((st,look(net,st,left,[0,1,2])))
    return dict(k=k,mlp=mlp,scale=scale,seed=seed,cond=cond,curve=cur)
if __name__=="__main__":
    if "--check" in sys.argv:                           # numerical gradient check, and that k=4 can be perfect
        r=np.random.default_rng(0)
        for mlp in (False,True):
            n=Net(5,mlp,1.,r); B=[x for i,x in enumerate(batch(r,20,np.arange(3),LEFT)) if i!=2]; _,g=n.grad(*B); e=[]
            for c in n.p:
                for _ in range(6): i=tuple(r.integers(s) for s in n.p[c].shape); v=n.p[c][i]; n.p[c][i]=v+1e-5; a=n.grad(*B)[0]; n.p[c][i]=v-1e-5; b=n.grad(*B)[0]; n.p[c][i]=v; e.append(abs((a-b)/2e-5-g[c][i]))
            print("mlp" if mlp else "linear","largest gradient error %.1e"%max(e))
        ph=np.exp(1j*np.array([0,0,LEFT])); H=np.zeros((3,3),complex)
        for (a,b),z in zip(PAIR,ph): H[a,b]=z; H[b,a]=np.conj(z)
        w,V=np.linalg.eigh(H); print("pattern strengths",w.round(2)); t=time.time(); one((4,True,1.,0,"IMPOSSIBLE")); print("one network %.1f s"%(time.time()-t)); sys.exit()
    J=[(k,m,s,d,c) for k in KS for m in (False,True) for s in (.05,1.) for d in range(6) for c in ("IMPOSSIBLE","POSSIBLE","LINKED")]; t=time.time()
    with ProcessPoolExecutor(7) as ex: R=list(ex.map(one,J,chunksize=4))
    p=Path("research/runs/N1t_toy"); p.mkdir(parents=True,exist_ok=True); json.dump(R,open(p/"runs.json","w")); print("%d networks in %.0f s"%(len(R),time.time()-t))
