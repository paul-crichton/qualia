"""N1w: does 'who moved?' need a shared viewpoint? Protocol: research/protocols/N1w_toy_who_moved.md.   python n1w_toy.py [--check]"""
import copy, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import n1_score as S
from n1t_toy import batch, PAIR
R90=np.pi/2; SENSES=np.eye(3); AT=[0,10,30,100,300,600]; BASE=2500
class MLP:
    def __init__(s,i,h,o,rng,scale=1.): s.p=[rng.normal(size=(h,i)),rng.normal(size=(o,h))*scale/np.sqrt(h)]; s.m=[0*v for v in s.p]; s.v=[0*v for v in s.p]; s.g=[0*v for v in s.p]; s.t=0
    def f(s,X): h=np.tanh(X@s.p[0].T); return h@s.p[1].T,(X,h)
    def b(s,c,go): X,h=c; s.g[1]+=go.T@h; gh=(go@s.p[1])*(1-h*h); s.g[0]+=gh.T@X; return gh@s.p[0]
    def step(s,lr=3e-3):
        s.t+=1
        for i,g in enumerate(s.g): s.m[i]=.9*s.m[i]+.1*g; s.v[i]=.999*s.v[i]+.001*g*g; s.p[i]=s.p[i]-lr*(s.m[i]/(1-.9**s.t))/(np.sqrt(s.v[i]/(1-.999**s.t))+1e-8); s.g[i]=0*g
def slots(q,a):
    """input for signals: q rows x 3 (which senses are present), a rows x 3 (their angles) -> rows x 9"""
    return np.stack([q*np.cos(a),q*np.sin(a),q],-1).reshape(len(q),9)
one=lambda s,a:slots(SENSES[s],np.repeat(np.asarray(a)[:,None],3,1))
class Net:
    def __init__(s,kind,size,rng):
        s.kind=kind; k,H={"small":(4,48),"big":(32,192)}[size]
        if kind=="FLAT": s.n={"f":MLP(20,2*H,5,rng)}
        else: s.n={"e":MLP(9,H,k,rng)}; s.n.update({"r":MLP(k,H,4,rng)} if kind=="SHARED" else {"h%d"%j:MLP(3,H,4,rng) for j in range(3)})
    def match(s,a,b,xa,xb,grad=None):                  # scores rows x 4; xb has 4 rows per item
        n=len(xa)
        if s.kind=="FLAT":
            X=np.concatenate([np.repeat(xa,4,0),xb,np.tile([1.,0.],(4*n,1))],1); o,c=s.n["f"].f(X)
            if grad is None: return o[:,0].reshape(n,4)
            g=np.zeros_like(o); g[:,0]=grad.ravel(); s.n["f"].b(c,g); return
        ea,ca=s.n["e"].f(xa); eb,cb=s.n["e"].f(xb); E=eb.reshape(n,4,-1)
        if grad is None: return np.einsum("nk,nik->ni",ea,E)
        s.n["e"].b(ca,np.einsum("ni,nik->nk",grad,E)); s.n["e"].b(cb,(grad[:,:,None]*ea[:,None]).reshape(4*n,-1))
    def name(s,x,grad=None):
        if s.kind=="FLAT":
            o,c=s.n["f"].f(np.concatenate([x,np.zeros((len(x),9)),np.tile([0.,1.],(len(x),1))],1))
            if grad is None: return o[:,1:]
            g=np.zeros_like(o); g[:,1:]=grad; s.n["f"].b(c,g); return
        if s.kind=="SHARED":
            e,c=s.n["e"].f(x); o,c2=s.n["r"].f(e)
            if grad is None: return o
            s.n["e"].b(c,s.n["r"].b(c2,grad)); return
        q=[s.n["h%d"%j].f(x[:,3*j:3*j+3]) for j in range(3)]; on=[x[:,3*j+2:3*j+3] for j in range(3)]
        if grad is None: return sum(o*w for (o,_),w in zip(q,on))
        for j in range(3): s.n["h%d"%j].b(q[j][1],grad*on[j])
    def learn(s,M,Nm):
        L=0.
        for f,args,k in ([(s.match,M[:-1],M[-1])] if M is not None else [])+[(s.name,Nm[:-1],Nm[-1])]:
            z=f(*args); p=np.exp(z-z.max(1,keepdims=True)); p/=p.sum(1,keepdims=True); L-=np.log(p[np.arange(len(k)),k]+1e-12).mean(); p[np.arange(len(k)),k]-=1; f(*args,grad=p/len(k))
        return L
    def step(s): [m.step() for m in s.n.values()]
def matching(rng,n,shift=(0,0,0)):                     # A->B and B->C, with each sense's signal shifted
    l,t,_,o,k=batch(rng,n,np.array([0,1]),0.); P=np.array(PAIR); a,b=P[l,0],P[l,1]; sh=np.array(shift); bb=np.repeat(b,4); return a,b,one(a,t+sh[a]),one(bb,o.ravel()+sh[bb]),k
def heads(rng,n):
    t=rng.uniform(-np.pi,np.pi,4*n); return t[np.abs(np.degrees(t)%90-45)>=10][:n]
word=lambda t:np.round(t/R90).astype(int)%4
def naming(rng,n,senses,shift=(0,0,0),together=False):
    t=heads(rng,n); sh=np.array(shift)
    if together: return slots(np.ones((n,3)),t[:,None]+sh[None]),word(t)
    q=np.array(senses)[rng.integers(len(senses),size=n)]; return one(q,t+sh[q]),word(t)
def table(seed,c,n=240): t=heads(np.random.default_rng(seed),n); return S.loglik(S.wrap(t[:,None]-R90*np.arange(4)[None]),np.array(c))   # displacement of answers from what the signal says
def ask(net,seed,s,n=240):                             # choices when one sense is asked alone
    r=np.random.default_rng(seed); t=heads(r,n); c=net.name(one(np.full(n,s),t)).argmax(1); return c.tolist(),float((c==word(t)).mean())
def run(a):
    kind,size,taught,seed=a; rng=np.random.default_rng([seed,len(kind),len(size),len(taught)]); net=Net(kind,size,rng); tau=[0] if taught=="A only" else [0,1,2]
    for _ in range(BASE): net.learn(matching(rng,128),naming(rng,64,tau)); net.step()
    M=matching(np.random.default_rng(1),600); out=dict(kind=kind,size=size,taught=taught,seed=seed,match=float((net.match(*M[:-1]).argmax(1)==M[-1]).mean()),name=[ask(net,2,s)[1] for s in range(3)],cells={})
    r=np.random.default_rng(3); l,t,g,o,k=batch(r,400,np.array([2]),0.); out["loop"]=float((net.match(None,None,one(np.full(400,2),t),one(np.zeros(1600,int),o.ravel())).argmax(1)==k).mean())
    for design in ("draft","new"):
        for cond,sh in (("ALL",(R90,)*3),("ONE",(R90,0,0)),("NONE",(0,0,0))):
            m=copy.deepcopy(net); r=np.random.default_rng([seed,7])
            for st in range(AT[-1]+1):
                if st in AT: out["cells"]["%s/%s/%d"%(design,cond,st)]=[ask(m,50+st,s)[0] for s in range(3)]
                m.learn(matching(r,128,sh) if design=="new" else None,naming(r,64,[0],sh,together=design=="draft")); m.step()
    return out
if __name__=="__main__":
    if "--check" in sys.argv:
        r=np.random.default_rng(0)
        for kind in ("SHARED","FLAT","HEADS"):
            n=Net(kind,"small",r); M=matching(r,12,(R90,0,0)); Q=naming(r,12,[0,1,2]); n.learn(M,Q); G={(a,i):n.n[a].g[i].copy() for a in n.n for i in (0,1)}; e=[]
            for (a,i),g in G.items():
                for _ in range(8): j=tuple(r.integers(v) for v in g.shape); p=n.n[a].p[i]; v=p[j]; p[j]=v+1e-5; u=n.learn(M,Q); p[j]=v-1e-5; w=n.learn(M,Q); p[j]=v; e.append(abs((u-w)/2e-5-g[j]))
            print(kind,"largest gradient error %.1e"%max(e))
        x,k=naming(r,5,[0],(R90,0,0)); print("shifted A signal reads",np.degrees(np.arctan2(x[:,1],x[:,0])).round().tolist(),"right words",k.tolist()); t=time.time(); BASE=300; AT=[0,10]; o=run(("HEADS","small","all",0)); print("speed %.1f ms/step"%(1e3*(time.time()-t)/360)); sys.exit()
    J=[(k,z,t,d) for k,t in (("SHARED","A only"),("SHARED","all"),("FLAT","A only"),("FLAT","all"),("HEADS","all")) for z in ("small","big") for d in range(6)]; t=time.time()
    with ProcessPoolExecutor(7) as ex: R=list(ex.map(run,J))
    p=Path("research/runs/N1w_toy"); p.mkdir(parents=True,exist_ok=True); json.dump(R,open(p/"runs.json","w")); print("%d networks in %.0f s"%(len(R),time.time()-t))
