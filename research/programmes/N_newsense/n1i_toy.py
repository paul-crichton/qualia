"""N1i: 'who moved?' with badly learned links. Protocol: research/protocols/N1i_imperfect_learners.md.   python n1i_toy.py [--check]"""
import copy, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import n1w_toy as W
AT=[0,3,10,30,100,300,600]; MAXBASE=2500
class Hybrid:
    """a shared readout plus one private readout per sense, summed; matching uses the shared code"""
    def __init__(s,size,rng): s.a=W.Net("SHARED",size,rng); s.b=W.Net("HEADS",size,rng); s.n={**{"s_"+k:v for k,v in s.a.n.items()},**{"p_"+k:v for k,v in s.b.n.items() if k!="e"}}
    def match(s,*x,grad=None): return s.a.match(*x,grad=grad)
    def name(s,x,grad=None):
        if grad is None: return s.a.name(x)+s.b.name(x)
        s.a.name(x,grad=grad); s.b.name(x,grad=grad)
    learn=W.Net.learn; step=W.Net.step
make=lambda kind,rng:Hybrid("big",rng) if kind=="HYBRID" else W.Net(kind,"big",rng)
def run(a):
    kind,level,seed=a; rng=np.random.default_rng([seed,len(kind),int(level*100)]); net=make(kind,rng); M=W.matching(np.random.default_rng(1),600)
    acc=lambda n:float((n.match(*M[:-1]).argmax(1)==M[-1]).mean())
    for st in range(1,MAXBASE+1):
        net.learn(W.matching(rng,128),W.naming(rng,64,[0,1,2])); net.step()
        if st%10==0 and acc(net)>=level: break
    out=dict(kind=kind,level=level,seed=seed,steps=st,match=acc(net),name=[W.ask(net,2,s)[1] for s in range(3)],cells={})
    for cond,sh in (("ALL",(W.R90,)*3),("ONE",(W.R90,0,0))):
        m=copy.deepcopy(net); r=np.random.default_rng([seed,7])
        for st in range(AT[-1]+1):
            if st in AT: out["cells"]["%s/%d"%(cond,st)]=[W.ask(m,50+st,s)[0] for s in range(3)]
            m.learn(W.matching(r,128,sh),W.naming(r,64,[0],sh)); m.step()
    return out
if __name__=="__main__":
    if "--check" in sys.argv:
        r=np.random.default_rng(0); n=make("HYBRID",r); M=W.matching(r,12); Q=W.naming(r,12,[0,1,2]); n.learn(M,Q); G={(a,i):n.n[a].g[i].copy() for a in n.n for i in (0,1)}; e=[]
        for (a,i),g in G.items():
            for _ in range(8): j=tuple(r.integers(v) for v in g.shape); p=n.n[a].p[i]; v=p[j]; p[j]=v+1e-5; u=n.learn(M,Q); p[j]=v-1e-5; w=n.learn(M,Q); p[j]=v; e.append(abs((u-w)/2e-5-g[j]))
        print("HYBRID parts",list(n.n),"largest gradient error %.1e"%max(e))
        for k in ("SHARED","HYBRID","FLAT","HEADS"):
            r=np.random.default_rng(1); n=make(k,r); t=time.time()
            for _ in range(30): n.learn(W.matching(r,128),W.naming(r,64,[0,1,2])); n.step()
            print(k,"%.1f ms/step"%(1e3*(time.time()-t)/30))
        sys.exit()
    J=[(k,l,d) for k in ("FLAT","HYBRID","SHARED") for l in (.95,.85,.7,.55) for d in range(6)]+[("HEADS",.7,d) for d in range(6)]; t=time.time()
    with ProcessPoolExecutor(7) as ex: R=list(ex.map(run,J))
    p=Path("research/runs/N1i_toy"); p.mkdir(parents=True,exist_ok=True); json.dump(R,open(p/"runs.json","w")); print("%d networks in %.0f s"%(len(R),time.time()-t))
