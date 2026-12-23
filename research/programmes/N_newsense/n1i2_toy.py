"""N1i part 2: 'who moved?' against base-training length and signal jitter. Protocol: research/protocols/N1i_imperfect_learners.md"""
import copy, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import n1_score as S, n1w_toy as W
from n1i_toy import make
BASES=[10,100,600,2500]; AT=[30,600]; JIT=[0.,None]
def one(s,a): a=np.asarray(a); return W.slots(W.SENSES[s],np.repeat((a+JIT[0]*JIT[1].normal(size=len(a)))[:,None],3,1))
W.one=one                                              # every signal shown anywhere passes through here
def run(a):
    kind,jit,base,seed=a; JIT[0]=np.radians(jit); JIT[1]=np.random.default_rng([seed,int(jit),base]); rng=np.random.default_rng([seed,len(kind),base]); net=make(kind,rng)
    for _ in range(base): net.learn(W.matching(rng,128),W.naming(rng,64,[0,1,2])); net.step()
    M=W.matching(np.random.default_rng(1),600); out=dict(kind=kind,jit=jit,base=base,seed=seed,match=float((net.match(*M[:-1]).argmax(1)==M[-1]).mean()),name=[W.ask(net,2,s)[1] for s in range(3)],cells={})
    for cond,sh in (("ALL",(W.R90,)*3),("ONE",(W.R90,0,0))):
        m=copy.deepcopy(net); r=np.random.default_rng([seed,7])
        for st in range(AT[-1]+1):
            if st in AT: out["cells"]["%s/%d"%(cond,st)]=[W.ask(m,50+st,s)[0] for s in range(3)]
            m.learn(W.matching(r,128,sh),W.naming(r,64,[0],sh)); m.step()
    return out
if __name__=="__main__":
    C=[("SHARED",0),("SHARED",40),("HYBRID",0),("HYBRID",40),("FLAT",40)]; J=[(k,j,b,d) for b in BASES[::-1] for k,j in C for d in range(6)]; t=time.time()
    with ProcessPoolExecutor(7) as ex: R=list(ex.map(run,J))
    p=Path("research/runs/N1i2_toy"); p.mkdir(parents=True,exist_ok=True); json.dump(R,open(p/"runs.json","w")); print("%d networks in %.0f s"%(len(R),time.time()-t))
    rng=np.random.default_rng(0); out={}; print("network jitter base  links names A/B/C       ALL A/B/C       ONE A/B/C     selectivity@30 @600 (min-max)  verdicts")
    for k,j in C:
        for b in BASES:
            q=[r for r in R if (r["kind"],r["jit"],r["base"])==(k,j,b)]; T=lambda r,c,s,st=600:W.table(50+st,r["cells"]["%s/%d"%(c,st)][s])
            mv={c:[float(np.mean([S.fit(T(r,c,s).sum(0))[0] for r in q])) for s in range(3)] for c in ("ALL","ONE")}; se={st:[float(S.select([S.fit(T(r,c,s,st).sum(0)) for c in ("ALL","ONE") for s in (1,2)])) for r in q] for st in AT}
            v=[S.who_moved([[T(r,c,s) for c in ("ALL","ONE") for s in (1,2)] for r in g],rng,100) for g in (q[:3],q[3:])]; nm=np.mean([r["name"] for r in q],0); m=float(np.mean([r["match"] for r in q]))
            out["%s/jit%d/%d"%(k,j,b)]=dict(match=m,name=nm.tolist(),moved=mv,selectivity=se,verdict=v)
            print("%-7s %3d %5d  %.2f  %.2f %.2f %.2f  %4.0f %4.0f %4.0f  %4.0f %4.0f %4.0f   %5.2f %5.2f (%.2f to %.2f)  %s"%(k,j,b,m,*nm,*mv["ALL"],*mv["ONE"],np.mean(se[30]),np.mean(se[600]),min(se[600]),max(se[600])," / ".join(v)))
    json.dump(out,open("research/results/N1i2_toy_summary.json","w"),indent=1)
