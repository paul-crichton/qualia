"""N1m: the untaught link, meaning and who moved?, on the Mac. Protocol: research/protocols/N1m_mac_linked.md (locked).
python n1m_run.py [--toy KIND] [--smoke]     Stage 1 for all six copies, then stage 2 for LINKED. One JSON per copy and stage; finished ones are skipped."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import n1_items as I
from n1_run import LINKS, m_eval, n_eval, grid
q=argparse.ArgumentParser(); q.add_argument("--toy"); q.add_argument("--smoke",action="store_true"); q.add_argument("--out"); q.add_argument("--links",type=int,default=400); q.add_argument("--more",type=int,default=200); q.add_argument("--words",type=int,default=150); q.add_argument("--fix",type=int,default=400); q.add_argument("--n",type=int,default=240); q.add_argument("--seeds",type=int,default=3); a=q.parse_args()
if a.smoke: a.links,a.more,a.words,a.fix,a.n,a.seeds=2,1,2,2,8,1
BS,NBS=16,8; G=a.n//2; root=Path(__file__).resolve().parents[2]/"runs"; out=Path(a.out or root/("N1m_smoke" if a.smoke else "N1m_toy_"+a.toy if a.toy else "N1m")); out.mkdir(parents=True,exist_ok=True); log=lambda *x:print(time.strftime("%H:%M:%S"),*x,flush=True)
if a.toy: from n1_toyback import Toy; B=Toy(a.toy); W={}; B.dump=lambda w,p:W.__setitem__(str(p),w); B.read=lambda p:W[str(p)]; B.fresh=lambda:B.load(B.save())
else: from n1_mlx import MacE2B; B=MacE2B(n_ord=4,pool=6) if a.smoke else MacE2B()
log("ready; ordinary questions before any training:",B.base)
def write(f,o): t=f.with_suffix(".tmp"); t.write_text(json.dumps(o)); t.replace(f)
def stage1(kind,seed):
    f=out/("%s_%d.json"%(kind,seed))
    if f.exists(): return
    t0=time.time(); L=LINKS[kind]; ev=lambda k:np.random.default_rng([seed,k,77]); r=np.random.default_rng([seed,11,77]); B.new(seed); o=dict(kind=kind,seed=seed,args=vars(a),base_ordinary=B.base,curve=[]); done=0
    for todo in (a.links,a.more):
        for _ in range(todo):
            B.step(I.match_items(r,L,BS,False),None); done+=1
            if done%50==0: c=[m_eval(B,ev(12),l,48,False)["acc"] for l in L]; o["curve"].append((done,c)); log("  %s %d step %d links %s"%(kind,seed,done," ".join("%.2f"%x for x in c)))
        o["held"]={l:m_eval(B,ev(13),l,G,True) for l in L}; o["shuffled"]={l:m_eval(B,ev(14),l,G,False,shuffle=ev(15))["acc"] for l in L}
        if min(e["acc"] for e in o["held"].values())>=.85: break
        log("  held-out links below 0.85: "+("training 200 more steps" if done==a.links else "gate failed"))
    o["link_steps"]=done; o["final"]={l:m_eval(B,ev(16),l,G,False) for l in L}; o["ordinary_links"]=B.ordinary()
    o["loop"]={l:m_eval(B,ev(17),l,a.n,None) for l in ("CA","AC","BA","CB")}; B.dump(B.save(),out/("%s_%d_links"%(kind,seed))); log("  %s %d taught links, held out %s | UNTAUGHT %s"%(kind,seed," ".join("%s %.2f"%(l,e["acc"]) for l,e in o["held"].items())," ".join("%s %.2f"%(l,e["acc"]) for l,e in o["loop"].items())))
    write(out/("%s_%d.partial"%(kind,seed)),o); B.fresh(); r=np.random.default_rng([seed,21,77])
    for _ in range(a.words): B.step(I.match_items(r,L,BS,False),I.name_items(r,"A",NBS,False))
    o["names"]={s:n_eval(B,ev(31),s,a.n) for s in "ABC"}; o["ordinary"]=B.ordinary(); B.dump(B.save(),out/("%s_%d_words"%(kind,seed))); o["seconds"]=time.time()-t0; write(f,o); log("%s %d stage 1 done: names %s, ordinary %s, %.0f min"%(kind,seed," ".join("%s %.2f"%(s,e["acc"]) for s,e in o["names"].items()),o["ordinary"],o["seconds"]/60))
def stage2(seed):
    f=out/("MOVED_%d.json"%seed)
    if f.exists(): return
    t0=time.time(); L=LINKS["LINKED"]; ev=lambda k:np.random.default_rng([seed,k,78]); s1=json.loads((out/("LINKED_%d.json"%seed)).read_text()); B.new(seed); w=B.read(out/("LINKED_%d_words"%seed)); B.load(w); o=dict(seed=seed,names=s1["names"],taught_all=min(s1["names"][s]["acc"] for s in "BC")<.70,moved={})
    if o["taught_all"]:
        r=np.random.default_rng([seed,23,78])
        for _ in range(a.words): B.step(I.match_items(r,L,BS,False),I.name_items(r,"ABC",NBS+1,False))
        o["names_all"]={s:n_eval(B,ev(32),s,a.n) for s in "ABC"}; w=B.save(); B.dump(w,out/("LINKED_%d_words_all"%seed)); log("  seed %d words taught on all: %s"%(seed," ".join("%.2f"%o["names_all"][s]["acc"] for s in "ABC")))
    for cond,sh in (("ALL",dict(A=90,B=90,C=90)),("ONE",dict(A=90))):
        B.load(w); r=np.random.default_rng([seed,22,78]); g=grid(a.fix); M={}
        for st in range(g[-1]+1):
            if st in g: M[st]={s:n_eval(B,ev(40),s,a.n if st==g[-1] else G) for s in "ABC"}; log("  seed %d %s step %d: still answers by the old signals A %.2f B %.2f C %.2f"%((seed,cond,st)+tuple(M[st][s]["acc"] for s in "ABC")))
            if st<g[-1]: B.step(I.match_items(r,L,BS,False,shift=sh),I.name_items(r,"A",NBS,False,shift=sh))
        o["moved"][cond]=M; o["ordinary_"+cond]=B.ordinary()
    o["seconds"]=time.time()-t0; write(f,o); log("seed %d stage 2 done, %.0f min"%(seed,o["seconds"]/60))
for d in range(a.seeds):
    for k in ("LINKED","UNLINKED"): stage1(k,d)
log("STAGE 1 COMPLETE")
for d in range(a.seeds): stage2(d)
log("ALLDONE")
