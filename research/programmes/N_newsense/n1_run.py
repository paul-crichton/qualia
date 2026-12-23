"""N1, the full experiment: 5 kinds of copy x 3 seeds. Protocol: research/protocols/N1_compass_sense.md.
python n1_run.py --e2b LAYERS LR --long N ...      (4090)      |      python n1_run.py --toy SHARED      (known-answer check, Mac)
Stages per copy: links (short curve + long training) -> [LINKED, UNLINKED: words on A] -> [LINKED: who moved?]. One JSON per copy; finished copies are skipped, so it can be stopped and restarted."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import n1_items as I
LINKS=dict(LINKED=["AB","BC"],UNLINKED=["AA","BB","CC"],POSSIBLE=["AB","BC","CA"],IMPOSSIBLE=["AB","BC","CA"],SEPARATE=["AB","CD","EF"]); ORDER=["POSSIBLE","SEPARATE","IMPOSSIBLE","LINKED","UNLINKED"]
def args(v=None):
    q=argparse.ArgumentParser(); q.add_argument("--e2b",nargs=2); q.add_argument("--toy"); q.add_argument("--seeds",type=int,default=3); q.add_argument("--copies",default=",".join(ORDER)); q.add_argument("--bs",type=int,default=48); q.add_argument("--nbs",type=int,default=24)
    q.add_argument("--every",type=int,default=50); q.add_argument("--long",type=int,default=6000,help="steps on links, the same for every copy"); q.add_argument("--words",type=int,default=1000); q.add_argument("--fix",type=int,default=2000,help="correction steps"); q.add_argument("--n",type=int,default=240); q.add_argument("--early",type=int,default=1); q.add_argument("--out"); return q.parse_args(v)
wrap=lambda d:((np.asarray(d)+180)%360-180).astype(int)
def m_eval(B,rng,link,n,held,left={},shuffle=None):
    """d: signed degrees from the right answer, positive = toward closing the triangle"""
    X=I.match_items(rng,[link],n,held,left=left); c=B.answer(X,shuffle=shuffle); return dict(d=[wrap([x["goal"]-o for o in x["opts"]]).tolist() for x in X],c=[int(v) for v in c],acc=float(np.mean([v==x["ans"] for v,x in zip(c,X)])))
def n_eval(B,rng,s,n):
    """d: signal heading minus each word's direction. After a 90-degree correction the fitted displacement is +90"""
    X=I.name_items(rng,[s],n,None); c=B.answer(X); return dict(d=[wrap([x["src"]-90*k for k in range(4)]).tolist() for x in X],c=[int(v) for v in c],held=[bool(I.HELD(x["heading"])) for x in X],acc=float(np.mean([v==x["ans"] for v,x in zip(c,X)])))
def grid(n): return sorted({0,n}|{int(round(n*f)) for f in (.005,.015,.05,.15,.5)})
def words_and_moves(B,w,kind,seed,a,log):
    """from saved weights: teach words on A (links kept in the mix), test B and C, then who moved?"""
    L=LINKS[kind]; r=np.random.default_rng([seed,21]); ev=lambda k:np.random.default_rng([seed,k]); B.load(w); o={}
    for _ in range(a.words): B.step(I.match_items(r,L,a.bs,False),I.name_items(r,"A",a.nbs,False))
    o["names"]={s:n_eval(B,ev(31),s,a.n) for s in "ABC"}; acc=[o["names"][s]["acc"] for s in "ABC"]; log("    words taught on A: names A %.2f B %.2f C %.2f"%tuple(acc))
    if kind!="LINKED": return o
    o["taught_all"]=min(acc)<.70
    if o["taught_all"]:
        for _ in range(a.words): B.step(I.match_items(r,L,a.bs,False),I.name_items(r,"ABC",a.nbs,False))
        o["names_all"]={s:n_eval(B,ev(32),s,a.n) for s in "ABC"}; log("    words taught on all: "+" ".join("%.2f"%o["names_all"][s]["acc"] for s in "ABC"))
    o["ordinary"]=B.ordinary(); w1=B.save(); o["moved"]={}
    for cond,sh in (("ALL",dict(A=90,B=90,C=90)),("ONE",dict(A=90)),("NONE",{})):
        B.load(w1); r=np.random.default_rng([seed,22]); G=grid(a.fix); M={}
        for st in range(G[-1]+1):
            if st in G: M[st]={s:n_eval(B,ev(40),s,a.n) for s in "ABC"}
            if st<G[-1]: B.step(I.match_items(r,L,a.bs,False,shift=sh),I.name_items(r,"A",a.nbs,False,shift=sh))
        o["moved"][cond]=M; log("    %s: right by the OLD signals A %.2f B %.2f C %.2f"%((cond,)+tuple(M[G[-1]][s]["acc"] for s in "ABC")))
    return o
def copy_run(B,kind,seed,a,path,log):
    t0=time.time(); L=LINKS[kind]; B.new(seed); r=np.random.default_rng([seed,11]); ev=lambda k:np.random.default_rng([seed,k]); left={}
    if kind in ("IMPOSSIBLE","SEPARATE"): left={L[int(np.random.default_rng([seed,99]).integers(3))]:120}
    o=dict(kind=kind,seed=seed,left=left,args=vars(a),curve=[],s85=None); early=None; pts=set(range(0,min(a.long,20*a.every)+1,a.every))|{int(x) for x in np.geomspace(a.every,a.long,14)}|{a.long}
    for st in range(a.long+1):
        if st in pts or (o["s85"] is None and st%a.every==0):           # regular checks until 85%, then sparse
            E={l:m_eval(B,ev(12),l,120,False,left) for l in L}; acc=[E[l]["acc"] for l in L]; o["curve"].append(dict(step=st,links=E))
            if o["s85"] is None and min(acc)>=.85: o["s85"]=st; early=B.save()
            log("  %s %d step %5d  links %s  %.0f s"%(kind,seed,st," ".join("%.2f"%x for x in acc),time.time()-t0))
        if st<a.long: B.step(I.match_items(r,L,a.bs,False,left=left),None)
    o["held"]={l:m_eval(B,ev(13),l,a.n,True,left) for l in L}; o["shuffled"]={l:m_eval(B,ev(14),l,a.n,False,left,shuffle=ev(15))["acc"] for l in L}; o["final"]={l:m_eval(B,ev(16),l,a.n,False,left) for l in L}; o["ordinary"]=B.ordinary()
    if kind in ("LINKED","UNLINKED"): o["loop"]={l:m_eval(B,ev(17),l,a.n,None) for l in ("CA","AC","BA","CB")}      # before any words
    late=B.save(); B.dump(late,path/("%s_%d"%(kind,seed)))
    if kind in ("LINKED","UNLINKED"):
        log("   long-trained copy"); o["late"]=words_and_moves(B,late,kind,seed,a,log)
        if a.early and kind=="LINKED" and early is not None: log("   copy saved at 85%"); o["early"]=words_and_moves(B,early,kind,seed,a,log)
    o["seconds"]=time.time()-t0; return o
def main(a,B,path,log=print,ready=lambda:True):
    path.mkdir(parents=True,exist_ok=True)
    for seed in range(a.seeds):
        for kind in ORDER:
            f=path/("%s_%d.json"%(kind,seed))
            if kind not in a.copies.split(",") or f.exists(): continue
            if not ready(): log("ALLDONE stopped: the card is in use. Run again to continue"); return
            o=copy_run(B,kind,seed,a,path,log); o["base_ordinary"]=B.base; g=f.with_suffix(".tmp"); g.write_text(json.dumps(o)); g.replace(f); log("%s %d saved, %.0f s"%(kind,seed,o["seconds"]))
    log("ALLDONE")
if __name__=="__main__":
    a=args(); root=Path(__file__).resolve().parents[2]/"runs"
    if a.toy: from n1_toyback import Toy; main(a,Toy(a.toy),Path(a.out or root/"N1_toycheck"/a.toy))
    else:
        import n1_senses as N
        if not N.quiet(): print("ALLDONE not started: the card is in use"); sys.exit()
        import functools; main(a,N.E2B(int(a.e2b[0]),float(a.e2b[1]),bs=a.bs),Path(a.out or root/"N1_main"),functools.partial(print,flush=True))
