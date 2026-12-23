"""N1m verdicts; rules as in N1 draft 6. Written before any untaught link was tested on E2B.   python n1m_analyse.py <run dir> [--json file]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import n1_score as S
from n1_analyse import FIT, LL, ci, moved, right
def analyse(d):
    d=Path(d); K={k:[json.load(open(f)) for f in sorted(d.glob(k+"_[0-9].json"))] for k in ("LINKED","UNLINKED","MOVED")}; rng=np.random.default_rng(0); o={"gates":{}}; C,U,M=K["LINKED"],K["UNLINKED"],K["MOVED"]
    for r in C+U:
        h=min(e["acc"] for e in r["held"].values()); sh=max(r["shuffled"].values()); pos=max(np.bincount(e["c"],minlength=4).max()/len(e["c"]) for e in r["final"].values()); kp=None if r["ordinary"] is None else r["ordinary"]/r["base_ordinary"]; o["gates"]["%s %d"%(r["kind"],r["seed"])]=dict(held_out=h,shuffled=sh,most_used_position=float(pos),ordinary_kept=kp,steps=r["link_steps"],G3=bool(h>=.85 and sh<=.35),G4=bool(pos<=.6 and (kp is None or kp>=.9)))
    q=[right(c["loop"]["CA"]) for c in C]; a=[float(x.mean()) for x in q]; iv=ci(np.mean,q,rng); fit=[FIT(c["loop"]["CA"]) for c in C]; lo=[float(x[0]) for x in fit]
    o["R1 loop"]=dict(verdict="closes" if min(a)>.5 and iv[0]>.5 and max(map(abs,lo))<=30 else "does not" if iv[1]<.35 else "partial",accuracy=a,ci=iv.tolist(),leftover=lo,sharpness=[float(x[1]) for x in fit],linked={l:[c["loop"][l]["acc"] for c in C] for l in C[0]["loop"]},unlinked={l:[c["loop"][l]["acc"] for c in U] for l in C[0]["loop"]})
    if len(U)==len(C):
        f=lambda c:np.concatenate([right(c["names"][s]) for s in "BC"]); A,Z=[f(c) for c in C],[f(c) for c in U]; n=len(A); iv=ci(lambda m:np.mean(m[:n])-np.mean(m[n:]),A+Z,rng); o["R3 meaning spreads"]=dict(verdict="yes" if iv[0]>.15 else "no",difference_ci=iv.tolist(),linked={s:[c["names"][s]["acc"] for c in C] for s in "ABC"},unlinked={s:[c["names"][s]["acc"] for c in U] for s in "ABC"})
    if M: o["R4 who moved"]=moved([dict(late=m) for m in M],"late",rng,C[0]["args"]["fix"])
    return o
if __name__=="__main__":
    o=analyse(sys.argv[1])
    for k,v in o["gates"].items(): print(k,v)
    for k,v in o.items():
        if k!="gates": print(k,"->",v["verdict"]); [print("    %-22s"%x,json.dumps(y,default=float)) for x,y in v.items() if x!="verdict"]
    if "--json" in sys.argv: json.dump(o,open(sys.argv[sys.argv.index("--json")+1],"w"),indent=1,default=float)
