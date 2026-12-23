"""N1 verdicts, written and rehearsed on tiny networks before any E2B copy existed.   python n1_analyse.py <run dir> [--json out.json]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import n1_score as S
LL=lambda e:S.loglik(np.radians(np.array(e["d"],float)),np.array(e["c"])); FIT=lambda e:S.fit(LL(e).sum(0))
def ci(stat,cells,rng,B=400):                          # cells: seeds x arrays of per-item values; resamples items within each seed
    return np.percentile([stat([np.mean(rng.choice(x,len(x))) for x in cells]) for _ in range(B)],[2.5,97.5])
right=lambda e:np.array([row[k]==(0 if "held" not in e else None) for row,k in zip(e["d"],e["c"])],float) if "held" not in e else np.array([abs(row[k])<45 for row,k in zip(e["d"],e["c"])],float)
def moved(C,part,rng,fix):
    """who moved? for a list of LINKED copies; part is 'late' or 'early'"""
    P=[c.get(part) for c in C]
    if any(p is None for p in P): return dict(verdict="no copy reached 85%")
    nm=[p.get("names_all",p["names"]) for p in P]; low=min(p[s]["acc"] for p in nm for s in "BC"); took=[]
    for p in P:
        st=sorted(map(int,p["moved"]["ALL"])); t=[x for x in st if all(abs(FIT(p["moved"][c][str(x)]["A"])[0]-90)<=20 for c in ("ALL","ONE"))]; took.append(next((x for x in t if all(y in t for y in st if y>=x)),None))
    end=str(fix); g={c:[[float(FIT(p["moved"][c][end][s])[0]) for s in "ABC"] for p in P] for c in ("ALL","ONE","NONE")}; Ls=[[LL(p["moved"][c][end][s]) for c in ("ALL","ONE") for s in "BC"] for p in P]
    curve={st:float(np.mean([S.select([FIT(p["moved"][c][st][s]) for c in ("ALL","ONE") for s in "BC"]) for p in P])) for st in P[0]["moved"]["ALL"]}; pt,iv=S.boot(Ls,S.select,rng,200)
    v="gate: B or C can't be named (%.2f)"%low if low<.70 else "gate: A was not corrected" if None in took else S.who_moved(Ls,rng,200)
    return dict(verdict=v,selectivity=pt.tolist(),ci=iv.tolist(),displaced=g,curve=curve,words_needed_on_all=[p["taught_all"] for p in P],A_corrected_at=took,read_late_enough=None not in took and fix>=20*max(took),names_BC_lowest=low)
def analyse(d):
    R=[json.load(open(f)) for f in sorted(Path(d).glob("*_[0-9].json"))]; K={}
    for r in R: K.setdefault(r["kind"],[]).append(r)
    rng=np.random.default_rng(0); out={"copies":{k:len(v) for k,v in K.items()},"gates":{}}
    for r in R:
        h=[e["acc"] for e in r["held"].values()]; sh=max(r["shuffled"].values()); pos=max(np.bincount(e["c"],minlength=4).max()/len(e["c"]) for e in r["final"].values()); od=r["ordinary"]; keep=None if od is None or not r["base_ordinary"] else od/r["base_ordinary"]
        out["gates"]["%s %d"%(r["kind"],r["seed"])]=dict(held_out=min(h),shuffled=sh,most_used_position=float(pos),ordinary_kept=keep,steps_to_85=r["s85"],G3=bool(r["kind"] not in ("LINKED","POSSIBLE") or min(h)>=.85 and sh<=.35),G4=bool(pos<=.6 and (keep is None or keep>=.9)))
    if "LINKED" in K:
        C=K["LINKED"]; q=[right(c["loop"]["CA"]) for c in C]; a=[float(x.mean()) for x in q]; iv=ci(np.mean,q,rng); lo=[float(FIT(c["loop"]["CA"])[0]) for c in C]
        out["R1 loop"]=dict(verdict="closes" if min(a)>.5 and iv[0]>.5 and max(map(abs,lo))<=30 else "does not" if iv[1]<.35 else "partial",accuracy=a,ci=iv.tolist(),leftover=lo,all_links={l:float(np.mean([c["loop"][l]["acc"] for c in C])) for l in C[0]["loop"]})
        for part in ("late","early"): out["R4 who moved, %s copy"%part]=moved(C,part,rng,C[0]["args"]["fix"])
        if "UNLINKED" in K:
            f=lambda c:np.concatenate([right(c["late"]["names"][s]) for s in "BC"]); A=[f(c) for c in C]; U=[f(c) for c in K["UNLINKED"]]; n=len(A); df=lambda m:np.mean(m[:n])-np.mean(m[n:]); iv=ci(df,A+U,rng); out["R3 meaning spreads"]=dict(verdict="yes" if iv[0]>.15 else "no",linked=float(np.mean([x.mean() for x in A])),unlinked=float(np.mean([x.mean() for x in U])),ci=iv.tolist(),UNLINKED_loop=float(np.mean([c["loop"]["CA"]["acc"] for c in K["UNLINKED"]])))
    if "IMPOSSIBLE" in K:
        C=K["IMPOSSIBLE"]; Ls=[[LL(e) for e in c["final"].values()] for c in C]; pt,iv=S.boot(Ls,S.bend,rng,200); room=min([min(e["acc"] for e in c["final"].values()) for c in K.get("SEPARATE",[])] or [0]); s85=[c["s85"] for c in K.get("POSSIBLE",[])]; long=C[0]["args"]["long"]
        v="no verdict: SEPARATE only reached %.2f"%room if room<.85 else "no verdict: training was shorter than 20x POSSIBLE's" if not s85 or None in s85 or long<20*max(s85) else "gate: no information" if not S.ok(Ls) else S.verdict(pt,iv,names=("one frame","separate links","mixed"))
        by=[{p["step"]:p["links"] for p in c["curve"]} for c in C]; cv=[(st,float(np.mean([S.bend([FIT(e) for e in b[st].values()]) for b in by]))) for st in sorted(set.intersection(*map(set,by)))]; out["R2 triangle"]=dict(verdict=v,bend=pt.tolist(),ci=iv.tolist(),accuracy=[float(np.mean([e["acc"] for e in c["final"].values()])) for c in C],highest_bend=max(b for _,b in cv[1:]),curve=cv)
    if out.get("R2 triangle",{}).get("verdict")=="one frame" and out.get("R4 who moved, late copy",{}).get("verdict")=="moves only when it should": out["one point of view"]=True
    return out
if __name__=="__main__":
    o=analyse(sys.argv[1]); show={k:({a:b for a,b in v.items() if a!="curve"} if isinstance(v,dict) else v) for k,v in o.items()}; bad=[k for k,g in o["gates"].items() if not(g["G3"] and g["G4"])]; print(sys.argv[1].split("/")[-1],"| copies",o["copies"],"| gates failed:",bad or "none")
    for k,v in show.items():
        if k.startswith("R") or k=="one point of view": print("  %-24s"%k,json.dumps(v,default=float) if "--full" in sys.argv else (v["verdict"],v.get("selectivity") or v.get("bend") or v.get("accuracy") or [v["linked"],v["unlinked"]] if "verdict" in v and len(v)>1 else "") if isinstance(v,dict) else v)
    if "--json" in sys.argv: json.dump(o,open(sys.argv[sys.argv.index("--json")+1],"w"),indent=1,default=float)
