"""Analysis for N1w, written before the results were read. Verdicts use n1_score.who_moved on groups of 3 seeds."""
import json, numpy as np, n1_score as S
from n1w_toy import table, AT
R=json.load(open("research/runs/N1w_toy/runs.json")); I={(r["kind"],r["taught"],r["size"],r["seed"]):r for r in R}; rng=np.random.default_rng(0); out={}
keys=sorted({k[:3] for k in I},key=lambda k:(["SHARED","FLAT","HEADS"].index(k[0]),k[1],-len(k[2])))
print("BEFORE CORRECTION (mean of 6)\n%-22s match  loop C->A  names A    B    C"%"network")
for k in keys: q=[I[k+(d,)] for d in range(6)]; print("%-22s %.2f   %.2f       %.2f %.2f %.2f"%(" ".join(k),np.mean([x["match"] for x in q]),np.mean([x["loop"] for x in q]),*np.mean([x["name"] for x in q],0)))
for ds in ("draft","new"):
    print("\n%s DESIGN: degrees moved after 600 steps (90 = corrected)          | selectivity after steps: %s | verdict, seeds 0-2 / 3-5"%(ds.upper(),AT[1:]))
    for k in keys:
        g=lambda d,c,st,s:table(50+st,I[k+(d,)]["cells"]["%s/%s/%d"%(ds,c,st)][s]); mv={c:[np.mean([S.fit(g(d,c,600,s).sum(0))[0] for d in range(6)]) for s in range(3)] for c in ("ALL","ONE","NONE")}
        sel=[np.mean([S.select([S.fit(g(d,c,st,s).sum(0)) for c in ("ALL","ONE") for s in (1,2)]) for d in range(6)]) for st in AT[1:]]
        v=[S.who_moved([[g(d,c,600,s) for c in ("ALL","ONE") for s in (1,2)] for d in grp],rng,100) for grp in ((0,1,2),(3,4,5))]; out[ds+"/"+"/".join(k)]=dict(moved=mv,selectivity=sel,verdict=v)
        print("%-22s "%" ".join(k)+"  ".join("%s A%4.0f B%4.0f C%4.0f"%((c,)+tuple(mv[c])) for c in mv)+" | "+" ".join("%5.2f"%x for x in sel)+" | "+" / ".join(v))
json.dump(out,open("research/results/N1w_toy_summary.json","w"),indent=1)
