"""Analysis for N1i, written before the run."""
import json, numpy as np, n1_score as S
from n1w_toy import table
from n1i_toy import AT
R=json.load(open("research/runs/N1i_toy/runs.json")); I={(r["kind"],r["level"],r["seed"]):r for r in R}; rng=np.random.default_rng(0); out={}
keys=sorted({k[:2] for k in I},key=lambda k:(["SHARED","HYBRID","FLAT","HEADS"].index(k[0]),k[1])); C={}
def tab(k,d,c,st,s):
    q=(k,d,c,st,s)
    if q not in C: C[q]=table(50+st,I[k+(d,)]["cells"]["%s/%d"%(c,st)][s])
    return C[q]
def took(k,d,st): return all(abs(S.fit(tab(k,d,c,st,0).sum(0))[0]-90)<=20 for c in ("ALL","ONE"))
def sel(k,d,st): return S.select([S.fit(tab(k,d,c,st,s).sum(0)) for c in ("ALL","ONE") for s in (1,2)])
short={"moves only when it should":"PASS","no selective carry-over":"no carry-over","changes, but not to the right answer":"wrong place","gate: no information":"no info"}
def verdict(k,grp,at):
    if any(a is None for a in at): return "A not corrected"
    return short.get(v:=S.who_moved([[tab(k,d,c,a,s) for c in ("ALL","ONE") for s in (1,2)] for d,a in zip(grp,at)],rng,100),v)
print("%-12s links steps  names A/B/C      | early at, selectivity, verdicts                        | late selectivity, verdicts"%"network")
for k in keys:
    q=[I[k+(d,)] for d in range(6)]; e=[next((a for a in AT[1:] if took(k,d,a)),None) for d in range(6)]; l=[600 if took(k,d,600) else None for d in range(6)]
    se=[sel(k,d,a) for d,a in enumerate(e) if a is not None]; sl=[sel(k,d,600) for d in range(6)]; ve=[verdict(k,g,[e[d] for d in g]) for g in ((0,1,2),(3,4,5))]; vl=[verdict(k,g,[l[d] for d in g]) for g in ((0,1,2),(3,4,5))]
    nm=np.mean([x["name"] for x in q],0); out["%s/%.2f"%k]=dict(match=np.mean([x["match"] for x in q]),steps=np.mean([x["steps"] for x in q]),name=nm.tolist(),early_at=e,early=se,late=sl,verdict_early=ve,verdict_late=vl,curve=[float(np.mean([sel(k,d,a) for d in range(6)])) for a in AT])
    print("%-7s %.2f  %.2f %5.0f  %.2f %.2f %.2f | %-24s %5.2f %-28s | %5.2f %s"%(*k,out["%s/%.2f"%k]["match"],out["%s/%.2f"%k]["steps"],*nm,e,np.mean(se) if se else np.nan," / ".join(ve),np.mean(sl)," / ".join(vl)))
print("\nselectivity by correction step",AT)
for k in keys: print("%-7s %.2f "%k," ".join("%5.2f"%x for x in out["%s/%.2f"%k]["curve"]))
json.dump(out,open("research/results/N1i_toy_summary.json","w"),indent=1)
