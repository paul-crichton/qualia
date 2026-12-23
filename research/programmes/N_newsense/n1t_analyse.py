"""Analysis for N1t, written before the results were read."""
import json, numpy as np
R=json.load(open("research/runs/N1t_toy/runs.json")); I={(r["k"],r["mlp"],r["scale"],r["seed"],r["cond"]):r["curve"] for r in R}
KS=sorted({r["k"] for r in R}); bend=lambda v:np.mean([x[1] for x in v])/40; acc=lambda v,j=(0,1,2):np.mean([v[i][0] for i in j]); sharp=lambda v:min(x[2] for x in v); out={}
print("bend: 1 = all three links bent equally (one viewpoint), 0 = learned separately. 'at check' = when the POSSIBLE twin first reaches 85%\n")
print("%-7s %-6s %3s | %5s | %-18s | %-18s | %-9s | %-9s || %-22s"%("map","start","k","step","bend at check","bend at end","peak bend","acc end","LINKED C->A: acc, |leftover|, closes"))
for m in (False,True):
    for s in (.05,1.):
        for k in KS:
            q=[]
            for d in range(6):
                P,X,L=(I[k,m,s,d,c] for c in ("POSSIBLE","IMPOSSIBLE","LINKED")); i=next((i for i,(st,v) in enumerate(P) if acc(v)>=.85),None); b=[bend(v) if sharp(v)>=1 else np.nan for _,v in X]; e=L[-1][1][2]
                q.append((P[i][0] if i is not None else np.nan,b[i] if i is not None else np.nan,np.mean(b[-3:]),np.nanmax(b),acc(X[-1][1]),e[0],abs(e[1]),float(e[0]>.5 and abs(e[1])<=30)))
            q=np.array(q); f=lambda c:"%5.2f (%.2f-%.2f)"%(np.nanmean(q[:,c]),np.nanmin(q[:,c]),np.nanmax(q[:,c])); out["%s/%s/k%d"%("mlp" if m else "linear",s,k)]=q.tolist()
            print("%-7s %-6s %3d | %5.0f | %-18s | %-18s | %6.2f    | %6.2f    || %.2f, %3.0f deg, %d of 6"%("mlp" if m else "linear","small" if s<1 else "large",k,np.nanmedian(q[:,0]),f(1),f(2),np.nanmean(q[:,3]),q[:,4].mean(),q[:,5].mean(),q[:,6].mean(),q[:,7].sum()))
print("\nbend over training, mean of 6 seeds"); st=[c[0] for c in R[0]["curve"]]; pick=[i for i in range(0,len(st),2)]; print("%-20s"%"step",*["%5d"%st[i] for i in pick])
for m in (False,True):
    for s in (.05,1.):
        for k in (2,4,64): print("%-20s"%("%s %s k=%d"%("mlp" if m else "linear","small" if s<1 else "large",k)),*["%5.2f"%np.mean([bend(I[k,m,s,d,"IMPOSSIBLE"][i][1]) for d in range(6)]) for i in pick])
json.dump(out,open("research/results/N1t_toy_summary.json","w"))
