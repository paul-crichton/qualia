import json, numpy as np
rows=[json.loads(l) for l in open('/Users/paulcrichton/Qualia/experiments/exp3_huginn_holonomy/results/exp3_holonomy_items.jsonl')]
def eig_phases(tr):
    # H in U(2): tr = e^{ia}+e^{ib} = 2cos(d) e^{is}, s=(a+b)/2, d=(a-b)/2
    m=abs(tr); s=np.angle(tr); d=np.arccos(np.clip(m/2,-1,1))
    return [np.angle(np.exp(1j*(s+d))), np.angle(np.exp(1j*(s-d)))]
out={}
for r in rows:
    tr=complex(r['trace_re'],r['trace_im']); ph=eig_phases(tr)
    l0_unit=min(2*(1-np.cos(abs(p)/4)) for p in ph)
    out.setdefault(r['model'],[]).append((r['id'],r['mean_r2'],r['lambda0'],l0_unit))
for m,v in out.items():
    a=np.array([[x[1],x[2],x[3]] for x in v])
    print(m, "n=",len(v)," items with lambda0==0:",int((a[:,1]==0).sum()), " mean_r2==0:",int((a[:,0]==0).sum()),
          " mean R2 range [%.3f,%.3f]"%(a[:,0].min(),a[:,0].max()),
          " reported mean lam0=%.5f"%a[:,1].mean(),
          " | counterfactual lam0 if all edge weights=1: mean=%.4f min=%.4f max=%.4f, #>0.05 = %d"%(a[:,2].mean(),a[:,2].min(),a[:,2].max(),(a[:,2]>0.05).sum()))
