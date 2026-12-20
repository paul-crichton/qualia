import json, sys, numpy as np
sys.path.insert(0, '/Users/paulcrichton/Qualia/experiments/exp1_tension_probe')
from analyze_exp1 import cv_auroc, mann_whitney_auroc
rows=[json.loads(l) for l in open('/Users/paulcrichton/Qualia/experiments/exp1_tension_probe/results/exp1_qwen25_7b_items.jsonl')]
y=np.array([r['is_error'] for r in rows],float)
cats=sorted(set(r['category'] for r in rows))
C=np.array([[1.0 if r['category']==c else 0.0 for c in cats] for r in rows])
toks=np.array([[r['gen_tokens']] for r in rows],float)
T=lambda f: np.array([[r['telemetry'][x] for x in f] for r in rows],float)
surf=["mean_neg_logprob","max_neg_logprob","mean_surface_entropy","ans_neg_logprob"]
intf=["residual_dirichlet","logit_lens_js","layer_flip_rate","ans_residual_dirichlet","ans_logit_lens_js","ans_layer_flip_rate"]
def cv(X,name):
    a,o=cv_auroc(X,y); k=36; catch=y[np.argsort(-o)[:k]].sum()/y.sum()
    print(f"{name:45s} AUROC={a:.4f} catch30={catch:.3f}")
    return o
# lookup-table baseline: category error rate (in-sample, and CV'd via one-hot logistic)
rate={c:np.mean([r['is_error'] for r in rows if r['category']==c]) for c in cats}
print("category error-rate lookup (in-sample) AUROC", mann_whitney_auroc(y,np.array([rate[r['category']] for r in rows])))
cv(C,"CV category one-hot only")
cv(toks,"CV gen_tokens only")
cv(np.hstack([C,toks]),"CV category + gen_tokens")
cv(T(surf),"CV surface (reported)")
cv(T(intf),"CV internal (reported)")
cv(np.hstack([C,T(surf)]),"CV category + surface")
cv(np.hstack([C,T(intf)]),"CV category + internal")
# how well do internal features identify category?
from itertools import combinations
X=T(intf)
# nearest-centroid category classification LOO
Xs=(X-X.mean(0))/X.std(0)
lab=np.array([cats.index(r['category']) for r in rows])
correct=0
for i in range(len(rows)):
    m=np.ones(len(rows),bool); m[i]=False
    cents=np.array([Xs[m&(lab==k)].mean(0) for k in range(4)])
    correct+= np.argmin(((cents-Xs[i])**2).sum(1))==lab[i]
print("LOO nearest-centroid category ID from 6 internal feats:", correct/len(rows))
Xs=T(surf); Xs=(Xs-Xs.mean(0))/Xs.std(0); correct=0
for i in range(len(rows)):
    m=np.ones(len(rows),bool); m[i]=False
    cents=np.array([Xs[m&(lab==k)].mean(0) for k in range(4)])
    correct+= np.argmin(((cents-Xs[i])**2).sum(1))==lab[i]
print("LOO nearest-centroid category ID from 4 surface feats:", correct/len(rows))
# within-category CV for internal vs surface (pooled OOF within-cat AUROC), excluding topology
for name,f in [("surface",surf),("internal",intf)]:
    res=[]
    for c in cats:
        idx=[i for i,r in enumerate(rows) if r['category']==c]
        yy=y[idx]
        if len(set(yy))<2: continue
        X=T(f)[idx]
        # reuse cv_auroc with local y
        import analyze_exp1 as A
        n=len(yy); oof=np.zeros(n); pos=np.where(yy==1)[0]; neg=np.where(yy==0)[0]
        for fold in range(5):
            vi=np.concatenate([pos[fold::5],neg[fold::5]]); m=np.ones(n,bool); m[vi]=False
            mu=X[m].mean(0); sd=X[m].std(0)+1e-8
            w,b=A.fit_logistic_l2((X[m]-mu)/sd,yy[m],l2=2.0)
            oof[vi]=1/(1+np.exp(-np.clip(((X[vi]-mu)/sd)@w+b,-30,30)))
        res.append((c,round(mann_whitney_auroc(yy,oof),3)))
    print("within-category CV",name,res)
# permutation / bootstrap CI for res_dir in holonomy_exact
rng=np.random.default_rng(0)
idx=[i for i,r in enumerate(rows) if r['category']=='holonomy_exact']
s=np.array([rows[i]['telemetry']['residual_dirichlet'] for i in idx]); yy=y[idx]
a=mann_whitney_auroc(yy,s)
bs=[]
for _ in range(5000):
    j=rng.integers(0,len(idx),len(idx))
    if len(set(yy[j]))<2: continue
    bs.append(mann_whitney_auroc(yy[j],s[j]))
print("holonomy resDir AUROC",a,"95% boot CI",np.percentile(bs,[2.5,97.5]))
# bootstrap diff internal vs surface CV AUROC (pooled)
_,oi=cv_auroc(T(intf),y); _,os_=cv_auroc(T(surf),y)
d=[]
for _ in range(5000):
    j=rng.integers(0,120,120)
    if len(set(y[j]))<2: continue
    d.append(mann_whitney_auroc(y[j],oi[j])-mann_whitney_auroc(y[j],os_[j]))
print("internal-surface CV AUROC diff 95% CI", np.percentile(d,[2.5,97.5]))
