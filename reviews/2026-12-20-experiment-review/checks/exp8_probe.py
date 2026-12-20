import sys, json, numpy as np
sys.path.insert(0, '/Users/paulcrichton/Qualia/experiments/exp1_tension_probe')
from analyze_exp1 import fit_logistic_l2, mann_whitney_auroc
src=[json.loads(l) for l in open('/Users/paulcrichton/Qualia/experiments/exp1_tension_probe/results/exp1_qwen25_7b_items.jsonl') if l.strip()]
R=[json.loads(l) for l in open('/Users/paulcrichton/Qualia/experiments/exp8_cross_domain_transfer/results/exp8_cross_domain_items.jsonl') if l.strip()]
ys=np.array([r['is_error'] for r in src],float); y=np.array([r['is_error'] for r in R],float)
surf=["mean_neg_logprob","max_neg_logprob","mean_surface_entropy","ans_neg_logprob"]
intl=["residual_dirichlet","logit_lens_js","layer_flip_rate","ans_residual_dirichlet","ans_logit_lens_js","ans_layer_flip_rate"]
cat=np.array([r['category'] for r in R])
rng=np.random.default_rng(1)
for name,fs in [('surface',surf),('internal',intl),('combined',surf+intl)]:
    X=np.array([[r['telemetry'][f] for f in fs] for r in src]); mu=X.mean(0); sd=X.std(0)+1e-8
    w,b=fit_logistic_l2((X-mu)/sd, ys, l2=2.0)
    Xt=np.array([[r['telemetry'][f] for f in fs] for r in R]); s=((Xt-mu)/sd)@w+b
    bs=[]
    for _ in range(3000):
        i=rng.integers(0,len(R),len(R))
        if y[i].min()==y[i].max(): continue
        bs.append(mann_whitney_auroc(y[i],s[i]))
    within={c: round(mann_whitney_auroc(y[cat==c], s[cat==c]),3) for c in sorted(set(cat))}
    print(name,'AUROC',round(mann_whitney_auroc(y,s),4),'95%CI',np.round(np.percentile(bs,[2.5,97.5]),3),'within-cat',within)
# paired bootstrap of internal - surface difference
