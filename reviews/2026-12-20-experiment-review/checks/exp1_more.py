import json, numpy as np, sys, re
sys.path.insert(0, '/Users/paulcrichton/Qualia/experiments/exp1_tension_probe')
from analyze_exp1 import mann_whitney_auroc as A
rows=[json.loads(l) for l in open('/Users/paulcrichton/Qualia/experiments/exp1_tension_probe/results/exp1_qwen25_7b_items.jsonl')]
bench={json.loads(l)['id']:json.loads(l) for l in open('/Users/paulcrichton/Qualia/experiments/benchmarks/sheaf_gauge_calibrated_v1.jsonl')}
metrics=list(rows[0]['telemetry'].keys())+['gen_tokens']
def val(r,m): return r['gen_tokens'] if m=='gen_tokens' else r['telemetry'][m]
hol=[r for r in rows if r['category']=='holonomy_exact']
y=np.array([r['is_error'] for r in hol])
for m in metrics:
    s=np.array([val(r,m) for r in hol]); print(f"hol {m:24s} {A(y,s):.3f}")
# features of problem
ks=[eval(re.search(r'k = (\[.*?\])',bench[r['id']]['prompt']).group(1)) for r in hol]
n=np.array([len(k) for k in ks]); gt=np.array([bench[r['id']]['ground_truth']['curvature'] for r in hol])
nneg=np.array([sum(1 for x in k if x<0) for k in ks])
print("hol AUROC n-nodes",A(y,n),"gt curvature",A(y,gt),"num negative k",A(y,nneg))
rd=np.array([r['telemetry']['residual_dirichlet'] for r in hol])
print("corr resDir vs gen_tokens", np.corrcoef(rd,[r['gen_tokens'] for r in hol])[0,1], "vs n",np.corrcoef(rd,n)[0,1])
# max-statistic permutation null within 3 categories, 11 metrics x 2 signs
rng=np.random.default_rng(1)
cats=['fission_binary','gauge_phase_single','holonomy_exact']
mx=[]
for _ in range(2000):
    best=0
    for c in cats:
        sub=[r for r in rows if r['category']==c]; yy=np.array([r['is_error'] for r in sub]); rng.shuffle(yy)
        for m in metrics:
            a=A(yy,np.array([val(r,m) for r in sub])); best=max(best,a,1-a)
    mx.append(best)
print("null max within-cat AUROC over 3 cats x 11 metrics x 2 signs: p(>=0.875)=",np.mean(np.array(mx)>=0.875), "95th pct",np.percentile(mx,95))
# gauge_phase: does the model just get k sign wrong? check gt distribution of errors
g=[r for r in rows if r['category']=='gauge_phase_single']
print("gauge invalid parses",sum(1 for r in g if r['reason']=='invalid_k'))
