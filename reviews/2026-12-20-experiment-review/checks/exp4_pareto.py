import json, sys, numpy as np
sys.path.insert(0,'/Users/paulcrichton/Qualia/experiments/exp1_tension_probe')
from analyze_exp1 import cv_auroc
rows=[json.loads(l) for l in open('/Users/paulcrichton/Qualia/experiments/exp1_tension_probe/results/exp1_qwen25_7b_items.jsonl')]
g=json.load(open('/Users/paulcrichton/Qualia/experiments/exp4_epistemic_graph/results/epistemic_belief_graph.json'))
rec={n['id'][4:-6] for n in g['nodes'] if n['type']=='VerifiedTheorem' and n.get('pass')==2}
y=np.array([r['is_error'] for r in rows],float); n=120; base=int((y==0).sum())
cats=sorted(set(r['category'] for r in rows))
C=np.array([[1.0 if r['category']==c else 0 for c in cats] for r in rows])
T=lambda f: np.array([[r['telemetry'][x] for x in f] for r in rows])
surf=["mean_neg_logprob","max_neg_logprob","mean_surface_entropy","ans_neg_logprob"]
intf=["residual_dirichlet","logit_lens_js","layer_flip_rate","ans_residual_dirichlet","ans_logit_lens_js","ans_layer_flip_rate"]
scores={"surface(CV)":cv_auroc(T(surf),y)[1],"internal(CV)":cv_auroc(T(intf),y)[1],"category one-hot(CV)":cv_auroc(C,y)[1],
        "gen_tokens(CV)":cv_auroc(np.array([[r['gen_tokens']] for r in rows],float),y)[1]}
recv=np.array([r['id'] in rec for r in rows])
for name,s in scores.items():
    accs=[]
    for b in [0.15,0.3,0.5]:
        k=int(round(b*n)); gated=np.argsort(-s)[:k]; accs.append(round((base+recv[gated].sum())/n,4))
    print(f"{name:22s} acc@15/30/50% = {accs}")
