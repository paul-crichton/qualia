import json, numpy as np, collections
R=[json.loads(l) for l in open('/Users/paulcrichton/Qualia/experiments/exp15_unified_stack/results/exp15_unified_stack_items.jsonl') if l.strip()]
print('n', len(R), 'pass1 errors', sum(r['is_error'] for r in R))
print('verbal conf values:', collections.Counter(r['verbal_conf'] for r in R))
for r in R:
    if r['is_error']:
        print(r['id'], '| p1', r['pass1_pred'], '| flag:', r['reason'], '| retry', r.get('retry_pred'), r.get('retry_correct'))
print('per-category pass1 acc:', {c: np.mean([not r['is_error'] for r in R if r['category']==c]) for c in sorted(set(r['category'] for r in R))})
# split eval-60 (first 15/cat) vs others
byc=collections.defaultdict(list)
for r in R: byc[r['category']].append(r)
first=[r for c in byc for r in byc[c][:15]]; rest=[r for c in byc for r in byc[c][15:]]
print('pass1 acc first15/cat', np.mean([not r['is_error'] for r in first]), 'rest', np.mean([not r['is_error'] for r in rest]))
y=np.array([r['is_error'] for r in R]); 
def auroc(y,s):
    pos=s[y==1]; neg=s[y==0]; return float(np.mean([(p>n)+0.5*(p==n) for p in pos for n in neg]))
rng=np.random.default_rng(0)
for f,sg in [('mean_neg_logprob',1),('logit_lens_js',-1),('residual_dirichlet',1)]:
    s=sg*np.array([r['telemetry'][f] for r in R]); bs=[]
    for _ in range(2000):
        i=rng.integers(0,len(R),len(R))
        if y[i].sum()==0: continue
        bs.append(auroc(y[i],s[i]))
    print(f, round(auroc(y,s),4), 'CI', np.round(np.percentile(bs,[2.5,97.5]),3))
cat_err=collections.Counter(r['category'] for r in R if r['is_error']); print('errors by cat', cat_err)
