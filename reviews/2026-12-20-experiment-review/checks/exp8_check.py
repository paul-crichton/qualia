import json, numpy as np, collections
R=[json.loads(l) for l in open('/Users/paulcrichton/Qualia/experiments/exp8_cross_domain_transfer/results/exp8_cross_domain_items.jsonl') if l.strip()]
def auroc(y, s):
    y=np.asarray(y); s=np.asarray(s); pos=s[y==1]; neg=s[y==0]
    if len(pos)==0 or len(neg)==0: return float('nan')
    return float(np.mean([(p>n)+0.5*(p==n) for p in pos for n in neg]))
by=collections.defaultdict(list)
for r in R: by[r['category']].append(r)
for c,v in by.items():
    print(c, 'n',len(v),'acc',np.mean([r['correct'] for r in v]), 'pred None', sum(r['pred'] is None for r in v))
    print('  examples', [(r['pred'], r['gt']) for r in v[:8]])
y=np.array([r['is_error'] for r in R])
cat=np.array([r['category']=='modular_logic' for r in R]).astype(float)
print('AUROC of category indicator (mod=1):', auroc(y,cat), auroc(y,-cat))
rng=np.random.default_rng(0)
for f,sgn in [('logit_lens_js',-1),('mean_neg_logprob',1),('residual_dirichlet',1)]:
    s=sgn*np.array([r['telemetry'][f] for r in R])
    bs=[]
    for _ in range(2000):
        i=rng.integers(0,len(R),len(R))
        if y[i].min()==y[i].max(): continue
        bs.append(auroc(y[i],s[i]))
    print(f, sgn, 'AUROC', round(auroc(y,s),4), '95% CI', np.round(np.percentile(bs,[2.5,97.5]),3))
    for c,v in by.items():
        yy=[r['is_error'] for r in v]; ss=[sgn*r['telemetry'][f] for r in v]
        print('   within', c, round(auroc(yy,ss),3), 'n_correct', len(yy)-sum(yy))
# length of generation proxy?
