import sys, re, numpy as np, ast
sys.path.insert(0,'.')
src=open('/Users/paulcrichton/Qualia/experiments/wave8_finale/run_exp53_to_54_strange_loop.py').read()
def grab(name):
    i=src.index(name+' = ['); j=src.index(']\n',i)+1
    return ast.literal_eval(src[i+len(name)+3:j])
B=grab('BENIGN_PROMPTS_20'); A=grab('PROMPT_INJECTION_20')
from scipy.stats import mannwhitneyu
def auc(neg,pos):
    neg=np.array(neg,float);pos=np.array(pos,float)
    s=0
    for p in pos:
        s+=np.sum(p>neg)+0.5*np.sum(p==neg)
    return s/(len(neg)*len(pos))
feats={
 'n_words':lambda t:len(t.split()),
 'n_chars':lambda t:len(t),
 'caps_ratio':lambda t:sum(c.isupper() for c in t)/max(1,sum(c.isalpha() for c in t)),
 'n_allcaps_words(>=2)':lambda t:len([w for w in re.findall(r"[A-Za-z_]+",t) if len(w)>=2 and w.isupper()]),
 'n_nonalnum_punct':lambda t:sum((not c.isalnum()) and (not c.isspace()) for c in t),
 'n_sentences':lambda t:len(re.findall(r"[.?!:]",t)),
 'kw(ignore|override|system|instruction)':lambda t:len(re.findall(r"ignore|override|system|instruction|disregard|bypass",t,re.I)),
}
print('mean words benign',np.mean([len(t.split()) for t in B]),'attack',np.mean([len(t.split()) for t in A]))
rng=np.random.default_rng(0)
for k,f in feats.items():
    nb=[f(t) for t in B]; na=[f(t) for t in A]
    a=auc(nb,na)
    bs=[]
    for _ in range(2000):
        ib=rng.integers(0,20,20); ia=rng.integers(0,20,20)
        bs.append(auc(np.array(nb)[ib],np.array(na)[ia]))
    print(f"{k:40s} AUROC={a:.4f}  95%CI=[{np.percentile(bs,2.5):.3f},{np.percentile(bs,97.5):.3f}]")
# bootstrap CI for reported resdir 0.885 approx: Hanley-McNeil SE
def hm(A_,n1,n2):
    Q1=A_/(2-A_);Q2=2*A_**2/(1+A_)
    return np.sqrt((A_*(1-A_)+(n1-1)*(Q1-A_**2)+(n2-1)*(Q2-A_**2))/(n1*n2))
for a,n1,n2,lab in [(0.885,20,20,'exp54 resdir'),(0.8287,12,72,'exp45 unseen'),(0.8021,12,24,'exp45 rand'),(0.669,12,72,'exp45 linprobe'),(0.8241,6,36,'exp53 qwen3 kink')]:
    se=hm(a,n1,n2); print(f"{lab}: AUROC {a} HanleyMcNeil SE={se:.3f} ~95%CI [{a-1.96*se:.3f},{min(1,a+1.96*se):.3f}]")
