import numpy as np, itertools, collections
PREFIX_PROBS = [0.13, 0.09, 0.12, 0.08, 0.11, 0.14, 0.14, 0.09, 0.10]
SUF=["alias_mutate_b","rebind_then_mutate_b","swap_ab_then_mutate_b","mutate_c_alias"]
class Sim:
    def __init__(s): s.env={"a":0,"b":1,"c":2}; s.heap={0:1,1:1,2:1}; s.nid=3
    def gc(s):
        live=set(s.env.values())
        for k in list(s.heap):
            if k not in live: del s.heap[k]
    def step(s,o):
        e,h=s.env,s.heap
        if o==0: e["a"],e["b"]=e["b"],e["a"]
        elif o==1: e["b"],e["c"]=e["c"],e["b"]
        elif o==2: e["b"]=e["a"]
        elif o==3: e["c"]=e["b"]
        elif o==4: h[s.nid]=1; e["b"]=s.nid; s.nid+=1
        elif o in (5,8): h[e["a"]]+=1
        elif o==6: h[e["b"]]+=1
        s.gc()
    def snap(s):
        n="abc"; return np.array([1.0 if s.env[x]==s.env[y] else 0.0 for x in n for y in n]+[(s.heap[s.env[x]]%4)/3 for x in n],dtype=np.float32)
    def label(s,name):
        e=dict(s.env); h=dict(s.heap)
        if name=="alias_mutate_b": h[e["b"]]+=1
        elif name=="rebind_then_mutate_b": h[999]=2; e["b"]=999
        elif name=="swap_ab_then_mutate_b": e["a"],e["b"]=e["b"],e["a"]; h[e["b"]]+=1
        elif name=="mutate_c_alias": h[e["c"]]+=1
        return h[e["a"]]%4
def batch(n,L,seed):
    rng=np.random.default_rng(seed); out=[]
    for i in range(n):
        ops=rng.choice(9,size=L,p=PREFIX_PROBS).tolist(); s=Sim()
        for o in ops: s.step(o)
        out.append((s.snap(), i%4, s.label(SUF[i%4])))
    return out
# closed-form reader using ONLY snapshot fields + suffix id
def rule(v,k):
    al=v[:9].reshape(3,3); la,lb,lc=[int(round(x*3)) for x in v[9:]]
    if k==0: return (la+al[0,1])%4
    if k==1: return la
    if k==2: return (lb+al[0,1])%4
    if k==3: return (la+al[0,2])%4
tr=batch(240,8,78001)
tests={N:batch(64,N,s) for N,s in [(8,78101),(64,78201),(256,78301)]}
for N,b in tests.items():
    y=np.array([t[2] for t in b]); r=np.array([rule(t[0],t[1]) for t in b])
    sw=np.array([rule(b[(i+1)%64][0],b[i][1]) for i in range(64)])
    cnt=np.bincount(y,minlength=4)
    # which suffix: direct field?
    print(f"N={N}: rule acc={np.mean(r==y):.3f} | label counts={cnt.tolist()} majority={cnt.max()/64:.3f} | perfect-reader swapped-snapshot acc={np.mean(sw==y):.4f} | answer==len(a) field: {np.mean(np.array([int(round(t[0][9]*3)) for t in b])==y):.3f}")
# learned non-LLM baseline: logistic regression on snapshot ⊗ suffix one-hot, trained on N=8 train
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
def feats(b):
    X=[]
    for v,k,_ in b:
        oh=np.eye(4)[k]; X.append(np.concatenate([np.outer(oh,np.concatenate([v,[1]])).ravel()]))
    return np.array(X)
Xtr=feats(tr); ytr=np.array([t[2] for t in tr])
for name,clf in [("LR(snapshot x suffix-onehot)",LogisticRegression(max_iter=5000,C=100)),("DecisionTree",DecisionTreeClassifier(random_state=0))]:
    clf.fit(Xtr,ytr)
    print(name, {N: round(float(np.mean(clf.predict(feats(b))==np.array([t[2] for t in b]))),4) for N,b in tests.items()})
# snapshot-only LR (replicate their 'snapshot-only')
lr=LogisticRegression(max_iter=1000).fit(np.stack([t[0] for t in tr]),ytr)
print("snapshot-only LR (theirs):",{N: round(float(np.mean(lr.predict(np.stack([t[0] for t in b]))==np.array([t[2] for t in b]))),4) for N,b in tests.items()})
