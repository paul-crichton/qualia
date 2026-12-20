import itertools, numpy as np, collections
S4_PERMS = list(itertools.permutations(range(4))); S4_TO_IDX={p:i for i,p in enumerate(S4_PERMS)}
CODE_OPS=[(1,0,2,3),(0,2,1,3),(0,1,3,2),(2,1,0,3),(0,3,2,1),(3,1,2,0),(0,1,2,3)]
LINES=["a, b = b, a","b, c = c, b","c, d = d, c","a, c = c, a","b, d = d, b","a, d = d, a","pass"]
T=np.zeros((7,24),dtype=np.int64)
for gi,perm in enumerate(CODE_OPS):
    for si,st in enumerate(S4_PERMS):
        T[gi,si]=S4_TO_IDX[tuple(st[perm[k]] for k in range(4))]
def batch(n,L,seed):
    rng=np.random.default_rng(seed); is_noop=rng.random((n,L))<0.25; sw=rng.integers(0,6,size=(n,L)); toks=np.where(is_noop,6,sw)
    s=np.zeros(n,dtype=np.int64)
    for t in range(L): s=T[toks[:,t],s]
    return toks,s
def fix(st):
    p=st.index(0); return "NONE" if p==0 else "abcd"[p]
for L in [16,64]:
    toks,s=batch(24,L,72800+L)
    # verify by exec
    ok=0
    for b in range(24):
        env={}; exec("a, b, c, d = 0, 1, 2, 3\n"+"\n".join(LINES[t] for t in toks[b]),env)
        ok+= (env['a'],env['b'],env['c'],env['d'])==S4_PERMS[s[b]]
    c=collections.Counter(fix(S4_PERMS[x]) for x in s)
    cw=collections.Counter(fix(tuple((v+1)%4 for v in S4_PERMS[x])) for x in s)
    agree=sum(fix(S4_PERMS[x])==fix(tuple((v+1)%4 for v in S4_PERMS[x])) for x in s)
    print(L,"exec-match",ok,"/24 gt dist",dict(c),"wrong-state dist",dict(cw),"wrong==gt",agree)
print("--- Exp73/76B swapped-control expectation for a pure memory reader (np.roll by 1) ---")
for name,n,L,seed in [("73 N=64",80,64,73200),("73 N=256",64,256,73300),("76B N=64",80,64,76200),("76B N=256",64,256,76300)]:
    toks,s=batch(n,L,seed); y=np.array([S4_PERMS[x].index(0) for x in s])
    print(name,"pure-memory-reader swapped acc =",round(float(np.mean(np.roll(y,1)==y)),4),"label counts",np.bincount(y,minlength=4).tolist())
