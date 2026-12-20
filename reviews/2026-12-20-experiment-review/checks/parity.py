import itertools, numpy as np
S5_PERMS=list(itertools.permutations(range(5))); IDX={p:i for i,p in enumerate(S5_PERMS)}
comp=lambda p,q: tuple(p[q[i]] for i in range(len(p)))
S5_GENS=[(0,1,2,3,4),(1,0,2,3,4),(0,2,1,3,4),(0,1,3,2,4),(0,1,2,4,3),(1,2,3,4,0),(1,2,0,3,4),(0,2,3,4,1)]
T=np.array([[IDX[comp(g,s)] for s in S5_PERMS] for g in S5_GENS])
def bfs(table):
    n_g,n_s=table.shape; w=[None]*n_s; w[0]=[]; q=[0]
    while q:
        s=q.pop(0)
        for g in range(n_g):
            nx=int(table[g,s])
            if w[nx] is None: w[nx]=w[s]+[g]; q.append(nx)
    return w
w=bfs(T)
mis=[(len(w[s])+1-len(w[int(T[g,s])]))%2 for s in range(120) for g in range(8)]
f=np.mean(mis); print('fraction parity-mismatched transitions',f,'-> predicted mean err under sign-twist M_k=-rho(g_k):',2*f)
# Also simulate: exact rep rho (permutation matrices) with sign twist, check acc on even vs odd lengths with cosine-prototype readout
P=lambda p: np.eye(5)[list(p)].T  # P e_i = e_{p[i]}
R=[-P(g) for g in S5_GENS]  # twisted
h0=np.array([1,2,3,4,5.0]); h0/=np.linalg.norm(h0)
protos=np.array([P(p)@h0 for p in S5_PERMS])
rng=np.random.default_rng(0)
for L in [8,9,64,65,8192,8193]:
    ok=0
    for _ in range(100):
        toks=rng.integers(0,8,L); st=0; h=h0.copy()
        for t in toks: st=T[t,st]; h=R[t]@h
        ok+= int(np.argmax(protos@h)==st)
    print('twisted exact rep, L=',L,'acc',ok/100)
