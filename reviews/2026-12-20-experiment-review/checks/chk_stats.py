import numpy as np, math
from scipy.stats import hypergeom, binomtest, mannwhitneyu, rankdata
# Exp 96: 60 items, base acc .6167 -> 23 errors; budget 15
E=round(60*(1-0.6167)); print("Exp96 errors",E, "expected random catch",15*E/60)
for k in (8,9,10): print(f"  P(random catches >= {k}) = {hypergeom.sf(k-1,60,E,15):.3f}")
# Exp 99/101 binomial n=32
for k in (17,18,20): print(f"n=32 k={k} acc={k/32:.3f} two-sided binom p={binomtest(k,32,0.5).pvalue:.3f}")
# AUROC 0.836 with 16/16: U = auc*256
for auc in (0.6133,0.6484,0.7539,0.8086,0.8359):
    U=auc*256
    # normal approx for MWU p (one-sided null auc=.5)
    mu=128; sd=math.sqrt(16*16*33/12); z=(U-mu)/sd
    from scipy.stats import norm
    print(f"  AUROC {auc}: z={z:.2f} two-sided p~{2*norm.sf(abs(z)):.4f}")
# Note: n=32 trials are 16 twin pairs on 4 passages x 4 concepts: effective n smaller.
# Exp 95: null distribution of max(auc,1-auc) for 24 vs 24
rng=np.random.default_rng(0); vals=[]
for _ in range(20000):
    x=rng.standard_normal(48); r=rankdata(x); U=r[:24].sum()-24*25/2; a=U/576; vals.append(max(a,1-a))
vals=np.array(vals); print(f"Exp95 null max(auc,1-auc): mean={vals.mean():.3f} 95th pct={np.percentile(vals,95):.3f}")
# Byzantine agent gauge check: agent k reports a consistently wrong frame on all its edges -> holonomy zero
def rand_so3(rng):
    A=rng.standard_normal((3,3)); Q,R=np.linalg.qr(A); Q=Q@np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q)<0: Q[:,0]*=-1
    return Q
g=[rand_so3(rng) for _ in range(10)]; g_fake=list(g); g_fake[0]=rand_so3(rng)
U=lambda u,v: g_fake[v]@g_fake[u].T
H=U(2,0)@U(1,2)@U(0,1); print("Exp89 consistent-liar agent holonomy 3-tr(H) =",3-np.trace(H))
# Exp 101: random isotropic unit vector energy in a fixed 64-d subspace of d dims
for d in (3584,1536):
    print(f"Exp101 isotropic random vector: expected energy fraction in 64-d subspace of R^{d} = {64/d:.4f}")
# Exp 103 binomial: raw branch_b 0/16 vs sheaf 16/16 - trivially significant; note template identical
