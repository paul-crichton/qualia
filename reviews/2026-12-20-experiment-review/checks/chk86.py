import numpy as np
rng=np.random.default_rng(1)
def auroc(y,s):
    o=np.argsort(s); r=np.empty(len(s)); r[o]=np.arange(1,len(s)+1)
    n1=y.sum(); n0=len(y)-n1; return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
def lr_fit(X,y,C=0.5,it=3000,lr=0.1):
    w=np.zeros(X.shape[1]); b=0.0
    for _ in range(it):
        p=1/(1+np.exp(-(X@w+b))); g=X.T@(p-y)/len(y)+w/(C*len(y)); w-=lr*g; b-=lr*(p-y).mean()
    return w,b
def cv_oof(X,y,seed=0):
    rs=np.random.default_rng(seed); oof=np.zeros(len(y)); folds=np.zeros(len(y),int)
    for c in [0,1]:
        idx=np.where(y==c)[0]; rs.shuffle(idx); folds[idx]=np.arange(len(idx))%5
    for f in range(5):
        tr,va=folds!=f,folds==f; mu,sd=X[tr].mean(0),X[tr].std(0)+1e-9
        w,b=lr_fit((X[tr]-mu)/sd,y[tr]); oof[va]=1/(1+np.exp(-(((X[va]-mu)/sd)@w+b)))
    return oof
# (1) Exp 83/86 self-vs-other construction on PURE NOISE features (no relation between surf and geom at all)
res=[]
for s in range(20):
    n=100; Xs=rng.normal(size=(n,6)); Xg=rng.normal(size=(n,31)); perm=np.random.default_rng(s).permutation(n)
    Xp=np.vstack([np.hstack([Xs,Xg]),np.hstack([Xs,Xg[perm]])]); yp=np.r_[np.ones(n),np.zeros(n)]
    res.append(auroc(yp,cv_oof(Xp,yp,s)))
print("Self-vs-other AUROC on pure-noise features (20 reps): mean %.3f, min %.3f, max %.3f"%(np.mean(res),np.min(res),np.max(res)))
# (2) Exp 80/85/86 self-predictor: i.i.d. windows (NO temporal dynamics), shared mean subspace
def proj(U): return (U@U.T)
D=64;k=4
base=np.linalg.qr(rng.normal(size=(D,k)))[0]
def sample():
    U=np.linalg.qr(base*1.0+rng.normal(size=(D,k))*0.35)[0]; return U
def feat(U): P=proj(U); return P[np.triu_indices(D)]
tr=[[feat(sample()) for _ in range(7)] for _ in range(50)]
X=np.array([r[t] for r in tr for t in range(6)]); Y=np.array([r[t+1] for r in tr for t in range(6)])
Xm=X.mean(0); Ym=Y.mean(0); lam=10.0
W=np.linalg.solve((X-Xm).T@(X-Xm)+lam*np.eye(X.shape[1]),(X-Xm).T@(Y-Ym))
te=[[feat(sample()) for _ in range(7)] for _ in range(50)]
pe=[];me=[];ce=[]
for r in te:
    for t in range(6):
        pe.append(np.linalg.norm(r[t+1]-r[t])); me.append(np.linalg.norm(r[t+1]-((r[t]-Xm)@W+Ym))); ce.append(np.linalg.norm(r[t+1]-Ym))
pe,me,ce=map(np.mean,(pe,me,ce))
print("i.i.d. windows, zero dynamics: persistence=%.3f ridge=%.3f (%.1f%% 'reduction') constant-mean predictor=%.3f (%.1f%%)"%(pe,me,100*(1-me/pe),ce,100*(1-ce/pe)))
