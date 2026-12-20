import numpy as np
rng=np.random.default_rng(0)
def softmax_lr(X,y,K,C=1.0,steps=3000,lr=0.05):
    n,d=X.shape; W=np.zeros((d,K)); b=np.zeros(K); Y=np.eye(K)[y]
    for _ in range(steps):
        Z=X@W+b; Z-=Z.max(1,keepdims=True); P=np.exp(Z); P/=P.sum(1,keepdims=True)
        G=X.T@(P-Y)+W/C; W-=lr*G/n; b-=lr*(P-Y).sum(0)/n
    return W,b
def strat_folds(y,k,seed):
    r=np.random.default_rng(seed); folds=[[] for _ in range(k)]
    for c in np.unique(y):
        idx=np.where(y==c)[0]; r.shuffle(idx)
        for i,j in enumerate(idx): folds[i%k].append(j)
    return [np.array(f) for f in folds]
def auroc(y,s):
    p=s[y==1];n=s[y==0];d=p[:,None]-n[None,:];return (np.sum(d>0)+.5*np.sum(d==0))/(len(p)*len(n))
def sim(concept_specific, shared, D=400, prompt_scale=8.0, noise=0.3, ks=(4,16,64), reps=10):
    out={k:[] for k in ks}; outany={k:[] for k in ks}; outcvr={k:[] for k in ks}
    for rep in range(reps):
        P=rng.normal(size=(12,D))*prompt_scale/np.sqrt(D)*np.sqrt(D)  # prompt identity effects
        common=rng.normal(size=D); common/=np.linalg.norm(common)
        spec=[rng.normal(size=D) for _ in range(4)]; spec=[s/np.linalg.norm(s) for s in spec]
        rnd=[rng.normal(size=D) for _ in range(4)]; rnd=[s/np.linalg.norm(s) for s in rnd]
        X=[];ty=[];yc=[]
        for p in range(12):
            base=P[p]
            X.append(base+noise*rng.normal(size=D)); ty.append(0); yc.append(-1)
            for c in range(4):
                X.append(base+shared*common+concept_specific*spec[c]+noise*rng.normal(size=D)); ty.append(1); yc.append(c)
            for c in range(4):
                X.append(base+shared*rnd[c]+noise*rng.normal(size=D)); ty.append(2); yc.append(-1)
        X=np.array(X);ty=np.array(ty);yc=np.array(yc)
        Xc=X-X.mean(0); _,_,Vt=np.linalg.svd(Xc,full_matrices=False)
        for k in ks:
            Xk=Xc@Vt[:k].T
            m=ty==1; Xm=Xk[m]; ym=yc[m]; pred=np.zeros(len(ym),int)
            for f in strat_folds(ym,4,42):
                tr=np.setdiff1d(np.arange(len(ym)),f); W,b=softmax_lr(Xm[tr],ym[tr],4); pred[f]=np.argmax(Xm[f]@W+b,1)
            out[k].append(np.mean(pred==ym))
            ya=(ty!=0).astype(int); oof=np.zeros(len(ya))
            for f in strat_folds(ya,4,42):
                tr=np.setdiff1d(np.arange(len(ya)),f); W,b=softmax_lr(Xk[tr],ya[tr],2); z=Xk[f]@W+b; oof[f]=z[:,1]-z[:,0]
            outany[k].append(auroc(ya,oof))
    return {k:(round(np.mean(out[k]),3),round(np.mean(outany[k]),3)) for k in ks}
print("zero concept-specific signal, zero shared:      (4-way acc, detect-any AUROC)", sim(0.0,0.0))
print("zero concept-specific signal, shared=1.0:      ", sim(0.0,1.0))
print("concept-specific signal 1.0 (same as noise*3): ", sim(1.0,1.0))
