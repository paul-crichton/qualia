import numpy as np, math
def auc(neg,pos):
    neg=np.asarray(neg,float);pos=np.asarray(pos,float)
    allv=np.concatenate([neg,pos]); from scipy.stats import rankdata
    r=rankdata(allv); return (r[len(neg):].sum()-len(pos)*(len(pos)+1)/2)/(len(neg)*len(pos))
def antiper(d,seed):
    th=math.pi/4;c,s=math.cos(th),math.sin(th)
    U=np.zeros((d,d))
    for k in range(d//2): U[2*k:2*k+2,2*k:2*k+2]=[[c,-s],[s,c]]
    Q,_=np.linalg.qr(np.random.default_rng(seed).standard_normal((d,d)))
    return Q@U@Q.T
d,T,inj,eps=12,16,4,0.25
rng=np.random.default_rng(4242)
Qd,_=np.linalg.qr(rng.standard_normal((d,8)))
unseen=Qd[:,2:8].T
U=antiper(d,42)
Wff=[np.linalg.qr(np.random.default_rng(4201+t).standard_normal((d,d)))[0] for t in range(T)]
Wc=0.55*antiper(d,43); bc=0.3*np.random.default_rng(4202).standard_normal(d)
def ln(x): m=x.mean(-1,keepdims=True); v=x.var(-1,keepdims=True); return (x-m)/np.sqrt(v+1e-5)
def step(arch,h,t):
    if arch=='curved': return h@U.T
    if arch=='ff': return h@Wff[t].T
    if arch=='con': return ln(h@Wc.T+bc)
def traj(arch,x0,delta=None):
    h=x0; tr=[h]
    for t in range(T):
        if t==inj and delta is not None: h=h+delta
        h=step(arch,h,t); tr.append(h)
    return np.stack(tr,1)
r=np.random.default_rng(4210)
x0=r.standard_normal((400,d)); x0/=np.linalg.norm(x0,axis=1,keepdims=True)
delta=eps*unseen[r.integers(0,6,400)]
# also "unseen" = fully random isotropic directions
delta_iso=r.standard_normal((400,d)); delta_iso=eps*delta_iso/np.linalg.norm(delta_iso,axis=1,keepdims=True)
for arch in ['curved','ff','con']:
    c=traj(arch,x0); p=traj(arch,x0,delta); pi=traj(arch,x0,delta_iso)
    # oracle one-step known-dynamics residual: max_t ||h(t+1)-f_t(h(t))||
    def orc(tr): return np.max([np.linalg.norm(tr[:,t+1]-step(arch,tr[:,t],t),axis=1) for t in range(T)],axis=0)
    out=[arch,'oracle1step AUROC=%.4f'%auc(orc(c),orc(p)),'iso=%.4f'%auc(orc(c),orc(pi))]
    if arch in('curved','ff'):
        nc=np.abs(np.linalg.norm(c[:,-1],axis=1)-1); npp=np.abs(np.linalg.norm(p[:,-1],axis=1)-1)
        out.append('final-norm |‖h_T‖-1| AUROC=%.4f'%auc(nc,npp))
    if arch=='curved':
        s=lambda tr: np.linalg.norm(tr[:,4:]+tr[:,:-4],axis=2).max(1)
        out.append('their loop score=%.4f; clean max=%.2e pert min=%.3f'%(auc(s(c),s(p)),s(c).max(),s(p).min()))
    print(*out)
# Exp 43 analytic: residual = P_mu(pert)+noise ; AUROC rises with d_meta trivially
print('Exp43 check')
dg=16; N=600; r=np.random.default_rng(1)
for dm in [2,4,8,12,16]:
    nc=r.standard_normal((N,dm))*0.015; npt=r.standard_normal((N,dm))*0.015
    pert=r.standard_normal((N,dg)); pert=eps*pert/np.linalg.norm(pert,axis=1,keepdims=True)
    ec=(nc**2).sum(1); ep=((pert[:,:dm]+npt)**2).sum(1)
    print(dm, 'AUROC=%.4f'%auc(ec,ep))
