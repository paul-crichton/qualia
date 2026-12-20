import numpy as np, math
from scipy.linalg import block_diag
def stats(arr):
    c=arr-arr.mean(0); sv=np.linalg.svd(c,compute_uv=False); ev=sv**2; s=ev.sum()
    pr=s**2/(ev**2).sum(); p=ev/s; se=-(p*np.log(p+1e-12)).sum()
    vel=np.linalg.norm(arr[101:]-arr[100:-1],axis=1).mean()
    return 'PR=%.2f specent=%.3f vel=%.4f normdrift=%.2e'%(pr,se,vel,abs(np.linalg.norm(arr[-1])-np.linalg.norm(arr[0])))
d=16;T=200; rng=np.random.default_rng(46)
freqs=[math.sqrt(2)*0.23,math.sqrt(3)*0.19,math.sqrt(5)*0.17,math.sqrt(7)*0.13,math.sqrt(11)*0.11,math.sqrt(13)*0.09,math.sqrt(17)*0.07,math.sqrt(19)*0.05]
Ut=block_diag(*[np.array([[math.cos(w),-math.sin(w)],[math.sin(w),math.cos(w)]]) for w in freqs])
Q,_=np.linalg.qr(rng.standard_normal((d,d))); Uf=Q@Ut@Q.T
A=rng.standard_normal((d,d))*0.08; As=0.5*(A-A.T)
x0=rng.standard_normal(d); x0/=np.linalg.norm(x0)
def run(f):
    h=x0.copy(); tr=[h]
    for t in range(T): h=f(h); tr.append(h)
    return np.stack(tr)
I=np.eye(d)
def frus(h):
    s=math.sin(h[0]*3); Ud=np.linalg.solve(I-0.5*s*As,I+0.5*s*As); return (Ud@Uf)@h
print('frustrated_nonabelian (repro):',stats(run(frus)))
print('ABELIAN torus only (no nonabelian twist):',stats(run(lambda h: Uf@h)))
Rk=np.linalg.qr(rng.standard_normal((d,d)))[0]
if np.linalg.det(Rk)<0: Rk[:,0]*=-1
print('generic random SO(16) rotation:',stats(run(lambda h: Rk@h)))
print('identity (their flat_unitary):',stats(run(lambda h: h)))
W=0.7*rng.standard_normal((d,d))/4; b=0.1*rng.standard_normal(d)
ln=lambda x:(x-x.mean())/np.sqrt(x.var()+1e-5)
ct=run(lambda h: ln(np.tanh(W@h+b)))
print('contractive tanh+LN:',stats(ct),' |h_T|=%.3f (LN forces sqrt(16)=4)'%np.linalg.norm(ct[-1]))
print('  contractive sign pattern last 6 steps, h[0]:',np.round(ct[-6:,0],3))
# Exp 47 exact repro
print('\nExp47')
for label,cp in [('flat',0.0),('frustrated',math.pi),('flat_NO_adaptation',0.0),('frustrated_NO_adaptation',math.pi)]:
    ephi=[0,0,0,cp]; th=np.array([0.15,0.10,0.05,0.0]); ad=np.zeros(4); P=[];E=[]
    noad=('NO_adaptation' in label)
    for t in range(600):
        e=0;g=np.zeros(4)
        for k in range(4):
            u,v=k,(k+1)%4; df=th[v]-th[u]-ephi[k]; e+=1-math.cos(df); s=math.sin(df); g[u]+=s; g[v]-=s
        drive=-0.35*np.sin(2*th)-(0 if noad else 0.45)*ad
        th=th+0.08*(0.9*g+drive); ad=ad+0.08*(0.25*np.cos(th)-0.12*ad)
        P.append(1 if np.mean(np.cos(th))>=0 else -1); E.append(e)
    fl=[t for t in range(1,600) if P[t]!=P[t-1]]
    print(label,'flips',len(fl),'at',fl,'meanE=%.4f'%np.mean(E),'E_at_flips=%.4f'%(np.mean([E[t] for t in fl]) if fl else float('nan')))
print('frustrated 4-cycle ground energy 4(1-cos(pi/4))=%.4f'%(4*(1-math.cos(math.pi/4))))
# Exp 49
print('\nExp49')
r=np.random.default_rng(4949); dd=32
Ec=np.linalg.qr(r.standard_normal((dd,8)))[0].T; Es=np.linalg.qr(r.standard_normal((dd,8)))[0].T
for M in [2,4,6,8]:
    N=1000
    cs=np.array([r.choice(8,M,replace=False) for _ in range(N)]); ss=np.array([r.choice(8,M,replace=False) for _ in range(N)])
    q=r.integers(0,M,N); qs=ss[np.arange(N),q]; gt=cs[np.arange(N),q]
    # tensor-product binding (Smolensky): T = sum_m Ec[c]⊗Es[s]; query: T @ Es[q]
    Tb=np.einsum('nmi,nmj->nij',Ec[cs],Es[ss]); ch=np.einsum('nij,nj->ni',Tb,Es[qs]); acc_tp=np.mean((ch@Ec.T).argmax(1)==gt)
    # additive bag WITH concatenated role slots (no binding info lost): per-slot vectors
    print(M,'tensor-product binding acc=%.3f'%acc_tp)
# gauge with M>K_harm: show phases collide when M>8 using 16 colors/shapes
print('gauge-phase with K_harm=8 and M=9..12 (16 colors/shapes):')
r=np.random.default_rng(1); dd=32
Ec=np.linalg.qr(r.standard_normal((dd,16)))[0].T; Es=np.linalg.qr(r.standard_normal((dd,16)))[0].T
for M in [8,9,10,12]:
    N=1000; K=8
    cs=np.array([r.choice(16,M,replace=False) for _ in range(N)]); ss=np.array([r.choice(16,M,replace=False) for _ in range(N)])
    q=r.integers(0,M,N); qs=ss[np.arange(N),q]; gt=cs[np.arange(N),q]
    ph=2*np.pi*np.arange(M)/K; ex=np.exp(1j*np.arange(K)[:,None]*ph[None,:])
    Zc=np.einsum('km,nmd->nkd',ex,Ec[cs]); Zs=np.einsum('km,nmd->nkd',ex,Es[ss])
    sig=np.einsum('nkd,nd->nk',Zs,Es[qs]); chat=np.einsum('nk,nkd->nd',sig.conj(),Zc).real
    print(' M=%d gauge acc=%.3f'%(M,np.mean((chat@Ec.T).argmax(1)==gt)))
