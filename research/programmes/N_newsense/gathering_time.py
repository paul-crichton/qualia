"""Fresh test. Prediction, fixed before running: a coupled system starts to act as ONE when the window exceeds G = sum of 1/eigenvalue over the
non-zero Laplacian eigenvalues (the 'gathering time'). 'Acts as one' = shared movement makes up half of an average unit's movement.
In the small-noise limit this is close to an identity; the test is whether it survives non-linear pulls, random wiring and finite samples."""
import numpy as np
rng=np.random.default_rng(7); D=.005; R=400; dt=.05
def rand_net():
    n=int(rng.integers(6,31)); g=int(rng.integers(1,4)); lab=rng.integers(0,g,n); w=10**rng.uniform(-2.5,-.7)
    K=rng.exponential(1.,(n,n))*np.where(lab[:,None]==lab[None],1.,w)*3/n; K=(K+K.T)/2; np.fill_diagonal(K,0); return K,n,g
rows=[]
while len(rows)<14:
    K,n,g=rand_net(); lam=np.linalg.eigvalsh(np.diag(K.sum(1))-K)[1:]; G=(1/lam).sum()
    if G>150: continue
    th=np.zeros((R,n)); step=lambda th:(lambda s,c:th+dt*(c*(s@K)-s*(c@K))+np.sqrt(2*D*dt)*rng.normal(size=th.shape))(np.sin(th),np.cos(th))
    for _ in range(int(min(5/lam[0],150)/dt)): th=step(th)
    t0=th.copy(); T=4*G; steps=int(T/dt); every=max(steps//80,1); ts=[];r=[]
    for i in range(1,steps+1):
        th=step(th)
        if i%every==0: d=th-t0; ts.append(i*dt); r.append(d.mean(1).var()/d.var(0).mean())
    r=np.convolve(np.pad(r,2,mode="edge"),np.ones(5)/5,"valid"); hit=np.argmax(r>.5) if (r>.5).any() else -1
    rows.append((n,g,1/lam[0],G,ts[hit] if hit>=0 else np.nan))
a=np.array(rows); print("units groups | slowest link 1/l2 | predicted G | measured")
for x in rows: print("%5d %5d   | %8.1f | %8.1f | %8.1f"%x)
q=a[:,4]/a[:,3]; print("measured/predicted: median %.2f, range %.2f to %.2f;  using 1/l2 instead: median %.2f, range %.2f to %.2f"%(np.nanmedian(q),np.nanmin(q),np.nanmax(q),*(f(a[:,4]/a[:,2]) for f in (np.nanmedian,np.nanmin,np.nanmax))))
