# Two senses, 24 cues each on a ring. All cues are rotated by the same angle g ("I changed"), or each by its own angle ("the world changed").
# The learner gets feedback on a few cues of sense 1 only. How much do UNTOUCHED cues correct?
import numpy as np
rng=np.random.default_rng(0); N=24; th=np.arange(N)*2*np.pi/N
wrap=lambda a:(a+np.pi)%(2*np.pi)-np.pi
def feedback(idx,shift,noise): return wrap(shift[idx]+rng.normal(0,noise,len(idx)))
cm=lambda e:np.angle(np.exp(1j*e).mean())
def learn(kind,idx,e):
    """returns the correction applied to each cue of sense 1, sense 2"""
    a=np.zeros(N); b=np.zeros(N)
    if kind=="table": a[idx]=e
    if kind.startswith("smooth"):
        w=float(kind.split()[1])*np.pi/180; K=lambda x,y:np.exp((np.cos(x[:,None]-y[None])-1)/w**2)
        a=K(th,th[idx])@np.linalg.solve(K(th[idx],th[idx])+.05*np.eye(len(idx)),e)
    if kind=="constant": a[:]=cm(e)                       # one offset for this sense, applied blindly
    if kind=="constant all": a[:]=cm(e); b[:]=cm(e)       # one offset for everything, applied blindly
    if kind=="point of view":                             # weighs "I moved" (one shared angle) against "these things moved" (separate angles)
        s=.15; g=cm(e); l1=-(wrap(e-g)**2).sum()/2/s**2-np.log(2*np.pi/s); l2=-len(e)*np.log(2*np.pi/s/np.sqrt(2*np.pi))
        p=1/(1+np.exp(np.clip(l2-l1,-50,50))); a[:]=p*g; b[:]=p*g; a[idx]=p*g+(1-p)*e
    return a,b
def score(kind,world,k=4,g=np.pi/2,noise=.15,reps=400,local=True):
    out=[]
    for _ in range(reps):
        shift=np.full(N,g) if world=="I changed" else rng.uniform(-np.pi,np.pi,N)
        if world=="one patch moved": shift=np.where(np.abs(wrap(th-th[2]))<1.1,g,0.)
        idx=np.arange(k) if local else rng.choice(N,k,replace=False)
        a,b=learn(kind,idx,feedback(idx,shift,noise)); un=np.setdiff1d(np.arange(N),idx)
        far=[i for i in un if np.min(np.abs(wrap(th[i]-th[idx])))>np.pi/2]
        near=[i for i in un if np.min(np.abs(wrap(th[i]-th[idx])))<=np.pi/4]
        out.append([np.mean(a[near])/g,np.mean(a[far])/g if far else np.nan,np.mean(b)/g,np.mean(np.abs(b))/g])
    return np.nanmean(out,0)
print("correction carried to: near cues | far cues | the OTHER sense (signed, |size|);  1 = fully")
for w in ("I changed","world changed"):
    print("---",w)
    for k in ("table","smooth 20","smooth 60","constant","constant all","point of view"): print("%-14s"%k,"%.2f %.2f %.2f %.2f"%tuple(score(k,w,local=(w=="I changed"))))
print("--- selectivity = other-sense correction when I changed minus size when the world changed")
for k in ("table","smooth 60","constant","constant all","point of view"): print("%-14s %.2f"%(k,score(k,"I changed")[2]-score(k,"world changed",local=False)[3]))
print("--- one patch moved, feedback on that patch only (looks exactly like 'I changed')"); print("point of view","%.2f %.2f %.2f %.2f"%tuple(score("point of view","one patch moved")))
print("--- number of cues needed before 'I changed' is believed"); print({k:round(score("point of view","I changed",k=k)[2],2) for k in (1,2,3,4,6)})
