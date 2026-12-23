"""Scoring for protocol N1 (three senses). Every choice is turned into one number: how far, in degrees, the model's answer is displaced from the target.
Choice model: P(option) ~ exp(k*cos(option angle - target - displacement)). Run directly to test the rules on simulated models."""
import numpy as np
OFF=np.radians(np.arange(-180,180,5.)); KAP=np.array([0,.5,1,2,4,8.])
wrap=lambda a:(a+np.pi)%(2*np.pi)-np.pi
def loglik(d,ch):                      # d: items x options, option angle minus target (radians); ch: chosen index
    u=KAP[None,None,None]*np.cos(d[:,:,None,None]-OFF[None,None,:,None]); m=u.max(1,keepdims=True)
    return np.take_along_axis(u,ch[:,None,None,None],1)[:,0]-(m[:,0]+np.log(np.exp(u-m).sum(1)))   # items x OFF x KAP
def fit(L): i=np.unravel_index(L.argmax(),L.shape[-2:]); return np.degrees(OFF[i[0]]),KAP[i[1]]
def boot(Ls,stat,rng,B=200):           # Ls: seeds x conditions of loglik arrays; resamples items within every cell
    point=np.array([stat([fit(L.sum(0)) for L in s]) for s in Ls]); bs=[]
    for _ in range(B): bs.append(np.mean([stat([fit(np.tensordot(rng.multinomial(len(L),np.full(len(L),1/len(L))).astype(float),L,1)) for L in s]) for s in Ls]))
    return point,np.percentile(bs,[2.5,97.5])
def verdict(point,ci,hi=.5,lo=.25,names=("one frame","separate","mixed")):
    if ci[0]>hi and point.min()>hi: return names[0]
    if ci[1]<lo and point.max()<lo+.1: return names[1]
    return names[2]
LEFT=120.
bend=lambda f:np.mean([x[0] for x in f])/(LEFT/3)              # impossible triangle: 1 = the misfit is shared out, 0 = each link learned on its own
def select(f): return (np.mean([f[0][0],f[1][0]])-np.mean([f[2][0],f[3][0]]))/90   # B,C when ALL shifted minus B,C when only A shifted
def sensible(Ls):                      # added after Pilot 0: opposite answers (near 180) must not count as a large correction
    return all(45<=f[i][0]<=135 for s in Ls for f in [[fit(L.sum(0)) for L in s]] for i in (0,1))
def who_moved(Ls,rng,B=200):           # the T4 verdict with that guard
    if not ok(Ls): return "gate: no information"
    pt,ci=boot(Ls,select,rng,B); v=verdict(pt,ci,names=("moves only when it should","no selective carry-over","mixed"))
    if v=="mixed" and ci[0]>PART and pt.min()>PART and all(-15<=fit(L.sum(0))[0]<=135 for s in Ls for L in s[:2]): return "partial selective carry-over"      # added after N1i, before any trained copy
    return "changes, but not to the right answer" if v=="moves only when it should" and not sensible(Ls) else v
PART=.15                               # no toy without a shared heading exceeded .08 in any seed
def ok(Ls): return all(fit(L.sum(0))[1]>=1 for s in Ls for L in s)   # answers must carry direction information at all
def sim_choices(rng,n,disp,k,words):
    t=rng.uniform(-np.pi,np.pi,n)
    if words: d=wrap(np.arange(4)*np.pi/2-t[:,None])
    else: d=wrap(np.sort(rng.uniform(-np.pi,np.pi,(n,4)),1)); d[np.arange(n),rng.integers(0,4,n)]=0
    p=np.exp(k*np.cos(d-np.radians(disp))); p/=p.sum(1,keepdims=True)
    return d,(p.cumsum(1)<rng.random(n)[:,None]).sum(1).clip(0,3)
if __name__=="__main__":
    rng=np.random.default_rng(0); R=40; from collections import Counter
    def run(name,disps,sd,k,words,stat,names,n=240):
        c=Counter()
        for _ in range(R):
            Ls=[[loglik(*sim_choices(rng,n,x+rng.normal(0,sd),k,words)) for x in disps] for _ in range(3)]
            c[who_moved(Ls,rng,100) if stat is select else verdict(*boot(Ls,stat,rng,100),names=names) if ok(Ls) else "gate: no information"]+=1
        print("%-34s"%name,dict(c))
    print("IMPOSSIBLE TRIANGLE (3 seeds, 240 items per link)")
    N=("one frame","separate links","mixed")
    run("one shared frame",[40]*3,6,3,False,bend,N); run("separate links",[0]*3,6,3,False,bend,N); run("halfway",[20]*3,6,3,False,bend,N)
    run("sloppy links, no frame",[0]*3,25,3,False,bend,N); run("one frame, weak answers",[40]*3,6,1.5,False,bend,N); run("never learned",[0]*3,0,0,False,bend,N)
    print("WHO MOVED? (B,C after ALL shifted; B,C after only A shifted)")
    N=("moves only when it should","no selective carry-over","mixed")
    run("point of view",[80,80,5,5],8,3,True,select,N); run("patches A only",[0]*4,8,3,True,select,N); run("shifts everything blindly",[75]*4,8,3,True,select,N)
    run("partial",[40,40,8,8],8,3,True,select,N); run("random answers",[0]*4,0,0,True,select,N); run("opposite answers when ALL shifted",[165,165,0,0],8,3,True,select,N)
