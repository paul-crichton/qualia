"""Pilot measure for 'gathering time' in EEG. Run directly to test it on simulated signals with a known answer.
Steps: (1) subtract each electrode's 4 nearest neighbours: removes the reference electrode and most skull blur;
(2) band-pass, take the phase, unwrap; (3) S(tau) = variance of the average channel's phase change over tau / average variance of a channel's change.
S=1: all move as one. S near 1/channels: independent. G = first tau where S > 0.5. Control: slide each channel in time, which keeps its own
rhythm and slowing exactly and destroys only the coupling."""
import numpy as np, re
from scipy.signal import butter, sosfiltfilt, hilbert, resample_poly
RING={"Fp":18,"AF":36,"F":54,"FT":72,"FC":72,"T":90,"C":90,"TP":108,"CP":108,"P":126,"PO":144,"O":162,"I":162}
MID={"Fp":72,"AF":54,"F":36,"FT":18,"FC":18,"T":0,"C":0,"TP":-18,"CP":-18,"P":-36,"PO":-54,"O":-72,"I":-90}
def pos(name):
    p,c=re.match(r"([A-Za-z]+?)(z|\d+)$",name).groups(); m=np.radians(MID[p]); mid=np.array([0,np.sin(m),np.cos(m)])
    if c=="z": return mid
    k=int(c); side=-1 if k%2 else 1; f=((k+1)//2)/4; a=np.radians(RING[p]); r=np.array([side*np.sin(a)*np.sin(np.radians(72)),np.cos(a)*np.sin(np.radians(72)),np.cos(np.radians(72))])
    if p in("Fp","O","I") : return r/np.linalg.norm(r) if p!="I" else mid
    w=np.arccos(np.clip(mid@r,-1,1)); return (np.sin((1-f)*w)*mid+np.sin(f*w)*r)/np.sin(w)
def local(x,P,k=4):
    d=np.linalg.norm(P[:,None]-P[None],axis=-1); nn=np.argsort(d,1)[:,1:k+1]; return x-x[nn].mean(1)
def phase(x,fs,lo,hi): return np.unwrap(np.angle(hilbert(sosfiltfilt(butter(3,[lo,hi],"band",fs=fs,output="sos"),x,axis=1),axis=1)),axis=1)
def S(ph,fs,taus):
    out=[]
    for t in taus:
        k=max(int(round(t*fs)),1); d=ph[:,k:]-ph[:,:-k]; out.append(d.mean(0).var()/d.var(1).mean())
    return np.array(out)
def slide(ph,rng):
    n=ph.shape[1]; out=[]          # slide the phase INCREMENTS so that wrapping round adds no jump
    for r in np.diff(ph,axis=1): out.append(np.cumsum(np.roll(r,rng.integers(n//10,n-n//10))))
    return np.array(out)
def G(taus,s): i=np.where(s>.5)[0]; return taus[i[0]] if len(i) else np.inf
TAUS=np.array([.05,.1,.2,.5,1,2,5,10,20.])
if __name__=="__main__":
    rng=np.random.default_rng(0); names=open("research/runs/D1_gathering/names.txt").read().split()[:62]; P=np.array([pos(c) for c in names]); d=np.linalg.norm(P[:,None]-P[None],axis=-1)
    print("electrodes",len(P),"| nearest-neighbour distance %.2f to %.2f"%(np.sort(d,1)[:,1].min(),np.sort(d,1)[:,1].max())); near=lambda c:[names[i] for i in np.argsort(d[names.index(c)])[1:5]]; print("neighbours of Cz",near("Cz"),"O1",near("O1"))
    fs=125; n=int(300*fs); N=62; dt=1/fs; D=2.
    def sim(k,blur=.35,ref=1.):
        th=np.zeros(N); z=np.zeros((N,n)); nz=np.sqrt(2*D*dt)*rng.normal(size=(n,N)); w=2*np.pi*10
        for t in range(n): s,c=np.sin(th),np.cos(th); th=th+dt*(w+k/N*(c*s.sum()-s*c.sum()))+nz[t]; z[:,t]=th
        src=np.cos(z); M=np.exp(-(d/blur)**2); M/=M.sum(1,keepdims=True); f=np.fft.rfftfreq(n); pink=np.fft.irfft(np.fft.rfft(rng.normal(size=n))/np.maximum(f,1/n)**.5); pink/=pink.std()
        return z,M@src+ref*pink+.1*rng.normal(size=(N,n))
    print("\nS at tau =",*["%5g"%t for t in TAUS])
    for k in (0,3,8,20):
        z,x=sim(k); show=lambda l,v:print("%-34s"%l,*["%5.2f"%a for a in v],"  G =",G(TAUS,v))
        print("coupling",k); show("  truth (hidden sources)",S(z,fs,TAUS)); show("  raw electrodes",S(phase(x,fs,8,12),fs,TAUS)); p=phase(local(x,P),fs,8,12); show("  after local subtraction",S(p,fs,TAUS)); show("  ... slid in time (control)",S(slide(p,rng),fs,TAUS))
