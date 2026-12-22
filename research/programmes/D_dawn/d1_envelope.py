"""Second measure: shared rise and fall of rhythm STRENGTH (log power), after local subtraction. Run directly to test it with known answers."""
import numpy as np, sys
sys.path.insert(0,"research/programmes/D_dawn")
from d1_measure import pos,local,S,G
from scipy.signal import butter,sosfiltfilt,hilbert
TAUS=np.array([.25,.5,1,2,5,10,20,40.]); FS=10
def logpow(x,fs,lo,hi,smooth=.5):                      # log power, smoothed over `smooth` s, sampled at 10 Hz
    p=np.abs(hilbert(sosfiltfilt(butter(3,[lo,hi],"band",fs=fs,output="sos"),x,axis=1),axis=1))**2
    k=int(smooth*fs); c=np.cumsum(np.pad(p,((0,0),(k,0))),1); return np.log((c[:,k:]-c[:,:-k])/k+1e-12)[:,::int(fs/FS)]
def slide(a,rng): n=a.shape[1]; return np.array([np.roll(r,rng.integers(n//10,n-n//10)) for r in a])
if __name__=="__main__":
    rng=np.random.default_rng(1); names=open("research/runs/D1_gathering/names.txt").read().split()[:62]; P=np.array([pos(c) for c in names]); d=np.linalg.norm(P[:,None]-P[None],axis=-1)
    fs=125; n=300*fs; N=62; dt=1/fs; M=np.exp(-(d/.35)**2); M/=M.sum(1,keepdims=True)
    def sim(k,leak=.1,D=.15,share_ref=True):
        a=np.zeros(N); A=np.zeros((N,n)); z=np.sqrt(2*D*dt)*rng.normal(size=(n,N))
        for t in range(n): a=a+dt*(k*(a.mean()-a)-leak*a)+z[t]; A[:,t]=a
        ph=np.cumsum(2*np.pi*10*dt+np.sqrt(2*3*dt)*rng.normal(size=(N,n)),1); f=np.fft.rfftfreq(n); pink=np.fft.irfft(np.fft.rfft(rng.normal(size=n))/np.maximum(f,1/n)**.5); pink/=pink.std()
        return A,M@(np.exp(A)*np.cos(ph))+pink+.05*rng.normal(size=(N,n))
    print("S at tau =",*["%5g"%t for t in TAUS])
    show=lambda l,v:print("%-30s"%l,*["%5.2f"%a for a in v],"  G =",G(TAUS,v))
    for k in (0,2,8,30):
        A,x=sim(k); print("coupling",k); show("  truth",S(A[:,::fs//FS],FS,TAUS)); e=logpow(local(x,P),fs,8,12); show("  recovered",S(e,FS,TAUS)); show("  ... slid (control)",S(slide(e,rng),FS,TAUS)); show("  raw electrodes, no subtraction",S(logpow(x,fs,8,12),FS,TAUS))
