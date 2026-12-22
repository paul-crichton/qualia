"""Shrink one ds005620 recording (65 channels, 5000 Hz, float32, 0.1 uV units) to 250 Hz. Usage: d1_shrink.py in.eeg out.npz names.txt"""
import sys, os, numpy as np
from scipy.signal import resample_poly
src,out,names=sys.argv[1:4]; ch=open(names,encoding="utf-8").read().split(); C=len(ch); assert C==65 and os.path.getsize(src)%(4*C)==0
x=np.fromfile(src,"<f4").reshape(-1,C); assert np.isfinite(x).all()
y=np.stack([resample_poly(x[:,i].astype(float)*.1,1,20) for i in range(C)]).astype("f4")
np.savez_compressed(out,x=y,ch=np.array(ch),fs=250.)
z=np.load(out); assert z["x"].shape==(C,-(-len(x)//20)) and np.array_equal(z["x"],y)
s=y[:62].std(1); print(os.path.basename(out),"seconds %.0f"%(y.shape[1]/250),"| channel SD uV: median %.1f, min %.1f (%s), max %.1f (%s)"%(np.median(s),s.min(),ch[s.argmin()],s.max(),ch[s.argmax()]),"| flat:",[ch[i] for i in np.where(s<.5)[0]],"| DC median %.0f uV"%np.median(np.abs(y[:62].mean(1))))
