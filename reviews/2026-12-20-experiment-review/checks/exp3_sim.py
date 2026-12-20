import numpy as np, math
from typing import Any, Dict, List, Tuple
src=open('/Users/paulcrichton/Qualia/experiments/exp3_huginn_holonomy/run_exp3.py').read().splitlines()
exec("\n".join(src[56:212]))  # lines 57-212: polar, fit, invariants, analyze_trajectory_holonomy
buggy_fit=fit_complex_transport
def fixed_fit(xu,xv,ridge=1e-5):
    G = xu.T @ xu.conj() + ridge*np.eye(2); C = xv.T @ xu.conj()
    T = C @ np.linalg.inv(G); pred=(T@xu.T).T
    ss_res=float(np.sum(np.abs(xv-pred)**2)); ss_tot=float(np.sum(np.abs(xv)**2))
    return T, max(0.0,min(1.0,1-ss_res/ss_tot))
rng=np.random.default_rng(0)
D=256
def contractive(K=32, rate=0.89, rot=0.0):
    hstar=rng.normal(size=D)*3
    Q,_=np.linalg.qr(rng.normal(size=(D,D)))
    # rotate in a few planes + contract
    A=np.eye(D)*rate
    for p in range(0,8,2):
        c,s=math.cos(rot),math.sin(rot); A[p:p+2,p:p+2]=rate*np.array([[c,-s],[s,c]])
    A=Q@A@Q.T
    h=hstar+rng.normal(size=D)*5; out=[]
    for k in range(K):
        h=hstar+A@(h-hstar)+rng.normal(size=D)*0.02
        out.append(h.copy())
    return np.array(out)
def randwalk(K=32): return np.cumsum(rng.normal(size=(K,D)),0)
def run(name,gen,n=20):
    for lab,f in [("buggy",buggy_fit),("fixed",fixed_fit)]:
        globals()['fit_complex_transport']=f
        rs=[analyze_trajectory_holonomy(gen()) for _ in range(n)]
        print(f"{name:38s} {lab}: R2={np.mean([r['mean_r2'] for r in rs]):.3f} NonU={np.mean([r['mean_non_unitarity'] for r in rs]):.3f} lam0={np.mean([r['lambda0'] for r in rs]):.4f} C={np.mean([r['curvature'] for r in rs]):.3f} decay={np.mean([r['orbit_decay_ratio'] for r in rs]):.3f} pass={sum(r['passes_all_3_gates'] for r in rs)}/{n}")
run("contractive fixed-point (rate .89)", lambda: contractive())
run("contractive + rotation pi/5/step", lambda: contractive(rot=math.pi/5))
run("pure rotation pi/5/step, no contraction", lambda: contractive(rate=1.0,rot=math.pi/5))
run("random walk (Qwen-like non-decaying)", randwalk)
