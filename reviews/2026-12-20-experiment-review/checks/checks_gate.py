import math, numpy as np
from typing import Any, Dict, List, Tuple
src=open('/Users/paulcrichton/Qualia/experiments/exp3_huginn_holonomy/run_exp3.py').read()
seg=src[src.index('def polar_decompose_u2'):src.index('def load_prompts')]
exec(seg)
rng=np.random.default_rng(0)
def rand_u2():
    A=rng.standard_normal((2,2))+1j*rng.standard_normal((2,2)); Q,R=np.linalg.qr(A); return Q*(np.diag(R)/abs(np.diag(R)))
# 1) analytic lambda0 for cycle with holonomy e^{i th} I
for th in [0,math.pi/2,math.pi]:
    Us=[rand_u2() for _ in range(3)]; H3=Us[2]@Us[1]@Us[0]
    U3=np.exp(1j*th)*np.linalg.inv(H3); Us.append(U3)
    inv=sheaf_cycle_invariants(Us,[1,1,1,1])
    print(f"theta={th:.3f} lam0={inv['lambda0']:.5f} analytic 2-2cos(th/4)={2-2*math.cos(th/4):.5f} curv={inv['curvature']:.4f}")
# 2) generic random U(2) cycle (no training at all): gate-3 pass rate
lam=[sheaf_cycle_invariants([rand_u2() for _ in range(4)],[1]*4)['lambda0'] for _ in range(2000)]
print("random untrained U(2) 4-cycles: frac lam0>0.05 =",np.mean(np.array(lam)>0.05), "median lam0",np.median(lam))
# 3) NonU gate is scale invariant: contraction c*U has NonU=0
U=rand_u2()
for c in [1.0,0.5,0.1]:
    print("c=",c,"NonU(c*U)=",polar_decompose_u2(c*U)['non_unitarity'])
# 4) Exp31-style: contracting trajectory K=16 -> analyze_trajectory_holonomy
for trial in range(3):
    D=512; K=16
    h=rng.standard_normal(D); fp=rng.standard_normal(D)*3
    traj=[]
    for k in range(K):
        h=fp+0.75*(h-fp)+0.05*rng.standard_normal(D); traj.append(h.copy())
    out=analyze_trajectory_holonomy(np.array(traj))
    # recompute edge r2 to see zeros
    print({k:out[k] for k in ['mean_r2','mean_non_unitarity','lambda0','passes_all_3_gates']})
# show r2-weight zero breaks cycle: lambda0 with a zero weight
Us=[rand_u2() for _ in range(4)]
print("lam0 weights [1,1,1,1]:",round(sheaf_cycle_invariants(Us,[1,1,1,1])['lambda0'],4)," weights [.3,.2,0,.1]:",sheaf_cycle_invariants(Us,[.3,.2,0,.1])['lambda0'], " weights [.3,.2,.05,.1]:",round(sheaf_cycle_invariants(Us,[.3,.2,.05,.1])['lambda0'],5))
