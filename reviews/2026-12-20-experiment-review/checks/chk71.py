import numpy as np
rng=np.random.default_rng(0)
d=12
def expm_f32(A):
    # scaling-and-squaring Taylor in float32 (mimics fp32 matrix_exp)
    A=A.astype(np.float32); s=max(0,int(np.ceil(np.log2(max(np.abs(A).sum(1).max(),1e-8))))+1)
    X=A/np.float32(2**s); E=np.eye(d,dtype=np.float32); T=np.eye(d,dtype=np.float32)
    for k in range(1,14): T=(T@X)/np.float32(k); E=E+T
    for _ in range(s): E=E@E
    return E
Ms=[]
for g in range(8):
    G=rng.normal(size=(d,d))*1.0; A=0.5*(G-G.T); Ms.append(expm_f32(A).astype(np.float64))
Ms=np.array(Ms)
print("fp32 orth err per gen:",[float(np.linalg.norm(M.T@M-np.eye(d))) for M in Ms[:3]])
h0=rng.normal(size=d); h0/=np.linalg.norm(h0)
for N in [8192, 65536, 262144]:
    drifts=[]
    for b in range(8):
        h=h0.copy(); toks=rng.integers(0,8,size=N)
        for t in toks: h=Ms[t]@h
        drifts.append(abs(np.linalg.norm(h)-1))
    print(N, "max |norm-1| over 8 random words (fp64 accumulation, fp32-computed generators):", max(drifts))
