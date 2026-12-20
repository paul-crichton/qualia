"""Qualia CPU controls. NumPy, SciPy. No checkpoint required."""
import itertools, json, platform
import numpy as np
from scipy.linalg import expm
def cycle(n,*c):
    x=np.arange(n)
    x[list(c)]=np.roll(c,-1)
    return x
def coverage(name,n,gens,count,seed,size):
    # Compute exact population probabilities and reproduce the training sampler.
    perm=np.array(list(itertools.permutations(range(n))))
    lookup={tuple(x):i for i,x in enumerate(perm)}
    step=np.array([[lookup[tuple(g[x])] for x in perm] for g in gens])
    reach=np.zeros(len(perm)); reach[0]=1
    hist=np.zeros(len(perm),int)
    for length in range(1,11):
        reach=reach[np.argsort(step,axis=1)].mean(axis=0)
        if length not in [4,6,8,10]:continue
        ops=np.random.default_rng(seed*10+length).integers(0,len(gens),(count,length),dtype=np.int64)
        state=np.zeros(count,int)
        for op in ops.T:state=step[op,state]
        hist+=np.bincount(state,minlength=len(perm))
    live=np.flatnonzero(reach)
    return dict(states=size,reachable_by_10=len(live),sampled=int((hist>0).sum()),
        fewer_than_5=int(size-(hist>=5).sum()),median_on_reachable=float(np.median(hist[live])),
        maximum=int(hist.max()),training_examples=int(hist.sum()))
I=np.arange(6)
a=[I]+[cycle(6,i,i+1,i+2) for i in range(4)]+[cycle(6,*range(i,i+5)) for i in range(2)]
s=[I]+[cycle(6,i,i+1) for i in range(5)]+[cycle(6,*range(6)),cycle(6,0,1,2)]
results={'A6':coverage('A6',6,a,6000,6902,360),'S6':coverage('S6',6,s,8000,6903,720)}
# Synthetic drift: determinant-corrected permutation matrices, perturbed by fixed
# small independent skew rotations for each active operator. No learned weights.
def drift(seed):
    rng=np.random.default_rng(seed)
    g=[np.arange(5)]+[cycle(5,i,i+1) for i in range(4)]+[cycle(5,*range(5)),cycle(5,0,1,2),cycle(5,1,2,3,4)]
    base=np.zeros((8,6,6))
    base[:,:5,:5]=np.eye(5)[g]
    base[:,5,5]=np.linalg.det(base[:,:5,:5])
    noise=rng.normal(size=base.shape)
    noise-=noise.transpose(0,2,1).copy()
    noise*=1e-5/np.linalg.norm(noise,axis=(1,2))[:,None,None]
    noise[0]=0
    learned=np.array([expm(x) for x in noise])@base
    ops=rng.integers(0,8,1048576,dtype=np.uint8)
    def product(m):
        totals=np.eye(6)
        for chunk in ops.reshape(-1,4096):
            block=m[chunk]
            while len(block)>1:block=block[1::2]@block[::2]
            totals=block[0]@totals
        return totals
    mixed=product(learned)
    repeated=np.linalg.matrix_power(learned[5],len(ops))
    return [np.linalg.norm(mixed-product(base)),np.linalg.norm(repeated-np.linalg.matrix_power(base[5],len(ops))),
        np.linalg.norm(repeated.T@repeated-np.eye(6))]
results['synthetic_drift_median_random_repeat_orthogonality']=np.median([drift(i) for i in range(12)],axis=0).tolist()
# Twin matching. Synthetic noisy traces from independent readouts of same hidden event.
rng=np.random.default_rng(97)
a,b,e,f,h=rng.normal(size=(5,10000,16))
own=a+e
other=b+f
ref=a+h
def match(z):
    return float(np.mean(((z-own)**2).sum(1)<((z-other)**2).sum(1)))
results['twins']={'own_reference':match(ref),'erased':match(rng.normal(size=a.shape)),
                  'shuffled':match(ref[rng.permutation(len(ref))])}
print(json.dumps(results,indent=2))
