"""Small CPU controls for paul-crichton/qualia at 0b606ae. No weights required."""
from collections import Counter
import numpy as np
from scipy.stats import spearmanr
from scipy.linalg import orthogonal_procrustes

def example(ops, ending):
    a,b,c = [0],[0],[0]
    for op in ops:
        if op==0: a,b=b,a
        elif op==1: b,c=c,b
        elif op==2: b=a
        elif op==3: c=b
        elif op==4: b=[0]
        elif op==5: a.append(1)
        elif op==6: b.append(1)
        elif op==7:
            a.append(1)
            a.pop()
        elif op==8: a.append(1)
    state=(len(a)%4,len(b)%4,len(c)%4,a is b,a is c,b is c)
    if ending=='B': b.append(1)
    elif ending=='R':
        b=[0]
        b.append(1)
    elif ending=='C': c.append(1)
    elif ending=='AB':
        a,b=b,a
        b.append(1)
    elif ending=='AC':
        a,c=c,a
        c.append(1)
    return state, len(a)%4

def evaluate(seed,n,L,bank):
    rng=np.random.default_rng(seed)
    scores=Counter()
    for i in range(n):
        ops=rng.choice(9,L,p=[.13,.09,.12,.08,.11,.14,.14,.09,.10])
        end=bank[i%len(bank)]
        (a,b,c,ab,ac,bc),y=example(ops,end)
        # Pretend every ending is just an append. For R the append is to a new list.
        shortcut=(a+int(ac if end in ('C','AC') else ab if end!='R' else False))%4
        explicit={'B':a+ab,'R':a,'C':a+ac,'AB':b+ab,'AC':c+ac}[end]%4
        assert explicit==y
        for k,v in [('ignore_suffix',a),('ignore_swaps',shortcut),('symbolic',explicit)]:
            scores[k]+=int(v==y)
    return scores

if __name__ == "__main__":
    for seed,L in [(78101,8),(78201,64),(78301,256)]:
        print(seed,L,evaluate(seed,64,L,['B','R','AB','C']))
    print(evaluate(90101,60,256,['B','R','C']))
    print(evaluate(90201,60,256,['AB','AC']))

# A synthetic counterexample for Exp 108. Each row is a 4D subspace in 32D.
# Score a binary attribute of its projector. Fit maps only on training rows.
def distances(u):
    i,j=np.triu_indices(len(u),1)
    cs=np.linalg.svd(u[i].transpose(0,2,1)@u[j],compute_uv=False)
    return np.linalg.norm(np.arccos(np.clip(cs,0,1)),axis=1)

def transfer(seed):
    rng=np.random.default_rng(seed)
    u=np.linalg.qr(rng.normal(size=(256,32,4)))[0]

    rotation=np.linalg.qr(rng.normal(size=(32,32)))[0]
    v=rotation@u
    # H flips a coordinate. H preserves all Grassmann distances but reverses
    # the sign of the off-diagonal projector entry P[0,1].
    alt=v.copy()
    alt[:,0,:]*=-1
    y=(v@v.transpose(0,2,1))[:,0,1]>0
    rho=[spearmanr(distances(u[-24:]),distances(w[-24:])).statistic for w in (v,alt)]
    def predict(w): return (w@w.transpose(0,2,1))[:,0,1]>0
    def score(w): return np.mean(predict(w)[128:]==y[128:])
    def fit(dest):
        # Paired, consistently oriented bases give stronger supervision than distances.
        Q,_=orthogonal_procrustes(u[:128].transpose(0,2,1).reshape(-1,32),
                                   dest[:128].transpose(0,2,1).reshape(-1,32))
        return score(Q.T@u)
    return rho+[score(v),score(alt),fit(v),fit(v[rng.permutation(128)])]

if __name__ == "__main__":
    results=np.array([transfer(seed) for seed in range(20)])
    print('mean rho_true rho_reflected transfer_true transfer_reflected fit_paired fit_shuffled')
    print(results.mean(axis=0))
    assert np.allclose(results[:,:5],[1,1,1,0,1])
    for bank in [['B','R','AB','C'],['AB','AC']]:
        vals=[evaluate(seed,200,256,bank)['ignore_swaps']/200 for seed in range(120000,120050)]
        print('Fresh tests at N=256',bank,'n=10000, ignoring swaps',np.mean(vals))
