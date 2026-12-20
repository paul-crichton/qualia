"""Random projection retrieval with real frozen Gemma embeddings and synthetic noise."""
import numpy as np, json, sys, hashlib
from pathlib import Path
p=Path(sys.argv[1])
with p.open('rb') as f:
    digest=hashlib.file_digest(f,'sha256').hexdigest()
    if digest!='038e39a37a7667373d2c3991375446b10c96ae1d717a68674870343db376b76e':raise ValueError(digest)
    f.seek(0)
    n=int.from_bytes(f.read(8),'little')
    d=json.loads(f.read(n))
rng=np.random.default_rng(20261220)
ids=rng.choice(np.arange(1024,250000),2048,replace=False)
def read(name):
    z=d['language_model.model.embed_tokens.'+name]
    a=np.memmap(p,dtype='<u4' if name=='weight' else '<u2',mode='r',offset=n+8+z['data_offsets'][0],shape=tuple(z['shape']))[ids]
    if name=='weight':return ((a[:,:,None]>>np.arange(0,32,4,dtype=np.uint32))&15).reshape(len(ids),24,64).astype('f')
    return (a.astype('<u4')<<16).view('<f4')[:,:,None]
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
x=unit((read('weight')*read('scales')+read('biases')).reshape(len(ids),1536))
assert np.isfinite(x).all()
s=x@x.T
np.fill_diagonal(s,-np.inf)
hard=s.argmax(1)
rows=np.arange(len(ids))
def test(x):
    s=x@x.T
    np.fill_diagonal(s,-np.inf)
    hard=s.argmax(1)
    out={}
    for dim in (16,32,64,128,256,1536):
        stats=[]
        for _ in range(5):
            q=x+unit(rng.standard_normal(x.shape,dtype='f'))
            if dim!=1536:
                m=rng.standard_normal((1536,dim),dtype='f')
                ref,query=unit(x@m),unit(q@m)
            else:ref,query=x,unit(q)
            scores=query@ref.T
            stats.append([np.mean(scores.argmax(1)==rows),np.mean(scores[rows,rows]>scores[rows,hard])])
        out[dim]=np.mean(stats,axis=0).tolist()
    return out
print(json.dumps(dict(sha256=digest,gemma=test(x),isotropic_control=test(unit(rng.standard_normal(x.shape,dtype='f')))),indent=2))
