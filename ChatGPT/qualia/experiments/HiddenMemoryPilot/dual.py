from train import *
from itertools import product
import numpy as np
P=20
N=8192
lengths=[4,16,64,256,1024,4096,8192]
rng=np.random.default_rng(6751)
moves=rng.integers(0,2,(N,P,2),dtype=np.int64)
swap=rng.random((N,P))<0.125
# Each clock tick swaps registers first if requested, then moves both slots.
# Compile slot commands into two tracks by following the physical memories.
route=np.bitwise_xor.accumulate(swap.astype(np.int64),axis=0)
pos=np.arange(2)[None,None,:]^route[:,:,None]
track=np.take_along_axis(moves,pos,axis=2)
pairs=np.array(list(product(range(5),repeat=2)))
# Independent oracle simulates slots directly, including each swap.
def oracle(reverse=False):
    state=np.broadcast_to(pairs,(P,25,2)).copy()
    targets={}
    for i in range(N):
        if reverse:state=(state+2*moves[i,:,None,:]-1)%5
        state[swap[i]]=state[swap[i],:,::-1]
        if not reverse:state=(state+2*moves[i,:,None,:]-1)%5
        if i+1 in lengths:targets[i+1]=state.copy()
    return targets
truth=oracle()
wrong_order=oracle(True)
def slots(v,i):
    return np.take_along_axis(v,pos[i,:,None,:],axis=2)
init=np.broadcast_to(np.arange(5),(P,2,5)).copy()
def expand(pred,i):
    a=pred[np.arange(P)[:,None,None],np.arange(2)[None,None,:],pairs[None,:,:]]
    return slots(a,i)
def validate():
    for n in lengths:
        orig=expand((init+(2*track[:n]-1).sum(0)[:,:,None])%5,n-1)
        assert np.array_equal(orig,truth[n])
        assert all(len(set(map(tuple,v)))==25 for v in truth[n])
cache={r['prompt']:r['token'] for r in map(json.loads,open('responses.jsonl'))}
lut=np.array([[cache[read(j,x)] for x in range(5)] for j in range(5)])
assert np.array_equal(lut,np.array(maps))
key=(np.arange(P)[:,None]+np.arange(25)[None,:])%5
def record(fp,seed,model,arm,n,pred):
    y=truth[n]
    good=(pred==y)
    assert np.array_equal(lut[key,pred[:,:,1]]==np.array(maps)[key,y[:,:,1]],good[:,:,1])
    print(json.dumps(dict(seed=seed,model=model,arm=arm,n=n,A=int(good[:,:,0].sum()),B=int(good[:,:,1].sum()),both=int(good.all(2).sum()),total=P*25,by_path=good.all(2).sum(1).tolist())),file=fp)
@t.inference_mode()
def evaluate(net,name,seed,fp):
    # Independent tracks let us batch only five possible initial values per track.
    # Four arms share moves but never share runtime state after initialization.
    arms=['continuous','refresh_both','refresh_A_keep_B','refresh_A_drop_B']
    shape=(len(arms),P,2,5)
    h=net.start(t.from_numpy(init)).expand(len(arms),-1,-1,-1,-1).contiguous()
    m=t.from_numpy(track)
    isrot=isinstance(net,Rot)
    if isrot:
        angles=net.angle[m]
        c,d=angles.cos(),angles.sin()
    else:inputs=nn.functional.one_hot(m,2).float()
    for i in range(0,N,4):
        if isrot:
            x,y=h.unbind(-1)
            for k in range(i,i+4):
                a,b=c[k,:,:,None],d[k,:,:,None]
                x,y=a*x-b*y,b*x+a*y
            h=t.stack([x,y],-1)
        else:
            z=inputs[i:i+4].permute(1,2,0,3)[None,:,:,None].expand(*shape,4,2)
            h=net.rnn(z.reshape(-1,4,2),h.reshape(1,-1,16))[1].reshape(*shape,16)
        digits=net.read(h).argmax(-1)
        if i+4 in lengths:
            for l,arm in enumerate(arms):
                record(fp,seed,name,arm,i+4,expand(digits[l].numpy(),i+3))
        # Only A is displayed. A is always decoded from the model, never the oracle.
        mask=t.from_numpy(pos[i+3]==0)[:,:,None,None]
        reset=net.start(digits)
        h[1]=reset[1]
        h[2]=t.where(mask,reset[2],h[2])
        h[3]=t.where(mask,reset[3],net.start.weight[0])
if __name__=='__main__':
    validate()
    with open('dual.jsonl','w') as fp:
        for n in lengths:
            record(fp,None,'oracle','swap_after_instead',n,wrong_order[n])
            record(fp,None,'oracle','visible_only',n,np.stack([truth[n][:,:,0],truth[n][:,:,0]],2))
        for seed in range(5):
            raw=train(Rot,seed)
            for name,model in [('rotation',raw),('polished',polish(raw)),('GRU',train(GRU,seed))]:
                evaluate(model,name,seed,fp)
                fp.flush()
                print(seed,name,flush=True)
