"""Test re-encoding a decoded state after every move or chunk. No additional fitting."""
from cpu import Rot,GRU,train,t,json
from tasks import *
t.set_num_threads(1)
with open('reset.jsonl','w') as fp:
    for seed in range(5):
        for cls in (Rot,GRU):
            net=train(cls,seed)
            with t.inference_mode():
                lut=net(t.arange(5).repeat_interleave(2),t.arange(2).repeat(5)[:,None]).argmax(1).view(5,2).tolist()
                for n in (64,1024,8192):
                    batch=list(trials(n))
                    for block in (1,4,16,64):
                        start=t.tensor([s for j,s,a,y in batch])
                        moves=t.tensor([[int(ch=='R') for ch in a] for j,s,a,y in batch])
                        if block==1:
                            # exact cache of model transitions, no target labels
                            preds=[]
                            for s,seq in zip(start.tolist(),moves.tolist()):
                                for move in seq:s=lut[s][move]
                                preds.append(s)
                        else:
                            for sub in moves.split(block,dim=1):
                                start=net(start,sub).argmax(1)
                            preds=start.tolist()
                        for (j,s,a,y),x in zip(batch,preds):
                            print(json.dumps(dict(seed=seed,model=cls.__name__,block=block,n=n,j=j,y=y,x=x)),file=fp)
            print(seed,cls.__name__,lut,flush=True)
