from cpu import t,Rot,GRU,train
from itertools import product
t.set_num_threads(1)
for seed in range(5):
    for cls in [Rot,GRU]:
        model=train(cls,seed)
        with t.inference_mode():
            for n in range(1,5):
                moves=t.tensor(list(product([0,1],repeat=n))).repeat(5,1)
                starts=t.arange(5).repeat_interleave(2**n)
                label=(starts+(2*moves-1).sum(1))%5
                pred=model(starts,moves).argmax(1)
                print(seed,cls.__name__,n,int((label!=pred).sum()),len(pred),flush=True)
