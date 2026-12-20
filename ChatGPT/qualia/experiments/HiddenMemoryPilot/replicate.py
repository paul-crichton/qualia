from train import *
from itertools import product
import csv
@t.inference_mode()
def run(net,seed,writer):
    # Use only the confidence range on known short chunks, no long labels.
    c=[]
    for n in range(1,5):
        m=t.tensor(list(product([0,1],repeat=n))).repeat(5,1)
        s=t.arange(5).repeat_interleave(2**n)
        prob=net(s,m).softmax(-1)
        c.append(prob.max(-1).values.min().item())
    threshold=min(c)
    b,n=100,8192
    r=t.Generator().manual_seed(86172)
    start=t.randint(5,(b,),generator=r)
    moves=t.randint(2,(n,b),generator=r)
    z=nn.functional.one_hot(moves,2).float()
    y=(start+(2*moves-1).sum(0))%5
    events=t.zeros(n,b,dtype=t.bool)
    def simulate(mode,k=None):
        h=net.start(start).unsqueeze(0)
        count=t.zeros(b,dtype=t.long)
        for i in range(1,n+1):
            _,h=net.rnn(z[i-1].unsqueeze(1),h)
            if i==n:break
            if mode=='none':continue
            p=net.read(h[0])
            if mode=='adaptive':mask=p.softmax(1).max(1).values<threshold
            else:mask=(i*(k+1)//n)!=((i-1)*(k+1)//n)
            if mode=='adaptive':events[i-1]=mask
            if mode=='reversed':mask=events[n-i-1]
            count+=mask.long()
            h=t.where(mask[None,:,None],net.start(p.argmax(1))[None],h)
        return net.read(h[0]).argmax(1),count
    adaptive,k=simulate('adaptive')
    even,q=simulate('even',k)
    assert t.equal(q,k)
    backwards,check=simulate('reversed',k)
    assert t.equal(check,k)
    base,_=simulate('none')
    for i in range(b):writer.writerow([seed,i,threshold,int(y[i]),int(base[i]),int(adaptive[i]),int(even[i]),int(k[i]),int(backwards[i])])
    print(seed,threshold,float(k.float().mean()),*[int((v==y).sum()) for v in (base,adaptive,even,backwards)],flush=True)
with open('replication.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['seed','path','threshold','goal','base','adaptive','even','resets','reversed'])
    for seed in range(5,10):
        run(train(GRU,seed),seed,w)
        f.flush()
