import torch as t, torch.nn as nn, re, json, random
class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.start=nn.Embedding(5,16)
        self.rnn=nn.GRU(2,16,batch_first=True)
        self.read=nn.Linear(16,5)
    def forward(self,s,m):
        return self.read(self.rnn(nn.functional.one_hot(m,2).float(),self.start(s)[None])[1][0])
import csv,sys
from itertools import product
t.set_num_threads(1)
B,N,K=100,8192,511
names=['none','even','random','position','distance','confidence','uncapped']
def target(start,m,task):
    if task=='circle':return (start+(m*2-1).sum(1))%5
    y=start
    for u in m.T:y=t.where(u.bool(),y+1,-y)%5
    return y
def train(seed,task):
    t.manual_seed(seed)
    net=GRU()
    opt=t.optim.Adam(net.parameters(),lr=.025)
    g=t.Generator().manual_seed(seed+100)
    for step in range(600):
        s=t.randint(5,(128,),generator=g)
        m=t.randint(2,(128,1+step%4),generator=g)
        loss=nn.functional.cross_entropy(net(s,m),target(s,m,task))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()
@t.inference_mode()
def run(seed,task,w,net):
    # Precompute short-domain thresholds. No test outputs used.
    S=[];M=[];H=[]
    for n in range(1,5):
        m=t.tensor(list(product([0,1],repeat=n))).repeat(5,1)
        s=t.arange(5).repeat_interleave(2**n)
        h=net.rnn(nn.functional.one_hot(m,2).float(),net.start(s)[None])[1][0]
        S.append(target(s,m,task));H.append(h)
    h=t.cat(H)
    c,p=net.read(h).softmax(1).max(1)
    short=int((p==t.cat(S)).sum())
    threshold=c.min()
    rare=int(p[c.argmin()])
    # Squared residual relative to the short-domain mean for the predicted class
    centers=t.stack([h[p==j].mean(0) for j in range(5)])
    assert t.isfinite(centers).all()
    limit=(h-centers[p]).square().sum(1).max()
    g=t.Generator().manual_seed(192213 if task=='circle' else 192214)
    start=t.randint(5,(B,),generator=g)
    m=t.randint(2,(N,B),generator=g)
    z=nn.functional.one_hot(m,2).float()
    rand=t.stack([t.randperm(N-1,generator=g)[:K] for _ in range(B)])
    random_mask=t.zeros(B,N,dtype=t.bool).scatter_(1,rand,True)
    h=net.start(start).repeat(len(names),1)[None]
    count=t.zeros(len(names),B,dtype=t.long)
    last=t.zeros_like(count)
    for i in range(1,N+1):
        _,h=net.rnn(z[i-1].repeat(len(names),1)[:,None],h)
        logits=net.read(h[0]).view(len(names),B,5)
        p=logits.argmax(-1)
        if i==N:break
        mask=t.zeros_like(count,dtype=t.bool)
        mask[1]=i%16==0
        mask[2]=random_mask[:,i-1]
        mask[3]=p[3]==rare
        mask[4]=(h[0,4*B:5*B]-centers[p[4]]).square().sum(1)>limit
        mask[5:]=logits[5:].softmax(-1).amax(-1)<threshold
        # Cap and deadline: spend exactly K by the final eligible tick.
        mask[3:6]=((mask[3:6] & (count[3:6]<K)) | (K-count[3:6]>=N-i))
        count+=mask
        last[mask]=i
        h=t.where(mask.reshape(1,-1,1),net.start(p.flatten())[None],h)
    assert t.all(count[1:6]==K)
    goal=target(start,m.T,task)
    for a,name in enumerate(names):
        for b in range(B):
            w.writerow([task,seed,b,name,short,int(goal[b]),int(p[a,b]),int(count[a,b]),int(last[a,b])])
    print(task,seed,short,(p==goal).sum(1).tolist(),flush=True)
if __name__=='__main__':
    with open('runs.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['task','seed','path','policy','short_correct','goal','answer','resets','last_reset'])
        for seed in range(10,20):
            for task in ['circle','reflect']:
                run(seed,task,w,train(seed,task));f.flush()
