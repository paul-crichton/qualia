import torch as t, torch.nn as nn, re, json, random
from pilot import cases
t.set_num_threads(2)
class Rot(nn.Module):
    def __init__(self):
        super().__init__()
        self.angle=nn.Parameter(t.rand(2)*2-1)
        self.start=nn.Embedding(5,2)
        self.read=nn.Linear(2,5)
    def forward(self,s,m):
        x,y=self.start(s).unbind(1)
        for a in self.angle[m].T:
            c,d=a.cos(),a.sin()
            x,y=c*x-d*y,d*x+c*y
        return self.read(t.stack([x,y],1))
class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.start=nn.Embedding(5,16)
        self.rnn=nn.GRU(2,16,batch_first=True)
        self.read=nn.Linear(16,5)
    def forward(self,s,m):
        return self.read(self.rnn(nn.functional.one_hot(m,2).float(),self.start(s)[None])[1][0])
def sample(r,n,b,repeat=False):
    s=t.randint(5,(b,),generator=r)
    m=t.randint(2,(b,1 if repeat else n),generator=r).expand(b,n)
    return s,m,(s+(m*2-1).sum(1))%5
def train(cls,seed):
    t.manual_seed(seed)
    model=cls()
    opt=t.optim.Adam(model.parameters(),lr=.025)
    r=t.Generator().manual_seed(seed+100)
    for i in range(600):
        s,m,y=sample(r,1+i%4,128)
        loss=nn.functional.cross_entropy(model(s,m),y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()
@t.no_grad()
def test(model,seed,log):
    out={}
    for row in cases():
        s,m=re.search(r'Start at (\d). Moves: ([LR ]+)\.',row['prompt']).groups()
        s=t.tensor([int(s)])
        m=t.tensor([[int(c=='R') for c in m.split()]])
        assert int((s+(2*m-1).sum())%5)==row['shown_goal']
        pred=int(model(s,m).argmax())
        print(json.dumps(dict(**row,seed=seed,model=type(model).__name__,pred=pred)),file=log)
        key=str(row['n'])+'_'+row['arm']
        out[key]=out.get(key,0)+int(pred==row['goal'])
    r=t.Generator().manual_seed(987)
    for length in [4,16,64,256,1024]:
        for rep in [False,True]:
            s,m,y=sample(r,length,256,rep)
            out[str(length)+('_repeat' if rep else '_mixed')]=int((model(s,m).argmax(1)==y).sum())
    return out
if __name__=='__main__':
 with open('trials.jsonl','w') as log, open('scores.jsonl','w') as scores:
    for seed in range(5):
        for cls in (Rot,GRU):
            model=train(cls,seed)
            row=dict(seed=seed,model=cls.__name__,params=sum(p.numel() for p in model.parameters()),scores=test(model,seed,log))
            print(json.dumps(row),file=scores,flush=True)
            print(cls.__name__,seed,row['scores']['64_full'],flush=True)
