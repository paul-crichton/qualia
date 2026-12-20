from cpu import Rot,GRU,train,t,nn,json
from tasks import *
from copy import deepcopy
t.set_num_threads(1)
def polish(model):
    model=deepcopy(model).double()
    opt=t.optim.LBFGS([model.angle,model.start.weight],max_iter=120,line_search_fn='strong_wolfe',tolerance_change=1e-15,tolerance_grad=1e-12)
    s=t.arange(5).repeat(2)
    m=t.arange(2).repeat_interleave(5)
    target=(s+2*m-1)%5
    def closure():
        opt.zero_grad()
        z=nn.functional.normalize(model.start.weight,dim=1)
        x,y=z[s].unbind(1)
        a=model.angle[m]
        guess=t.stack([a.cos()*x-a.sin()*y,a.sin()*x+a.cos()*y],1)
        loss=(guess-z[target]).square().mean()
        loss.backward()
        return loss
    opt.step(closure)
    return model.float()
with open('states.jsonl','w') as out:
    for seed in range(5):
        rot=train(Rot,seed)
        models=dict(raw=rot,polished=polish(rot),gru=train(GRU,seed))
        with t.inference_mode():
            for n in [4,16,64,1024,8192]:
                data=list(trials(n))
                s=t.tensor([v[1] for v in data])
                m=t.tensor([[int(ch=='R') for ch in v[2]] for v in data])
                results={k:model(s,m).argmax(1).tolist() for k,model in models.items()}
                for i,(j,start,a,y) in enumerate(data):
                    check=start
                    for c in a:check=(check+(1 if c=='R' else -1))%5
                    assert check==y
                    print(json.dumps(dict(seed=seed,n=n,j=j,start=start,y=y,**{k:v[i] for k,v in results.items()})),file=out)
                out.flush()
        print('seed',seed,flush=True)
