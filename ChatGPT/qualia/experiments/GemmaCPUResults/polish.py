from cpu import *
class Polished(Rot):pass
with open('polish.jsonl','w') as scores, open('polish_trials.jsonl','w') as log:
    for seed in range(5):
        model=train(Polished,seed).double()
        print(json.dumps(dict(seed=seed,model='DoubleOnly',scores=test(model,seed,log))),file=scores,flush=True)
        before=model.angle.detach().tolist()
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
        print(json.dumps(dict(seed=seed,model='Polished',before=before,after=model.angle.tolist(),loss=float(closure().detach()),scores=test(model,seed,log))),file=scores,flush=True)
        print(json.dumps(dict(seed=seed,model='PolishedFloat',scores=test(model.float(),seed,log))),file=scores,flush=True)
