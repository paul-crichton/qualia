"""Natural errors in a single GRU memory track. Evaluate before reporting the state."""
from train import *
import numpy as np,csv
def auc(score,error):
    a=score[error]
    b=score[~error]
    if not len(a) or not len(b): return None
    return float(((a[:,None]>b).astype(float)+0.5*(a[:,None]==b)).mean())
@t.inference_mode()
def test(net,seed,f):
    # Each fresh path is evaluated at all lengths. Track evolution is independent
    # of the swap routing in dual.py. Never fit or select thresholds on labels.
    r=t.Generator().manual_seed(99117)
    start=t.randint(5,(200,),generator=r)
    y=start.clone()
    h=net.start(start).unsqueeze(0)
    lut=net(t.arange(5).repeat_interleave(2),t.arange(2).repeat(5)[:,None]).argmax(1).view(5,2)
    prior=start
    weakest=t.ones_like(start,dtype=t.float)
    alarms=t.zeros_like(start)
    total=0
    for end in [16,64,256,1024,8192]:
        while total<end:
            size=min(64,end-total)
            moves=t.randint(2,(200,size),generator=r)
            z,h=net.rnn(nn.functional.one_hot(moves,2).float(),h)
            conf,digit=net.read(z).softmax(-1).max(-1)
            previous=t.cat([prior[:,None],digit[:,:-1]],dim=1)
            alarms+=(lut[previous,moves]!=digit).sum(1)
            weakest=t.minimum(weakest,conf.min(1).values)
            prior=digit[:,-1]
            y=(y+(2*moves-1).sum(1))%5
            total+=size
        err=(prior!=y).numpy()
        flags=alarms.numpy()>0
        risk=1-conf[:,-1].numpy()
        floor=1-weakest.numpy()
        row=[seed,end,int(err.sum()),int((flags&err).sum()),int((flags&~err).sum()),int((~flags&err).sum()),auc(risk,err),auc(floor,err),auc(alarms.numpy(),err)]
        f.writerow(row)
        for i in range(200):
            detail.writerow([seed,end,i,int(y[i]),int(prior[i]),float(risk[i]),float(floor[i]),int(alarms[i])])
with open('monitor.csv','w') as out,open('probe_rows.csv','w') as log:
    f=csv.writer(out)
    f.writerow(['seed','n','errors','true_flags','false_flags','missed','auc_last','auc_worst','auc_count'])
    detail=csv.writer(log)
    detail.writerow(['seed','n','path','target','answer','final_risk','worst_risk','inconsistencies'])
    for seed in range(5):
        test(train(GRU,seed),seed,f)
        out.flush()
        print(seed,flush=True)
