# Reuse the same models, paths and thresholds. Give each controller one reset per 16-move window.
from budget import *
@t.inference_mode()
def simulate(net,seed,task,w):
    S=[];H=[]
    for n in range(1,5):
        m=t.tensor(list(product([0,1],repeat=n))).repeat(5,1)
        s=t.arange(5).repeat_interleave(2**n)
        H.append(net.rnn(nn.functional.one_hot(m,2).float(),net.start(s)[None])[1][0])
        S.append(target(s,m,task))
    h=t.cat(H)
    c,p=net.read(h).softmax(1).max(1)
    threshold=c.min()
    short=int((p==t.cat(S)).sum())
    rare=int(p[c.argmin()])
    centers=t.stack([h[p==j].mean(0) for j in range(5)])
    limit=(h-centers[p]).square().sum(1).max()
    g=t.Generator().manual_seed(192213 if task=='circle' else 192214)
    start=t.randint(5,(B,),generator=g)
    m=t.randint(2,(N,B),generator=g)
    z=nn.functional.one_hot(m,2).float()
    policies=['window_random','window_position','window_distance','window_confidence']
    rand=t.randint(16,(K,B),generator=g)
    h=net.start(start).repeat(4,1)[None]
    count=t.zeros(4,B,dtype=t.long)
    last=t.zeros_like(count)
    for i in range(1,N+1):
        _,h=net.rnn(z[i-1].repeat(4,1)[:,None],h)
        logits=net.read(h[0]).view(4,B,5)
        p=logits.argmax(-1)
        if i>16*K:continue
        j=(i-1)//16
        mask=t.stack([rand[j]==(i-1)%16,p[1]==rare,(h[0,2*B:3*B]-centers[p[2]]).square().sum(1)>limit,logits[3].softmax(-1).amax(-1)<threshold])
        mask=(mask | (i%16==0)) & (count==j)
        count+=mask.long()
        last[mask]=i
        h=t.where(mask.reshape(1,-1,1),net.start(p.flatten())[None],h)
    assert t.all(count==K)
    goal=target(start,m.T,task)
    for a,name in enumerate(policies):
        for b in range(B):w.writerow([task,seed,b,name,short,int(goal[b]),int(p[a,b]),int(count[a,b]),int(last[a,b])])
    print(task,seed,short,(p==goal).sum(1).tolist(),flush=True)
if __name__=='__main__':
    with open('paced.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['task','seed','path','policy','short_correct','goal','answer','resets','last_reset'])
        for seed in range(10,20):
            for task in ['circle','reflect']:
                simulate(train(seed,task),seed,task,w);f.flush()
