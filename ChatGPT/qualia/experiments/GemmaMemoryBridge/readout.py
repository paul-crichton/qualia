from gem import *
from tasks import *
from collections import defaultdict
setup()
choices=[tok.encode(ch,add_special_tokens=False).ids for ch in letters]
assert all(len(x)==1 for x in choices)
ids=[x[0] for x in choices]
groups=defaultdict(list)
for j in range(5):
    for x in [0,1,2,3,4,'?']:
        p=read(j,x)
        groups[len(encode(p))].append((j,x,p))
for j,s,a,y in trials(16):
    p=direct(j,s,a)
    groups[len(encode(p))].append((j,'full',p))
with open('responses.jsonl','w') as fp:
    for n,b in groups.items():
        for i in range(0,len(b),5):
            batch=b[i:i+5]
            q=forward([encode(p) for j,x,p in batch])
            assert t.isfinite(q).all()
            for (j,x,p),z in zip(batch,q):
                logits=z[ids]
                row=dict(j=j,x=x,prompt=p,token=tok.id_to_token(int(z.argmax())),choice=letters[int(logits.argmax())],logits=logits.tolist())
                print(json.dumps(row),file=fp,flush=True)
            print(n,i,flush=True)
