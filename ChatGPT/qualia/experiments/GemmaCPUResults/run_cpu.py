from gem import *
from collections import defaultdict
setup()
ps=['Reply with only the digit '+str(i)+'.' for i in range(5)]
def score(batch):
    y=forward([encode(p) for p in batch])
    assert t.isfinite(y).all()
    return [tok.id_to_token(i) for i in y.argmax(-1).tolist()]
checks=score(ps)
print('copy',checks,flush=True)
assert checks==list('01234')
data=list(cases())
groups=defaultdict(dict)
for row in data:
    p=row['prompt']
    groups[len(encode(p))][p]=None
answers={}
with open('gemma_predictions.jsonl','w') as fp:
    for n,g in sorted(groups.items()):
        for i in range(0,len(g),4):
            batch=list(g)[i:i+4]
            preds=score(batch)
            print(n,i,preds,flush=True)
            for p,a in zip(batch,preds):
                answers[p]=a
                print(json.dumps(dict(prompt=p,pred=a)),file=fp,flush=True)
with open('gemma_trials.jsonl','w') as fp:
    for row in data:
        a=answers[row['prompt']]
        print(json.dumps(dict(**row,pred=a,correct=a==str(row['goal']),visible_correct=a==str(row['shown_goal']))),file=fp)
