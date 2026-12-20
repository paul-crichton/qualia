from gem import *
from collections import defaultdict
first={r['prompt']:r['pred'] for r in map(json.loads,open('gemma_predictions.jsonl'))}
assert len(first)==60
def generate(batch):
    ids=t.tensor([encode(p) for p in batch])
    seq=[[] for _ in batch]
    done=[False]*len(seq)
    cache=None
    for step in range(8):
        out=model(input_ids=ids,use_cache=True,past_key_values=cache)
        cache=out.past_key_values
        logits=out.last_hidden_state[:,-1]@model.embed_tokens.weight.T
        assert t.isfinite(logits).all()
        ids=logits.argmax(-1,keepdim=True)
        for i,v in enumerate(ids.flatten().tolist()):
            if step==0:assert tok.id_to_token(v)==first[batch[i]]
            if v in [1,106]:done[i]=True
            if not done[i]:seq[i].append(v)
        if all(done):break
    return [dict(prompt=p,answer=tok.decode(v,skip_special_tokens=False).strip(),tokens=v,ended=e) for p,v,e in zip(batch,seq,done)]
setup()
groups=defaultdict(list)
for p in first:groups[len(encode(p))].append(p)
with open('greedy.jsonl','w') as fp:
    for n,b in sorted(groups.items()):
        for i in range(0,len(b),8):
            results=generate(b[i:i+8])
            for r in results:print(json.dumps(r),file=fp,flush=True)
            print(n,i,[r['answer'] for r in results],flush=True)
