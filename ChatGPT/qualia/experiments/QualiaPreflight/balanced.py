"""Build contrast pairs. The two test inputs share a snapshot, only one swaps."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from controls import example
rng=np.random.default_rng(970108)
inputs=[]
labels=[]
groups=Counter()
while len(inputs)<512:
    ops=rng.choice(9,256,p=[.13,.09,.12,.08,.11,.14,.14,.09,.10])
    name=['b','c'][int(rng.integers(2))]
    (a,b,c,ab,ac,bc),y0=example(ops,name.upper())
    _,y1=example(ops,'A'+name.upper())
    if y0==y1 or groups[name,y0,y1]>=11:
        continue
    # Select equal counts for each marginal by taking 10 per combination
    # and one additional for each of two cyclic offsets.
    limit=10+int((y1-y0)%4 in (1,2))
    if groups[name,y0,y1]>=limit: continue
    groups[name,y0,y1]+=1
    snapshot=[1,int(ab),int(ac),int(ab),1,int(bc),int(ac),int(bc),1,a/3,b/3,c/3]
    for swap,y in enumerate((y0,y1)):
        code=(f'a, {name} = {name}, a\n' if swap else '')+f'{name}.append(1)'
        inputs.append(dict(snapshot=snapshot,suffix_code=code))
        labels.append(dict(pair=len(labels)//2,swap=swap,label=y))
assert all(labels[i]['label']!=labels[i+1]['label'] for i in range(0,len(labels),2))
for swap in [0,1]:
    hist=Counter(row['label'] for row in labels if row['swap']==swap)
    assert sorted(hist.values())==[64]*4
order=rng.permutation(len(inputs))
for file,data in [('inputs.jsonl',inputs),('scoring-key.jsonl',labels)]:
    with Path(file).open('w') as f:
        for j,i in enumerate(order):
            f.write(json.dumps(dict(id=j,**data[i]))+'\n')
print('Balanced contrast set: 256 pairs, 512 rows. Each target occurs 64 times per arm.')
