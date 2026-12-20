from collections import defaultdict
import json
from tasks import *
answers={r['prompt']:r['token'] for r in map(json.loads,open('responses.jsonl'))}
res=defaultdict(list)
for r in map(json.loads,open('reset.jsonl')):
    y,j,x=r['y'],r['j'],r['x']
    res[r['model'],r['n'],r['block']].append((x==y,answers[read(j,x)]==maps[j][y]))
assert len(res)==24
print('model length reset_interval state% top_token%')
for k,arr in sorted(res.items()):
    assert len(arr)==125
    print(*k,*[round(sum(a)*100/len(a),2) for a in zip(*arr)])
