from pilot import cases
from itertools import product
import json,re
pred={r['prompt']:r['pred'] for r in map(json.loads,open('gemma_predictions.jsonl'))}
prompt=next(cases())['prompt']
rows=[]
for start in range(5):
    for a,b in product('LR',repeat=2):
        p=re.sub(r'Start at \d. Moves: [LR ]+\.',f'Start at {start}. Moves: {a} {b}.',prompt)
        goal=(start+(1 if a=='R' else -1)+(1 if b=='R' else -1))%5
        rows.append(dict(start=start,moves=a+b,goal=goal,pred=pred[p]))
for condition in ('all','cancel','move'):
    z=[r for r in rows if condition=='all' or (r['start']==r['goal'])==(condition=='cancel')]
    print(condition,len(z),'correct',sum(str(r['goal'])==r['pred'] for r in z),'copy',sum(str(r['start'])==r['pred'] for r in z))
json.dump(rows,open('balanced.json','w'),indent=2)
