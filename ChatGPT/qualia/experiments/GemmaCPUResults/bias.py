import json,re
from collections import Counter
from pilot import cases
pred={r['prompt']:r['pred'] for r in map(json.loads,open('gemma_predictions.jsonl'))}
for arm in ('full','exact','wrong'):
    rows=[r for r in cases() if r['arm']==arm and r['prompt'] in pred]
    print(arm,len(rows),'scored')
    for repeated in (True,False):
        stats=Counter()
        for r in rows:
            if r['repeat']!=repeated:continue
            s,m=re.search(r'Start at (\d). Moves: ([LR ]+)\.',r['prompt']).groups()
            a=pred[r['prompt']]
            stats['count']+=1
            stats['start']+=a==s
            stats['shown_correct']+=a==str(r['shown_goal'])
            stats['goal_correct']+=a==str(r['goal'])
            stats['zero_net']+=s==str(r['shown_goal'])
            if s!=str(r['shown_goal']):
                stats['moves_required']+=1
                stats['moved_correctly']+=a==str(r['shown_goal'])
        print('repeated' if repeated else 'mixed',dict(stats))
