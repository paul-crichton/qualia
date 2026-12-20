from collections import Counter
import json
from pilot import cases
rows=[json.loads(l) for l in open('gemma_trials.jsonl')]
assert len(rows)==144 and len({r['prompt'] for r in rows})==60
for r,q in zip(rows,cases()):
    assert all(r[k]==v for k,v in q.items())
    assert r['correct']==(str(r['goal'])==r['pred'])
    assert r['visible_correct']==(str(r['shown_goal'])==r['pred'])
def report(group):
    return [len(group),sum(r['correct'] for r in group),sum(r['visible_correct'] for r in group),dict(Counter(r['pred'] for r in group))]
for a in ('full','exact','wrong'):
    arm=[r for r in rows if r['arm']==a]
    print(a,report(arm))
    print('unique',report(list({r['prompt']:r for r in arm}.values())))
    for n in [4,16,64]:
        print(n,report([r for r in arm if r['n']==n]))
for a in ('exact','wrong'):
    pairs=list(zip(rows[::3],rows[1 if a=='exact' else 2::3]))
    print(a,'vs full',Counter((r['correct'],q['correct']) for r,q in pairs))
print('predictions changed when offset',sum(r['pred']!=q['pred'] for r,q in zip(rows[1::3],rows[2::3])))
