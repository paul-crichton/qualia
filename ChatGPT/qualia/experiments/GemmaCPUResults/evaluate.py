from pilot import cases
import json,re,collections
answers={r['prompt']:r for r in map(json.loads,open('greedy.jsonl'))}
assert len(answers)==60
data=[]
for r in cases():
    response=answers[r['prompt']]
    a=response['answer']
    start=re.search(r'Start at (\d)',r['prompt'])[1]
    data.append(dict(**r,answer=a,valid=a in list('01234'),correct=a==str(r['goal']),visible=a==str(r['shown_goal']),copy=a==start,ended=response['ended']))
with open('scored.jsonl','w') as f:
    for r in data: print(json.dumps(r),file=f)
def stats(rows):
    return dict(N=len(rows),**{k:sum(r[k] for r in rows) for k in ['valid','correct','visible','copy','ended']})
for arm in ['full','exact','wrong']:
    z=[r for r in data if r['arm']==arm]
    print(arm,stats(z))
    for n in [4,16,64]:print(n,stats([r for r in z if r['n']==n]))
two=list({r['prompt']:r for r in data if r['arm']!='full'}.values())
for r in two: r["correct"]=r["visible"]  # distinct inputs have only their visible target
print('two move balanced',stats(two))
for same in [True,False]:
    print('cancelling',same,stats([r for r in two if (int(re.search(r'Start at (\d)',r['prompt'])[1])==r['shown_goal'])==same]))
print('unique responses',collections.Counter(r['answer'] for r in answers.values()))
