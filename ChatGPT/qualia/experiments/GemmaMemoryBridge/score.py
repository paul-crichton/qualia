from tasks import *
import json,collections
def rows(name):return [json.loads(line) for line in open(name+'.jsonl')]
answers={r['prompt']:r for r in rows('responses')}
states=rows('states')
assert len(answers)==55 and len(states)==625
full={(j,y):direct(j,s,a) for j,s,a,y in trials(16)}
assert set(answers)==set(full.values())|{read(j,x) for j in range(5) for x in [0,1,2,3,4,'?']}
metrics=collections.defaultdict(list)
with open('paired.jsonl','w') as out:
    for r in states:
        j,y,n=r['j'],r['y'],r['n']
        target=maps[j][y]
        for arm in ['polished','raw','gru','oracle','offset','erased','start','full']:
            if arm=='full' and n!=16:continue
            x=r.get(arm,dict(oracle=y,offset=(y+1)%5,erased='?').get(arm))
            prompt=full[j,y] if arm=='full' else read(j,x)
            a=answers[prompt]
            scores=[x==y,a['token']==target,a['choice']==target]
            metrics[n,arm].append(scores)
            print(json.dumps(dict(n=n,j=j,y=y,seed=r['seed'],arm=arm,state=x,target=target,prompt=prompt,token=a['token'],choice=a['choice'])),file=out)
print('length arm state% top_token% forced_letter%')
for key,z in sorted(metrics.items()):
    assert len(z)==125
    print(*key,*[round(100*sum(a)/len(a),2) if i or key[1] not in ['erased','full'] else '-' for i,a in enumerate(zip(*z))])
print('full first tokens',collections.Counter(a['token'] for a in answers.values() if a['x']=='full'))
print('polished errors by seed',collections.Counter(r['seed'] for r in states if r['polished']!=r['y']))
