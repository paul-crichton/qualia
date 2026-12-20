import json
rows=[json.loads(l) for f in ['scores.jsonl','polish.jsonl'] for l in open(f)]
for name in sorted(set(r['model'] for r in rows)):
    group=[r['scores'] for r in rows if r['model']==name]
    assert len(group)==5
    print(name,{k:round(100*sum(s[k] for s in group)/5/(256 if k.endswith(('repeat','mixed')) else 16),2) for k in group[0]})
