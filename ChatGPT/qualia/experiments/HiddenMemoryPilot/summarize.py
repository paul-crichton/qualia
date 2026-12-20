import csv,json,collections
rows=collections.defaultdict(list)
for r in map(json.loads,open('dual.jsonl')):rows[r['model'],r['arm'],r['n']].append(r)
assert len(rows)==98
with open('dual.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['model','policy','length','A_pct','B_pct','pair_pct','min_seed_pair_pct','max_seed_pair_pct'])
 for k,rs in sorted(rows.items()):
    assert len(rs)==(1 if k[0]=='oracle' else 5)
    pct=[round(100*sum(r[a] for r in rs)/sum(r['total'] for r in rs),3) for a in ('A','B','both')]
    bounds=[round(fn(r['both']/r['total'] for r in rs)*100,3) for fn in [min,max]]
    w.writerow([*k,*pct,*bounds])
    if k[2]==8192:print(*k,*pct,*bounds)
