import csv,collections,statistics as st
groups=collections.defaultdict(dict)
goal={}
for file in ['runs.csv','paced.csv']:
    for r in csv.DictReader(open(file)):
        k=(r['task'],int(r['seed']),int(r['path']))
        assert r['goal']==goal.setdefault(k,r['goal'])
        assert int(r['short_correct'])==150
        p=r['policy']
        row=groups[k[0],p]
        assert k[1:] not in row
        if p not in ['none','uncapped']:assert int(r['resets'])==511
        row[k[1:]]=(int(r['goal']==r['answer']),int(r['resets']),int(r['last_reset']))
assert len(groups)==22 and len(goal)==2000
with open('summary.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['task','policy','accuracy_pct','mean_resets','median_last_reset','wins_vs_even','ties','losses','seed_accuracy_pct_10_to_19'])
 for (task,p),d in sorted(groups.items()):
    assert len(d)==1000
    scores=[sum(d[s,b][0] for b in range(100)) for s in range(10,20)]
    ref=groups[task,'even']
    delta=[v-sum(ref[s,b][0] for b in range(100)) for s,v in enumerate(scores,10)]
    line=[task,p,st.mean(scores),st.mean(x[1] for x in d.values()),st.median(x[2] for x in d.values()),sum(x>0 for x in delta),delta.count(0),sum(x<0 for x in delta)]
    print(*line)
    w.writerow(line+[' '.join(map(str,scores))])
