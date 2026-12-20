import csv,statistics
for file in ('intervention.csv','replication.csv'):
 rows=list(csv.DictReader(open(file)))
 assert len(rows)==500
 print(file)
 for label in ('base','adaptive','even','reversed'):
    if label not in rows[0]:continue
    byseed=[sum(x[label]==x['goal'] for x in rows if int(x['seed'])==s) for s in sorted(set(int(r['seed']) for r in rows))]
    print(label,byseed,statistics.mean(byseed))
 print('resets',statistics.mean(int(r['resets']) for r in rows))
