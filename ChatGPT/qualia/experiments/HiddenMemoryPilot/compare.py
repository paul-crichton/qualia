import csv
r=list(csv.DictReader(open('intervention.csv')))
assert len(r)==500
for a in ['base','adaptive','even']:
 print(a,sum(x[a]==x['goal'] for x in r))
print('mean resets',sum(int(x['resets']) for x in r)/len(r))
for a,b in [('adaptive','even'),('adaptive','base')]:
 print(a,'only correct vs',b,sum(x[a]==x['goal']!=x[b] for x in r),sum(x[b]==x['goal']!=x[a] for x in r))
