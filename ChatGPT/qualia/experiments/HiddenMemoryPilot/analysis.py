import csv,statistics
data=list(csv.DictReader(open('monitor.csv')))
assert len(data)==25
for n in [16,64,256,1024,8192]:
 rows=[r for r in data if int(r['n'])==n]
 e,tp,fp,miss=[sum(int(a[k]) for a in rows) for k in ['errors','true_flags','false_flags','missed']]
 print(n,'errors',e,'flags',tp+fp,'false',fp,'missed',miss,'clean',1000-tp-fp,'AUCs',end=' ')
 for k in ['auc_last','auc_worst','auc_count']:
    values=[float(a[k]) for a in rows if a[k]]
    print(round(statistics.mean(values),3),len(values),end=' ')
 print()
