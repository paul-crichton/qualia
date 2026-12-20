from budget import *
from statistics import mean
rows=list(csv.DictReader(open('confirmation.csv')))
assert len(rows)==8000
for task,table in [('circle',[[4,0,1,2,3],[1,2,3,4,0]]),('reflect',[[0,4,3,2,1],[1,2,3,4,0]])]:
    g=t.Generator().manual_seed(812213 if task=='circle' else 812214)
    s=t.randint(5,(100,),generator=g).tolist()
    for step in t.randint(2,(8192,100),generator=g).tolist():
        s=[table[m][x] for m,x in zip(step,s)]
    for p in ['even','window_position','window_distance','window_confidence']:
        z=[r for r in rows if r['policy']==p and r['task']==task]
        assert len(set((r['seed'],r['path']) for r in z))==1000
        assert all(int(r['resets'])==511 and int(r['goal'])==s[int(r['path'])] for r in z)
        a=[sum(r['answer']==r['goal'] for r in z if int(r['seed'])==j) for j in range(20,30)]
        if p=='even':base=a
        print(task,p,mean(a),a,'win tie loss',sum(x>y for x,y in zip(a,base)),sum(x==y for x,y in zip(a,base)),sum(x<y for x,y in zip(a,base)))
