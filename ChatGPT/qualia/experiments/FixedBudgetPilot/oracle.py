"""Independent five-state table and reverse-order control."""
import csv,torch as t
t.set_num_threads(1)
rows=list(csv.DictReader(open('runs.csv')))
for task,table in [('circle',[[4,0,1,2,3],[1,2,3,4,0]]),('reflect',[[0,4,3,2,1],[1,2,3,4,0]])]:
    g=t.Generator().manual_seed(192213 if task=='circle' else 192214)
    start=t.randint(5,(100,),generator=g)
    moves=t.randint(2,(8192,100),generator=g).T.tolist()
    def apply(s,seq):
        for op in seq:s=table[op][s]
        return s
    answers=[apply(s,seq) for s,seq in zip(start.tolist(),moves)]
    rev=[apply(s,reversed(seq)) for s,seq in zip(start.tolist(),moves)]
    trials=[r for r in rows if r['task']==task]
    assert len(trials)==7000 and all(answers[int(r['path'])]==int(r['goal']) for r in trials)
    print(task,'verified 100/100 labels, reversed order changed',sum(a!=b for a,b in zip(answers,rev)))
