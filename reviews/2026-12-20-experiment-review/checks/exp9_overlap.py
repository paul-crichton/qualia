import ast, json, random, collections, numpy as np
ns={'json':json,'random':random,'np':np,'List':list,'Tuple':tuple,'Dict':dict,'Any':object}
ns['SCHEMA_HINTS']={"gauge_phase_single":'{"k": <int in (-4, 4]>}',"holonomy_exact":'{"curvature": <int in {0, 1, 2}>}',"topology_flatness":'{"betti1": <int>, "always_flat": <true or false>}',"fission_binary":'{"classification": "FISSION" or "UNIFIED"}'}
for f,names in [('/Users/paulcrichton/Qualia/experiments/exp5_calibration_lora/run_exp5.py',['build_eval_prompt']),('/Users/paulcrichton/Qualia/experiments/exp9_contrastive_calibration/run_exp9.py',['generate_contrastive_training_set'])]:
    t=ast.parse(open(f).read())
    exec(compile(ast.Module([n for n in t.body if isinstance(n,ast.FunctionDef) and n.name in names],[]),'x','exec'),ns)
tr=ns['generate_contrastive_training_set'](50,88888); tp=set(p for p,_ in tr)
bench=[json.loads(l) for l in open('/Users/paulcrichton/Qualia/experiments/benchmarks/sheaf_gauge_calibrated_v1.jsonl')]
hits=collections.Counter(r['category'] for r in bench if ns['build_eval_prompt'](r) in tp)
print('Exp9 training set size', len(tr), '| exact prompt duplicates of benchmark items:', dict(hits))
byc=collections.defaultdict(list)
for r in bench: byc[r['category']].append(r)
ev=[r for c in sorted(byc) for r in byc[c][:15]]
print('dupes within the 60-item eval split:', sum(ns['build_eval_prompt'](r) in tp for r in ev))
# Holonomy: answer depends only on multiset sum; how many eval holonomy items have the same k-list as some training item?
