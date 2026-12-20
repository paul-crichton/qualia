import ast, itertools, numpy as np
from typing import *
ns={'np':np,'itertools':itertools,'List':List,'Tuple':Tuple,'Dict':Dict,'Any':Any,'__builtins__':__builtins__}
def pull(path,names):
    src=open(path).read(); tree=ast.parse(src)
    for node in tree.body:
        nm=getattr(node,'name',None) or (node.targets[0].id if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) else None)
        if nm in names: exec(compile(ast.Module([node],[]),path,'exec'),ns)
pull('/Users/paulcrichton/Qualia/experiments/wave14_simple_groups/run_exp69_a5_a6_s6.py',['perm_parity','compose_perm','build_group_table','A5_GENS'])
pull('/Users/paulcrichton/Qualia/experiments/wave15_barrington_ablation/run_exp70_barrington_and_ablation.py',['_bfs_shortest_words','build_barrington_compiler','make_random_formula'])
a5_table,to_idx,target_c,compile_formula,eval_formula,to_tokens=ns['build_barrington_compiler']()
rng=np.random.default_rng(7000)
# replicate the exact RNG consumption order of run_part_a (model training uses torch RNG, not this rng)
tid=to_idx[target_c]; iid=to_idx[(0,1,2,3,4)]
for depth in [2,3,4,5]:
    n=100 if depth<=4 else 40; L=[]; ok=0; odd=0
    for _ in range(n):
        f=ns['make_random_formula'](depth,8,rng); x=rng.integers(0,2,size=8).tolist()
        gt=eval_formula(f,x); toks=to_tokens(compile_formula(f,x,target_c))
        st=0
        for t in toks: st=int(a5_table[t,st])
        ok+= int(st==(tid if gt else iid)); L.append(len(toks)); odd+=len(toks)%2
    print(depth,'mean len',round(np.mean(L),1),'max',max(L),'exact-table correct',ok,'/',n,'odd-length words',odd)
