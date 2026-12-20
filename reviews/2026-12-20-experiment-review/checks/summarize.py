import json, collections, numpy as np
rows=[json.loads(l.split('RESULT ',1)[1]) for l in open('grid_results.txt') if 'RESULT' in l]
g=collections.defaultdict(list)
for r in rows: g[(r['exp'],r['task'],r['arch'],r['d'])].append(r)
for k in sorted(g):
    v=sorted(g[k], key=lambda r:r['seed'])
    Ls=[c for c in ['acc_len_8','acc_len_16','acc_len_32','acc_len_64'] if c in v[0]]
    print(k, 'n_seeds', len(v))
    for L in Ls:
        a=[r[L] for r in v]; print(f'   {L}: mean {np.mean(a):.3f} sd {np.std(a):.3f} | per-seed', {r["seed"]: r[L] for r in v})
