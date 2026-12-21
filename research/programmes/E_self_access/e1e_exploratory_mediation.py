"""Exploratory (not pre-registered): is Gemma's in-context self-advantage in E1e carried by its own token confidence?
Per task: rank-transform scores; partial correlation with correctness controlling for the target's own confidence."""
import json, sys, numpy as np
sys.path.insert(0, "/Users/paulcrichton/Qualia/research/programmes/E_self_access")
from e1d_self_recognition import rank
d = sys.argv[1]
R = [json.loads(l) for l in open(d + "/items.jsonl")]
A = json.load(open(d + "/answers.json"))
inc = {}
for r in R:
    if r.get("kind") == "incontext":
        inc.setdefault((r["observer"], r["target"]), {})[r["id"]] = (r["score"], r["truth"], r["task"])
def pc(a, b, cs):
    X = np.c_[np.ones(len(a)), *[c for c in cs]]
    res = lambda y: y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return float(np.corrcoef(res(a), res(b))[0, 1])
def stat(Y, ids_by_task):
    out = {}
    for obs in "GO":
        v_raw, v_part = [], []
        for t, ids in ids_by_task.items():
            s = rank([inc[(obs, Y)][i][0] for i in ids]); y = np.array([inc[(obs, Y)][i][1] for i in ids], float)
            conf = rank([A[Y][str(i)]["conf"] for i in ids])
            if y.std() == 0: continue
            v_raw.append(float(np.corrcoef(s, y)[0, 1])); v_part.append(pc(s, y, [conf]))
        out[obs] = (np.mean(v_raw), np.mean(v_part))
    return out
for Y in "GO":
    ids = {}
    for i, (_, _, t) in inc[("G", Y)].items():
        ids.setdefault(t, []).append(i)
    est = stat(Y, ids)
    rng = np.random.default_rng(0); bs = []
    for _ in range(1000):
        smp = {t: list(rng.choice(v, len(v))) for t, v in ids.items()}
        o = stat(Y, smp); bs.append((o["G"][0] - o["O"][0], o["G"][1] - o["O"][1]))
    bs = np.array(bs)
    print(f"target {Y}: point-biserial r(score, correct), macro over tasks")
    for obs in "GO":
        print(f"   observer {obs}: raw {est[obs][0]:+.3f}   controlling target's own confidence {est[obs][1]:+.3f}")
    print(f"   self - other: raw {est['G'][0]-est['O'][0] if Y=='G' else est['O'][0]-est['G'][0]:+.3f}"
          f"   partial {est['G'][1]-est['O'][1] if Y=='G' else est['O'][1]-est['G'][1]:+.3f}"
          f"   CI(G-O raw) {np.quantile(bs[:,0],[.025,.975]).round(3)}  CI(G-O partial) {np.quantile(bs[:,1],[.025,.975]).round(3)}")
