import json, sys, numpy as np
sys.path.insert(0, "/Users/paulcrichton/Qualia/research/programmes/E_self_access")
from e1d_self_recognition import rank
from transformers import AutoTokenizer
P = [json.loads(l) for l in open(sys.argv[1] + "/items.jsonl")]
tg = AutoTokenizer.from_pretrained("/private/tmp/claude-501/s/982243999472/scratchpad/gemma-e2b")
to = AutoTokenizer.from_pretrained("/Users/paulcrichton/.lmstudio/models/mlx-community/gpt-oss-20b-MXFP4-Q8")
nt = {"G": lambda s: len(tg.encode(s.strip(), add_special_tokens=False)), "O": lambda s: len(to.encode(s.strip(), add_special_tokens=False))}
F = {}
for X in "GO":
    Y = "O" if X == "G" else "G"
    F[X] = {
        "e": np.array([p[f"e_{X}"] for p in P]), "m": np.array([p[f"m_{X}"] for p in P]), "c": np.array([p[f"c_{X}"] for p in P]),
        "L": np.array([p[f"lendiff_{X}"] for p in P], float),
        "T": np.array([nt[X](p[X]) - nt[X](p[Y]) for p in P], float),
        "mn": np.array([p[f"lp_{X}_of_{X}"] / nt[X](p[X]) - p[f"lp_{X}_of_{Y}"] / nt[X](p[Y]) for p in P]),
        "cn": np.array([p[f"lp_{Y}_of_{X}"] / nt[Y](p[X]) - p[f"lp_{Y}_of_{Y}"] / nt[Y](p[Y]) for p in P]),
    }
def pc(e, m, cs):
    X = np.c_[np.ones(len(e)), *[rank(c) for c in cs]]
    res = lambda y: y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return float(np.corrcoef(res(rank(e)), res(rank(m)))[0, 1])
rng = np.random.default_rng(0); B = [rng.integers(0, len(P), len(P)) for _ in range(1000)]
def boot(X, a, b, cs):
    f = F[X]; est = pc(f[a], f[b], [f[c] for c in cs])
    v = [pc(f[a][i], f[b][i], [f[c][i] for c in cs]) for i in B]
    return round(est, 3), np.quantile(v, [.025, .975]).round(3).tolist()
for X in "GO":
    f = F[X]
    print(X, "pre-reg partial(e, m | c)                 ", boot(X, "e", "m", ["c"]))
    print(X, "partial(e, m | c, chars, tokens)          ", boot(X, "e", "m", ["c", "L", "T"]))
    print(X, "partial(e, m_per_tok | c_per_tok, chars, toks)", boot(X, "e", "mn", ["cn", "L", "T"]))
    print(X, "rho(m, chars)", round(float(np.corrcoef(rank(f["m"]), rank(f["L"]))[0, 1]), 3),
          "| explicit acc: equal length", round(float(np.mean(f["e"][f["L"] == 0] > 0)), 3), "n", int((f["L"] == 0).sum()),
          "own shorter", round(float(np.mean(f["e"][f["L"] < 0] > 0)), 3), "n", int((f["L"] < 0).sum()),
          "own longer", round(float(np.mean(f["e"][f["L"] > 0] > 0)), 3), "n", int((f["L"] > 0).sum()))
