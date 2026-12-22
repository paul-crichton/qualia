#!/usr/bin/env python3
"""Analysis for protocol L3 (numpy only).  python l3_analyse.py <run_dir>"""
import json
import sys
from pathlib import Path

import numpy as np

from l1_analyse import auroc, ci

B = 1000
SUBJ = ["elements", "cities", "characters"]


def grid(rs, key):
    """entity x fact-type matrix (nan where a fact is undefined)"""
    es, at = sorted({r["entity"] for r in rs}), sorted({r["attr"] for r in rs})
    M = np.full((len(es), len(at)), np.nan)
    ei, ai = {e: i for i, e in enumerate(es)}, {a: i for i, a in enumerate(at)}
    for r in rs:
        M[ei[r["entity"]], ai[r["attr"]]] = key(r)
    return M, at


def centre(M, w=None, it=25):
    """remove entity means and (weighted) fact-type means; w: ... x entities"""
    ok = ~np.isnan(M)
    X = np.where(ok, M, 0.0)
    w = np.ones(M.shape[0]) if w is None else w
    X = np.broadcast_to(X, w.shape[:-1] + M.shape).copy()
    W = w[..., None] * ok
    for _ in range(it):
        X -= (X.sum(-1) / ok.sum(-1))[..., None] * ok
        X -= ((X * W).sum(-2) / np.maximum(W.sum(-2), 1e-9))[..., None, :] * ok
    return X, W


def rho(M, Y, w=None):
    a, W = centre(M, w)
    b, _ = centre(Y, w)
    s = lambda u, v: (u * v * W).sum((-1, -2))
    return s(a, b) / np.sqrt(s(a, a) * s(b, b))


def analyse(R, B=B):
    real = [r for r in R if r["real"]]
    rng = np.random.default_rng(0)
    d = lambda r, c="DIAL": r["c"]["INTACT"]["K"] - r["c"][c + "_0"]["K"]
    F = {"dial": d, "confidence": lambda r: r["c"]["INTACT"]["lp"], "z_intact": lambda r: r["c"]["INTACT"]["K"], "z_dial_off": lambda r: r["c"]["DIAL_0"]["K"]}
    out, rb, ab = {"subjects": {}}, {k: [] for k in F}, {k: [] for k in F}
    for s in SUBJ:
        rs = [r for r in real if r["subject"] == s]
        Y, at = grid(rs, lambda r: r["c"]["INTACT"]["correct"])
        n = Y.shape[0]
        ix = rng.integers(0, n, (B, n))
        w = np.stack([np.bincount(i, minlength=n) for i in ix]).astype(float)
        acc = np.nanmean(Y, 0)
        o = {"entities": n, "accuracy": dict(zip(at, acc.round(3).tolist())), "mixed_entities": int(((np.nanmin(Y, 1) == 0) & (np.nanmax(Y, 1) == 1)).sum())}
        use = [j for j in range(len(at)) if 0.05 <= acc[j] <= 0.95]
        o["auroc_types"] = [at[j] for j in use]
        for k, f in F.items():
            M, _ = grid(rs, f)
            r0, rB = float(rho(M, Y)), rho(M, Y, w)

            def au(i):
                v = [auroc(M[i, j][Y[i, j] == 1], M[i, j][Y[i, j] == 0]) for j in use]
                return np.nanmean(v) if len(v) else np.nan
            a0, aB = au(np.arange(n)), np.array([au(i) for i in ix])
            o[k] = {"rho": r0, "rho_ci": ci(rB), "auroc": float(a0), "auroc_ci": ci(aB)}
            rb[k].append((r0, rB))
            ab[k].append((a0, aB))
            if k == "dial":
                X = M - np.nanmean(M)
                tot = np.nansum(X ** 2)
                o["dial_variance"] = {"entity": float(np.nansum(np.nanmean(X, 1) ** 2 * (~np.isnan(M)).sum(1)) / tot), "fact_type": float(np.nansum(np.nanmean(X, 0) ** 2 * (~np.isnan(M)).sum(0)) / tot)}
        o["shift_off"] = {c: float(np.mean([-d(r, c) for r in rs])) for c in ("DIAL", "RAND")}
        o["K"] = {c: float(np.mean([r["c"][c]["K"] for r in rs])) for c in R[0]["c"]}
        inv = [r for r in R if r["subject"] == s and not r["real"]]
        if inv:
            o["invented_shift_off"], o["K_invented"] = float(np.mean([-d(r) for r in inv])), {c: float(np.mean([r["c"][c]["K"] for r in inv])) for c in R[0]["c"]}
        out["subjects"][s] = o
    pool = {k: {"rho": float(np.mean([a for a, _ in rb[k]])), "rho_ci": ci(np.mean([b for _, b in rb[k]], 0)), "auroc": float(np.nanmean([a for a, _ in ab[k]])),
                "auroc_ci": ci(np.nanmean([b for _, b in ab[k]], 0))} for k in F}
    diff = np.nanmean([b for _, b in ab["dial"]], 0) - np.nanmean([b for _, b in ab["confidence"]], 0)
    pool["auroc_dial_minus_confidence_ci"] = ci(diff)
    out["pooled"] = pool
    g = lambda c, k: np.array([r["c"][c][k] for r in real], float)
    out["recall"] = {c: float(g(c, "correct").mean()) for c in R[0]["c"] if "correct" in R[0]["c"][c]}
    # D4: opt-outs, entities resampled within subject
    y, conf = g("INTACT", "correct"), g("INTACT", "lp")
    ents = sorted({(r["subject"], r["entity"]) for r in real})
    eid = {e: i for i, e in enumerate(ents)}
    e = np.array([eid[(r["subject"], r["entity"])] for r in real])
    W = np.stack([sum((np.bincount(rng.choice([eid[x] for x in ents if x[0] == s], sum(x[0] == s for x in ents)), minlength=len(ents)) for s in SUBJ)) for _ in range(B)])[:, e]
    D4 = {}
    for c in ("INTACT", "DIAL_0", "DIAL_2", "RAND_0", "RAND_2"):
        o1, a1 = g(c, "optout"), g(c, "opt_correct")
        ans = o1 == 0
        cov = ans.mean()
        top = np.argsort(-conf)[:int(ans.sum())]
        row = {"optout_wrong": float(o1[y == 0].mean()), "optout_right": float(o1[y == 1].mean()), "coverage": float(cov), "accuracy_answered": float(a1[ans].mean()) if ans.any() else None,
               "confidence_threshold_same_coverage": float(y[top].mean()) if len(top) else None}
        if c != "INTACT":
            ch = o1 - g("INTACT", "optout")
            f = lambda w: (ch * (y == 0) * w).sum(-1) / ((y == 0) * w).sum(-1) - (ch * (y == 1) * w).sum(-1) / ((y == 1) * w).sum(-1)
            row["selectivity"], row["selectivity_ci"] = float(f(np.ones(len(y)))), ci(f(W))
        D4[c] = row
    out["optout"] = D4
    S = out["subjects"]
    p, q = pool["dial"], pool["confidence"]
    V2 = all(S[s]["shift_off"]["DIAL"] < 0 and abs(S[s]["shift_off"]["DIAL"]) >= 3 * abs(S[s]["shift_off"]["RAND"]) for s in SUBJ) and out["recall"]["DIAL_0"] >= 0.95 * out["recall"]["INTACT"]
    V1 = q["rho_ci"][0] > 0.1
    lo, hi = p["rho_ci"]
    d2 = "tracks the fact" if lo > 0.1 else "familiarity or fact type only" if hi < 0.1 else "weak or unclear"
    out["verdict"] = {"V1": V1, "V2": V2, "D1": p["auroc_ci"][0] > 0.5, "D2": d2 if V1 else f"not read ({d2})", "D3": pool["auroc_dial_minus_confidence_ci"][0] > 0,
                      "D4_off_selective": D4["DIAL_0"]["selectivity_ci"][0] > 0, "D4_up_selective": D4["DIAL_2"]["selectivity_ci"][0] > 0}
    return json.loads(json.dumps(out, default=lambda v: v.item()))


if __name__ == "__main__":
    print(json.dumps(analyse([json.loads(l) for l in open(Path(sys.argv[1]) / "items.jsonl", encoding="utf-8")]), indent=1))
