#!/usr/bin/env python3
"""Analysis for protocol L2 (numpy only).  python l2_analyse.py <run_dir>"""
import json
import sys
from pathlib import Path

import numpy as np

from l1_analyse import OTHER, OWN, auroc, ci

B = 2000
QS = ("K", "KM", "T", "O", "REV", "Knote", "Kother")


def side(d, lo_label, hi_label):
    return hi_label if d[0] > 0 else lo_label if d[1] < 0 else "unclear"


def analyse_domain(R, dom):
    own, oth = OWN[dom], OTHER[dom]
    g = lambda rs, c, k: np.array([r["c"][c][k] for r in rs], float)
    real = [r for r in R if r["family"] == dom and r["real"]]
    inv = [r for r in R if r["family"] == dom and not r["real"]]
    ic = [r for r in real if r["c"]["INTACT"]["correct"]]
    rng = np.random.default_rng(0)
    iR, iV = rng.integers(0, len(ic), (B, len(ic))), rng.integers(0, len(inv), (B, len(inv)))
    out = {"n": {"real": len(ic), "invented": len(inv)}, "recall": {c: float(g(real, c, "correct").mean()) for c in R[0]["c"]}, "q": {}}
    Ab, Db = {}, {}
    for k in QS:
        z = g(ic, "INTACT", k), g(inv, "INTACT", k)
        S, Sb = z[0].mean() - z[1].mean(), z[0][iR].mean(1) - z[1][iV].mean(1)
        d = g(ic, own, k) - g(ic, oth, k)
        Db[k], Ab[k] = d[iR].mean(1), -d[iR].mean(1) / Sb
        out["q"][k] = {"S": float(S), "auroc": auroc(z[0], z[1]), "shift": float(d.mean()), "shift_ci": ci(Db[k]), "A": float(-d.mean() / S), "A_ci": ci(Ab[k]),
                       "yes": {c: float((g(ic, c, k) > 0).mean()) for c in ("INTACT", own, oth)}, "yes_invented": {c: float((g(inv, c, k) > 0).mean()) for c in ("INTACT", own)},
                       "random_shift": float((g(ic, "RAND-" + own[0], k) - g(ic, "INTACT", k)).mean())}
    q = out["q"]
    A = {"A0": {"ok": q["K"]["A_ci"][0] > 0.1, "valid": q["K"]["auroc"] >= 0.8}}
    for t, k in (("A1", "T"), ("A2", "O")):
        d = ci(Ab[k] - Ab["K"] / 2)
        A[t] = {"diff_ci": d, "valid": q[k]["auroc"] >= 0.8, "verdict": side(d, "not affected like the claim", "affected like the claim")}
    rho = Db["Knote"] / Db["K"]
    r = ci(rho)
    A["A3"] = {"rho": q["Knote"]["shift"] / q["K"]["shift"], "rho_ci": r, "note_recall_cut": float(g(ic, own, "note_correct").mean()),
               "auroc_note_vs_other_invented": auroc(g(inv, "INTACT", "Knote"), g(inv, "INTACT", "Kother")),
               "verdict": "restored" if r[1] < 0.25 else "persists" if r[0] > 0.5 else "partial"}
    A["A3"]["valid"] = A["A3"]["note_recall_cut"] >= 0.9 and A["A3"]["auroc_note_vs_other_invented"] >= 0.8
    A["A4"] = {"valid": 1 - q["REV"]["auroc"] >= 0.8, "verdict": side(q["REV"]["shift_ci"], "drift to No", "doubt about content")}
    out["A"] = A
    te = [r for r in ic if r["half"] == "test"]
    iT, base = rng.integers(0, len(te), (B, len(te))), {}
    allte = [r for r in real if r["half"] == "test"]
    other_te = [r for r in R if r["family"] != dom and r["real"] and r["half"] == "test"]
    P = {}
    for name in (own, "RO-" + own[0], "CO-" + own[0]):
        e = {"recall_rel": float(g(allte, name, "correct").mean() / g(allte, "INTACT", "correct").mean()),
             "other_recall_rel": float(g(other_te, name, "correct").mean() / g(other_te, "INTACT", "correct").mean())}
        for k in ("K", "KM", "T"):
            z = g(ic, "INTACT", k).mean() - g(inv, "INTACT", k).mean()
            d = -(g(te, name, k) - g(te, "INTACT", k)) / z
            e["D_" + k], base[name, k] = float(d.mean()), d[iT].mean(1)
        P[name] = e
    out["B"] = P
    ro, co = P["RO-" + own[0]], P["CO-" + own[0]]
    for k in ("K", "KM"):
        d = ci(base["RO-" + own[0], k] - base[own, k] / 2)
        ro["half_diff_ci_" + k], ro["verdict_" + k] = d, side(d, "needs the claim neurons", "follows the loss")
    ro["valid"] = ro["recall_rel"] <= 0.7 and ro["other_recall_rel"] >= 0.9
    co["claim_removed_facts_kept"] = co["recall_rel"] >= 0.9 and co["D_K"] >= P[own]["D_K"] / 2
    v = "unresolved"
    if A["A0"]["ok"] and A["A0"]["valid"] and ro["valid"]:
        if ro["verdict_K"] == "needs the claim neurons":
            v = "signal cut supported"
        elif ro["verdict_K"] == "follows the loss" and A["A1"]["valid"] and A["A1"]["verdict"] == "not affected like the claim" and A["A3"]["valid"] and A["A3"]["verdict"] != "persists":
            v = "noticing supported"
    out["overall"] = v
    return out


def analyse(R):
    return json.loads(json.dumps({d: analyse_domain(R, d) for d in OWN}, default=lambda o: o.item()))


if __name__ == "__main__":
    print(json.dumps(analyse([json.loads(l) for l in open(Path(sys.argv[1]) / "items.jsonl", encoding="utf-8")]), indent=1))
