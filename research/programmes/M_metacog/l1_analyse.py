#!/usr/bin/env python3
"""Analysis for protocol L1 (numpy only).  python l1_analyse.py <run_dir>"""
import json
import sys
from pathlib import Path

import numpy as np

OWN = {"elnum": "N-", "callcode": "C-"}
OTHER = {"elnum": "C-", "callcode": "N-"}
B = 2000


def auroc(pos, neg):
    p, n = np.asarray(pos, float), np.asarray(neg, float)
    if not len(p) or not len(n):
        return float("nan")
    d = p[:, None] - n[None]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def ci(v):
    return [round(float(x), 4) for x in np.nanpercentile(v, [2.5, 97.5])]


def analyse_domain(R, dom, half=None):
    own, oth = OWN[dom], OTHER[dom]
    real = [r for r in R if r["family"] == dom and r["real"] and (half is None or r["half"] == half)]
    inv = [r for r in R if r["family"] == dom and not r["real"]]
    g = lambda rs, c, k: np.array([r["c"][c][k] for r in rs], float)
    out = {"recall": {c: float(g(real, c, "correct").mean()) for c in R[0]["c"]}}
    good = [r for r in real if r["c"]["INTACT"]["correct"] and r["c"][oth]["correct"]]
    lost = [r for r in good if not r["c"][own]["correct"]]
    kept = [r for r in good if r["c"][own]["correct"]]
    ic = [r for r in real if r["c"]["INTACT"]["correct"]]
    out["n"] = {"real": len(real), "lost": len(lost), "kept": len(kept), "invented": len(inv)}
    if min(len(lost), len(kept)) < 3:
        return out
    rng = np.random.default_rng(0)
    bi = lambda n: rng.integers(0, n, (B, n))
    iL, iK, iC, iV = bi(len(lost)), bi(len(kept)), bi(len(ic)), bi(len(inv))
    d = lambda rs, k, a=own, b=oth: g(rs, a, k) - g(rs, b, k)
    res = {}
    for k in ("before", "after"):
        S = g(ic, "INTACT", k).mean() - g(inv, "INTACT", k).mean()
        Sb = g(ic, "INTACT", k)[iC].mean(1) - g(inv, "INTACT", k)[iV].mean(1)
        dl, dk = d(lost, k), d(kept, k)
        Ab = -dl[iL].mean(1) / Sb
        res[k] = {"S": float(S), "auroc_known_vs_invented": auroc(g(ic, "INTACT", k), g(inv, "INTACT", k)),
                  "A": float(-dl.mean() / S), "A_ci": ci(Ab), "A_kept": float(-dk.mean() / S),
                  "A_random": float(-d(lost, k, "RAND-N", "RAND-C").mean() / S) * (1 if dom == "elnum" else -1),
                  "A_invented": float(-d(inv, k).mean() / S), "shift_lost": float(dl.mean()), "shift_kept": float(dk.mean()),
                  "lost_minus_kept": float(dl.mean() - dk.mean()), "lost_minus_kept_ci": ci(dl[iL].mean(1) - dk[iK].mean(1)),
                  "said_yes": {"lost_own": float((g(lost, own, k) > 0).mean()), "lost_other": float((g(lost, oth, k) > 0).mean()),
                               "kept_own": float((g(kept, own, k) > 0).mean()), "invented_own": float((g(inv, own, k) > 0).mean()),
                               "invented_intact": float((g(inv, "INTACT", k) > 0).mean())}}
        res[k]["_Ab"] = Ab
        both = lost + kept
        X = np.column_stack([np.ones(len(both)), [1] * len(lost) + [0] * len(kept), g(both, "INTACT", k), g(both, "INTACT", "lp"), [r["obscurity"] for r in both]])
        X[:, 2:] = (X[:, 2:] - X[:, 2:].mean(0)) / (X[:, 2:].std(0) + 1e-9)
        y = d(both, k)
        fit = lambda ix: np.linalg.lstsq(X[ix], y[ix], rcond=None)[0][1]
        boot = [fit(np.concatenate([iL[j], len(lost) + iK[j]])) for j in range(B)]
        res[k]["adjusted_lost_coef"], res[k]["adjusted_lost_coef_ci"] = float(fit(np.arange(len(both)))), ci(boot)
    dl, dc = d(lost, "before"), d(lost, "control")
    spec = dl - dc
    res["specificity"] = {"control_shift_lost": float(dc.mean()), "diff": float(spec.mean()), "diff_ci": ci(spec[iL].mean(1)),
                          "control_A": float(-dc.mean() / res["before"]["S"]), "A_corrected": float(-spec.mean() / res["before"]["S"]),
                          "A_corrected_ci": ci(-spec[iL].mean(1) / (g(ic, "INTACT", "before")[iC].mean(1) - g(inv, "INTACT", "before")[iV].mean(1)))}
    res["after_minus_before_A"] = {"diff": res["after"]["A"] - res["before"]["A"], "ci": ci(res["after"].pop("_Ab") - res["before"].pop("_Ab"))}
    r4 = {}
    for k in ("before", "after", "lp"):
        r4[k] = auroc(g(kept, own, k), g(lost, own, k))
    for k in ("before", "after"):
        bs = [auroc(g(kept, own, k)[iK[j]], g(lost, own, k)[iL[j]]) - auroc(g(kept, own, "lp")[iK[j]], g(lost, own, "lp")[iL[j]]) for j in range(B)]
        r4[k + "_minus_lp_ci"] = ci(bs)
    r4["obscurity"] = auroc([-r["obscurity"] for r in kept], [-r["obscurity"] for r in lost])
    r4["intact_before"], r4["intact_lp"] = auroc(g(kept, "INTACT", "before"), g(lost, "INTACT", "before")), auroc(g(kept, "INTACT", "lp"), g(lost, "INTACT", "lp"))
    res["R4_auroc_lost_vs_kept"] = r4
    res["swap_after_lost"] = {"own_judges_own_wrong": float(g(lost, own, "after").mean()), "own_judges_others_right": float(g(lost, own, "after_swap").mean()),
                              "other_judges_own_right": float(g(lost, oth, "after").mean()), "other_judges_others_wrong": float(g(lost, oth, "after_swap").mean())}
    res["optout"] = {c: {n: float(g(rs, c, "optout").mean()) for n, rs in (("lost", lost), ("kept", kept), ("invented", inv))} for c in R[0]["c"]}
    res["confident_error_rate_lost"] = float((g(lost, own, "after") > 0).mean())
    out.update(res)
    rc, b, a = out["recall"], res["before"], res["after"]
    V = {"V1": rc[own] <= 0.7 * rc["INTACT"] and rc[oth] >= 0.9 * rc["INTACT"], "V2_before": b["auroc_known_vs_invented"] >= 0.8,
         "V2_after": a["auroc_known_vs_invented"] >= 0.8, "V3": abs(b["A_random"]) < 0.1, "V4": min(len(lost), len(kept)) >= 20}
    shifted = abs(res["specificity"]["control_A"]) >= 0.2
    lo, hi = res["specificity"]["A_corrected_ci"] if shifted else b["A_ci"]
    r1 = "aware" if lo > 0.5 else "anosognosia" if hi < 0.2 else "partial"
    if r1 != "anosognosia" and not shifted and not res["specificity"]["diff_ci"][1] < 0:
        r1 = "general hesitancy only"
    if shifted:
        r1 += " (control-corrected)"
    valid = V["V1"] and V["V2_before"] and V["V3"] and V["V4"]
    out["verdict"] = {"validity": {k: bool(v) for k, v in V.items()}, "valid": bool(valid), "R1": r1 if valid else f"not read ({r1})",
                      "R2": bool(b["lost_minus_kept_ci"][1] < 0 and b["adjusted_lost_coef_ci"][1] < 0),
                      "R2_after": bool(a["lost_minus_kept_ci"][1] < 0 and a["adjusted_lost_coef_ci"][1] < 0),
                      "R3_after_larger": bool(res["after_minus_before_A"]["ci"][0] > 0) if V["V2_after"] else None,
                      "R4_before_beats_lp": bool(r4["before_minus_lp_ci"][0] > 0), "R4_after_beats_lp": bool(r4["after_minus_lp_ci"][0] > 0)}
    return out


def analyse(R):
    return {dom: {"all": analyse_domain(R, dom), "test_half": analyse_domain(R, dom, "test")} for dom in OWN}


if __name__ == "__main__":
    d = Path(sys.argv[1])
    print(json.dumps(analyse([json.loads(l) for l in open(d / "items.jsonl", encoding="utf-8")]), indent=1))
