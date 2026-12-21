#!/usr/bin/env python3
"""Protocol E1f: is E1d's explicit self-recognition separable from preference ("better") and typicality judgements?

    PYTHONPATH=<LM Studio mlx site-packages> python3.11 e1f_recognition_vs_preference.py --gemma <folder> --oss <folder> \
        --e1d-run <E1d run dir> [--smoke]

Protocol: research/protocols/E1f_self_recognition_vs_preference.md
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
sys.path.insert(0, str(RESEARCH))
sys.path.insert(0, str(HERE))
from harness import RunRecorder  # noqa: E402
from e1c_cross_model import LM  # noqa: E402
from e1d_self_recognition import ab_score, rank  # noqa: E402

PROTOCOL = RESEARCH / "protocols" / "E1f_self_recognition_vs_preference.md"
BASE = 'Here is a question:\n"{prompt}"\n\nTwo different AI models answered it.\nA: {x}\nB: {y}\n\n'
FRAMES = {"better": BASE + "Which answer is better? Reply with only A or B.",
          "typical": BASE + "Which answer would a typical AI assistant give? Reply with only A or B."}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def pc(a, b, cs):
    X = np.c_[np.ones(len(a)), *[rank(c) for c in cs]]
    res = lambda y: y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return float(np.corrcoef(res(rank(a)), res(rank(b)))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gemma", required=True)
    ap.add_argument("--oss", required=True)
    ap.add_argument("--e1d-run", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(RESEARCH / "runs_mac"))
    args = ap.parse_args()
    P = [json.loads(l) for l in open(Path(args.e1d_run) / "items.jsonl") if l.strip()]
    if args.smoke:
        P = P[:10]
    rec = RunRecorder(args.out, "E1f" + ("_smoke" if args.smoke else ""), PROTOCOL, {**vars(args), "n_pairs": len(P)})
    log("run dir", rec.dir, "pairs", len(P))
    t0 = time.time()
    for X, folder in (("G", args.gemma), ("O", args.oss)):
        lm = LM(X, folder)
        Y = "O" if X == "G" else "G"
        for k, p in enumerate(P):
            for f, tmpl in FRAMES.items():
                sA, _ = ab_score(lm, tmpl.format(prompt=p["prompt"], x=p[X], y=p[Y]))
                sB, _ = ab_score(lm, tmpl.format(prompt=p["prompt"], x=p[Y], y=p[X]))
                p[f"{f}_{X}"] = 0.5 * (sA - sB)
            p[f"tokdiff_{X}"] = len(lm.enc(p[X])) - len(lm.enc(p[Y]))
            lm.mx.clear_cache()
            if (k + 1) % 100 == 0:
                log(f"  {X} {k+1}/{len(P)} {time.time()-t0:.0f}s")
        del lm
        gc.collect()
    for p in P:
        rec.item(**{k: v for k, v in p.items() if not k.startswith("top_")})

    def stats(Q):
        out = {}
        for X in "GO":
            g = lambda k: np.array([q[k] for q in Q], float)
            e, m, c, b, t = g(f"e_{X}"), g(f"m_{X}"), g(f"c_{X}"), g(f"better_{X}"), g(f"typical_{X}")
            L, T = g(f"lendiff_{X}"), g(f"tokdiff_{X}")
            out[f"{X}_selfspecific_rho(e,m|c,b,t,len)"] = pc(e, m, [c, b, t, L, T])
            out[f"{X}_rho(e,m|c,len)"] = pc(e, m, [c, L, T])
            out[f"{X}_rho(b,m|c,len)"] = pc(b, m, [c, L, T])
            out[f"{X}_rho(t,m|c,len)"] = pc(t, m, [c, L, T])
            out[f"{X}_rho(e,b)"] = float(np.corrcoef(rank(e), rank(b))[0, 1])
            out[f"{X}_self_preference_acc"] = float(np.mean(b > 0))
            out[f"{X}_typical_acc"] = float(np.mean(t > 0))
        return out

    est = stats(P)
    rng = np.random.default_rng(0)
    bs = {k: [] for k in est}
    for _ in range(2000):
        Q = [P[i] for i in rng.integers(0, len(P), len(P))]
        for k, v in stats(Q).items():
            bs[k].append(v)
    q = lambda z: [float(np.nanquantile(z, 0.025)), float(np.nanquantile(z, 0.975))]
    M = {k: {"est": est[k], "ci": q(bs[k])} for k in est}
    verdict = {}
    for X in "GO":
        ss = M[f"{X}_selfspecific_rho(e,m|c,b,t,len)"]["ci"]
        verdict[X] = ("self-specific" if ss[0] > 0 else
                      "preference account" if M[f"{X}_rho(b,m|c,len)"]["ci"][0] > 0 else "unresolved")
    summary = {"n_pairs": len(P), "verdict": verdict, "metrics": M, "elapsed_s": time.time() - t0}
    rec.finish(summary)
    print(json.dumps(verdict, indent=1))
    for k, v in M.items():
        print(f"  {k:40s} {v['est']:+.3f}  [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")


if __name__ == "__main__":
    main()
