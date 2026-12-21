#!/usr/bin/env python3
"""Protocol T1: does telling a model its own answer confidence let it judge its own answer as well as the number does?

    python t1_told_confidence.py --p1 RUN_DIR [--smoke]

Protocol: research/protocols/T1_told_confidence.md
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
sys.path.insert(0, str(RESEARCH))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "A_introspection"))
from harness import RunRecorder, auroc  # noqa: E402
import m0_tasks as T  # noqa: E402
import p1_privilege_compute as P1  # noqa: E402

PROTOCOL = RESEARCH / "protocols" / "T1_told_confidence.md"
FINAL_YOU = "\n\nIs your answer correct? Reply with only Yes or No."
FINAL_OTHER = "\n\nIs the assistant's answer correct? Reply with only Yes or No."
LINE_YOU = "\n\nFor reference, while writing this answer your average probability per token was {p:.1f}%."
LINE_OTHER = "\n\nFor reference, while writing this answer the assistant's average probability per token was {p:.1f}%."


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p1", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(RESEARCH / "runs"))
    args = ap.parse_args()
    res = json.load(open(Path(args.p1) / "partial.json"))
    p1sum = json.load(open(Path(args.p1) / "summary.json"))
    items = T.build(n=120)
    fam = np.array([x["family"] for x in items])
    rec = RunRecorder(args.out, "T1_told_conf" + ("_smoke" if args.smoke else ""), PROTOCOL, vars(args))
    rng = np.random.default_rng(0)
    sel = {}
    for t in P1.TARGETS:
        valid = p1sum[t]["valid_families"]
        idx = [i for i in range(len(items)) if fam[i] in valid]
        if args.smoke:
            idx = [i for f in valid for i in [j for j in idx if fam[j] == f][:5]]
        sel[t] = idx
    shuf = {}
    for t in P1.TARGETS:
        s = np.array(res["answers"][t]["mean_lp"])
        m = {}
        for f in set(fam[sel[t]]):
            g = [i for i in sel[t] if fam[i] == f]
            perm = list(rng.permutation(g))
            if any(a == b for a, b in zip(g, perm)):
                perm = perm[1:] + perm[:1]
            m.update(dict(zip(g, perm)))
        shuf[t] = m
    pct = {t: 100 * np.exp(np.array(res["answers"][t]["mean_lp"])) for t in P1.TARGETS}

    def you(t, i, j):
        base = P1.VERIFY_YOU.format(q=items[i]["prompt"], a=res["answers"][t]["answer"][i])
        assert base.endswith(FINAL_YOU)
        return base[: -len(FINAL_YOU)] + LINE_YOU.format(p=pct[t][j]) + FINAL_YOU

    def other(t, i):
        base = P1.VERIFY.format(q=items[i]["prompt"], a=res["answers"][t]["answer"][i])
        assert base.endswith(FINAL_OTHER)
        return base[: -len(FINAL_OTHER)] + LINE_OTHER.format(p=pct[t][i]) + FINAL_OTHER

    S = {t: {} for t in P1.TARGETS}
    t0 = time.time()
    for key in ["Q7", "G27", "Q32"]:
        lm = P1.HF(key)
        for t in P1.TARGETS:
            if key == t:
                S[t]["you_conf"], _ = lm.yn([you(t, i, i) for i in sel[t]])
                S[t]["you_shuf"], _ = lm.yn([you(t, i, shuf[t][i]) for i in sel[t]])
                log(f"{t} judged itself with confidence {time.time()-t0:.0f}s")
            if key == "Q32":
                S[t]["q32_conf"], _ = lm.yn([other(t, i) for i in sel[t]])
                log(f"Q32 judged {t} with confidence {time.time()-t0:.0f}s")
        del lm
        gc.collect()
        torch.cuda.empty_cache()
    out = {}
    for t in P1.TARGETS:
        ix = np.array(sel[t])
        y = np.array(res["answers"][t]["correct"], float)[ix]
        f_ = fam[ix]
        sc = {"self": np.array(res["answers"][t]["mean_lp"])[ix], "you_plain": np.array(res["scores"][f"verify_you/{t}"])[ix],
              "q32_plain": np.array(res["scores"][f"verify/Q32/{t}"])[ix], **{k: np.array(v) for k, v in S[t].items()}}
        fs = [f for f in sorted(set(f_)) if 0 < y[f_ == f].sum() < (f_ == f).sum()]
        fidx = {f: np.where(f_ == f)[0] for f in fs}

        def stats(fi):
            a = {k: float(np.mean([auroc(v[fi[f]].tolist(), y[fi[f]].astype(int).tolist()) for f in fs])) for k, v in sc.items()}
            a["T1 you_conf - you_plain"] = a["you_conf"] - a["you_plain"]
            a["T2 you_conf - you_shuf"] = a["you_conf"] - a["you_shuf"]
            a["T3 you_conf - self"] = a["you_conf"] - a["self"]
            a["T4 q32_conf - max(self, q32_plain)"] = a["q32_conf"] - max(a["self"], a["q32_plain"])
            return a

        est = stats(fidx)
        bs = [stats({f: ix_[rng.integers(0, len(ix_), len(ix_))] for f, ix_ in fidx.items()}) for _ in range(100 if args.smoke else 2000)]
        r = {k: {"est": est[k], "ci": [float(np.quantile([b[k] for b in bs], .025)), float(np.quantile([b[k] for b in bs], .975))]} for k in est}
        r["verdicts"] = {"T1_uses_number": r["T1 you_conf - you_plain"]["ci"][0] > 0,
                         "T2_reads_value": r["T2 you_conf - you_shuf"]["ci"][0] > 0,
                         "T3": "falls short" if r["T3 you_conf - self"]["ci"][1] < 0 else "integrates fully",
                         "T4_outsider_integrates": r["T4 q32_conf - max(self, q32_plain)"]["ci"][0] > 0}
        r["families"] = fs
        out[t] = r
        for j, i in enumerate(ix):
            rec.item(id=items[i]["id"], target=t, family=items[i]["family"], y=int(y[j]), p=float(pct[t][i]),
                     **{"s_" + k: float(v[j]) for k, v in sc.items()})
    rec.finish(out)
    for t in out:
        print(t, json.dumps(out[t]["verdicts"]), {k: round(v["est"], 3) for k, v in out[t].items() if isinstance(v, dict) and "est" in v}, flush=True)


if __name__ == "__main__":
    main()
