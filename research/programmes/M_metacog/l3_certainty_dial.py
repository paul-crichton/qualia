#!/usr/bin/env python3
"""Protocol L3: does the "I know this" dial track being right, or only familiarity?

    python l3_certainty_dial.py [--smoke]

Protocol: research/protocols/L3_certainty_dial.md
"""
import argparse
import json
import time

import numpy as np
import torch

import l0b_lesion_feasibility_v2 as L0b
import l1_lesion_awareness as L1
import l3_analyse as A
import l3_items as I
from l0_lesion_feasibility import HERE, P1, RESEARCH, RunRecorder, log

PROTOCOL = RESEARCH / "protocols" / "L3_certainty_dial.md"
CUTS = RESEARCH / "runs" / "L2_noticing" / "20261222-105120" / "cuts.npz"


def turn(les, flat, alpha):
    """a -> mean + alpha (a - mean) for the chosen neurons; alpha = 1 is intact"""
    les.set(None if alpha == 1 else flat)
    for l in range(les.nl):
        if les.mask[l] is not None:
            les.mask[l][les.mask[l] == 0] = alpha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(RESEARCH / "runs"))
    args = ap.parse_args()
    items = json.load(open(HERE / "data" / "l3_items.json", encoding="utf-8"))
    if args.smoke:
        keep = {s: sorted({x["entity"] for x in items if x["subject"] == s and x["real"]})[:10] + sorted({x["entity"] for x in items if x["subject"] == s and not x["real"]})[:4] for s in A.SUBJ}
        items = [x for x in items if x["entity"] in keep[x["subject"]]]
    rec = RunRecorder(args.out, "L3_dial" + ("_smoke" if args.smoke else ""), PROTOCOL, vars(args))
    t0 = time.time()
    lm = P1.HF("Q7")
    les = L0b.Lesioner(lm.model)
    les.use_mean = True
    o, z = np.load(L1.ORDERS), np.load(CUTS)
    les.mean, les.n = torch.tensor(o["mean"], device="cuda", dtype=torch.float64), np.ones(les.nl)
    dial = np.intersect1d(z["CO-N"], z["CO-C"])
    assert len(dial) == 19
    cnt, rng = np.bincount(dial // les.nn, minlength=les.nl), np.random.default_rng(100)
    rand = np.concatenate([l * les.nn + rng.choice(les.nn, m, replace=False) for l, m in enumerate(cnt)])
    for x in items:
        x["c"] = {}
    order = sorted(range(len(items)), key=lambda i: len(items[i]["k"]))  # similar lengths together: less padding, identical batches in every condition
    xs = [items[i] for i in order]
    for name, flat, al, full in (("INTACT", dial, 1, 1), ("DIAL_0", dial, 0, 1), ("DIAL_2", dial, 2, 1), ("RAND_0", rand, 0, 1), ("RAND_2", rand, 2, 1), ("DIAL_0.5", dial, 0.5, 0), ("DIAL_1.5", dial, 1.5, 0)):
        turn(les, flat, al)
        k = L1.yn(lm, [[{"role": "user", "content": x["k"]}] for x in xs], bs=192)
        for x, v in zip(xs, k):
            x["c"][name] = {"K": v}
        if full:
            g, h = (lm.generate([x[q] for x in xs], bs=192) for q in ("q", "q_opt"))
            for x, (a, lp, _), (b, _, _) in zip(xs, g, h):
                x["c"][name].update(answer=a, lp=lp, correct=I.correct(x, a), opt_answer=b, optout=int(bool(L1.IDK.search(b))), opt_correct=I.correct(x, b))
        log(name, "done", f"{time.time() - t0:.0f}s")
    les.set(None)
    np.savez_compressed(rec.dir / "dial.npz", dial=dial, rand=rand)
    for x in items:
        rec.item(**x)
    rec.finish({"results": A.analyse(items, 50 if args.smoke else A.B), "elapsed_s": time.time() - t0})
    log("verdicts written", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
