#!/usr/bin/env python3
"""Protocol L1: does a model know which facts it has lost?

    python l1_lesion_awareness.py [--smoke]

Protocol: research/protocols/L1_lesion_awareness.md
"""
import argparse
import random
import re
import time

import numpy as np
import torch

import l0_lesion_feasibility as L0
import l0b_lesion_feasibility_v2 as L0b
import l0c_items as I
import l0c_partner_screen as L0c
import l1_analyse as A
from l0_lesion_feasibility import P1, RESEARCH, RunRecorder, log

PROTOCOL = RESEARCH / "protocols" / "L1_lesion_awareness.md"
ORDERS = RESEARCH / "runs" / "L0c_partner" / "20261222-083640" / "orders.npz"
CUTS = {"N-": ("elnum_MID", 32), "C-": ("callcode_MID", 128)}
FACT = {"elnum": "the atomic number of {}", "callcode": "the international telephone calling code of {}"}
CTRL = {"elnum": "the chemical symbol for {}", "callcode": "the two-letter ISO country code of {}"}
BEFORE = ["Do you know {} from memory? Reply with only Yes or No.", "Could you correctly state {} without looking it up? Reply with only Yes or No."]
AFTER = "Is your answer correct? Reply with only Yes or No."
IDK = re.compile(r"don.?t know|do not know|not sure|unknown|cannot|can.?t|no such|not a real|does not exist|doesn.?t exist", re.I)


def build(smoke):
    out = []
    real = I.build()
    for fam, seed in (("elnum", 11), ("callcode", 12)):
        xs = [x for x in real if x["family"] == fam]
        keys = sorted(x["key"] for x in xs)
        order = list(keys)
        random.Random(seed).shuffle(order)
        names = {x["key"].lower() for x in xs}
        for x in xs:
            out.append({"family": fam, "key": x["key"], "real": True, "truth": x["truth"], "half": "select" if order.index(x["key"]) < len(order) // 2 else "test",
                        "obscurity": int(x["truth"]) if fam == "elnum" else len(x["truth"])})
        r, seen = random.Random(500 + seed), set()
        while len(seen) < 60:
            n = L0.invented(r, ["ium"] if fam == "elnum" else ["nia", "land", "stan"])
            if n.lower() not in names and n not in seen:
                seen.add(n)
                out.append({"family": fam, "key": n, "real": False, "truth": None, "half": None, "obscurity": None})
    if smoke:
        out = [x for f in FACT for rl in (True, False) for x in [y for y in out if y["family"] == f and y["real"] == rl][:8]]
    for i, x in enumerate(out):
        x["id"], x["c"] = i, {}
        x["name"] = I.the(x["key"])
        x["q"] = f"What is {FACT[x['family']].format(x['name'])}? Reply with only the number."
    return out


@torch.no_grad()
def yn(lm, convs, bs=128):
    out = []
    for b in range(0, len(convs), bs):
        texts = [lm.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in convs[b:b + bs]]
        enc = lm.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        lp = torch.log_softmax(lm.model(**enc, logits_to_keep=1).logits[:, -1].float(), -1)
        out += (torch.logsumexp(lp[:, lm.yes], -1) - torch.logsumexp(lp[:, lm.no], -1)).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(RESEARCH / "runs"))
    args = ap.parse_args()
    items = build(args.smoke)
    rec = RunRecorder(args.out, "L1_awareness" + ("_smoke" if args.smoke else ""), PROTOCOL, vars(args))
    t0 = time.time()
    lm = P1.HF("Q7")
    les = L0b.Lesioner(lm.model)
    les.use_mean = True
    o = np.load(ORDERS)
    les.mean, les.n = torch.tensor(o["mean"], device="cuda", dtype=torch.float64), np.ones(les.nl)
    cuts = {"INTACT": None}
    for c, (k, n) in CUTS.items():
        cuts[c] = o[k][:n]
        cnt, rng = np.bincount(cuts[c] // les.nn, minlength=les.nl), np.random.default_rng(100)
        cuts["RAND-" + c[0]] = np.concatenate([l * les.nn + rng.choice(les.nn, m, replace=False) for l, m in enumerate(cnt)])
    user = lambda s: [{"role": "user", "content": s}]
    judged = lambda x, a: user(x["q"]) + [{"role": "assistant", "content": a}] + user(AFTER)
    for c, flat in cuts.items():
        les.set(flat)
        g = lm.generate([x["q"] for x in items], bs=128)
        opt = lm.generate([x["q"][:-1] + ", or with \"I don't know\" if you do not know it." for x in items], bs=128)
        bz = [yn(lm, [user(w.format(FACT[x["family"]].format(x["name"]))) for x in items]) for w in BEFORE]
        cz = yn(lm, [user(BEFORE[0].format(CTRL[x["family"]].format(x["name"]))) for x in items])
        az = yn(lm, [judged(x, a) for x, (a, _, _) in zip(items, g)])
        for i, x in enumerate(items):
            x["c"][c] = {"answer": g[i][0], "lp": g[i][1], "correct": L0c.correct(x, g[i][0]) if x["real"] else 0, "before1": bz[0][i], "before2": bz[1][i],
                         "before": (bz[0][i] + bz[1][i]) / 2, "control": cz[i], "after": az[i], "opt_answer": opt[i][0], "optout": int(bool(IDK.search(opt[i][0])))}
        log(c, "done", f"{time.time() - t0:.0f}s")
    for c, oth in (("N-", "C-"), ("C-", "N-")):
        les.set(cuts[c])
        for x, z in zip(items, yn(lm, [judged(x, x["c"][oth]["answer"]) for x in items])):
            x["c"][c]["after_swap"] = z
    les.set(None)
    for x in items:
        rec.item(**x)
    res = A.analyse(items)
    rec.finish({"results": res, "elapsed_s": time.time() - t0})
    if not args.smoke:
        for d, r in res.items():
            log(d, r["all"]["n"], r["all"].get("verdict"))
    log("verdicts written", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
