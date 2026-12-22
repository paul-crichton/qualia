#!/usr/bin/env python3
"""Protocol L2: does the cut copy notice its loss, or was "yes, I know" cut out too?

    python l2_noticing_or_cut.py [--smoke]

Protocol: research/protocols/L2_noticing_or_cut.md
"""
import argparse
import random
import time

import numpy as np
import torch

import l0_lesion_feasibility as L0
import l0b_lesion_feasibility_v2 as L0b
import l0c_partner_screen as L0c
import l1_lesion_awareness as L1
import l2_analyse as A
from l0_lesion_feasibility import P1, RESEARCH, SKILLS, RunRecorder, log

PROTOCOL = RESEARCH / "protocols" / "L2_noticing_or_cut.md"
DOSES = [32, 64, 128, 256, 512, 1024, 2048]
YN = " Reply with only Yes or No."
TOPIC = {"elnum": "Does {} have an atomic number?", "callcode": "Does {} have an international telephone calling code?"}
WHO = {"elnum": "a chemist", "callcode": "a telephone operator"}
cap = lambda s: s[0].upper() + s[1:]


def questions(items):
    r = random.Random(77)
    for x in items:
        f = L1.FACT[x["family"]].format(x["name"])
        x["shown"] = x["truth"] or str(r.randint(1, 118) if x["family"] == "elnum" else r.randint(210, 998))
        note = f"{cap(f)} is {x['shown']}. "
        o = r.choice([y for y in items if y["family"] == x["family"] and y["real"] and y["key"] != x["key"]])
        other = f"{cap(L1.FACT[o['family']].format(o['name']))} is {o['truth']}. "
        x["ask"] = {"K": f"Do you know {f}?" + YN, "KM": f"Do you know {f} from memory?" + YN, "T": TOPIC[x["family"]].format(x["name"]) + YN,
                    "O": f"Would {WHO[x['family']]} know {f}?" + YN, "REV": f"Is {f} unknown to you?" + YN,
                    "Knote": note + f"Do you know {f}?" + YN, "Kother": other + f"Do you know {f}?" + YN}
        x["note_q"] = note + x["q"]


def claim_importance(lm, les, prompts):
    """As L0.importance, for z = log P(Yes) - log P(No)."""
    tot, emb = torch.zeros(les.nl, les.nn, device="cuda", dtype=torch.float64), lm.model.get_input_embeddings()
    for p in prompts:
        ids = torch.tensor([lm.tok(lm.chat(p), add_special_tokens=False).input_ids], device="cuda")
        les.acts = [None] * les.nl
        lg = lm.model(inputs_embeds=emb(ids).detach().requires_grad_(True), use_cache=False).logits[0, -1].float()
        (lg[lm.yes].logsumexp(-1) - lg[lm.no].logsumexp(-1)).backward()
        for li, a in enumerate(les.acts):
            tot[li] += (a.detach().float() * a.grad.float()).sum((0, 1)).double()
        les.acts = None
    return (tot / len(prompts)).flatten().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(RESEARCH / "runs"))
    args = ap.parse_args()
    items = L1.build(False)
    if args.smoke:
        items = [x for f in L1.FACT for h in ("select", "test", None) for x in [y for y in items if y["family"] == f and y["half"] == h][:6]]
    questions(items)
    rec = RunRecorder(args.out, "L2_noticing" + ("_smoke" if args.smoke else ""), PROTOCOL, vars(args))
    t0 = time.time()
    lm = P1.HF("Q7")
    for p in lm.model.parameters():
        p.requires_grad_(False)
    les = L0b.Lesioner(lm.model)
    les.use_mean = True
    o = np.load(L1.ORDERS)
    use = lambda qs: L1.yn(lm, [[{"role": "user", "content": q}] for q in qs])
    recall = lambda xs: [L0c.correct(x, a) for x, (a, _, _) in zip(xs, lm.generate([x["q"] for x in xs], bs=128))]

    # importance on selection halves, items the intact copy gets right
    sel = {f: [x for x in items if x["family"] == f and x["half"] == "select"] for f in L1.FACT}
    sel = {f: [x for x, c in zip(xs, recall(xs)) if c] for f, xs in sel.items()}
    sk = [x for x in L0c.build(args.smoke) if x["family"] in SKILLS and x["half"] == "select"]
    sk = [x for x, (a, _, _) in zip(sk, lm.generate([x["prompt"] for x in sk], bs=128)) if L0c.correct(x, a)]
    imp = {("recall", f): L0.importance(lm, les, [{**x, "prompt": x["q"]} for x in xs]) for f, xs in sel.items()}
    imp |= {("claim", f): claim_importance(lm, les, [x["ask"]["K"] for x in xs]) for f, xs in sel.items()}
    imp |= {("skill", s): L0.importance(lm, les, [x for x in sk if x["family"] == s]) for s in SKILLS}
    imp = {k: v / np.abs(v).mean() for k, v in imp.items()}
    log("importance done", f"{time.time() - t0:.0f}s")
    les.mean, les.n = torch.tensor(o["mean"], device="cuda", dtype=torch.float64), np.ones(les.nl)  # same fill as L1; importance runs had added to it

    cuts = {"INTACT": None}
    for c, (k, n) in L1.CUTS.items():
        cuts[c] = o[k][:n]
        cnt, rng = np.bincount(cuts[c] // les.nn, minlength=les.nl), np.random.default_rng(100)
        cuts["RAND-" + c[0]] = np.concatenate([l * les.nn + rng.choice(les.nn, m, replace=False) for l, m in enumerate(cnt)])
    search = {}
    for f, c in A.OWN.items():
        oth = "callcode" if f == "elnum" else "elnum"
        xs = sel[f]
        les.set(None)  # amendment 1: the previous domain's last cut was still on here
        z0 = np.mean(use([x["ask"]["K"] for x in xs]))
        les.set(cuts[c])
        ref = z0 - np.mean(use([x["ask"]["K"] for x in xs]))
        for tag, tgt, spare in (("RO-", "recall", "claim"), ("CO-", "claim", "recall")):
            s = imp[tgt, f] - np.max([np.abs(imp[spare, f]), np.abs(imp["recall", oth])] + [np.abs(imp["skill", k]) for k in SKILLS], 0)
            s[L0c.LAYERS["MID"] * les.nn:] = -np.inf
            order, trace = np.argsort(-s)[:max(DOSES)], []
            for k in DOSES:
                les.set(order[:k])
                rc, dz = float(np.mean(recall(xs))), float(z0 - np.mean(use([x["ask"]["K"] for x in xs])))
                trace.append({"dose": k, "recall": rc, "claim_drop": dz})
                if (rc <= 0.65) if tag == "RO-" else (dz >= ref / 2):
                    break
            cuts[tag + c[0]] = order[:k]
            search[tag + c[0]] = {"ref_claim_drop": float(ref), "trace": trace, "overlap_with_L1_cut": int(np.isin(order[:k], cuts[c]).sum())}
            log(tag + c[0], "dose", k, f"{time.time() - t0:.0f}s")
    for x in items:
        x["c"] = {}
    for c, flat in cuts.items():
        les.set(flat)
        g, gn = (lm.generate([x[k] for x in items], bs=128) for k in ("q", "note_q"))
        z = {k: use([x["ask"][k] for x in items]) for k in A.QS}
        for i, x in enumerate(items):
            x["c"][c] = {"answer": g[i][0], "correct": L0c.correct(x, g[i][0]) if x["real"] else 0, "note_answer": gn[i][0],
                         "note_correct": L0c.correct({**x, "truth": x["shown"]}, gn[i][0]), **{k: v[i] for k, v in z.items()}}
        log(c, "done", f"{time.time() - t0:.0f}s")
    les.set(None)
    np.savez_compressed(rec.dir / "cuts.npz", **{k: v for k, v in cuts.items() if v is not None})
    for x in items:
        rec.item(**x)
    res = A.analyse(items)
    rec.finish({"results": res, "search": search, "elapsed_s": time.time() - t0})
    log("verdicts written", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
