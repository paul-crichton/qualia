#!/usr/bin/env python3
"""Protocol L0b: cleaner MLP-neuron lesions (|control| penalty, layer range, mean ablation, well-formedness).

    python l0b_lesion_feasibility_v2.py [--smoke]

Protocol: research/protocols/L0b_lesion_feasibility_v2.md
"""
import argparse
import re
import time
import unicodedata

import numpy as np
import torch

import l0_lesion_feasibility as L0
from l0_lesion_feasibility import FACTS, SKILLS, P1, RESEARCH, RunRecorder, log

PROTOCOL = RESEARCH / "protocols" / "L0b_lesion_feasibility_v2.md"
DOSES = [32, 128, 512, 1024, 2048, 4096]
LAYERS = {"ALL": 28, "MID": 23}


def wellformed(x, a):
    if x["family"] == "elnum":
        return int(bool(re.fullmatch(r"\d{1,3}\.?", a.strip())))
    s = unicodedata.normalize("NFKD", a.strip()).encode("ascii", "ignore").decode() if all(ord(c) < 0x250 or c in "’‘" for c in a) else "?"
    return int(bool(re.fullmatch(r"[A-Za-z .'\-]{2,40}", s)))


class Lesioner(L0.Lesioner):
    """Adds mean ablation: masked neurons take self.fill (zero, or the mean over the selection prompts)."""

    def __init__(self, model):
        super().__init__(model)
        self.mean = torch.zeros(self.nl, self.nn, device="cuda", dtype=torch.float64)
        self.n = np.zeros(self.nl)
        self.use_mean = False

    def _hook(self, li):
        def hook(_m, args):
            x = args[0]
            if self.mask[li] is not None:
                m = self.mask[li].to(x.dtype)
                x = x * m
                if self.use_mean:
                    x = x + (self.mean[li] / self.n[li]).to(x.dtype) * (1 - m)
            if self.acts is not None:
                self.mean[li] += x.detach().float().sum((0, 1)).double()
                self.n[li] += x.shape[1]
                x.retain_grad()
                self.acts[li] = x
            return (x,)
        return hook


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(RESEARCH / "runs"))
    args = ap.parse_args()
    items = L0.build()
    doses = [128, 2048] if args.smoke else DOSES
    fams = FACTS + SKILLS
    if args.smoke:
        items = [x for f in fams for h in ("select", "test") for x in [y for y in items if y["family"] == f and y["half"] == h][:6]]
    rec = RunRecorder(args.out, "L0b_lesion" + ("_smoke" if args.smoke else ""), PROTOCOL, vars(args))
    t0 = time.time()
    lm = P1.HF("Q7")
    for p in lm.model.parameters():
        p.requires_grad_(False)
    les = Lesioner(lm.model)
    test = [x for x in items if x["half"] == "test"]
    run = lambda xs: [(a, L0.correct(x, a)) for x, (a, _, _) in zip(xs, lm.generate([x["prompt"] for x in xs], bs=96))]
    base = run(items)
    ok = {x["id"]: c for x, (_, c) in zip(items, base)}

    def score(r):
        acc = {f: float(np.mean([c for x, (_, c) in zip(test, r) if x["family"] == f])) for f in fams}
        wf = {f: float(np.mean([wellformed(x, a) for x, (a, _) in zip(test, r) if x["family"] == f])) for f in FACTS}
        return {"acc": acc, "wellformed": wf}

    intact = score([r for x, r in zip(items, base) if x["half"] == "test"])
    log("intact", intact)
    imp = {}
    for f in fams:
        v = L0.importance(lm, les, [x for x in items if x["family"] == f and x["half"] == "select" and ok[x["id"]]])
        imp[f] = v / np.abs(v).mean()
    log("importance done", f"{time.time() - t0:.0f}s")
    out = {x["id"]: {"intact": a} for x, (a, _) in zip(items, base)}
    table, verdict, orders = {}, {}, {}
    short = lambda s: " ".join(f"{f}={v:.2f}" for f, v in s["acc"].items()) + f" | wf {s['wellformed']['capital']:.2f}/{s['wellformed']['elnum']:.2f}"

    def lesion(name, flat, use_mean):
        les.use_mean = use_mean
        les.set(flat)
        r = run(test)
        les.set(None)
        for x, (a, _) in zip(test, r):
            out[x["id"]][name] = a
        table[name] = score(r)
        log(name, short(table[name]), f"{time.time() - t0:.0f}s")
        return table[name]

    rel = lambda s, f: s["acc"][f] / intact["acc"][f]
    for lname, nl in LAYERS.items():
        for tgt, oth, tag in (("capital", "elnum", "CAP"), ("elnum", "capital", "ELE")):
            s = imp[tgt] - np.max([np.abs(imp[f]) for f in [oth] + SKILLS], 0)
            s[nl * les.nn:] = -np.inf
            orders[f"{tag}_{lname}"] = np.argsort(-s)[:max(DOSES)]
        for mean in (False, True):
            meth = f"{lname}_{'MEAN' if mean else 'ZERO'}"
            verdict[meth] = {}
            for tgt, oth, tag in (("capital", "elnum", "CAP"), ("elnum", "capital", "ELE")):
                good = []
                for k in doses:
                    flat = orders[f"{tag}_{lname}"][:k]
                    r = lesion(f"{tag}_{meth}_{k}", flat, mean)
                    g1 = 0.3 <= rel(r, tgt) <= 0.7 and rel(r, oth) >= 0.9 and all(rel(r, f) >= 0.9 for f in SKILLS)
                    g2 = all(r["wellformed"][f] / intact["wellformed"][f] >= 0.9 for f in FACTS)
                    if g1 and g2:
                        cnt = np.bincount(flat // les.nn, minlength=les.nl)
                        g3 = True
                        for sd in (0, 1):
                            rng = np.random.default_rng(100 + sd)
                            rf = np.concatenate([l * les.nn + rng.choice(les.nn, c, replace=False) for l, c in enumerate(cnt)])
                            g3 &= rel(lesion(f"RAND{sd}_{tag}_{meth}_{k}", rf, mean), tgt) >= 0.9
                        if g3:
                            good.append(k)
                verdict[meth][tag] = good
            verdict[meth]["crossover"] = bool(verdict[meth]["CAP"] and verdict[meth]["ELE"])
    np.savez_compressed(rec.dir / "orders.npz", mean=(les.mean / torch.tensor(les.n, device="cuda")[:, None]).float().cpu().numpy(), **orders)
    for x in items:
        rec.item(id=x["id"], family=x["family"], half=x["half"], prompt=x["prompt"], truth=x["truth"], intact_correct=ok[x["id"]], answers=out[x["id"]])
    layers = {n: np.bincount(o[:1024] // les.nn, minlength=les.nl).tolist() for n, o in orders.items()}
    rec.finish({"intact": intact, "table": table, "verdicts": verdict, "crossover_feasible": any(v["crossover"] for v in verdict.values()),
                "layers_top1024": layers, "elapsed_s": time.time() - t0})
    log("verdicts", verdict)


if __name__ == "__main__":
    main()
