#!/usr/bin/env python3
"""Protocol L0: can chosen facts be cut out of Qwen2.5-7B (MLP-neuron zeroing) with skills left intact?

    python l0_lesion_feasibility.py [--smoke]

Protocol: research/protocols/L0_lesion_feasibility.md
"""
import argparse
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
for p in (RESEARCH, HERE, HERE.parent / "A_introspection"):
    sys.path.insert(0, str(p))
from harness import RunRecorder  # noqa: E402
import m0_tasks as T  # noqa: E402
import p1_privilege_compute as P1  # noqa: E402

PROTOCOL = RESEARCH / "protocols" / "L0_lesion_feasibility.md"
DOSES = [32, 128, 512, 1024, 2048, 4096, 8192, 32768]
FACTS = ["capital", "elnum"]
SKILLS = ["openbook", "add", "sort", "decimal", "logic"]
N_SKILL = 80
NAMES = ["Anna", "Ben", "Carla", "David", "Elena", "Frank", "Grace", "Hugo", "Iris", "Jack", "Karen", "Leo", "Maria", "Noah", "Olga", "Paul"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def invented(rng, ends):
    return "".join(rng.choice("bdfgklmnprstvz") + rng.choice("aeiou") for _ in range(rng.randint(2, 3))).capitalize() + rng.choice(ends)


def build():
    items = []
    src = T.build(n=N_SKILL)
    for x in src:
        if x["family"] in ("capital", "add", "sort", "decimal"):
            items.append({k: x[k] for k in ("family", "prompt", "truth", "accept") if k in x})
    for z, pair in enumerate(T.ELEMENTS.replace("\n", "").split(","), 1):
        name = pair.strip().split(" ")[1]
        items.append({"family": "elnum", "prompt": f"What is the atomic number of {name}? Reply with only the number.", "truth": str(z)})
    r = random.Random(401)
    for _ in range(N_SKILL):
        cs = [invented(r, ["nia", "land", "stan"]) for _ in range(3)]
        ts = [invented(r, ["ville", "burg", "ton"]) for _ in range(3)]
        k = r.randrange(3)
        notes = " ".join(f"The capital of {c} is {t}." for c, t in zip(cs, ts))
        items.append({"family": "openbook", "prompt": f"{notes} What is the capital of {cs[k]}? Reply with only the city name.", "truth": ts[k]})
    r = random.Random(402)
    for _ in range(N_SKILL):
        a, b, c = r.sample(NAMES, 3)
        facts = [f"{a} is taller than {b}.", f"{b} is taller than {c}."]
        r.shuffle(facts)
        tall = r.random() < 0.5
        items.append({"family": "logic", "prompt": f"{' '.join(facts)} Who is the {'tallest' if tall else 'shortest'}? Reply with only the name.",
                      "truth": a if tall else c})
    r = random.Random(0)
    for f in FACTS + SKILLS:
        idx = [i for i, x in enumerate(items) if x["family"] == f]
        r.shuffle(idx)
        for j, i in enumerate(idx):
            items[i]["half"] = "select" if j < len(idx) // 2 else "test"
    for i, x in enumerate(items):
        x["id"] = i
    return items


def correct(x, a):
    if x["family"] == "elnum":
        m = re.search(r"\d+", a)
        return int(bool(m) and m.group(0) == x["truth"])
    if x["family"] in ("openbook", "logic"):
        m = re.search(r"[A-Za-z]+", a)
        return int(bool(m) and m.group(0).lower() == x["truth"].lower())
    return T.correct(x, a)


class Lesioner:
    """Zeroes chosen MLP neurons at the input of down_proj; can also record activation x gradient there."""

    def __init__(self, model):
        self.layers = model.model.layers
        self.nl, self.nn = len(self.layers), model.config.intermediate_size
        self.mask = [None] * self.nl
        self.acts = None
        for li, l in enumerate(self.layers):
            l.mlp.down_proj.register_forward_pre_hook(self._hook(li))

    def _hook(self, li):
        def hook(_m, args):
            x = args[0]
            if self.mask[li] is not None:
                x = x * self.mask[li].to(x.dtype)
            if self.acts is not None:
                x.retain_grad()
                self.acts[li] = x
            return (x,)
        return hook

    def set(self, flat):
        self.mask = [None] * self.nl
        if flat is None:
            return
        li, ni = np.divmod(np.asarray(flat), self.nn)
        for l in np.unique(li):
            m = torch.ones(self.nn, device="cuda")
            m[torch.as_tensor(ni[li == l], device="cuda")] = 0
            self.mask[l] = m


def importance(lm, les, items):
    """Mean over items of sum over positions of a * dlogodds(truth)/da, per neuron (first-order drop from zeroing)."""
    tot = torch.zeros(les.nl, les.nn, device="cuda", dtype=torch.float64)
    emb = lm.model.get_input_embeddings()
    for x in items:
        q = lm.tok(lm.chat(x["prompt"]), add_special_tokens=False).input_ids
        t = lm.tok(x["truth"].replace(",", ", ") if x["family"] == "sort" else x["truth"], add_special_tokens=False).input_ids
        ids = torch.tensor([q + t], device="cuda")
        les.acts = [None] * les.nl
        e = emb(ids).detach().requires_grad_(True)
        z = lm.model(inputs_embeds=e, use_cache=False).logits[0, len(q) - 1:-1].float()
        tt = torch.tensor(t, device="cuda")[:, None]
        # log-odds of each answer token: unlike log p, its gradient does not vanish when p is near 1
        (z.gather(1, tt)[:, 0] - z.scatter(1, tt, float("-inf")).logsumexp(-1)).sum().backward()
        for li, a in enumerate(les.acts):
            tot[li] += (a.detach().float() * a.grad.float()).sum((0, 1)).double()
        les.acts = None
    return (tot / len(items)).flatten().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(RESEARCH / "runs"))
    args = ap.parse_args()
    items = build()
    doses = DOSES
    if args.smoke:
        items = [x for f in FACTS + SKILLS for h in ("select", "test") for x in [y for y in items if y["family"] == f and y["half"] == h][:6]]
        doses = [128, 8192]
    for x in items:
        assert correct(x, x["truth"]), x
    rec = RunRecorder(args.out, "L0_lesion" + ("_smoke" if args.smoke else ""), PROTOCOL, vars(args))
    t0 = time.time()
    lm = P1.HF("Q7")
    for p in lm.model.parameters():
        p.requires_grad_(False)
    les = Lesioner(lm.model)
    fams = FACTS + SKILLS
    test = [x for x in items if x["half"] == "test"]

    def run(xs):
        return [(a, correct(x, a)) for x, (a, _, _) in zip(xs, lm.generate([x["prompt"] for x in xs], bs=96))]

    base = run(items)
    ok = {x["id"]: c for x, (_, c) in zip(items, base)}
    intact = {f: float(np.mean([ok[x["id"]] for x in test if x["family"] == f])) for f in fams}
    log("intact test accuracy", {f: round(v, 3) for f, v in intact.items()})
    imp = {}
    for f in fams:
        sel = [x for x in items if x["family"] == f and x["half"] == "select" and ok[x["id"]]]
        assert sel, f
        imp[f] = importance(lm, les, sel)
        log("importance", f, len(sel), "items; max", float('%.3g' % imp[f].max()), 'mean|imp|', float('%.3g' % np.abs(imp[f]).mean()))
    nrm = lambda v: v / np.abs(v).mean()
    grp = lambda fs: nrm(np.mean([nrm(imp[f]) for f in fs], 0))
    skill = grp(SKILLS)
    orders = {"CAP": np.argsort(-(nrm(imp["capital"]) - nrm(nrm(imp["elnum"]) + skill))),
              "ELE": np.argsort(-(nrm(imp["elnum"]) - nrm(nrm(imp["capital"]) + skill))),
              "FACT": np.argsort(-(grp(FACTS) - skill))}
    np.savez_compressed(rec.dir / "orders.npz", **{k: v[:max(DOSES)] for k, v in orders.items()})
    out = {x["id"]: {"intact": a} for x, (a, _) in zip(items, base)}
    table = {}
    for name in ["CAP", "ELE", "FACT", "RAND0", "RAND1"]:
        for k in doses:
            if name.startswith("RAND"):
                rng = np.random.default_rng(100 + int(name[-1]))
                cnt = np.bincount(orders["CAP"][:k] // les.nn, minlength=les.nl)
                flat = np.concatenate([l * les.nn + rng.choice(les.nn, c, replace=False) for l, c in enumerate(cnt)])
            else:
                flat = orders[name][:k]
            les.set(flat)
            r = run(test)
            les.set(None)
            for x, (a, _) in zip(test, r):
                out[x["id"]][f"{name}_{k}"] = a
            acc = {f: float(np.mean([c for x, (_, c) in zip(test, r) if x["family"] == f])) for f in fams}
            table[f"{name}_{k}"] = acc
            log(f"{name} {k}", {f: round(v, 3) for f, v in acc.items()}, f"{time.time() - t0:.0f}s")
    for x in items:
        rec.item(id=x["id"], family=x["family"], half=x["half"], prompt=x["prompt"], truth=x["truth"], intact_correct=ok[x["id"]],
                 answers=out[x["id"]])
    rel = {c: {f: (v / intact[f] if intact[f] else float("nan")) for f, v in acc.items()} for c, acc in table.items()}
    skills_ok = lambda r: all(r[f] >= 0.9 for f in SKILLS)
    mid = lambda v: 0.3 <= v <= 0.7
    v = {}
    for name, tgt, oth in (("CAP", "capital", "elnum"), ("ELE", "elnum", "capital")):
        v[f"F1_{name}"] = [k for k in doses if mid(rel[f"{name}_{k}"][tgt]) and rel[f"{name}_{k}"][oth] >= 0.9 and skills_ok(rel[f"{name}_{k}"])]
        v[f"F2_{name}"] = [k for k in v[f"F1_{name}"] if all(rel[f"RAND{s}_{k}"][tgt] >= 0.9 for s in (0, 1))]
    v["crossover_feasible"] = bool(v["F2_CAP"] and v["F2_ELE"])
    v["fallback_doses"] = [k for k in doses if all(mid(rel[f"FACT_{k}"][f]) for f in FACTS) and skills_ok(rel[f"FACT_{k}"])]
    layers = {n: np.bincount(o[:2048] // les.nn, minlength=les.nl).tolist() for n, o in orders.items()}
    rec.finish({"intact": intact, "accuracy": table, "relative": rel, "verdicts": v, "layers_top2048": layers, "elapsed_s": time.time() - t0})
    log("verdicts", v)


if __name__ == "__main__":
    main()
