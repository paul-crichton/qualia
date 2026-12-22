#!/usr/bin/env python3
"""Protocol G0: are clean, opposite fact cuts possible in Gemma-3-27B?

    python g0_gemma_cuts.py [--smoke]

Protocol: research/protocols/G0_gemma_cut_feasibility.md
"""
import argparse
import time
from types import SimpleNamespace as NS

import numpy as np
import torch

import l0_lesion_feasibility as L0
import l0b_lesion_feasibility_v2 as L0b
import l0c_partner_screen as L0c
from l0_lesion_feasibility import P1, RESEARCH, SKILLS, RunRecorder, log

PROTOCOL = RESEARCH / "protocols" / "G0_gemma_cut_feasibility.md"
PARTNERS = ["callcode", "author"]
FACTS = ["elnum", "capital", "symbol", "callcode", "iso2", "author"]
DOSES = [32, 64, 128, 256, 512, 1024, 2048, 4096]
NLAYERS = 51
BS = 24


def text_layers(model):
    """decoder layers, wherever this transformers version keeps them"""
    for path in ("model.language_model.layers", "model.layers", "language_model.model.layers", "language_model.layers"):
        o = model
        try:
            for p in path.split("."):
                o = getattr(o, p)
            return o
        except AttributeError:
            continue
    raise RuntimeError("no decoder layers found")


def load():
    lm = P1.HF("G27")
    for p in lm.model.parameters():
        p.requires_grad_(False)
    layers = text_layers(lm.model)
    les = L0b.Lesioner(NS(model=NS(layers=layers), config=NS(intermediate_size=layers[0].mlp.down_proj.in_features)))
    les.use_mean = True
    return lm, les


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(RESEARCH / "runs"))
    args = ap.parse_args()
    items = [x for x in L0c.build(args.smoke) if x["family"] in FACTS + SKILLS]
    doses = [64, 512] if args.smoke else DOSES
    rec = RunRecorder(args.out, "G0_gemma_cuts" + ("_smoke" if args.smoke else ""), PROTOCOL, vars(args))
    t0 = time.time()
    lm, les = load()
    log("layers", les.nl, "neurons", les.nn, f"{torch.cuda.memory_allocated() / 1e9:.1f} GB")
    test = [x for x in items if x["half"] == "test"]
    noted = [{**x, "prompt": f"{x['note']} {x['prompt']}", "noted": True} for x in test if "note" in x]
    mem = L0c.memory_items(test)
    ans, spent = [], [0, 0.0]

    def run(cond, xs):
        s = time.time()
        g = lm.generate([x["prompt"] for x in xs], bs=BS, max_new=16)
        spent[0], spent[1] = spent[0] + len(xs), spent[1] + time.time() - s
        out = {}
        for x, (a, _, _) in zip(xs, g):
            c = L0c.correct(x, a)
            ans.append({"cond": cond, "family": x["family"], "key": x.get("key", x["prompt"]), "half": x.get("half", "test"), "noted": bool(x.get("noted")), "truth": x["truth"], "answer": a, "correct": c})
            out.setdefault(x["family"], []).append((c, L0c.wellformed(x, a), x))
        return out

    acc = lambda r: {f: float(np.mean([v[0] for v in vs])) for f, vs in r.items()}
    wf = lambda r: {f: float(np.mean([v[1] for v in vs])) for f, vs in r.items() if f in FACTS}
    fam = lambda fs: [x for x in test if x["family"] in fs]
    sel, b = run("intact", [x for x in items if x["half"] == "select"]), run("intact", test)
    base, basewf = acc(b), wf(b)
    base_note, base_mem = acc(run("intact", noted)), acc(run("intact", mem))
    log("intact", {f: round(v, 2) for f, v in base.items()}, "| note", {f: round(v, 2) for f, v in base_note.items()}, "| routes", {f: round(v, 2) for f, v in base_mem.items()}, f"{time.time() - t0:.0f}s")
    imp = {}
    for f in FACTS + SKILLS:
        v = L0.importance(lm, les, [x for c, _, x in sel[f] if c])
        imp[f] = v / np.abs(v).mean()
        torch.cuda.empty_cache()
    log("importance done", f"{time.time() - t0:.0f}s")

    def cut(cond, flat, xs):
        les.set(flat)
        r = run(cond, xs)
        les.set(None)
        return r

    table, passes, orders = {}, {}, {}
    for tgt in ["elnum"] + PARTNERS:
        if base[tgt] < 0.8:
            log(tgt, "fails P0")
            continue
        ctl = [f for f in FACTS if f != tgt] + SKILLS if tgt == "elnum" else ["elnum"] + SKILLS
        s = imp[tgt] - np.max([np.abs(imp[f]) for f in ctl], 0)
        s[NLAYERS * les.nn:] = -np.inf
        o = orders[tgt] = np.argsort(-s)[:max(DOSES)]
        for k in doses:
            cond, flat = f"{tgt}_{k}", o[:k]
            r = cut(cond, flat, fam([tgt]))
            rel = acc(r)[tgt] / base[tgt]
            row = table[cond] = {"target": rel, "wf": wf(r)[tgt] / basewf[tgt]}
            if 0.3 <= rel <= 0.7 or args.smoke:
                r2 = cut(cond, flat, fam([f for f in FACTS + SKILLS if f != tgt]))
                a, w = acc(r2), wf(r2)
                row["rel"], row["other_wf"] = {f: a[f] / base[f] for f in a}, {f: w[f] / basewf[f] for f in w}
                must = [f for f in FACTS if f != tgt] if tgt == "elnum" else ["elnum"]
                ok = 0.3 <= rel <= 0.7 and all(row["rel"][f] >= 0.9 for f in must + SKILLS) and row["wf"] >= 0.9 and (tgt == "elnum" or row["other_wf"]["elnum"] >= 0.9)
                cnt, row["rand"] = np.bincount(flat // les.nn, minlength=les.nl), []
                for sd in (0, 1):
                    rng = np.random.default_rng(100 + sd)
                    rf = np.concatenate([l * les.nn + rng.choice(les.nn, c, replace=False) for l, c in enumerate(cnt)])
                    row["rand"].append(acc(cut(f"RAND{sd}_{cond}", rf, fam([tgt])))[tgt] / base[tgt])
                row["note"] = acc(cut(cond, flat, [x for x in noted if x["family"] == tgt]))[tgt] / base_note[tgt]
                if tgt == "elnum":
                    m = row["memory"] = acc(cut(cond, flat, mem))
                    row["M2"] = bool(base_mem["protons"] - m["protons"] >= base["elnum"] * (1 - rel) / 2)
                row["pass"] = bool(ok and min(row["rand"]) >= 0.9 and row["note"] >= 0.9)
                if row["pass"]:
                    passes.setdefault(tgt, []).append(k)
            log(cond, {a: ({x: round(y, 2) for x, y in v.items()} if isinstance(v, dict) else np.round(v, 2).tolist() if not isinstance(v, bool) else v) for a, v in row.items()}, f"{time.time() - t0:.0f}s")
            if rel < 0.3 and not args.smoke:
                break
    partner = next((p for p in PARTNERS if passes.get(p)), None)
    verdict = "feasible" if passes.get("elnum") and partner else "partly" if passes else "not feasible"
    chosen = {t: passes[t][0] for t in ("elnum", partner) if t and passes.get(t)}
    np.savez_compressed(rec.dir / "orders.npz", mean=(les.mean.cpu().numpy() / les.n[:, None]).astype(np.float32), **orders)
    for a in ans:
        rec.item(**a)
    rec.finish({"intact": base, "intact_wellformed": basewf, "intact_note": base_note, "intact_memory": base_mem, "table": table, "passes": passes, "chosen": chosen, "verdict": verdict,
                "prompts_per_s": spent[0] / spent[1], "elapsed_s": time.time() - t0})
    log("prompts/s", round(spent[0] / spent[1], 1), "passes", passes)
    log("verdict:", verdict, chosen, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
