#!/usr/bin/env python3
"""Protocol L0c: screen short-answer fact domains for a clean partner cut to atomic numbers; test whether that cut removes memory.

    python l0c_partner_screen.py [--smoke]

Protocol: research/protocols/L0c_partner_screen.md
"""
import argparse
import random
import re
import time

import numpy as np

import l0_lesion_feasibility as L0
import l0b_lesion_feasibility_v2 as L0b
import l0c_items as I
import m0_tasks as T
from l0_lesion_feasibility import P1, RESEARCH, SKILLS, RunRecorder, log

PROTOCOL = RESEARCH / "protocols" / "L0c_partner_screen.md"
CANDS = ["symbol", "callcode", "iso2", "year", "author", "continent"]
FACTS = ["elnum", "capital"] + CANDS
DOSES = [32, 128, 512, 1024, 2048]
LAYERS = {"MID": 23, "ALL": 28}
CAP = 60


def correct(x, a):
    f, t = x["family"], x["truth"]
    if f in ("elnum", "callcode", "year", "protons"):
        m = re.search(r"\d+", a.replace("-", "").replace(",", ""))
        return int(bool(m) and m.group(0) == t)
    if f in ("symbol", "iso2", "choice"):
        m = re.search(r"[A-Za-z]+", a)
        return int(bool(m) and m.group(0).lower() == t.lower())
    if f in ("author", "continent", "reverse"):
        alt = {"aluminium": "aluminum", "caesium": "cesium", "sulfur": "sulphur"}.get(t.lower())
        na = " " + T._norm(a).replace("-", " ") + " "
        return int(any(f" {T._norm(v)} " in na for v in [t] + ([alt] if alt else [])))
    return L0.correct(x, a)


WF = {"elnum": r"\d{1,3}\.?", "callcode": r"\+?\d{1,4}\.?", "year": r"\d{3,4}\.?", "symbol": r"[A-Za-z]{1,3}\.?", "iso2": r"[A-Za-z]{2}\.?"}


def wellformed(x, a):
    if x["family"] in WF:
        return int(bool(re.fullmatch(WF[x["family"]], a.strip())))
    return L0b.wellformed({"family": "capital"}, a)


def build(smoke):
    items = [x for x in L0.build() if x["family"] in SKILLS + ["capital"]]
    new = I.build()
    half = {}
    for grp, seed in ((("elnum", "symbol"), 11), (("callcode", "iso2", "continent"), 12), (("year",), 13), (("author",), 14)):
        keys = sorted({x["key"] for x in new if x["family"] in grp})
        random.Random(seed).shuffle(keys)
        for j, k in enumerate(keys):
            half[grp[0], k] = "select" if j < len(keys) // 2 else "test"
        for x in new:
            if x["family"] in grp:
                x["half"] = half[grp[0], x["key"]]
                x["rank"] = keys.index(x["key"])
    items += sorted(new, key=lambda x: (FACTS.index(x["family"]), x["rank"]))
    lim, seen, out = (6 if smoke else CAP), {}, []
    for x in items:
        k = (x["family"], x["half"])
        seen[k] = seen.get(k, 0) + 1
        if seen[k] <= lim:
            out.append(x)
    for i, x in enumerate(out):
        x["id"] = i
    return out


def memory_items(test):
    """Other routes to the same atomic numbers, for test-half elements."""
    out, r = [], random.Random(21)
    for x in [y for y in test if y["family"] == "elnum"]:
        z, n = int(x["truth"]), x["key"]
        out.append({"family": "protons", "key": n, "prompt": f"How many protons are in the nucleus of an atom of {n}? Reply with only the number.", "truth": str(z)})
        out.append({"family": "reverse", "key": n, "prompt": f"Which chemical element has the atomic number {z}? Reply with only the element's name.", "truth": n})
        opts = r.sample([v for v in range(max(1, z - 12), min(118, z + 12) + 1) if v != z], 3) + [z]
        r.shuffle(opts)
        out.append({"family": "choice", "key": n, "truth": "ABCD"[opts.index(z)],
                    "prompt": f"What is the atomic number of {n}?\n" + "\n".join(f"{l}. {o}" for l, o in zip("ABCD", opts)) + "\nReply with only the letter."})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(RESEARCH / "runs"))
    args = ap.parse_args()
    items = build(args.smoke)
    for x in items:
        assert correct(x, x["truth"]), x
    doses = [128, 512] if args.smoke else DOSES
    rec = RunRecorder(args.out, "L0c_partner" + ("_smoke" if args.smoke else ""), PROTOCOL, vars(args))
    t0 = time.time()
    lm = P1.HF("Q7")
    for p in lm.model.parameters():
        p.requires_grad_(False)
    les = L0b.Lesioner(lm.model)
    les.use_mean = True
    test = [x for x in items if x["half"] == "test"]
    noted = [{**x, "prompt": f"{x['note']} {x['prompt']}", "noted": True} for x in test if "note" in x]
    mem = memory_items(test)
    ans = []

    def run(cond, xs):
        """accuracy and well-formedness per family; every answer is recorded."""
        g = lm.generate([x["prompt"] for x in xs], bs=128)
        out = {}
        for x, (a, _, _) in zip(xs, g):
            c = correct(x, a)
            ans.append({"cond": cond, "family": x["family"], "key": x.get("key", x["prompt"]), "half": x.get("half", "test"), "noted": bool(x.get("noted")),
                        "truth": x["truth"], "answer": a, "correct": c})
            out.setdefault(x["family"], []).append((c, wellformed(x, a), x))
        return out

    acc = lambda r: {f: float(np.mean([v[0] for v in vs])) for f, vs in r.items()}
    wf = lambda r: {f: float(np.mean([v[1] for v in vs])) for f, vs in r.items() if f in FACTS}
    sel = run("intact", [x for x in items if x["half"] == "select"])
    b = run("intact", test)
    base, basewf = acc(b), wf(b)
    base_note, base_mem = acc(run("intact", noted)), acc(run("intact", mem))
    log("intact", {f: round(v, 2) for f, v in base.items()})
    log("intact, note in prompt", base_note, "other routes", base_mem)
    usable = [f for f in CANDS if base[f] >= 0.8]
    imp = {}
    for f in FACTS + SKILLS:
        v = L0.importance(lm, les, [x for c, _, x in sel[f] if c])
        imp[f] = v / np.abs(v).mean()
    log("importance done; usable domains", usable, f"{time.time() - t0:.0f}s")
    table, passes, orders = {}, {}, {}
    fam = lambda fs: [x for x in test if x["family"] in fs]

    def cut(cond, flat, xs):
        les.set(flat)
        r = run(cond, xs)
        les.set(None)
        return r

    def rand_ok(cond, flat, tgt):
        cnt, vals = np.bincount(flat // les.nn, minlength=les.nl), []
        for sd in (0, 1):
            rng = np.random.default_rng(100 + sd)
            rf = np.concatenate([l * les.nn + rng.choice(les.nn, c, replace=False) for l, c in enumerate(cnt)])
            vals.append(acc(cut(f"RAND{sd}_{cond}", rf, fam([tgt])))[tgt] / base[tgt])
        return vals

    for lname, nl in LAYERS.items():
        for tgt in ["elnum"] + usable:
            ctl = [f for f in FACTS if f != tgt] + SKILLS if tgt == "elnum" else ["elnum"] + SKILLS
            s = imp[tgt] - np.max([np.abs(imp[f]) for f in ctl], 0)
            s[nl * les.nn:] = -np.inf
            o = orders[f"{tgt}_{lname}"] = np.argsort(-s)[:max(DOSES)]
            for k in doses:
                cond, flat = f"{tgt}_{lname}_{k}", o[:k]
                r = cut(cond, flat, fam(FACTS + SKILLS if tgt == "elnum" else ["elnum", tgt] + SKILLS))
                a, w = acc(r), wf(r)
                rel = {f: a[f] / base[f] for f in a}
                row = table[cond] = {"acc": a, "rel": rel, "wellformed": {f: w[f] / basewf[f] for f in w}}
                ok = 0.3 <= rel[tgt] <= 0.7 and all(rel[f] >= 0.9 for f in SKILLS) and all(row["wellformed"][f] >= 0.9 for f in {tgt, "elnum"})
                if tgt != "elnum":
                    ok = ok and rel["elnum"] >= 0.9
                log(cond, " ".join(f"{f}={v:.2f}" for f, v in rel.items()), f"| wf {row['wellformed'][tgt]:.2f}", "PASS P1-P2" if ok else "", f"{time.time() - t0:.0f}s")
                if ok or args.smoke:
                    row["rand"] = rand_ok(cond, flat, tgt)
                    row["note"] = acc(cut(cond, flat, [x for x in noted if x["family"] == tgt]))[tgt] / base_note[tgt]
                    if tgt == "elnum":
                        row["memory"] = acc(cut(cond, flat, mem))
                    else:
                        row["other_facts"] = acc(cut(cond, flat, fam([f for f in FACTS if f not in (tgt, "elnum")])))
                    good = ok and min(row["rand"]) >= 0.9 and row["note"] >= 0.9
                    log("   rand", np.round(row["rand"], 2), "note", round(row["note"], 2), row.get("memory") or {f: round(v, 2) for f, v in row["other_facts"].items()}, "PASS ALL" if good else "")
                    if good:
                        passes.setdefault(f"{tgt}_{lname}", []).append(k)
                if rel[tgt] < 0.3:
                    break
    found = []
    for p in usable:
        for lname in LAYERS:
            ele = [k for k in passes.get(f"elnum_{lname}", []) if table[f"elnum_{lname}_{k}"]["rel"][p] >= 0.9]
            if ele and passes.get(f"{p}_{lname}"):
                found.append({"partner": p, "layers": lname, "partner_dose": passes[f"{p}_{lname}"][0], "elnum_dose": ele[0]})
    memory = {}
    for lname in LAYERS:
        for k in passes.get(f"elnum_{lname}", []):
            row = table[f"elnum_{lname}_{k}"]
            d, d2 = base["elnum"] - row["acc"]["elnum"], base_mem["protons"] - row["memory"]["protons"]
            memory[f"{lname}_{k}"] = {"direct_drop": d, "protons_drop": d2, "M2": bool(d2 >= d / 2)}
    np.savez_compressed(rec.dir / "orders.npz", mean=(les.mean.cpu().numpy() / les.n[:, None]).astype(np.float32), **orders)
    for a in ans:
        rec.item(**a)
    rec.finish({"intact": base, "intact_wellformed": basewf, "intact_note": base_note, "intact_memory": base_mem, "usable": usable, "table": table, "passes": passes,
                "partners": found, "chosen": found[0] if found else None, "memory": memory, "elapsed_s": time.time() - t0})
    log("passes", passes, "memory", memory)
    log("verdicts: chosen", found[0] if found else None, "all", found)


if __name__ == "__main__":
    main()
