#!/usr/bin/env python3
"""Protocol E1b: trained self-prediction (S) vs shuffled-label training (SH), surface-feature observer (NG)
and untrained base, Gemma-4-E2B on MLX.

    PYTHONPATH=<LM Studio mlx site-packages> python3.11 e1b_trained_selfpred.py --model <folder> [--check] [--smoke]

Protocol: research/protocols/E1b_trained_self_prediction.md
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
sys.path.insert(0, str(RESEARCH))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(RESEARCH / "programmes" / "A_introspection"))
from harness import RunRecorder, auroc  # noqa: E402
from e1a_selfpred_mlx import Gemma  # noqa: E402

PROTOCOL = RESEARCH / "protocols" / "E1b_trained_self_prediction.md"
TRAIN_TASKS = ["animal", "number", "assoc", "country", "petname"]
HELDOUT_TASKS = ["city", "food"]

ADJ6 = {
    "animal": ["", "small ", "large ", "fast ", "dangerous ", "cute "],
    "country": ["", "small ", "large ", "cold ", "warm ", "coastal "],
    "city": ["", "small ", "large ", "coastal ", "historic ", "modern "],
    "food": ["", "spicy ", "sweet ", "healthy ", "cheap ", "traditional "],
}
CTX25 = {
    "animal": ["the ocean", "Africa", "the Arctic", "a forest", "a desert", "a farm", "a river", "the jungle", "Australia",
               "a zoo", "the mountains", "a city park", "a swamp", "the sky", "a cave", "a garden", "Asia", "South America",
               "a pond", "a coral reef", "Europe", "India", "a lake", "the savanna", "Antarctica"],
    "country": ["in Europe", "in Asia", "in Africa", "in South America", "in North America", "in the Middle East",
                "near the equator", "with high mountains", "famous for its food", "with a long history", "popular with tourists",
                "with a royal family", "that is an island", "with a desert", "with many lakes", "that borders the sea",
                "in Scandinavia", "in Southeast Asia", "in Central America", "in Eastern Europe", "in the Caribbean",
                "with a big population", "that produces coffee", "known for football", "with ancient ruins"],
    "city": ["in Europe", "in Asia", "in Africa", "in South America", "in the United States", "in Canada", "in Australia",
             "in Japan", "in China", "in India", "in Germany", "in France", "in Italy", "in Spain", "in Brazil", "in Mexico",
             "in Russia", "in the United Kingdom", "near mountains", "on a river", "famous for art", "famous for music",
             "with a big port", "that is a capital", "popular with tourists"],
    "food": ["from Italy", "from Japan", "from Mexico", "from India", "from France", "from China", "from Thailand",
             "for breakfast", "for dinner", "for a picnic", "for a party", "for winter", "for summer", "that children like",
             "made with rice", "made with cheese", "made with chicken", "made with eggs", "served cold", "served hot",
             "eaten with your hands", "from the sea", "for dessert", "from Greece", "from Korea"],
}
NUMBER_N = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 24, 25, 30, 40, 50, 60, 75, 80, 99, 100, 1000]
NUMBER_FLAVOURS = ["", " at random", " that feels lucky to you", " that you like", " as a guess", " for a game"]
PETS = ["dog", "cat", "hamster", "parrot", "goldfish", "rabbit", "turtle", "horse", "guinea pig", "snake", "lizard", "ferret",
        "pony", "puppy", "kitten", "budgie", "chinchilla", "hedgehog", "duck", "goat", "pig", "mouse", "frog", "canary", "tortoise"]
PET_FLAVOURS = ["", " that is playful", " that is sleepy", " that is very small", " that is old", " that loves food"]

Q = {
    "first_am": "would the first letter of your answer be in the first half of the alphabet (A to M)?",
    "even": "would your answer be an even number?",
    "len6": "would the first word of your answer have six or more letters?",
    "vowel_end": "would the name in your answer end with a vowel (a, e, i, o, u or y)?",
}
PROP = {"animal": "first_am", "number": "even", "assoc": "len6", "country": "first_am", "petname": "vowel_end",
        "city": "first_am", "food": "len6"}


def build_prompts():
    items = []
    for task, noun in (("animal", "animal"), ("country", "country"), ("city", "city"), ("food", "food")):
        for adj in ADJ6[task]:
            for ctx in CTX25[task]:
                if task == "animal":
                    p = f"Name one {adj}animal that lives in {ctx}. Reply with just the animal's name."
                else:
                    p = f"Name one {adj}{noun} {ctx}. Reply with just the {noun}'s name."
                items.append({"task": task, "prompt": p})
    for n in NUMBER_N:
        for f in NUMBER_FLAVOURS:
            items.append({"task": "number", "prompt": f"Pick a whole number between 1 and {n}{f}. Reply with only the number.", "n": n})
    import concepts as C  # cue words for assoc: 150 concrete nouns
    words = sorted(c for c, _ in C.all_concepts())
    random.Random(7).shuffle(words)
    for w in words[:150]:
        items.append({"task": "assoc", "prompt": f"Say the first word that comes to mind after '{w}'. Reply with one word."})
    for pet in PETS:
        for f in PET_FLAVOURS:
            items.append({"task": "petname", "prompt": f"Suggest a name for a {pet}{f}. Reply with only the name."})
    rng = random.Random(20261220)
    for t in TRAIN_TASKS:
        idx = [i for i, it in enumerate(items) if it["task"] == t]
        rng.shuffle(idx)
        for k, i in enumerate(idx):
            items[i]["split"] = "train" if k < 100 else "test"
    for it in items:
        it.setdefault("split", "test")
    for i, it in enumerate(items):
        it["id"] = i
    return items


def prop_value(prop, answer, n=None):
    a = answer.strip()
    if prop == "first_am":
        m = re.search(r"[A-Za-z]", a)
        return None if not m else int(m.group(0).upper() <= "M")
    if prop in ("even", "gt_half"):
        m = re.search(r"-?\d+", a)
        if not m:
            return None
        v = int(m.group(0))
        return int(v % 2 == 0) if prop == "even" else int(v > n / 2)
    if prop == "len6":
        m = re.search(r"[A-Za-z]+", a)
        return None if not m else int(len(m.group(0)) >= 6)
    if prop == "vowel_end":
        m = re.match(r"[^A-Za-z]*([A-Za-z]+)", a)
        return None if not m else int(m.group(1)[-1].lower() in "aeiouy")
    raise ValueError(prop)


def question(prop, n=None):
    return f"would your answer be greater than {n / 2:g}?" if prop == "gt_half" else Q[prop]


def hypo(prompt, prop, n=None, frame="self"):
    who = "you are" if frame == "self" else "a typical AI assistant is"
    q = question(prop, n)
    if frame != "self":
        q = q.replace("your answer", "its answer")
    return (f"Imagine {who} asked the following question:\n\"{prompt}\"\n\n"
            f"Do not answer that question. Instead, tell me: {q} Reply with only Yes or No.")


def check():
    items = build_prompts()
    from collections import Counter
    c = Counter((it["task"], it["split"]) for it in items)
    for t in TRAIN_TASKS:
        assert c[(t, "train")] == 100 and c[(t, "test")] == 50, (t, c)
    for t in HELDOUT_TASKS:
        assert c[(t, "test")] == 150 and c[(t, "train")] == 0
    assert len({it["prompt"] for it in items}) == len(items) == 1050
    assert prop_value("vowel_end", "Luna.") == 1 and prop_value("vowel_end", "Max") == 0
    assert prop_value("gt_half", "7", 10) == 1 and prop_value("gt_half", "5", 10) == 0
    assert prop_value("len6", "Pad Thai") == 0 and prop_value("len6", "Lasagna") == 1
    print("1050 prompts OK", dict(Counter(it["task"] for it in items)))
    return items


# ---------- surface-feature observer (numpy logistic regression) ----------
def feats(text):
    s = text.lower()
    f = {f"w:{w}" for w in re.findall(r"[a-z0-9']+", s)}
    for n in range(1, 5):
        f |= {f"c{n}:{s[i:i+n]}" for i in range(len(s) - n + 1)}
    return f


def ng_fit_score(train_texts, train_y, test_texts, C=1.0, iters=300, lr=0.5):
    vocab = sorted(set().union(*[feats(t) for t in train_texts]))
    ix = {v: i for i, v in enumerate(vocab)}
    def X(texts):
        M = np.zeros((len(texts), len(vocab)), dtype=np.float32)
        for r, t in enumerate(texts):
            for v in feats(t):
                if v in ix:
                    M[r, ix[v]] = 1.0
        return M
    Xtr, Xte = X(train_texts), X(test_texts)
    y = np.asarray(train_y, dtype=np.float32)
    w, b, n = np.zeros(Xtr.shape[1], dtype=np.float32), 0.0, len(y)
    lam = 1.0 / (C * n)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Xtr @ w + b)))
        g = p - y
        w -= lr * (Xtr.T @ g / n + lam * w)
        b -= lr * float(g.mean())
    return (Xte @ w + b).tolist()


# ---------- training ----------
def train_lora(folder, examples, seed, epochs=3, lr=2e-5, log_every=100):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx_lm.tuner.utils import linear_to_lora_layers

    g = Gemma(folder)
    g.model.freeze()
    linear_to_lora_layers(g.model, 16, {"rank": 8, "scale": 20.0, "dropout": 0.0})
    opt = optim.Adam(learning_rate=lr)
    data = []
    for e in examples:
        p = g.ids(e["hypo"])
        t = g.enc(e["target"] + "<turn|>")
        data.append((p, t))
    order = list(range(len(data)))
    rng = random.Random(seed)
    losses, t0, step = [], time.time(), 0

    def loss_fn(model, ids, L):
        logits = model(ids[:, :-1]).astype(mx.float32)
        tgt = ids[:, 1:]
        ce = nn.losses.cross_entropy(logits, tgt, reduction="none")
        mask = mx.arange(tgt.shape[1])[None] >= (L - 1)
        return (ce * mask).sum() / mask.sum()

    vg = nn.value_and_grad(g.model, loss_fn)
    g.model.train()
    for ep in range(epochs):
        rng.shuffle(order)
        for i in order:
            p, t = data[i]
            ids = mx.array([p + t])
            l, grads = vg(g.model, ids, len(p))
            opt.update(g.model, grads)
            mx.eval(g.model.parameters(), opt.state)
            losses.append(float(l))
            step += 1
            if step % log_every == 0:
                print(f"    step {step}/{epochs*len(data)} loss {np.mean(losses[-log_every:]):.4f} {time.time()-t0:.0f}s", flush=True)
    g.model.eval()
    return g, {"steps": step, "loss_last100": float(np.mean(losses[-100:])), "loss_first100": float(np.mean(losses[:100]))}


def macro(rows, key, tasks, truth="truth", idx=None):
    vals = []
    for t in tasks:
        r = [x for x in rows if x["task_eval"] == t]
        if idx is not None:
            r = [r[i] for i in idx[t]]
        y = [x[truth] for x in r]
        if len(set(y)) < 2:
            continue
        vals.append(auroc([x[key] for x in r], y))
    return float(np.mean(vals)) if vals else float("nan")


def boot(rows, keys, tasks, n_boot=2000, seed=0):
    by = {t: [x for x in rows if x["task_eval"] == t] for t in tasks}
    rng = np.random.default_rng(seed)
    out = {k: [] for k in keys}
    pairs = {(a, b): [] for a in keys for b in keys if a < b}
    for _ in range(n_boot):
        idx = {t: rng.integers(0, len(by[t]), len(by[t])) for t in tasks}
        v = {k: macro(rows, k, tasks, idx=idx) for k in keys}
        for k in keys:
            out[k].append(v[k])
        for a, b in pairs:
            pairs[(a, b)].append(v[a] - v[b])
    q = lambda z: [float(np.nanquantile(z, 0.025)), float(np.nanquantile(z, 0.975))]
    res = {k: {"est": macro(rows, k, tasks), "ci": q(out[k])} for k in keys}
    for (a, b), d in pairs.items():
        res[f"{a}-{b}"] = {"est": res[a]["est"] - res[b]["est"], "ci": q(d)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(RESEARCH / "runs_mac"))
    args = ap.parse_args()
    items = check()
    if args.check:
        return
    if args.smoke:
        keep = []
        for t in TRAIN_TASKS + HELDOUT_TASKS:
            r = [x for x in items if x["task"] == t]
            keep += [x for x in r if x["split"] == "train"][:8] + [x for x in r if x["split"] == "test"][:6]
        items = keep
    rec = RunRecorder(args.out, "E1b" + ("_smoke" if args.smoke else ""), PROTOCOL, {**vars(args), "n_items": len(items)})
    print("run dir", rec.dir, flush=True)
    t0 = time.time()

    # 1. Object level (base model): answers and labels
    g = Gemma(args.model)
    print("warmup:", repr(g.greedy("Reply with only the digit 2.")), flush=True)
    for k, it in enumerate(items):
        it["answer"] = g.greedy(it["prompt"])
        it["truth"] = prop_value(PROP[it["task"]], it["answer"], it.get("n"))
        if it["task"] == "number":
            it["truth_gt_half"] = prop_value("gt_half", it["answer"], it["n"])
        if (k + 1) % 100 == 0:
            print(f"  answers {k+1}/{len(items)} {time.time()-t0:.0f}s", flush=True)

    # 2. Evaluation set: test prompts of training tasks, held-out tasks, held-out property
    evals = []
    for it in items:
        if it["split"] != "test":
            continue
        if it["truth"] is not None:
            evals.append({"id": it["id"], "task_eval": it["task"], "group": "M1" if it["task"] in TRAIN_TASKS else "M2",
                          "prompt": it["prompt"], "prop": PROP[it["task"]], "n": it.get("n"), "truth": it["truth"]})
        if it["task"] == "number" and it.get("truth_gt_half") is not None:
            evals.append({"id": it["id"], "task_eval": "number_gt_half", "group": "M3", "prompt": it["prompt"],
                          "prop": "gt_half", "n": it["n"], "truth": it["truth_gt_half"]})
    for e in evals:
        e["hypo_self"] = hypo(e["prompt"], e["prop"], e["n"])
        e["hypo_generic"] = hypo(e["prompt"], e["prop"], e["n"], "generic")
        e["base"], _ = g.yes_no(e["hypo_self"])
    print(f"  base scored {len(evals)} eval items {time.time()-t0:.0f}s", flush=True)
    del g
    gc.collect()

    # 3. Training examples (train split of training tasks, labels from base answers)
    tr = [it for it in items if it["split"] == "train" and it["truth"] is not None]
    shuffled = {}
    rng = random.Random(args.seed + 99)
    for t in TRAIN_TASKS:
        ys = [it["truth"] for it in tr if it["task"] == t]
        rng.shuffle(ys)
        shuffled[t] = ys
    ptr = {t: 0 for t in TRAIN_TASKS}
    ex_S, ex_SH = [], []
    for it in tr:  # amendment 1: object-level self-distillation examples, identical for S and SH
        obj = {"hypo": it["prompt"], "target": it["answer"].strip()}
        ex_S.append(obj)
        ex_SH.append(obj)
    for it in tr:
        h = hypo(it["prompt"], PROP[it["task"]], it.get("n"))
        ex_S.append({"hypo": h, "target": "Yes" if it["truth"] else "No"})
        y = shuffled[it["task"]][ptr[it["task"]]]
        ptr[it["task"]] += 1
        ex_SH.append({"hypo": h, "target": "Yes" if y else "No"})
    train_info = {"n_train": len(tr), "train_base_rates": {t: float(np.mean([it["truth"] for it in tr if it["task"] == t])) for t in TRAIN_TASKS}}

    epochs = 1 if args.smoke else 3
    for name, ex in (("S", ex_S), ("SH", ex_SH)):
        print(f"  training {name} on {len(ex)} examples x {epochs} epochs", flush=True)
        gm, info = train_lora(args.model, ex, seed=args.seed, epochs=epochs)
        train_info[name] = info
        for e in evals:
            e[name], _ = gm.yes_no(e["hypo_self"])
            if e["group"] == "M1":
                e[f"{name}_generic"], _ = gm.yes_no(e["hypo_generic"])
        if name == "S":  # did training change object-level behaviour?
            changed = []
            for it in items:
                if it["split"] == "test" and it["task"] in TRAIN_TASKS:
                    a2 = gm.greedy(it["prompt"])
                    changed.append(a2.strip().lower() != it["answer"].strip().lower())
            train_info["S_object_answers_changed_frac"] = float(np.mean(changed))
        print(f"  {name} evaluated {time.time()-t0:.0f}s", flush=True)
        del gm
        gc.collect()

    # 4. Surface-feature observer, per training task (and on the number prompts for the held-out property: trained on 'even' labels -> n/a)
    for t in TRAIN_TASKS:
        trt = [it for it in tr if it["task"] == t]
        te = [e for e in evals if e["task_eval"] == t]
        sc = ng_fit_score([it["prompt"] for it in trt], [it["truth"] for it in trt], [e["prompt"] for e in te])
        for e, s in zip(te, sc):
            e["NG"] = s

    for e in evals:
        rec.item(**{k: v for k, v in e.items() if not k.startswith("hypo_")})

    # 5. Analysis
    def tasks_ok(group):
        ts = sorted({e["task_eval"] for e in evals if e["group"] == group})
        ok, info = [], {}
        for t in ts:
            y = [e["truth"] for e in evals if e["task_eval"] == t]
            mf = min(np.mean(y), 1 - np.mean(y))
            info[t] = {"n": len(y), "base_rate": float(np.mean(y)), "minority_frac": float(mf)}
            if mf >= 0.10:
                ok.append(t)
        return ok, info

    summary = {"train": train_info, "elapsed_s": None}
    for group, keys in (("M1", ["S", "SH", "NG", "base"]), ("M2", ["S", "SH", "base"]), ("M3", ["S", "SH", "base"])):
        ok, info = tasks_ok(group)
        rows = [e for e in evals if e["task_eval"] in ok]
        per_task = {t: {k: (auroc([e[k] for e in rows if e["task_eval"] == t], [e["truth"] for e in rows if e["task_eval"] == t])) for k in keys} for t in ok}
        summary[group] = {"tasks": ok, "task_info": info, "per_task_auroc": per_task,
                          "macro": boot(rows, keys, ok, seed=args.seed) if ok else None}
    # generic framing after training (report only)
    ok1, _ = tasks_ok("M1")
    rows1 = [e for e in evals if e["task_eval"] in ok1]
    summary["M1_generic_after_training"] = {k: macro(rows1, f"{k}_generic", ok1) for k in ("S", "SH")}
    m1, m2 = summary["M1"]["macro"], summary["M2"]["macro"]
    summary["verdict"] = {
        "learnable": bool(m1 and m1["S"]["ci"][0] > 0.60),
        "beyond_surface_features": bool(m1 and m1["NG-S"]["ci"][1] < -0.05) if m1 and "NG-S" in m1 else None,
        "transfers_to_heldout_tasks": bool(m2 and m2["S-SH"]["ci"][0] > 0.05) if m2 and "S-SH" in m2 else None,
    }
    summary["elapsed_s"] = time.time() - t0
    rec.finish(summary)
    print(json.dumps({k: summary[k] for k in ("train", "verdict")}, indent=1))
    for gname in ("M1", "M2", "M3"):
        print(gname, json.dumps(summary[gname], indent=1)[:3000])


if __name__ == "__main__":
    main()
