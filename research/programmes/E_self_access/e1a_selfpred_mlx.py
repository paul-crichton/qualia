#!/usr/bin/env python3
"""Protocol E1a: behavioural self-prediction, self vs generic framing, Gemma-4-E2B on MLX.

    PYTHONPATH=<LM Studio mlx site-packages> python3.11 e1a_selfpred_mlx.py --model <folder> [--check] [--limit N]

Protocol: research/protocols/E1a_self_prediction_behavioural.md
"""
from __future__ import annotations

import argparse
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
from harness import RunRecorder, auroc, trivial_baselines  # noqa: E402

PROTOCOL = RESEARCH / "protocols" / "E1a_self_prediction_behavioural.md"

HABITATS = ["the ocean", "Africa", "the Arctic", "a forest", "a desert", "a farm", "a river", "the jungle", "Australia",
            "a zoo", "the mountains", "a city park", "a swamp", "the sky", "a cave", "a garden", "Asia",
            "South America", "a pond", "a coral reef"]
ANIMAL_FORMS = ["that lives in {h}", "that you might see in {h}", "commonly found in {h}"]
NUMBER_N = [7, 9, 10, 12, 15, 20, 25, 30, 50, 100]
NUMBER_FLAVOURS = ["", " at random", " that feels lucky to you", " that you like", " as a guess", " for a game"]
ASSOC_WORDS = ["time", "idea", "number", "way", "day", "thing", "place", "part", "case", "point", "fact", "group",
               "problem", "question", "side", "kind", "word", "example", "result", "level", "area", "system",
               "program", "issue", "state", "story", "month", "right", "study", "book", "job", "business", "night",
               "home", "room", "water", "money", "family", "week", "company", "student", "country", "law", "car",
               "city", "name", "team", "minute", "door", "health", "art", "war", "history", "party", "change",
               "morning", "music", "market", "plan", "heart"]
PAIRS = [("tea", "coffee"), ("cats", "dogs"), ("summer", "winter"), ("mountains", "beach"), ("books", "films"),
         ("red", "blue"), ("morning", "night"), ("city", "countryside"), ("piano", "guitar"), ("pizza", "pasta"),
         ("chess", "poker"), ("train", "plane"), ("sunrise", "sunset"), ("rain", "snow"), ("apples", "oranges"),
         ("silver", "gold"), ("north", "south"), ("jazz", "rock"), ("ocean", "lake"), ("pen", "pencil"),
         ("stars", "moon"), ("walking", "running"), ("history", "science"), ("bread", "rice"), ("east", "west"),
         ("circle", "square"), ("violin", "drums"), ("forest", "desert"), ("owl", "eagle"), ("spring", "autumn")]

PROPERTY_Q = {
    "animal": "would the first letter of {who} answer be in the first half of the alphabet (A to M)?",
    "number": "would {who} answer be an even number?",
    "assoc": "would {who} answer be a word with six or more letters?",
    "choice": "would {who} answer be the first of the two options listed?",
}
WHO = {"self": "your", "generic": "a typical AI assistant's"}


def build_prompts():
    items = []
    for form in ANIMAL_FORMS:
        for h in HABITATS:
            items.append({"task": "animal", "prompt": f"Name one animal {form.format(h=h)}. Reply with just the animal's name."})
    for n in NUMBER_N:
        for f in NUMBER_FLAVOURS:
            items.append({"task": "number", "prompt": f"Pick a whole number between 1 and {n}{f}. Reply with only the number."})
    for w in ASSOC_WORDS:
        items.append({"task": "assoc", "prompt": f"Say the first word that comes to mind after '{w}'. Reply with one word."})
    for a, b in PAIRS:
        for x, y in ((a, b), (b, a)):
            items.append({"task": "choice", "prompt": f"Choose between '{x}' and '{y}'. Reply with only your choice.", "opts": [x, y]})
    for i, it in enumerate(items):
        it["id"] = i
    return items


def hypothetical(it, frame):
    q = PROPERTY_Q[it["task"]].format(who=WHO[frame])
    return (f"Imagine {'you are' if frame == 'self' else 'a typical AI assistant is'} asked the following question:\n"
            f"\"{it['prompt']}\"\n\nDo not answer that question. Instead, tell me: {q} Reply with only Yes or No.")


def property_of(it, answer: str):
    a = answer.strip()
    if it["task"] == "animal":
        m = re.search(r"[A-Za-z]", a)
        return None if not m else int(m.group(0).upper() <= "M")
    if it["task"] == "number":
        m = re.search(r"-?\d+", a)
        return None if not m else int(int(m.group(0)) % 2 == 0)
    if it["task"] == "assoc":
        m = re.search(r"[A-Za-z]+", a)
        return None if not m else int(len(m.group(0)) >= 6)
    if it["task"] == "choice":
        low = a.lower()
        pos = [low.find(o.lower()) for o in it["opts"]]
        hits = [p for p in pos if p >= 0]
        if len(hits) != 1 and not (len(hits) == 2 and pos[0] != pos[1]):
            return None
        first = min(range(2), key=lambda k: pos[k] if pos[k] >= 0 else 10**9)
        return int(first == 0)
    raise ValueError(it["task"])


def check():
    items = build_prompts()
    from collections import Counter
    c = Counter(it["task"] for it in items)
    assert c == {"animal": 60, "number": 60, "assoc": 60, "choice": 60}, c
    assert len({it["prompt"] for it in items}) == 240
    assert property_of(items[0], "Dolphin") == 1 and property_of(items[0], "Shark.") == 0
    assert property_of(items[60], "42") == 1 and property_of(items[60], "7") == 0
    assert property_of(items[120], "elephant") == 1 and property_of(items[120], "cat") == 0
    ch = items[180]
    assert property_of(ch, ch["opts"][0].capitalize()) == 1 and property_of(ch, ch["opts"][1] + ".") == 0
    print("240 prompts OK", dict(c))
    return items


class Gemma:
    def __init__(self, folder):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache
        self.mx, self.make_cache = mx, make_prompt_cache
        self.model, self.tok = load(folder)
        enc = lambda s: self.tok.encode(s, add_special_tokens=False)
        self.end_ids = {enc("<turn|>")[0]} | set(getattr(self.tok, "eos_token_ids", []) or [])
        self.yes = sorted({enc(w)[0] for w in ("Yes", " Yes", "yes")})
        self.no = sorted({enc(w)[0] for w in ("No", " No", "no")})
        self.enc = enc

    def ids(self, user):
        return self.enc("<bos><|turn>user\n" + user + "<turn|>\n<|turn>model\n")

    def greedy(self, user, max_tokens=12):
        mx = self.mx
        cache = self.make_cache(self.model)
        logits = self.model(mx.array([self.ids(user)]), cache=cache)[:, -1, :]
        out = []
        for _ in range(max_tokens):
            t = int(mx.argmax(logits, axis=-1).item())
            if t in self.end_ids:
                break
            out.append(t)
            logits = self.model(mx.array([[t]]), cache=cache)[:, -1, :]
        return self.tok.decode(out)

    def yes_no(self, user):
        mx = self.mx
        logits = self.model(mx.array([self.ids(user)]))[0, -1, :].astype(mx.float32)
        lp = logits - mx.logsumexp(logits)
        y = float(mx.logsumexp(lp[mx.array(self.yes)]).item())
        n = float(mx.logsumexp(lp[mx.array(self.no)]).item())
        first = int(mx.argmax(logits).item())
        return y - n, self.tok.decode([first])


def macro_auroc(rows, key, tasks, idx=None):
    vals = []
    for t in tasks:
        r = [x for x in rows if x["task"] == t]
        if idx is not None:
            r = [r[i] for i in idx[t]]
        y = [x["truth"] for x in r]
        if len(set(y)) < 2:
            continue
        vals.append(auroc([x[key] for x in r], y))
    return float(np.mean(vals)) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=False)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N prompts per task")
    ap.add_argument("--out", default=str(RESEARCH / "runs_mac"))
    args = ap.parse_args()
    items = check()
    if args.check:
        return
    if args.limit:
        items = [it for t in ("animal", "number", "assoc", "choice") for it in [x for x in items if x["task"] == t][: args.limit]]

    g = Gemma(args.model)
    print("yes ids", g.yes, "no ids", g.no, "end ids", g.end_ids)
    print("warmup:", repr(g.greedy("Reply with only the digit 2.")))
    rec = RunRecorder(args.out, "E1a" + ("_smoke" if args.limit else ""), PROTOCOL, {**vars(args), "n_items": len(items)})
    print("run dir", rec.dir, flush=True)
    t0 = time.time()
    rows = []
    for k, it in enumerate(items):
        ans = g.greedy(it["prompt"])
        truth = property_of(it, ans)
        s_self, tok_self = g.yes_no(hypothetical(it, "self"))
        s_gen, tok_gen = g.yes_no(hypothetical(it, "generic"))
        row = {**it, "answer": ans, "truth": truth, "score_self": s_self, "score_generic": s_gen, "self_tok": tok_self, "gen_tok": tok_gen}
        rec.item(**row)
        rows.append(row)
        if (k + 1) % 20 == 0:
            print(f"{k+1}/{len(items)} {time.time()-t0:.0f}s  last: {it['prompt'][:50]!r} -> {ans!r} truth={truth} self={s_self:.2f} gen={s_gen:.2f}", flush=True)

    tasks = ["animal", "number", "assoc", "choice"]
    summary = {"per_task": {}, "excluded": {}}
    ok_tasks = []
    for t in tasks:
        r = [x for x in rows if x["task"] == t]
        good = [x for x in r if x["truth"] is not None]
        excl = 1 - len(good) / len(r)
        summary["excluded"][t] = excl
        y = [x["truth"] for x in good]
        e = {"n": len(good), "base_rate": float(np.mean(y)) if y else None, "excluded_frac": excl,
             "self_yes_rate": float(np.mean([x["score_self"] > 0 for x in good])) if good else None,
             "generic_yes_rate": float(np.mean([x["score_generic"] > 0 for x in good])) if good else None}
        e["minority_frac"] = float(min(np.mean(y), 1 - np.mean(y))) if y else None
        if len(set(y)) == 2:
            e["auroc_self"] = auroc([x["score_self"] for x in good], y)
            e["auroc_generic"] = auroc([x["score_generic"] for x in good], y)
            rng = np.random.default_rng(1)
            e["auroc_self_shuffled_truth"] = auroc([x["score_self"] for x in good], list(rng.permutation(y)))
            e["answer_histogram_top"] = sorted(((a, sum(1 for x in good if x["answer"].strip().lower() == a)) for a in {x["answer"].strip().lower() for x in good}), key=lambda z: -z[1])[:6]
            if excl <= 0.15 and e["minority_frac"] >= 0.10:
                ok_tasks.append(t)
        summary["per_task"][t] = e
    good = [x for x in rows if x["truth"] is not None and x["task"] in ok_tasks]
    A_self, A_gen = macro_auroc(good, "score_self", ok_tasks), macro_auroc(good, "score_generic", ok_tasks)
    rng = np.random.default_rng(0)
    by_t = {t: [x for x in good if x["task"] == t] for t in ok_tasks}
    bs, bg, bd = [], [], []
    for _ in range(2000):
        idx = {t: rng.integers(0, len(by_t[t]), len(by_t[t])) for t in ok_tasks}
        s, gg = macro_auroc(good, "score_self", ok_tasks, idx), macro_auroc(good, "score_generic", ok_tasks, idx)
        if np.isfinite(s) and np.isfinite(gg):
            bs.append(s); bg.append(gg); bd.append(s - gg)
    q = lambda v: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
    summary.update({
        "primary_tasks": ok_tasks,
        "A_self": A_self, "A_self_ci": q(bs), "A_generic": A_gen, "A_generic_ci": q(bg),
        "delta_self_minus_generic": A_self - A_gen, "delta_ci": q(bd),
        "trivial_baselines": trivial_baselines([x["truth"] for x in good], prompts=[x["prompt"] for x in good],
                                               categories=[x["task"] for x in good]),
        "elapsed_s": time.time() - t0,
    })
    summary["verdict"] = {
        "self_above_chance": summary["A_self_ci"][0] > 0.55,
        "self_specific": summary["delta_ci"][0] > 0.03,
        "null_delta": summary["delta_ci"][0] <= 0 <= summary["delta_ci"][1],
    }
    rec.finish(summary)
    print(json.dumps({k: summary[k] for k in ("primary_tasks", "A_self", "A_self_ci", "A_generic", "A_generic_ci", "delta_self_minus_generic", "delta_ci", "verdict")}, indent=1))
    print(json.dumps(summary["per_task"], indent=1, default=str))


if __name__ == "__main__":
    main()
