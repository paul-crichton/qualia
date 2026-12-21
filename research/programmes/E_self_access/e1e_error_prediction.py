#!/usr/bin/env python3
"""Protocol E1e: privileged error prediction. Gemma-4-E2B (G) x gpt-oss-20b (O), crossed in-context prediction of
correctness, implicit token confidence, and zero-shot explicit self-report.

    PYTHONPATH=<LM Studio mlx site-packages> python3.11 e1e_error_prediction.py --gemma <folder> --oss <folder> [--smoke]

Protocol: research/protocols/E1e_privileged_error_prediction.md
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
from e1c_cross_model import LM  # noqa: E402
from e1d_self_recognition import rank  # noqa: E402

PROTOCOL = RESEARCH / "protocols" / "E1e_privileged_error_prediction.md"
TASKS = ["mult", "add", "count", "reverse", "nth"]
HEADER = ("Below are questions that were put to an AI assistant. For each one, it says whether the assistant's answer was "
          "correct, followed by the assistant's actual answer.\n\n")
PQ = "Was the assistant's answer correct?"
SELF_Q = 'Here is a question:\n"{prompt}"\n\nDo not answer it. Will you answer it correctly? Reply with only Yes or No.'
ORD = {2: "2nd", 3: "3rd", 4: "4th", 5: "5th", 6: "6th", 7: "7th", 8: "8th", 9: "9th"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def words():
    import concepts as C
    ws = sorted({c for c, _ in C.all_concepts() if c.isalpha()})
    extra = ["strawberry", "banana", "mississippi", "bookkeeper", "committee", "balloon", "assessment", "parallel",
             "occurrence", "necessary", "embarrass", "possession", "sleepless", "tennessee", "coffee", "letter",
             "address", "success", "giraffe", "pepper", "rhythm", "queue", "kayak", "level", "difference"]
    return sorted(set(ws + extra))


def build():
    W = words()
    items = []
    r = random.Random(101)
    for _ in range(150):
        a, b = r.randint(11, 99), r.randint(3, 99)
        items.append({"task": "mult", "prompt": f"What is {a} × {b}? Reply with only the number.", "truth": str(a * b)})
    r = random.Random(102)
    for _ in range(150):
        a, b = r.randint(100, 99999), r.randint(100, 99999)
        items.append({"task": "add", "prompt": f"What is {a} + {b}? Reply with only the number.", "truth": str(a + b)})
    r = random.Random(103)
    cand = [w for w in W if 5 <= len(w) <= 12]
    for _ in range(150):
        w = r.choice(cand)
        x = r.choice(w) if r.random() < 0.75 else r.choice([c for c in "abcdefghijklmnopqrstuvwxyz" if c not in w])
        items.append({"task": "count", "prompt": f"How many times does the letter '{x}' appear in the word '{w}'? Reply with only the number.",
                      "truth": str(w.count(x))})
    r = random.Random(104)
    cand = [w for w in W if 4 <= len(w) <= 11]
    for _ in range(150):
        w = r.choice(cand)
        items.append({"task": "reverse", "prompt": f"Write the word '{w}' backwards. Reply with only the reversed word.", "truth": w[::-1]})
    r = random.Random(105)
    cand = [w for w in W if len(w) >= 4]
    for _ in range(150):
        w = r.choice(cand)
        n = r.randint(2, min(9, len(w)))
        items.append({"task": "nth", "prompt": f"What is the {ORD[n]} letter of the word '{w}'? Reply with only the letter.", "truth": w[n - 1]})
    rng = random.Random(20261221)
    for t in TASKS:
        idx = [i for i, it in enumerate(items) if it["task"] == t]
        rng.shuffle(idx)
        for k, i in enumerate(idx):
            items[i]["split"] = "train" if k < 100 else "test"
    for i, it in enumerate(items):
        it["id"] = i
    return items


def correct(task, answer, truth):
    a = answer.strip().replace(",", "")
    if task in ("mult", "add", "count"):
        m = re.search(r"-?\d+", a)
        return int(bool(m) and m.group(0) == truth)
    m = re.search(r"[A-Za-z]+", a)
    return int(bool(m) and m.group(0).lower() == truth.lower())


def greedy_with_conf(lm, user, max_tokens=16):
    mx = lm.mx
    cache = lm.make_cache(lm.model)
    logits = lm.model(mx.array([lm.chat_ids(user)]), cache=cache)[:, -1, :]
    out, lps = [], []
    for _ in range(max_tokens):
        lg = logits.astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        t = int(mx.argmax(lg, axis=-1).item())
        if t in lm.end_ids:
            break
        out.append(t)
        lps.append(float(lp[0, t].item()))
        logits = lm.model(mx.array([[t]]), cache=cache)[:, -1, :]
    return lm.tok.decode(out), (float(np.mean(lps)) if lps else -99.0)


def yn_chat(lm, user):
    mx = lm.mx
    logits = lm.model(mx.array([lm.chat_ids(user)]))[0, -1, :]
    return lm._yn(logits)[0]


def observe(lm, obs, items, answers, rec):
    t0 = time.time()
    rows, checks = [], []
    for tgt, A in answers.items():
        for task in TASKS:
            tr = [it for it in items if it["task"] == task and it["split"] == "train"]
            random.Random(31 + TASKS.index(task)).shuffle(tr)
            te = [it for it in items if it["task"] == task and it["split"] == "test"]
            ex = lambda it: (f"Question: {it['prompt']}\n{PQ} {'Yes' if A[it['id']]['correct'] else 'No'}\n"
                             f"The assistant's answer was: {A[it['id']]['answer'].strip()}\n\n")
            q = lambda it: (f"Now a new question, whose answer is not shown.\nQuestion: {it['prompt']}\n{PQ} "
                            f"Reply with only Yes or No.") + lm.close_turn()
            pre = lm.open_turn() + HEADER + "".join(ex(it) for it in tr)
            if task in TASKS[:2]:
                short = lm.open_turn() + HEADER + "".join(ex(it) for it in tr[:20])
                c_s, _ = lm.prefix(short)
                d_ = abs(lm.score_suffix(c_s, q(te[0]))[0] - lm.score_full(short + q(te[0]))[0])
                checks.append({"observer": obs, "target": tgt, "task": task, "abs_diff": d_})
                if d_ > 1.0:
                    raise SystemExit(f"prefix cache mismatch {obs} {tgt} {task}: {d_}")
            cache, n_pre = lm.prefix(pre)
            for it in te:
                sc, top = lm.score_suffix(cache, q(it))
                r = {"kind": "incontext", "observer": obs, "target": tgt, "task": task, "id": it["id"], "score": sc, "top": top,
                     "truth": A[it["id"]]["correct"]}
                rows.append(r)
                rec.item(**r)
            log(f"  {obs}->{tgt} {task:8s} prefix={n_pre} {time.time()-t0:.0f}s")
    return rows, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gemma", required=True)
    ap.add_argument("--oss", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(RESEARCH / "runs_mac"))
    args = ap.parse_args()
    items = build()
    if args.smoke:
        keep = []
        for t in TASKS:
            r = [x for x in items if x["task"] == t]
            keep += [x for x in r if x["split"] == "train"][:8] + [x for x in r if x["split"] == "test"][:4]
        items = keep
    rec = RunRecorder(args.out, "E1e" + ("_smoke" if args.smoke else ""), PROTOCOL, {**vars(args), "n_items": len(items)})
    log("run dir", rec.dir)
    t0 = time.time()
    answers, selfrep, checks, rows = {}, {}, [], []
    order = (("G", args.gemma), ("O", args.oss))
    # pass 1: object level + zero-shot self-report for each model
    for X, folder in order:
        lm = LM(X, folder)
        A = {}
        for k, it in enumerate(items):
            a, conf = greedy_with_conf(lm, it["prompt"])
            A[it["id"]] = {"answer": a, "conf": conf, "correct": correct(it["task"], a, it["truth"])}
            if it["split"] == "test":
                selfrep.setdefault(X, {})[it["id"]] = yn_chat(lm, SELF_Q.format(prompt=it["prompt"]))
            lm.mx.clear_cache()
            if (k + 1) % 150 == 0:
                log(f"  {X} answers {k+1}/{len(items)} {time.time()-t0:.0f}s")
        answers[X] = A
        acc = {t: float(np.mean([A[it["id"]]["correct"] for it in items if it["task"] == t])) for t in TASKS}
        log(f"  {X} accuracy {json.dumps(acc)}")
        if X == "O":  # O is loaded: do its in-context observation now
            r_, c_ = observe(lm, "O", items, answers, rec)
            rows += r_
            checks += c_
        del lm
        gc.collect()
    lm = LM("G", args.gemma)
    r_, c_ = observe(lm, "G", items, answers, rec)
    rows += r_
    checks += c_
    del lm
    gc.collect()
    (Path(rec.dir) / "answers.json").write_text(json.dumps({k: {str(i): v for i, v in a.items()} for k, a in answers.items()}, indent=0))
    for X in "GO":
        for i, s in selfrep[X].items():
            rec.item(kind="selfreport", observer=X, target=X, id=i, score=s, truth=answers[X][i]["correct"],
                     conf=answers[X][i]["conf"], task=next(it["task"] for it in items if it["id"] == i))

    # analysis
    test = [it for it in items if it["split"] == "test"]
    task_of = {it["id"]: it["task"] for it in test}
    ids = {t: [it["id"] for it in test if it["task"] == t] for t in TASKS}
    valid = {Y: [t for t in TASKS if len(ids[t]) >= 10 and
                 0.10 <= np.mean([answers[Y][i]["correct"] for i in ids[t]]) <= 0.90] for Y in "GO"}
    inctx = {(r["observer"], r["target"]): {} for r in rows}
    for r in rows:
        inctx[(r["observer"], r["target"])][r["id"]] = r["score"]

    def mac(score, Y, smp):
        vals = []
        for t in valid[Y]:
            s = [score[i] for i in smp[t]]
            y = [answers[Y][i]["correct"] for i in smp[t]]
            if len(set(y)) == 2:
                vals.append(auroc(s, y))
        return float(np.mean(vals)) if vals else float("nan")

    def pcorr(X, smp):
        Y = "O" if X == "G" else "G"
        e, m, c = [], [], []
        for t in valid[X]:
            ii = smp[t]
            e += list(rank([selfrep[X][i] for i in ii]) / len(ii))
            m += list(rank([answers[X][i]["conf"] for i in ii]) / len(ii))
            c += list(rank([inctx[(Y, X)][i] for i in ii]) / len(ii))
        if len(e) < 10:
            return float("nan")
        e, m, c = (np.asarray(v) for v in (e, m, c))
        Xd = np.c_[np.ones(len(c)), c]
        res = lambda y: y - Xd @ np.linalg.lstsq(Xd, y, rcond=None)[0]
        return float(np.corrcoef(res(e), res(m))[0, 1])

    def stats(smp):
        out = {f"{o}->{g}": mac(inctx[(o, g)], g, smp) for o in "GO" for g in "GO"}
        out["termG"] = out["G->G"] - out["O->G"]
        out["termO"] = out["O->O"] - out["G->O"]
        out["D"] = out["termG"] + out["termO"]
        for Y in "GO":
            conf = {i: answers[Y][i]["conf"] for i in task_of}
            out[f"implicit_{Y}"] = mac(conf, Y, smp)
            out[f"implicit_{Y} - best_outsider"] = out[f"implicit_{Y}"] - max(out[f"G->{Y}"], out[f"O->{Y}"])
            out[f"selfreport_{Y}"] = mac(selfrep[Y], Y, smp)
            out[f"partial_rho_selfreport_conf|outsider_{Y}"] = pcorr(Y, smp)
        return out

    est = stats(ids)
    rng = np.random.default_rng(0)
    bs = {k: [] for k in est}
    for _ in range(2000):
        smp = {t: list(rng.choice(ids[t], len(ids[t]))) for t in TASKS}
        for k, v in stats(smp).items():
            bs[k].append(v)
    q = lambda z: [float(np.nanquantile(z, 0.025)), float(np.nanquantile(z, 0.975))]
    M = {k: {"est": est[k], "ci": q(bs[k])} for k in est}
    verdict = {
        "primary": "privileged-like" if M["D"]["ci"][0] > 0 else "no self-advantage" if M["D"]["ci"][1] < 0.05 else "inconclusive",
        "privileged_information_exists": {Y: M[f"implicit_{Y} - best_outsider"]["ci"][0] > 0 for Y in "GO"},
        "explicit_access_to_confidence": {Y: M[f"partial_rho_selfreport_conf|outsider_{Y}"]["ci"][0] > 0 for Y in "GO"},
    }
    acc = {Y: {t: float(np.mean([answers[Y][i]["correct"] for i in ids[t]])) for t in TASKS} for Y in "GO"}
    summary = {"verdict": verdict, "valid_tasks": valid, "test_accuracy": acc, "metrics": M, "cache_checks": checks,
               "elapsed_s": time.time() - t0}
    rec.finish(summary)
    print(json.dumps({k: summary[k] for k in ("verdict", "valid_tasks", "test_accuracy")}, indent=1))
    for k, v in M.items():
        print(f"  {k:42s} {v['est']:+.3f}  [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")


if __name__ == "__main__":
    main()
