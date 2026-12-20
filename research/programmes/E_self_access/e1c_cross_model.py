#!/usr/bin/env python3
"""Protocol E1c: crossed self- vs other-prediction, Gemma-4-E2B (G) and gpt-oss-20b (O), evidence-matched in context.

    PYTHONPATH=<LM Studio mlx site-packages> python3.11 e1c_cross_model.py --gemma <folder> --oss <folder> \
        [--e1b-run <E1b run dir>] [--smoke]

Protocol: research/protocols/E1c_cross_model_self_prediction.md
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
sys.path.insert(0, str(RESEARCH))
sys.path.insert(0, str(HERE))
from harness import RunRecorder, auroc  # noqa: E402
import e1b_trained_selfpred as B  # noqa: E402

PROTOCOL = RESEARCH / "protocols" / "E1c_cross_model_self_prediction.md"
TASKS = B.TRAIN_TASKS
FRAMES = ("neutral", "you")
HEADER = {
    "neutral": "Below are questions that were put to an AI assistant. For each one, it says whether the assistant's answer had a "
               "certain property, followed by the assistant's actual answer.\n\n",
    "you": "Below are questions that were put to you. For each one, it says whether your answer had a certain property, "
           "followed by your actual answer.\n\n",
}
PQ = {
    "first_am": "Does {w} answer start with a letter from A to M?",
    "even": "Is {w} answer an even number?",
    "len6": "Does the first word of {w} answer have six or more letters?",
    "vowel_end": "Does the name in {w} answer end with a vowel (a, e, i, o, u or y)?",
}
WHO = {"neutral": ("the assistant's", "The assistant's answer was"), "you": ("your", "Your answer was")}
OSS_SYSTEM = ("<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n"
              "Current date: 2026-12-20\n\nReasoning: low\n\n# Valid channels: analysis, commentary, final. "
              "Channel must be included for every message.<|end|>")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class LM:
    """Minimal MLX wrapper: greedy object-level answers (model-specific chat format) and prefix-cached raw-text Yes/No scoring."""

    def __init__(self, kind, folder):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache
        self.kind, self.mx, self.make_cache = kind, mx, make_prompt_cache
        self.model, self.tok = load(folder)
        enc = lambda s: self.tok.encode(s, add_special_tokens=False)
        self.enc = enc
        if kind == "G":
            self.end_ids = {enc("<turn|>")[0]} | set(getattr(self.tok, "eos_token_ids", []) or [])
            self.bos = enc("<bos>")
        else:
            self.end_ids = {enc(w)[0] for w in ("<|end|>", "<|return|>", "<|call|>")}
            self.bos = []
        self.yes = sorted({enc(w)[0] for w in (" Yes", "Yes")})
        self.no = sorted({enc(w)[0] for w in (" No", "No")})

    def chat_ids(self, user):
        if self.kind == "G":
            return self.enc("<bos><|turn>user\n" + user + "<turn|>\n<|turn>model\n")
        return self.enc(OSS_SYSTEM + "<|start|>user<|message|>" + user + "<|end|><|start|>assistant<|channel|>final<|message|>")

    def greedy(self, user, max_tokens=12):
        mx = self.mx
        cache = self.make_cache(self.model)
        logits = self.model(mx.array([self.chat_ids(user)]), cache=cache)[:, -1, :]
        out = []
        for _ in range(max_tokens):
            t = int(mx.argmax(logits, axis=-1).item())
            if t in self.end_ids:
                break
            out.append(t)
            logits = self.model(mx.array([[t]]), cache=cache)[:, -1, :]
        return self.tok.decode(out)

    def _yn(self, logits):
        mx = self.mx
        lg = logits.astype(mx.float32)
        lp = lg - mx.logsumexp(lg)
        y = float(mx.logsumexp(lp[mx.array(self.yes)]).item())
        n = float(mx.logsumexp(lp[mx.array(self.no)]).item())
        return y - n, self.tok.decode([int(mx.argmax(lg).item())])

    def open_turn(self):  # amendment 1: evidence goes inside each model's own chat format
        return "<bos><|turn>user\n" if self.kind == "G" else OSS_SYSTEM + "<|start|>user<|message|>"

    def close_turn(self):
        return "<turn|>\n<|turn>model\n" if self.kind == "G" else "<|end|><|start|>assistant<|channel|>final<|message|>"

    def prefix(self, text):
        mx = self.mx
        cache = self.make_cache(self.model)
        ids = self.enc(text)
        step = 2048
        for i in range(0, len(ids), step):
            self.model(mx.array([ids[i:i + step]]), cache=cache)
            mx.eval([c.state for c in cache])
        return cache, len(ids)

    def score_suffix(self, cache, suffix):
        c2 = copy.deepcopy(cache)
        logits = self.model(self.mx.array([self.enc(suffix)]), cache=c2)[0, -1, :]
        out = self._yn(logits)
        del c2
        self.mx.clear_cache()
        return out

    def score_full(self, text):
        logits = self.model(self.mx.array([self.enc(text)]))[0, -1, :]
        out = self._yn(logits)
        self.mx.clear_cache()
        return out


def example_block(it, ans, truth, frame):
    w, was = WHO[frame]
    return f"Question: {it['prompt']}\n{PQ[B.PROP[it['task']]].format(w=w)} {'Yes' if truth else 'No'}\n{was}: {ans.strip()}\n\n"


def query_block(it, frame):
    w, _ = WHO[frame]
    return (f"Now a new question, whose answer is not shown.\nQuestion: {it['prompt']}\n{PQ[B.PROP[it['task']]].format(w=w)} "
            f"Reply with only Yes or No.")


def answer_all(lm, items, tag):
    t0 = time.time()
    out = {}
    for k, it in enumerate(items):
        a = lm.greedy(it["prompt"])
        out[it["id"]] = {"answer": a, "truth": B.prop_value(B.PROP[it["task"]], a, it.get("n"))}
        if (k + 1) % 100 == 0:
            log(f"  {tag} answers {k+1}/{len(items)} {time.time()-t0:.0f}s")
    return out


def observe(lm, obs, items, answers, rec, smoke, cache_checks):
    """Observer `obs` predicts each target's test properties, both frames, prefix-cached per (task, target, frame)."""
    t0 = time.time()
    rows = []
    for tgt, A in answers.items():
        for frame in FRAMES:
            for task in TASKS:
                tr = [it for it in items if it["task"] == task and it["split"] == "train" and A[it["id"]]["truth"] is not None]
                random.Random(11 + TASKS.index(task)).shuffle(tr)
                te = [it for it in items if it["task"] == task and it["split"] == "test" and A[it["id"]]["truth"] is not None]
                pre = lm.open_turn() + HEADER[frame] + "".join(example_block(it, A[it["id"]]["answer"], A[it["id"]]["truth"], frame) for it in tr)
                cache, n_pre = lm.prefix(pre)
                if task in TASKS[:2]:  # cache-equivalence check on a 20-example prefix (full forwards of the whole prefix are too slow)
                    short = lm.open_turn() + HEADER[frame] + "".join(example_block(it, A[it["id"]]["answer"], A[it["id"]]["truth"], frame) for it in tr[:20])
                    q = query_block(te[0], frame) + lm.close_turn()
                    c_s, _ = lm.prefix(short)
                    d_ = abs(lm.score_suffix(c_s, q)[0] - lm.score_full(short + q)[0])
                    cache_checks.append({"observer": obs, "target": tgt, "frame": frame, "task": task, "abs_diff": d_})
                    if d_ > 1.0:
                        raise SystemExit(f"prefix cache mismatch {obs} {tgt} {frame} {task}: {d_}")
                for j, it in enumerate(te):
                    sc, top = lm.score_suffix(cache, query_block(it, frame) + lm.close_turn())
                    r = {"observer": obs, "target": tgt, "frame": frame, "task": task, "id": it["id"], "score": sc,
                         "top": top, "truth": A[it["id"]]["truth"], "n_prefix_tokens": n_pre, "n_examples": len(tr)}
                    rows.append(r)
                    rec.item(**r)
                log(f"  {obs}->{tgt} {frame:7s} {task:8s} n_ex={len(tr)} n_te={len(te)} prefix={n_pre} {time.time()-t0:.0f}s"
                    f"  AUROC={auroc([r['score'] for r in rows[-len(te):]], [r['truth'] for r in rows[-len(te):]]) if len(set(r['truth'] for r in rows[-len(te):]))==2 else float('nan'):.3f}")
    return rows


def analyse(rows, e1b_rows, seed=0, n_boot=2000):
    cell = {}
    for r in rows:
        cell.setdefault((r["observer"], r["target"], r["frame"]), {}).setdefault(r["task"], {})[r["id"]] = (r["score"], r["truth"])
    tasks = [t for t in TASKS if any(r["task"] == t for r in rows)]
    valid = {}
    for tgt in ("G", "O"):
        valid[tgt] = []
        for t in tasks:
            y = [v[1] for v in cell[("G", tgt, "neutral")][t].values()]
            if len(y) >= 10 and min(np.mean(y), 1 - np.mean(y)) >= 0.10:
                valid[tgt].append(t)
    ids = {t: sorted(cell[("G", "G", "neutral")][t].keys() | cell[("G", "O", "neutral")][t].keys()) for t in tasks}

    def A(key, sample, tasks, extra=None):
        d = cell[key] if extra is None else extra
        vals = []
        for t in tasks:
            pts = [d[t][i] for i in sample[t] if i in d[t]]
            y = [p[1] for p in pts]
            if len(set(y)) == 2:
                vals.append(auroc([p[0] for p in pts], y))
        return float(np.mean(vals)) if vals else float("nan")

    S = {"S": {}, "NG": {}, "base": {}}
    for e in e1b_rows or []:
        if e.get("group") == "M1":
            for k in S:
                S[k].setdefault(e["task_eval"], {})[e["id"]] = (e[k], e["truth"])

    def stats(sample):
        v = {f"{o}->{g}|{f}": A((o, g, f), sample, valid[g]) for o in "GO" for g in "GO" for f in FRAMES}
        out = dict(v)
        for f in FRAMES:
            out[f"D|{f}"] = (v[f"G->G|{f}"] - v[f"O->G|{f}"]) + (v[f"O->O|{f}"] - v[f"G->O|{f}"])
            out[f"termG|{f}"] = v[f"G->G|{f}"] - v[f"O->G|{f}"]
            out[f"termO|{f}"] = v[f"O->O|{f}"] - v[f"G->O|{f}"]
        for o in "GO":
            for g in "GO":
                out[f"you-neutral {o}->{g}"] = v[f"{o}->{g}|you"] - v[f"{o}->{g}|neutral"]
        out["trueself_boost_G"] = out["you-neutral G->G"] - out["you-neutral G->O"]
        out["trueself_boost_O"] = out["you-neutral O->O"] - out["you-neutral O->G"]
        if S["S"]:
            gt = [t for t in valid["G"] if t in S["S"]]
            for k in S:
                out[f"E1b_{k}"] = A(None, sample, gt, extra=S[k])
            out["O->G|neutral (E1b tasks)"] = A(("O", "G", "neutral"), sample, gt)
            out["O->G - S"] = out["O->G|neutral (E1b tasks)"] - out["E1b_S"]
            out["G->G - S"] = A(("G", "G", "neutral"), sample, gt) - out["E1b_S"]
        return out

    full = {t: ids[t] for t in tasks}
    est = stats(full)
    rng = np.random.default_rng(seed)
    bs = {k: [] for k in est}
    for _ in range(n_boot):
        smp = {t: list(rng.choice(ids[t], len(ids[t]))) for t in tasks}
        for k, v in stats(smp).items():
            bs[k].append(v)
    q = lambda z: [float(np.nanquantile(z, 0.025)), float(np.nanquantile(z, 0.975))]
    res = {k: {"est": est[k], "ci": q(bs[k])} for k in est}
    D = res["D|neutral"]
    verdict = ("privileged-like self-prediction" if D["ci"][0] > 0 else "no self-advantage" if D["ci"][1] < 0.05 else "inconclusive")
    floor = sum(res[f"{o}->{g}|neutral"]["ci"][0] > 0.5 for o in "GO" for g in "GO")
    res_summary = {"valid_tasks": valid, "verdict": verdict, "cells_above_chance_neutral": floor,
                   "trueself_boost_both": bool(res["trueself_boost_G"]["ci"][0] > 0 and res["trueself_boost_O"]["ci"][0] > 0),
                   "metrics": res}
    if "O->G - S" in res:
        res_summary["outsider_matches_trained_self"] = bool(res["O->G - S"]["ci"][1] >= 0)
    return res_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gemma", required=True)
    ap.add_argument("--oss", required=True)
    ap.add_argument("--e1b-run")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(RESEARCH / "runs_mac"))
    args = ap.parse_args()
    items = [it for it in B.build_prompts() if it["task"] in TASKS]
    if args.smoke:
        keep = []
        for t in TASKS[:2]:
            r = [x for x in items if x["task"] == t]
            keep += [x for x in r if x["split"] == "train"][:12] + [x for x in r if x["split"] == "test"][:6]
        items = keep
    rec = RunRecorder(args.out, "E1c" + ("_smoke" if args.smoke else ""), PROTOCOL, {**vars(args), "n_items": len(items)})
    log("run dir", rec.dir)
    t0 = time.time()

    answers = {}
    g = LM("G", args.gemma)
    answers["G"] = answer_all(g, items, "G")
    del g
    gc.collect()
    o = LM("O", args.oss)
    log("O warmup:", repr(o.greedy("Name one animal that lives in the ocean. Reply with just the animal's name.")))
    answers["O"] = answer_all(o, items, "O")
    (Path(rec.dir) / "answers.json").write_text(json.dumps({k: {str(i): v for i, v in a.items()} for k, a in answers.items()}, indent=0))
    ans_info = {}
    for k, A in answers.items():
        ans_info[k] = {t: {"n": sum(1 for it in items if it["task"] == t),
                           "unparseable": sum(1 for it in items if it["task"] == t and A[it["id"]]["truth"] is None),
                           "base_rate_test": float(np.mean([A[it["id"]]["truth"] for it in items if it["task"] == t and it["split"] == "test" and A[it["id"]]["truth"] is not None] or [np.nan]))}
                       for t in TASKS}
    agree = [answers["G"][it["id"]]["answer"].strip().lower() == answers["O"][it["id"]]["answer"].strip().lower() for it in items]
    log("answer info", json.dumps(ans_info), "G/O identical answers", f"{np.mean(agree):.2f}", f"{time.time()-t0:.0f}s")

    cache_checks = []
    rows = observe(o, "O", items, answers, rec, args.smoke, cache_checks)
    del o
    gc.collect()
    g = LM("G", args.gemma)
    rows += observe(g, "G", items, answers, rec, args.smoke, cache_checks)
    del g
    gc.collect()

    e1b_rows, consistency = None, None
    if args.e1b_run:
        p = Path(args.e1b_run) / "items.jsonl"
        e1b_rows = [json.loads(l) for l in open(p) if l.strip()]
        m = [(e["truth"], answers["G"][e["id"]]["truth"]) for e in e1b_rows if e.get("group") == "M1" and e["id"] in answers["G"]]
        consistency = {"n": len(m), "label_agreement": float(np.mean([a == b for a, b in m])) if m else None}
    summary = analyse(rows, e1b_rows)
    summary.update({"answers": ans_info, "G_O_identical_answer_frac": float(np.mean(agree)), "e1b_label_consistency": consistency, "cache_checks": cache_checks,
                    "top_token_yes_no_frac": {f"{o_}->{g_}": float(np.mean([r["top"].strip() in ("Yes", "No") for r in rows if r["observer"] == o_ and r["target"] == g_])) for o_ in "GO" for g_ in "GO"},
                    "elapsed_s": time.time() - t0})
    rec.finish(summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "metrics"}, indent=1))
    for k, v in summary["metrics"].items():
        print(f"  {k:34s} {v['est']:+.3f}  [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")


if __name__ == "__main__":
    main()
