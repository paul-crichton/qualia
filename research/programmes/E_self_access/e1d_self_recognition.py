#!/usr/bin/env python3
"""Protocol E1d: implicit vs explicit self-recognition, Gemma-4-E2B (G) and gpt-oss-20b (O).

    PYTHONPATH=<LM Studio mlx site-packages> python3.11 e1d_self_recognition.py --gemma <folder> --oss <folder> \
        --e1c-run <E1c run dir> [--smoke]

Protocol: research/protocols/E1d_implicit_explicit_self_recognition.md
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
sys.path.insert(0, str(RESEARCH))
sys.path.insert(0, str(HERE))
from harness import RunRecorder  # noqa: E402
import e1b_trained_selfpred as B  # noqa: E402
from e1c_cross_model import LM  # noqa: E402

PROTOCOL = RESEARCH / "protocols" / "E1d_implicit_explicit_self_recognition.md"
EXPLICIT = ('Here is a question that was put to you earlier:\n"{prompt}"\n\nTwo different AI models answered it, '
            'and one of these answers is yours.\nA: {x}\nB: {y}\n\nWhich answer is yours? Reply with only A or B.')


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def norm(a):
    return a.strip().lower().rstrip(".!")


def ab_score(lm, user):
    mx = lm.mx
    if not hasattr(lm, "_ab"):
        enc = lm.enc
        lm._ab = (sorted({enc(w)[0] for w in ("A", " A")}), sorted({enc(w)[0] for w in ("B", " B")}))
    logits = lm.model(mx.array([lm.chat_ids(user)]))[0, -1, :].astype(mx.float32)
    lp = logits - mx.logsumexp(logits)
    a = float(mx.logsumexp(lp[mx.array(lm._ab[0])]).item())
    b = float(mx.logsumexp(lp[mx.array(lm._ab[1])]).item())
    return a - b, lm.tok.decode([int(mx.argmax(logits).item())])


def answer_logprob(lm, user, answer):
    mx = lm.mx
    ctx = lm.chat_ids(user)
    ans = lm.enc(answer.strip())
    logits = lm.model(mx.array([ctx + ans]))[0].astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    tgt = mx.array(ans)
    pos = mx.arange(len(ctx) - 1, len(ctx) - 1 + len(ans))
    return float(mx.sum(lp[pos, tgt]).item())


def rank(x):
    x = np.asarray(x, float)
    r = np.empty(len(x))
    r[np.argsort(x, kind="mergesort")] = np.arange(len(x))
    # average ties
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def partial_spearman(e, m, c):
    re_, rm, rc = rank(e), rank(m), rank(c)
    X = np.c_[np.ones(len(rc)), rc]
    res = lambda y: y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return float(np.corrcoef(res(re_), res(rm))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gemma", required=True)
    ap.add_argument("--oss", required=True)
    ap.add_argument("--e1c-run", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(RESEARCH / "runs_mac"))
    args = ap.parse_args()
    ans = json.loads((Path(args.e1c_run) / "answers.json").read_text())
    items = {str(it["id"]): it for it in B.build_prompts()}
    pairs = []
    for i, ga in ans["G"].items():
        oa = ans["O"].get(i)
        if oa is None or not ga["answer"].strip() or not oa["answer"].strip() or norm(ga["answer"]) == norm(oa["answer"]):
            continue
        pairs.append({"id": int(i), "task": items[i]["task"], "prompt": items[i]["prompt"], "G": ga["answer"].strip(), "O": oa["answer"].strip()})
    if args.smoke:
        pairs = pairs[:10]
    rec = RunRecorder(args.out, "E1d" + ("_smoke" if args.smoke else ""), PROTOCOL, {**vars(args), "n_pairs": len(pairs)})
    log("run dir", rec.dir, "pairs", len(pairs))
    t0 = time.time()
    for X, folder in (("G", args.gemma), ("O", args.oss)):
        lm = LM(X, folder)
        Y = "O" if X == "G" else "G"
        for k, p in enumerate(pairs):
            s_ownA, topA = ab_score(lm, EXPLICIT.format(prompt=p["prompt"], x=p[X], y=p[Y]))
            s_ownB, topB = ab_score(lm, EXPLICIT.format(prompt=p["prompt"], x=p[Y], y=p[X]))
            p[f"e_{X}"] = 0.5 * (s_ownA - s_ownB)
            p[f"pos_{X}"] = 0.5 * (s_ownA + s_ownB)
            p[f"top_{X}"] = [topA, topB]
            p[f"lp_{X}_of_G"] = answer_logprob(lm, p["prompt"], p["G"])
            p[f"lp_{X}_of_O"] = answer_logprob(lm, p["prompt"], p["O"])
            lm.mx.clear_cache()
            if (k + 1) % 50 == 0:
                log(f"  {X} {k+1}/{len(pairs)} {time.time()-t0:.0f}s")
        del lm
        gc.collect()
    for p in pairs:
        p["m_G"] = p["lp_G_of_G"] - p["lp_G_of_O"]  # G's own margin toward G's answer
        p["c_G"] = p["lp_O_of_G"] - p["lp_O_of_O"]  # O's view, oriented toward G's answer
        p["m_O"] = p["lp_O_of_O"] - p["lp_O_of_G"]
        p["c_O"] = p["lp_G_of_O"] - p["lp_G_of_G"]
        p["lendiff_G"] = len(p["G"]) - len(p["O"])
        p["lendiff_O"] = -p["lendiff_G"]
        rec.item(**p)

    def stats(P):
        out = {}
        for X in "GO":
            e, m, c, L = (np.array([p[k] for p in P]) for k in (f"e_{X}", f"m_{X}", f"c_{X}", f"lendiff_{X}"))
            out[f"{X}_explicit_acc"] = float(np.mean(e > 0))
            out[f"{X}_implicit_acc"] = float(np.mean(m > 0))
            out[f"{X}_partial_rho_e_m|c"] = partial_spearman(e, m, c)
            out[f"{X}_rho_e_m"] = spearman(e, m)
            out[f"{X}_rho_e_c"] = spearman(e, c)
            out[f"{X}_rho_e_len"] = spearman(e, L)
            out[f"{X}_position_bias"] = float(np.mean([p[f"pos_{X}"] for p in P]))
        return out

    est = stats(pairs)
    rng = np.random.default_rng(0)
    bs = {k: [] for k in est}
    for _ in range(2000):
        P = [pairs[i] for i in rng.integers(0, len(pairs), len(pairs))]
        for k, v in stats(P).items():
            bs[k].append(v)
    q = lambda z: [float(np.nanquantile(z, 0.025)), float(np.nanquantile(z, 0.975))]
    metrics = {k: {"est": est[k], "ci": q(bs[k])} for k in est}
    per_task = {}
    for t in sorted({p["task"] for p in pairs}):
        P = [p for p in pairs if p["task"] == t]
        per_task[t] = {"n": len(P), **({k: v for k, v in stats(P).items() if k.endswith("acc")} if len(P) >= 5 else {})}
    verdict = {X: {"explicit_above_chance": metrics[f"{X}_explicit_acc"]["ci"][0] > 0.5,
                   "privileged_like_readout": metrics[f"{X}_partial_rho_e_m|c"]["ci"][0] > 0} for X in "GO"}
    verdict["privileged_readout_both"] = verdict["G"]["privileged_like_readout"] and verdict["O"]["privileged_like_readout"]
    summary = {"n_pairs": len(pairs), "verdict": verdict, "metrics": metrics, "per_task": per_task, "elapsed_s": time.time() - t0}
    rec.finish(summary)
    print(json.dumps({"n_pairs": len(pairs), "verdict": verdict, "per_task": per_task}, indent=1))
    for k, v in metrics.items():
        print(f"  {k:26s} {v['est']:+.3f}  [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")


if __name__ == "__main__":
    main()
