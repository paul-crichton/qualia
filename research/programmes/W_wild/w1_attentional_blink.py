#!/usr/bin/env python3
"""Protocol W1: attentional blink in LLMs (token-stream two-target report).

    PYTHONPATH=<LM Studio mlx site-packages> python3.11 w1_attentional_blink.py --model <folder> --kind G|O [--smoke]

Protocol: research/protocols/W1_attentional_blink.md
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
sys.path.insert(0, str(RESEARCH / "programmes" / "E_self_access"))
from harness import RunRecorder  # noqa: E402
from e1c_cross_model import LM  # noqa: E402

PROTOCOL = RESEARCH / "protocols" / "W1_attentional_blink.md"
LAGS = [1, 2, 3, 4, 5, 6, 8, 10, 13]
LETTERS = [c for c in "ABCDEFHJKLMNPRTUVWXY"]  # no O I S Z B G Q
DUAL = ("Here is a stream of characters:\n{s}\n\nIt contains exactly two digits. What were they, in order? "
        "Reply with only the two digits separated by a space.")
SINGLE = "Here is a stream of characters:\n{s}\n\nIt contains exactly one digit. What was it? Reply with only the digit."
# amendment 1: semantic targets (two animal names among other concrete nouns)
DUAL_SEM = ("Here is a stream of words:\n{s}\n\nExactly two of the words are animals. Which were they, in order? "
            "Reply with only the two animals, separated by a comma.")
SINGLE_SEM = "Here is a stream of words:\n{s}\n\nExactly one of the words is an animal. Which was it? Reply with only the animal."


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def streams_sem(n_per_lag, seed=0):
    sys.path.insert(0, str(RESEARCH / "programmes" / "A_introspection"))
    import concepts as C
    animals = sorted(w for w, k in C.all_concepts() if k == "animals")
    fill = sorted(w for w, k in C.all_concepts() if k not in ("animals", "plants"))
    r = random.Random(seed)
    out = []
    for lag in LAGS:
        for k in range(n_per_lag):
            seq = r.sample(fill, 30)
            p1 = r.randint(6, 12)
            p2 = p1 + lag
            t1, t2 = r.sample(animals, 2)
            dual = list(seq)
            dual[p1], dual[p2] = t1, t2
            single = list(seq)
            single[p2] = t2
            out.append({"lag": lag, "k": k, "p1": p1, "p2": p2, "t1": t1, "t2": t2,
                        "dual": " ".join(dual), "single": " ".join(single)})
    return out


def streams(n_per_lag, seed=0):
    r = random.Random(seed)
    out = []
    for lag in LAGS:
        for k in range(n_per_lag):
            seq = []
            while len(seq) < 30:
                c = r.choice(LETTERS)
                if not seq or seq[-1] != c:
                    seq.append(c)
            p1 = r.randint(6, 12)
            p2 = p1 + lag
            t1, t2 = r.sample("23456789", 2)
            dual = list(seq)
            dual[p1], dual[p2] = t1, t2
            single = list(seq)
            single[p2] = t2
            out.append({"lag": lag, "k": k, "p1": p1, "p2": p2, "t1": t1, "t2": t2,
                        "dual": " ".join(dual), "single": " ".join(single)})
    return out


def boot_mean(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [float("nan")] * 3
    rng = np.random.default_rng(seed)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(x.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", choices=["G", "O"], required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-per-lag", type=int, default=40)
    ap.add_argument("--out", default=str(RESEARCH / "runs_mac"))
    ap.add_argument("--mode", choices=["semantic", "digits"], default="semantic")
    args = ap.parse_args()
    sem = args.mode == "semantic"
    S = (streams_sem if sem else streams)(3 if args.smoke else args.n_per_lag)
    rec = RunRecorder(args.out, f"W1_blink_{args.kind}" + ("_smoke" if args.smoke else ""), PROTOCOL, {**vars(args), "n": len(S)})
    lm = LM(args.kind, args.model)
    toks = lm.enc(" " + S[0]["dual"])
    log("run dir", rec.dir, "tokens for 30-char stream:", len(toks), "(expect ~30 with spaces merged, or ~59)")
    t0 = time.time()
    pat = (lambda s: [w.lower() for w in re.findall(r"[A-Za-z]+", s)]) if sem else (lambda s: re.findall(r"\d", s))
    for i, x in enumerate(S):
        a = lm.greedy((DUAL_SEM if sem else DUAL).format(s=x["dual"]), max_tokens=12)
        d = pat(a)
        x["dual_answer"] = a
        x["t1_ok"] = int(len(d) >= 1 and d[0] == x["t1"])
        x["t2_ok"] = int(len(d) >= 2 and d[1] == x["t2"])
        x["t2_anywhere"] = int(x["t2"] in d)
        x["order_error"] = int(len(d) >= 2 and d[0] == x["t2"] and d[1] == x["t1"])
        b = lm.greedy((SINGLE_SEM if sem else SINGLE).format(s=x["single"]), max_tokens=8)
        db = pat(b)
        x["single_answer"] = b
        x["single_ok"] = int(len(db) >= 1 and db[0] == x["t2"])
        rec.item(**x)
        if (i + 1) % 60 == 0:
            log(f"  {i+1}/{len(S)} {time.time()-t0:.0f}s")

    per = {}
    for lag in LAGS:
        r = [x for x in S if x["lag"] == lag]
        c = [x for x in r if x["t1_ok"]]
        per[lag] = {"n": len(r), "t1_acc": boot_mean([x["t1_ok"] for x in r]), "t2_given_t1": boot_mean([x["t2_ok"] for x in c]),
                    "t2_anywhere": boot_mean([x["t2_anywhere"] for x in r]), "single_t2": boot_mean([x["single_ok"] for x in r]),
                    "order_errors": int(sum(x["order_error"] for x in r))}

    def contrast(key, early, late, cond=None, seed=0):
        rows_e = [x for x in S if x["lag"] in early and (cond is None or x[cond])]
        rows_l = [x for x in S if x["lag"] in late and (cond is None or x[cond])]
        e, l = np.array([x[key] for x in rows_e], float), np.array([x[key] for x in rows_l], float)
        rng = np.random.default_rng(seed)
        b = [l[rng.integers(0, len(l), len(l))].mean() - e[rng.integers(0, len(e), len(e))].mean() for _ in range(2000)]
        return [float(l.mean() - e.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]

    blink = contrast("t2_ok", [2, 3, 4], [8, 10, 13], cond="t1_ok")
    blink_single = contrast("single_ok", [2, 3, 4], [8, 10, 13])
    sparing = contrast("t2_ok", [2, 3, 4], [1], cond="t1_ok")
    ceiling = all(per[l]["t2_given_t1"][0] >= 0.95 for l in LAGS)
    is_blink = blink[1] > 0.05 and (blink_single[1] <= 0 or blink[0] - blink_single[0] > 0.05)
    summary = {"per_lag": per, "blink_late_minus_early_T2givenT1": blink, "same_contrast_single_target": blink_single,
               "lag1_sparing_lag1_minus_early": sparing, "ceiling": ceiling,
               "verdict": "ceiling: uninformative" if ceiling else ("blink" + (" with lag-1 sparing" if sparing[1] > 0 else "")) if is_blink else "no blink",
               "elapsed_s": time.time() - t0}
    rec.finish(summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_lag"}, indent=1))
    for lag in LAGS:
        p = per[lag]
        print(f"  lag {lag:2d}: T1 {p['t1_acc'][0]:.2f}  T2|T1 {p['t2_given_t1'][0]:.2f}  single {p['single_t2'][0]:.2f}  order-err {p['order_errors']}")


if __name__ == "__main__":
    main()
