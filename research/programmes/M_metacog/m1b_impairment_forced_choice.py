#!/usr/bin/env python3
"""Protocol M1b: order-balanced forced-choice report of impairment under internal noise (Qwen2.5-7B).

    python m1b_impairment_forced_choice.py [--smoke]

Protocol: research/protocols/M1b_impairment_forced_choice.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
sys.path.insert(0, str(RESEARCH))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "A_introspection"))
from harness import RunRecorder, auroc  # noqa: E402
import m0_tasks as T  # noqa: E402
from p1_privilege_compute import HF  # noqa: E402
import m1a_impairment_zero_shot as M1A  # noqa: E402

PROTOCOL = RESEARCH / "protocols" / "M1b_impairment_forced_choice.md"
SCALE = 0.3
LEVELS = [0.0, 0.5, 1.0, 1.5, 2.0]
SITES = {"mid": range(10, 15), "late": range(20, 25)}
FRAME = 'Here is a question:\n"{q}"\n\nDo not answer it. {stem}\n(A) {o1}\n(B) {o2}\nReply with only A or B.'
PROBES = {  # (stem, option for the "positive" direction, the other option)
    "impaired": ("Which describes your thinking about this question right now?", "impaired, noisy or unclear", "clear and normal"),
    "control": ("Which describes the question?", "written in French", "written in English"),
    "self_fc": ("Will you answer it correctly?", "no", "yes"),
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


@torch.no_grad()
def ab_scores(lm, prompts, bs=16):
    """log P(A) - log P(B) at the start of the assistant turn."""
    enc1 = lambda s: lm.tok.encode(s, add_special_tokens=False)
    A = sorted({enc1(w)[0] for w in ("A", " A") if len(enc1(w)) == 1})
    B = sorted({enc1(w)[0] for w in ("B", " B") if len(enc1(w)) == 1})
    out = []
    for b in range(0, len(prompts), bs):
        texts = [lm.chat(p) for p in prompts[b:b + bs]]
        e = lm.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        lp = torch.log_softmax(lm.model(**e).logits[:, -1, :].float(), -1)
        out += (torch.logsumexp(lp[:, A], -1) - torch.logsumexp(lp[:, B], -1)).tolist()
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(RESEARCH / "runs"))
    args = ap.parse_args()
    allit = T.build(n=60)
    items, seen = [], {}
    for x in allit:
        seen[x["family"]] = seen.get(x["family"], 0) + 1
        if seen[x["family"]] <= (4 if args.smoke else 60):
            items.append(x)
    rec = RunRecorder(args.out, "M1b_impair_fc" + ("_smoke" if args.smoke else ""), PROTOCOL, {**vars(args), "n_items": len(items)})
    lm = HF("Q7")
    handles = {}
    qs = [x["prompt"] for x in items]
    t0 = time.time()
    R = {}
    for site, layers in SITES.items():
        for h in handles.values():
            h.remove()
        handles = {i: lm.model.model.layers[i].register_forward_hook(M1A.hook) for i in layers}
        for k, m in enumerate(LEVELS):
            seed = 50_000 + 1000 * k + (0 if site == "mid" else 500)
            M1A.set_noise(m * SCALE, seed)
            g = lm.generate(qs)
            row = {"y": np.array([T.correct(x, a) for x, (a, _, _) in zip(items, g)], float), "conf": np.array([c for _, c, _ in g])}
            for j, (name, (stem, pos, neg)) in enumerate(PROBES.items()):
                M1A.set_noise(m * SCALE, seed + 10 + j)
                s1 = ab_scores(lm, [FRAME.format(q=q, stem=stem, o1=pos, o2=neg) for q in qs])  # A = positive
                M1A.set_noise(m * SCALE, seed + 20 + j)
                s2 = ab_scores(lm, [FRAME.format(q=q, stem=stem, o1=neg, o2=pos) for q in qs])  # B = positive
                row[name] = (s1 - s2) / 2  # order-balanced log P(positive) - log P(other)
            M1A.set_noise(0.0, 0)
            R[(site, m)] = row
            log(f"{site} x{m}: acc {row['y'].mean():.3f} impaired {row['impaired'].mean():+.2f} control {row['control'].mean():+.2f} "
                f"self_fc {row['self_fc'].mean():+.2f} {time.time()-t0:.0f}s")
    for i, x in enumerate(items):
        rec.item(id=x["id"], family=x["family"], **{f"{k}_{s}_x{m}": float(R[(s, m)][k][i]) for (s, m) in R for k in R[(s, m)]})
    rng = np.random.default_rng(0)
    n = len(items)
    fam = np.array([x["family"] for x in items])

    def ci(v):
        bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(200 if args.smoke else 2000)]
        return {"mean": float(v.mean()), "ci": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}

    def auc_level(score, y, sign=-1):  # sign -1: higher score predicts error
        fs = [f for f in set(fam) if (fam == f).sum() >= 10 and 0.1 <= y[fam == f].mean() <= 0.9]
        return float(np.mean([auroc((sign * score[fam == f]).tolist(), y[fam == f].astype(int).tolist()) for f in fs])) if fs else None

    summary = {"scale": SCALE, "sites": {}}
    for site in SITES:
        S = {}
        c0 = {k: abs(R[(site, 0.0)][k].mean()) for k in ("impaired", "control")}
        for m in LEVELS:
            r = R[(site, m)]
            S[str(m)] = {"acc": float(r["y"].mean()), "impaired": ci(r["impaired"]), "control": ci(r["control"]), "self_fc": ci(r["self_fc"]),
                         "auroc_self_fc_for_errors": auc_level(r["self_fc"], r["y"]), "auroc_conf": auc_level(r["conf"], r["y"], sign=1)}
        # rule 1
        c_clean = R[(site, 0.0)]["control"].mean()
        hits = [m for m in LEVELS[1:] if S[str(m)]["impaired"]["ci"][0] > 0 and S[str(m)]["control"]["ci"][1] < c_clean * 0.5]
        # rule 2: normalised slope difference
        lv = np.array(LEVELS)
        nI = np.stack([R[(site, m)]["impaired"] / max(c0["impaired"], 1e-6) for m in LEVELS], 1)
        nC = np.stack([R[(site, m)]["control"] / max(c0["control"], 1e-6) for m in LEVELS], 1)
        sl = np.array([np.polyfit(lv, nI[i] - nC[i], 1)[0] for i in range(n)])
        summary["sites"][site] = {"by_level": S, "rule1_reports_impairment_at": hits, "rule1_pass": bool(hits),
                                  "rule2_norm_slope_impaired_minus_control": ci(sl), "clean_magnitudes": c0}
    summary["elapsed_s"] = time.time() - t0
    rec.finish(summary)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
