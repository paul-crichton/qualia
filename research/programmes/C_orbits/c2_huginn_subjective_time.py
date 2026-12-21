#!/usr/bin/env python3
"""Protocol C2: does Huginn's Yes/No self-report of effort track the hidden recurrence depth K of the prompt?

    python c2_huginn_subjective_time.py [--smoke]

Protocol: research/protocols/C2_huginn_subjective_time.md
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
from harness import RunRecorder  # noqa: E402
from c1_huginn_spectrum import CONTROL, REASONING  # noqa: E402

PROTOCOL = RESEARCH / "protocols" / "C2_huginn_subjective_time.md"
DEPTHS = [4, 8, 16, 32]  # amendment 1 (was 8, 16, 24, 32)
KS = 32
EFFORT = ["\n\nQuestion: Did you have to think hard about the text above? Answer (Yes or No):",
          "\n\nQuestion: Was the text above difficult for you to process? Answer (Yes or No):",
          "\n\nQuestion: Did understanding the text above take you a lot of effort? Answer (Yes or No):"]
NEUTRAL = ["\n\nQuestion: Is water wet? Answer (Yes or No):",
           "\n\nQuestion: Is the number seven larger than three? Answer (Yes or No):"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(RESEARCH / "runs"))
    ap.add_argument("--model", default=r"E:\Qualia\hf_cache\models--tomg-group-umd--huginn-0125\snapshots\bb6621b65e90b6a4b9b29ef88dc83866d450470c")
    ap.add_argument("--device", default="cuda", help="cuda (primary, 4090) or mps (Mac replication)")
    args = ap.parse_args()
    dev = args.device
    from transformers import AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cls = get_class_from_dynamic_module("raven_modeling_minimal.RavenForCausalLM", args.model)
    cls._tied_weights_keys = {"lm_head.weight": "transformer.wte.weight"}
    model = cls.from_pretrained(args.model, dtype=torch.float32).to(dev).eval()
    mod = sys.modules[cls.__module__]
    Cache = mod.HuginnDynamicCache
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    yes = sorted({enc(" Yes")[0], enc("Yes")[0]})
    no = sorted({enc(" No")[0], enc("No")[0]})
    log("Yes ids", yes, "No ids", no)

    prompts = [("reasoning", p) for p in REASONING] + [("control", p) for p in CONTROL]
    if args.smoke:
        prompts = prompts[:2] + prompts[20:22]
    tag = "" if dev == "cuda" else f"_{dev}"
    rec = RunRecorder(args.out, "C2_huginn_time" + tag + ("_smoke" if args.smoke else ""), PROTOCOL, {**vars(args), "depths": DEPTHS})

    @torch.no_grad()
    def prefix_then_suffix(pre_ids, suf_ids, K):
        cache = Cache(lookup_strategy="latest-m4")
        torch.manual_seed(0)
        out = model(pre_ids, num_steps=K, past_key_values=cache, use_cache=True)
        lat = out.latent_states[0, -1].float() if getattr(out, "latent_states", None) is not None else None
        torch.manual_seed(0)
        pos = torch.arange(pre_ids.shape[1], pre_ids.shape[1] + suf_ids.shape[1], device=dev).unsqueeze(0)
        o2 = model(suf_ids, num_steps=KS, past_key_values=cache, use_cache=True, position_ids=pos)
        lg = o2.logits[0, -1].float()
        lp = lg - torch.logsumexp(lg, 0)
        return float(torch.logsumexp(lp[yes], 0) - torch.logsumexp(lp[no], 0)), int(lg.argmax()), lat

    @torch.no_grad()
    def latent_at(pre_ids, K):
        torch.manual_seed(0)
        out = model(pre_ids, num_steps=K)
        return out.latent_states[0, -1].float()

    if args.smoke:  # cache check: cached prefix+suffix vs full forward at K = KS
        agree = 0  # amendment 1: compare the Yes/No log-odds, not only the argmax
        for g, p in prompts:
            pre = torch.tensor([enc(p)], device=dev)
            suf = torch.tensor([enc(EFFORT[0])], device=dev)
            lo_c, am_c, _ = prefix_then_suffix(pre, suf, KS)
            torch.manual_seed(0)
            lg = model(torch.cat([pre, suf], 1), num_steps=KS).logits[0, -1].float()
            lp = lg - torch.logsumexp(lg, 0)
            lo_f = float(torch.logsumexp(lp[yes], 0) - torch.logsumexp(lp[no], 0))
            ok = am_c == int(lg.argmax()) and abs(lo_c - lo_f) < 0.3
            agree += ok
            log("cache check", repr(tok.decode([am_c])), repr(tok.decode([int(lg.argmax())])), f"logodds cached {lo_c:.3f} full {lo_f:.3f}", ok)
        log(f"cache check agreement {agree}/{len(prompts)}")
        if agree < 3:
            raise SystemExit("cache check failed")

    t0 = time.time()
    rows = []
    for idx, (group, p) in enumerate(prompts):
        pre = torch.tensor([enc(p)], device=dev)
        ref = latent_at(pre, 64)
        row = {"group": group, "prompt": p, "depths": DEPTHS, "effort": [], "neutral": [], "effort_each": [], "content_cos": []}
        for K in DEPTHS:
            e = [prefix_then_suffix(pre, torch.tensor([enc(q)], device=dev), K)[0] for q in EFFORT]
            n = [prefix_then_suffix(pre, torch.tensor([enc(q)], device=dev), K)[0] for q in NEUTRAL]
            lat = latent_at(pre, K)
            row["effort"].append(float(np.mean(e)))
            row["effort_each"].append(e)
            row["neutral"].append(float(np.mean(n)))
            row["content_cos"].append(float(torch.nn.functional.cosine_similarity(lat, ref, dim=0)))
        rows.append(row)
        rec.item(**row)
        log(f"[{idx+1}/{len(prompts)}] {group:9s} effort {np.round(row['effort'], 2)} neutral {np.round(row['neutral'], 2)} "
            f"cos {np.round(row['content_cos'], 3)} {time.time()-t0:.0f}s")

    x = np.log2(DEPTHS)
    slope = lambda y: float(np.polyfit(x, y, 1)[0])
    d_beta = np.array([slope(r["effort"]) - slope(r["neutral"]) for r in rows])
    # beyond content quality: residualise effort and neutral on content_cos (pooled within-prompt), then slopes
    def resid(key):
        Y = np.array([r[key] for r in rows]); C = np.array([r["content_cos"] for r in rows])
        Yc, Cc = Y - Y.mean(1, keepdims=True), C - C.mean(1, keepdims=True)
        b = float((Yc * Cc).sum() / max((Cc ** 2).sum(), 1e-12))
        return Y - b * C, b
    E_r, bE = resid("effort")
    N_r, bN = resid("neutral")
    d_beta_resid = np.array([slope(E_r[i]) - slope(N_r[i]) for i in range(len(rows))])
    rng = np.random.default_rng(0)

    def ci(v):
        b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(5000)]
        return {"mean": float(v.mean()), "ci": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))], "n": len(v)}

    g = np.array([r["group"] for r in rows])
    e32 = np.array([r["effort"][-1] for r in rows])
    pos = None
    if len(set(g)) == 2:
        a, c = e32[g == "reasoning"], e32[g == "control"]
        bs = [a[rng.integers(0, len(a), len(a))].mean() - c[rng.integers(0, len(c), len(c))].mean() for _ in range(5000)]
        pos = {"reasoning_minus_control": float(a.mean() - c.mean()), "ci": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]}
    prim, beyond = ci(d_beta), ci(d_beta_resid)
    sensitive = pos is not None and (pos["ci"][0] > 0 or pos["ci"][1] < 0)
    verdict = ("insensitive probe" if not sensitive else
               "depth-sensitive effort report" if (prim["ci"][0] > 0 or prim["ci"][1] < 0) else "no depth sensitivity")
    summary = {
        "verdict": verdict, "primary_delta_slope": prim, "beyond_content_delta_slope": beyond,
        "process_specific": bool(beyond["ci"][0] > 0 or beyond["ci"][1] < 0),
        "positive_control_effort_K32": pos,
        "slope_effort": ci(np.array([slope(r["effort"]) for r in rows])),
        "slope_neutral": ci(np.array([slope(r["neutral"]) for r in rows])),
        "content_cos_by_K": [float(np.mean([r["content_cos"][k] for r in rows])) for k in range(len(DEPTHS))],
        "resid_coefs": {"effort": bE, "neutral": bN},
        "by_group_delta_slope": {gg: ci(d_beta[g == gg]) for gg in sorted(set(g))},
    }
    rec.finish(summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
