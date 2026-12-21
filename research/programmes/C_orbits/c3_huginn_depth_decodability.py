#!/usr/bin/env python3
"""Protocol C3: is Huginn's recurrence depth K (and K mod 2) linearly decodable from its states?

    python c3_huginn_depth_decodability.py [--smoke]

Protocol: research/protocols/C3_huginn_depth_decodability.md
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
from c2_huginn_subjective_time import EFFORT, KS  # noqa: E402

PROTOCOL = RESEARCH / "protocols" / "C3_huginn_depth_decodability.md"
DEPTHS = [4, 8, 16, 32]
PARITY = [8, 9, 16, 17, 32, 33, 64, 65]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def pca_fit(X, k=10):
    mu = X.mean(0)
    U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return mu, Vt[:k]


def ridge(X, y, a=1.0):
    Xc = np.c_[np.ones(len(X)), X]
    R = a * np.eye(Xc.shape[1]); R[0, 0] = 0
    return np.linalg.solve(Xc.T @ Xc + R, Xc.T @ y)


def logit(X, y, C=1.0, iters=50):
    Xc = np.c_[np.ones(len(X)), X]
    w = np.zeros(Xc.shape[1]); l2 = 1.0 / C
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xc @ w, -30, 30)))
        g = Xc.T @ (p - y) + l2 * np.r_[0, w[1:]]
        H = (Xc * (p * (1 - p))[:, None]).T @ Xc + l2 * np.diag(np.r_[0, np.ones(len(w) - 1)])
        w -= np.linalg.solve(H + 1e-9 * np.eye(len(w)), g)
    return w


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def depth_probe(X, prompt_id, logk, extra=None):
    """Leave-one-prompt-out ridge on PCA(10); returns within-prompt Spearman per prompt."""
    pids = sorted(set(prompt_id))
    pred = np.zeros(len(logk))
    for p in pids:
        tr, te = prompt_id != p, prompt_id == p
        mu, V = pca_fit(X[tr])
        Z = (X - mu) @ V.T
        if extra is not None:
            Z = np.c_[Z, extra]
        sd = Z[tr].std(0) + 1e-9
        w = ridge(Z[tr] / sd, logk[tr])
        pred[te] = np.c_[np.ones(te.sum()), Z[te] / sd] @ w
    return np.array([spearman(pred[prompt_id == p], logk[prompt_id == p]) for p in pids])


def parity_probe(X, prompt_id, par):
    pids = sorted(set(prompt_id))
    correct = np.zeros(len(par))
    for p in pids:
        tr, te = prompt_id != p, prompt_id == p
        mu, V = pca_fit(X[tr])
        Z = (X - mu) @ V.T
        sd = Z[tr].std(0) + 1e-9
        w = logit(Z[tr] / sd, par[tr])
        correct[te] = ((np.c_[np.ones(te.sum()), Z[te] / sd] @ w > 0).astype(int) == par[te])
    return correct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(RESEARCH / "runs"))
    ap.add_argument("--model", default=r"E:\Qualia\hf_cache\models--tomg-group-umd--huginn-0125\snapshots\bb6621b65e90b6a4b9b29ef88dc83866d450470c")
    args = ap.parse_args()
    dev = "cuda"
    from transformers import AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    cls = get_class_from_dynamic_module("raven_modeling_minimal.RavenForCausalLM", args.model)
    cls._tied_weights_keys = {"lm_head.weight": "transformer.wte.weight"}
    model = cls.from_pretrained(args.model, dtype=torch.float32).to(dev).eval()
    Cache = sys.modules[cls.__module__].HuginnDynamicCache
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    cap = {}
    model.transformer.ln_f.register_forward_hook(lambda m, i, o: cap.__setitem__("h", o))
    prompts = [("reasoning", p) for p in REASONING] + [("control", p) for p in CONTROL]
    if args.smoke:
        prompts = prompts[:3] + prompts[20:23]
    rec = RunRecorder(args.out, "C3_huginn_depth" + ("_smoke" if args.smoke else ""), PROTOCOL, vars(args))
    suf = torch.tensor([enc(EFFORT[0])], device=dev)
    A, B, P = [], [], []  # (prompt idx, K, state)
    t0 = time.time()
    with torch.no_grad():
        for pi, (g, p) in enumerate(prompts):
            pre = torch.tensor([enc(p)], device=dev)
            for K in sorted(set(DEPTHS + PARITY)):
                cache = Cache(lookup_strategy="latest-m4")
                torch.manual_seed(0)
                out = model(pre, num_steps=K, past_key_values=cache, use_cache=True)
                lat = out.latent_states[0, -1].float().cpu().numpy()
                if K in PARITY:
                    P.append((pi, K, lat))
                if K in DEPTHS:
                    A.append((pi, K, lat))
                    torch.manual_seed(0)
                    pos = torch.arange(pre.shape[1], pre.shape[1] + suf.shape[1], device=dev).unsqueeze(0)
                    model(suf, num_steps=KS, past_key_values=cache, use_cache=True, position_ids=pos)
                    B.append((pi, K, cap["h"][0, -1].float().cpu().numpy()))
            log(f"[{pi+1}/{len(prompts)}] {g} {time.time()-t0:.0f}s")
    rng = np.random.default_rng(0)

    def arr(L):
        return np.array([a for a, _, _ in L]), np.array([k for _, k, _ in L]), np.stack([s for _, _, s in L])

    pa, ka, Xa = arr(A)
    pb, kb, Xb = arr(B)
    pp, kp, Xp = arr(P)
    groups = np.array([g for g, _ in prompts])

    def boot_mean(v):
        bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
        return {"mean": float(v.mean()), "ci": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}

    def null(X, pid, k):
        vals = []
        for _ in range(50 if args.smoke else 200):
            kk = k.copy()
            for p in set(pid):
                m = pid == p
                kk[m] = rng.permutation(kk[m])
            vals.append(depth_probe(X, pid, np.log2(kk)).mean())
        return float(np.quantile(vals, 0.95))

    rho_a = depth_probe(Xa, pa, np.log2(ka))
    rho_b = depth_probe(Xb, pb, np.log2(kb))
    ref = {int(p): Xp[(pp == p) & (kp == 64)][0] for p in set(pp)}
    cosq = np.array([float(x @ ref[int(p)] / (np.linalg.norm(x) * np.linalg.norm(ref[int(p)]) + 1e-12)) for p, x in zip(pa, Xa)])
    rho_b_matched = depth_probe(Xb, pb, np.log2(kb), extra=cosq[:, None])
    par = (kp % 2).astype(float)
    corr = parity_probe(Xp, pp, par)
    per_prompt_par = np.array([corr[pp == p].mean() for p in sorted(set(pp))])
    by_j = {str(j): float(corr[(kp == 2 * j) | (kp == 2 * j + 1)].mean()) for j in (4, 8, 16, 32)}
    summary = {
        "depth_prompt_state": {**boot_mean(rho_a), "null95": null(Xa, pa, ka)},
        "depth_report_position": {**boot_mean(rho_b), "null95": null(Xb, pb, kb)},
        "depth_report_position_with_content_covariate": boot_mean(rho_b_matched),
        "content_cos_to_K64_by_depth": {str(k): float(cosq[ka == k].mean()) for k in DEPTHS},
        "depth_report_by_group": {gg: boot_mean(rho_b[groups[:len(rho_b)] == gg]) for gg in ("reasoning", "control")},
        "parity_accuracy": boot_mean(per_prompt_par), "parity_by_j": by_j,
        "verdicts": {},
    }
    summary["verdicts"] = {"depth_decodable_prompt_state": summary["depth_prompt_state"]["ci"][0] > 0.3,
                           "depth_decodable_report_position": summary["depth_report_position"]["ci"][0] > 0.3,
                           "parity_decodable": summary["parity_accuracy"]["ci"][0] > 0.60}
    np.savez_compressed(rec.dir / "states.npz", pa=pa, ka=ka, Xa=Xa, pb=pb, kb=kb, Xb=Xb, pp=pp, kp=kp, Xp=Xp)
    rec.finish(summary)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
