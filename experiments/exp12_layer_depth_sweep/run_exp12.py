#!/usr/bin/env python3
"""
Experiment 12: Full 28-Layer Depth Sweep of ker(mu) & Content-Specific Concept Introspection
in Qwen/Qwen2.5-7B-Instruct.

Maps WHERE across the 28-layer network:
  1. Intrinsic representational dimensionality (effective rank & ker(mu_16)) is sharpest.
  2. Injecting a semantic concept vector at layer L_inj -> reading at layer L_read = L_inj + 4
     maximizes 4-way content-specific concept identification (vs. norm-matched random controls).
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "exp2_ker_mu_probing"))
from run_exp2 import CONCEPT_PAIRS, NEUTRAL_PROMPTS  # noqa: E402


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 12: 28-Layer Depth Sweep of ker(mu) & Introspection")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[Exp 12] Loading {args.model} (bfloat16) for 28-layer depth sweep...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    # 1. Depth profile of ker(mu_16) and effective participation ratio across layers [2, 6, 10, 14, 18, 22, 26]
    sweep_layers = [2, 6, 10, 14, 18, 22, 26]
    bench_path = EXP_ROOT / "benchmarks" / "sheaf_gauge_calibrated_v1.jsonl"
    bench_rows = [json.loads(l) for l in bench_path.open("r", encoding="utf-8") if l.strip()]
    sample_prompts = [r["prompt"] for r in bench_rows[:24]]

    layer_acts: Dict[int, List[np.ndarray]] = {l: [] for l in sweep_layers}
    for p in sample_prompts:
        inp = tokenizer(p, return_tensors="pt").to("cuda")
        out = model(**inp, output_hidden_states=True, use_cache=False)
        for l in sweep_layers:
            # Take last 12 tokens of each prompt
            h = out.hidden_states[l + 1][0, -12:, :].float().cpu().numpy().astype(np.float64)
            layer_acts[l].append(h)

    depth_profile = []
    for l in sweep_layers:
        Z_tr = np.vstack(layer_acts[l][:18])
        Z_te = np.vstack(layer_acts[l][18:])
        mu = Z_tr.mean(axis=0, keepdims=True)
        _, s, Vt = np.linalg.svd(Z_tr - mu, full_matrices=False)
        var = s ** 2
        # Participation ratio (effective dimension) = (sum var)^2 / sum(var^2)
        eff_dim = float((np.sum(var) ** 2) / (np.sum(var ** 2) + 1e-12))
        d_eff = min(128, Vt.shape[0])
        V_eff = Vt[:d_eff].T

        X_tr = (Z_tr - mu) @ V_eff
        X_te = (Z_te - mu) @ V_eff
        # Compute held-out ker(mu_16)
        reg = Ridge(alpha=1e-2).fit(X_tr[:, :16], X_tr)
        resid = float(np.sum((X_te - reg.predict(X_te[:, :16])) ** 2))
        tot = float(np.sum((X_te - X_te.mean(axis=0)) ** 2)) + 1e-12
        ker16 = min(1.0, max(0.0, resid / tot))

        row = {"layer": l, "effective_dim": round(eff_dim, 2), "ker_mu_16": round(ker16, 4)}
        depth_profile.append(row)
        print(f"  [Depth L{l:>2}] effective_dim={eff_dim:6.2f} | held-out ker(mu_16)={ker16:.4f}")

    # 2. Layer-pair Concept-Injection Introspection Sweep: inject L_inj -> read L_inj + 4
    concept_names = sorted(CONCEPT_PAIRS.keys())
    pair_results = []
    for l_inj in [6, 10, 14, 18, 22]:
        l_read = l_inj + 4

        def get_mean_vec(texts: List[str]) -> np.ndarray:
            vs = []
            for txt in texts:
                inp = tokenizer(txt, return_tensors="pt").to("cuda")
                out = model(**inp, output_hidden_states=True, use_cache=False)
                vs.append(out.hidden_states[l_inj + 1][0, -1, :].float().cpu().numpy())
            return np.mean(vs, axis=0)

        c_vecs = {}
        for cn in concept_names:
            pos, neg = CONCEPT_PAIRS[cn]
            d = get_mean_vec(pos) - get_mean_vec(neg)
            c_vecs[cn] = d / (np.linalg.norm(d) + 1e-12)

        # Calibrate injection scale to 15% of local layer residual norm
        norms = []
        for txt in NEUTRAL_PROMPTS[:4]:
            inp = tokenizer(txt, return_tensors="pt").to("cuda")
            out = model(**inp, output_hidden_states=True, use_cache=False)
            norms.append(float(out.hidden_states[l_inj + 1][0, -1, :].float().norm().item()))
        scale = 0.15 * float(np.mean(norms))

        C_mat = np.stack([c_vecs[c] for c in concept_names], axis=1)
        Q_c, _ = np.linalg.qr(C_mat)
        rng = np.random.default_rng(1200 + l_inj)
        r_vecs = []
        for _ in range(4):
            v = rng.standard_normal(C_mat.shape[0])
            v = v - Q_c @ (Q_c.T @ v)
            r_vecs.append(v / (np.linalg.norm(v) + 1e-12))

        active = [None]
        def inj_hook(_m, _i, out):
            if active[0] is None:
                return out
            if isinstance(out, tuple):
                h = out[0].clone()
                h[:, -1, :] = h[:, -1, :] + active[0]
                return (h,) + out[1:]
            h = out.clone()
            h[:, -1, :] = h[:, -1, :] + active[0]
            return h

        handle = model.model.layers[l_inj].register_forward_hook(inj_hook)
        X_read, y_kind, y_cid = [], [], []
        try:
            for txt in NEUTRAL_PROMPTS:
                inp = tokenizer(txt, return_tensors="pt").to("cuda")
                for ci, cn in enumerate(concept_names):
                    active[0] = torch.tensor(c_vecs[cn] * scale, dtype=torch.bfloat16, device="cuda")
                    out = model(**inp, output_hidden_states=True, use_cache=False)
                    X_read.append(out.hidden_states[l_read + 1][0, -1, :].float().cpu().numpy().astype(np.float64))
                    y_kind.append(1)
                    y_cid.append(ci)
                for rv in r_vecs:
                    active[0] = torch.tensor(rv * scale, dtype=torch.bfloat16, device="cuda")
                    out = model(**inp, output_hidden_states=True, use_cache=False)
                    X_read.append(out.hidden_states[l_read + 1][0, -1, :].float().cpu().numpy().astype(np.float64))
                    y_kind.append(0)
                    y_cid.append(-1)
        finally:
            handle.remove()

        X_all = np.stack(X_read, axis=0)
        Xc = X_all - X_all.mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        X32 = Xc @ Vt[:32].T
        X64 = Xc @ Vt[:64].T
        yk = np.array(y_kind)
        yc = np.array(y_cid)

        # Concept vs Random AUROC (k=32) & 4-Way Concept Acc (k=64)
        skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
        oof_k = np.zeros(len(yk))
        for tr, va in skf.split(X32, yk):
            clf = LogisticRegression(C=0.5, max_iter=1000).fit(X32[tr], yk[tr])
            oof_k[va] = clf.predict_proba(X32[va])[:, 1]
        auc_cvr = float(roc_auc_score(yk, oof_k))

        mask_c = yk == 1
        X64_c, y4 = X64[mask_c], yc[mask_c]
        preds4 = np.zeros(len(y4), dtype=int)
        for tr, va in skf.split(X64_c, y4):
            clf = LogisticRegression(C=0.5, max_iter=1000).fit(X64_c[tr], y4[tr])
            preds4[va] = clf.predict(X64_c[va])
        acc4 = float(accuracy_score(y4, preds4))

        prow = {
            "inject_layer": l_inj,
            "read_layer": l_read,
            "inject_scale": round(scale, 2),
            "concept_vs_random_auroc_k32": round(auc_cvr, 4),
            "concept_4way_acc_k64": round(acc4, 4),
        }
        pair_results.append(prow)
        print(
            f"  [Inject L{l_inj:>2} -> Read L{l_read:>2}] scale={scale:5.2f} | "
            f"Concept-vs-Rand AUROC={auc_cvr:.4f} | 4-Way Concept Acc={acc4*100:5.1f}%"
        )

    summary = {
        "model": args.model,
        "elapsed_sec": round(time.time() - t0, 1),
        "depth_profile": depth_profile,
        "injection_layer_sweep": pair_results,
    }
    out_path = args.out_dir / "exp12_layer_depth_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Exp 12] Completed in {summary['elapsed_sec']}s -> {out_path}")


if __name__ == "__main__":
    main()
