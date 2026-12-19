#!/usr/bin/env python3
"""
Detailed statistical analysis of Experiment 1 (Qwen/Qwen2.5-7B-Instruct on
sheaf_gauge_calibrated_v1.jsonl):
  - Overall & within-category AUROC (controlling for cross-category difficulty confounds)
  - Length-controlled partial analysis
  - 5-fold Stratified Cross-Validation comparing:
      (A) Surface-only baseline (NLL + surface entropy)
      (B) Internal activation-only probe (residual_dirichlet + logit_lens_js + layer_flip_rate)
      (C) Combined Surface + Internal probe
  - Top-30% tension-gated verifier catch rate for each model
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def mann_whitney_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact AUROC via rank sum (zero external dependencies beyond numpy)."""
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Pairwise comparisons with 0.5 for ties
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def fit_logistic_l2(X: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 300) -> Tuple[np.ndarray, float]:
    """Simple Newton/gradient L2-regularized logistic regression in pure numpy."""
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    lr = 0.15
    for _ in range(steps):
        z = np.clip(X @ w + b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - y
        gw = (X.T @ err) / n + (l2 / n) * w
        gb = float(np.mean(err))
        w -= lr * gw
        b -= lr * gb
    return w, b


def cv_auroc(X: np.ndarray, y: np.ndarray, k: int = 5, l2: float = 2.0) -> Tuple[float, np.ndarray]:
    """Deterministic stratified K-fold CV AUROC + out-of-fold probability predictions."""
    n = len(y)
    oof = np.zeros(n, dtype=np.float64)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]

    for fold in range(k):
        val_pos = pos_idx[fold::k]
        val_neg = neg_idx[fold::k]
        val_idx = np.concatenate([val_pos, val_neg])
        mask = np.ones(n, dtype=bool)
        mask[val_idx] = False
        tr_idx = np.where(mask)[0]

        mu = X[tr_idx].mean(axis=0)
        sd = X[tr_idx].std(axis=0) + 1e-8
        Xtr = (X[tr_idx] - mu) / sd
        Xval = (X[val_idx] - mu) / sd

        w, b = fit_logistic_l2(Xtr, y[tr_idx], l2=l2)
        z = np.clip(Xval @ w + b, -30, 30)
        oof[val_idx] = 1.0 / (1.0 + np.exp(-z))

    return mann_whitney_auroc(y, oof), oof


def main() -> None:
    res_dir = Path(__file__).resolve().parent / "results"
    rows = [json.loads(l) for l in (res_dir / "exp1_qwen25_7b_items.jsonl").open("r", encoding="utf-8")]
    y = np.array([r["is_error"] for r in rows], dtype=np.float64)

    print(f"Loaded {len(rows)} items | Correct={int(np.sum(y == 0))} | Errors={int(np.sum(y == 1))} | Acc={100*np.mean(y==0):.1f}%\n")

    # 1. Per-category breakdown (controls for cross-category difficulty confounds!)
    print("=== WITHIN-CATEGORY AUROC (Controlling for Task Confounds) ===")
    cats = sorted(set(r["category"] for r in rows))
    cat_aucs: Dict[str, List[float]] = {
        "nll": [], "surf_ent": [], "res_dir": [], "neg_js": [], "neg_ans_res_dir": [], "gen_toks": []
    }
    for cat in cats:
        sub = [r for r in rows if r["category"] == cat]
        ys = np.array([r["is_error"] for r in sub], dtype=np.float64)
        n_ok = int(np.sum(ys == 0))
        a_nll = mann_whitney_auroc(ys, np.array([r["telemetry"]["mean_neg_logprob"] for r in sub]))
        a_ent = mann_whitney_auroc(ys, np.array([r["telemetry"]["mean_surface_entropy"] for r in sub]))
        a_rdir = mann_whitney_auroc(ys, np.array([r["telemetry"]["residual_dirichlet"] for r in sub]))
        a_njs = mann_whitney_auroc(ys, np.array([-r["telemetry"]["logit_lens_js"] for r in sub]))
        a_nard = mann_whitney_auroc(ys, np.array([-r["telemetry"]["ans_residual_dirichlet"] for r in sub]))
        a_tok = mann_whitney_auroc(ys, np.array([r["gen_tokens"] for r in sub]))

        if not math.isnan(a_nll):
            cat_aucs["nll"].append(a_nll)
            cat_aucs["surf_ent"].append(a_ent)
            cat_aucs["res_dir"].append(a_rdir)
            cat_aucs["neg_js"].append(a_njs)
            cat_aucs["neg_ans_res_dir"].append(a_nard)
            cat_aucs["gen_toks"].append(a_tok)

        print(
            f"  {cat:<20} acc={n_ok:2}/{len(sub)} ({100*n_ok/len(sub):5.1f}%) | "
            f"nll={a_nll:.3f} | ent={a_ent:.3f} | resDir={a_rdir:.3f} | "
            f"-js={a_njs:.3f} | -ansResDir={a_nard:.3f} | toks={a_tok:.3f}"
        )

    print("\n  Mean Within-Category AUROC:")
    for k, vals in cat_aucs.items():
        print(f"    {k:<18} = {np.mean(vals):.4f}")

    # 2. 5-fold Stratified Cross-Validation (Surface vs Internal vs Combined)
    surf_feats = ["mean_neg_logprob", "max_neg_logprob", "mean_surface_entropy", "ans_neg_logprob"]
    int_feats = [
        "residual_dirichlet", "logit_lens_js", "layer_flip_rate",
        "ans_residual_dirichlet", "ans_logit_lens_js", "ans_layer_flip_rate",
    ]
    X_surf = np.array([[r["telemetry"][f] for f in surf_feats] for r in rows], dtype=np.float64)
    X_int = np.array([[r["telemetry"][f] for f in int_feats] for r in rows], dtype=np.float64)
    X_comb = np.hstack([X_surf, X_int])

    auc_surf, oof_surf = cv_auroc(X_surf, y)
    auc_int, oof_int = cv_auroc(X_int, y)
    auc_comb, oof_comb = cv_auroc(X_comb, y)

    k_gate = int(round(0.30 * len(rows)))
    tot_err = int(np.sum(y == 1))
    catch_surf = float(np.sum(y[np.argsort(-oof_surf)[:k_gate]])) / tot_err
    catch_int = float(np.sum(y[np.argsort(-oof_int)[:k_gate]])) / tot_err
    catch_comb = float(np.sum(y[np.argsort(-oof_comb)[:k_gate]])) / tot_err

    print("\n=== 5-FOLD STRATIFIED CV (OUT-OF-FOLD) ===")
    print(f"  Surface-Only Probe   (4 features):  AUROC = {auc_surf:.4f} | Top-30% Error Catch = {100*catch_surf:5.1f}%")
    print(f"  Internal-Only Probe  (6 features):  AUROC = {auc_int:.4f} | Top-30% Error Catch = {100*catch_int:5.1f}%")
    print(f"  Combined Probe      (10 features):  AUROC = {auc_comb:.4f} | Top-30% Error Catch = {100*catch_comb:5.1f}%")


if __name__ == "__main__":
    main()
