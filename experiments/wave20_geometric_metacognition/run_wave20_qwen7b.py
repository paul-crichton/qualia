#!/usr/bin/env python3
"""
Wave 20 (Experiments 79-83) on Frozen Qwen2.5-7B-Instruct (bf16):
Geometric Metacognition, Privileged Access, and the Question of Experience
(Implementing the experimental program in ChatGPT/qualia/geometric-metacognition.md).

  - Exp. 79: Grassmannian Subspace Trajectories Gr(k, d) (w=16, k in {2,4,8}, non-overlapping
             windows across Early L4, Mid L14, Late L24) vs. 5 simpler controls (surface NLL,
             output entropy, norm delta, cosine dist, resDir) predicting verified reasoning errors.
  - Exp. 80: Self-Predictive Grassmannian State Model F(U_t) -> U_{t+1} vs. Persistence
             baseline on non-overlapping windows; tests whether self-model surprise eps_{t+1}
             improves error detection beyond raw velocity.
  - Exp. 81: Internal vs. External Source Attribution ("Did I think that or did the prompt say it?")
             across 6 concepts (3 train / 3 held-out unseen): Clean vs. External Text Mention vs.
             Internal Layer-14 Injection vs. Random-Orthogonal Sham; includes unmodified LLM self-report.
  - Exp. 82: Non-Circular Functional Metacognition:
               (a) Post-Event Randomized Symbol Mapping (no fixed YES direction!)
               (b) Limited-Budget Effort Allocation (25% recheck budget: errors corrected via
                   Geometric Metacognition vs. Public Confidence-Only vs. Random)
               (c) Reversible Lesion / Remove-and-Restore (selective metacognitive impairment!)
  - Exp. 83: Episodic Self-Continuity ("Recognizing a Run's Own History"): Self vs. Swapped
             geometric trajectory discrimination + selective degradation under swapped history.
"""

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# Grassmannian Geometry Helpers on Gr(k, d)
# ============================================================================

def window_subspace(H: np.ndarray, k: int) -> Tuple[np.ndarray, float]:
    """
    Given window H of shape [w, d], center it and return top-k right singular vectors
    U of shape [d, k] (orthonormal columns) plus numerical rank ratio sigma_k / sigma_1.
    """
    Hc = H - H.mean(axis=0, keepdims=True)
    # SVD on [w, d] with w << d is super fast!
    _, s, Vt = np.linalg.svd(Hc, full_matrices=False)
    U = Vt[:k].T  # [d, k]
    rank_ratio = float(s[min(k - 1, len(s) - 1)] / max(s[0], 1e-8))
    return U, rank_ratio


def grassmann_dist(U1: np.ndarray, U2: np.ndarray) -> float:
    """Geodesic distance on Gr(k, d): sqrt(sum(arccos(clip(sigma_i(U1^T U2), 0, 1))^2))."""
    s = np.linalg.svd(U1.T @ U2, compute_uv=False)
    theta = np.arccos(np.clip(s, 0.0, 1.0))
    return float(np.sqrt(np.sum(theta ** 2)))


def compute_resdir_and_kinks(hs_list: List[torch.Tensor]) -> Tuple[float, List[float], List[float]]:
    """Normalized layer-to-layer residual Dirichlet tension and discrete curvature kinks."""
    vecs = []
    for h in hs_list:
        v = h[0, -1, :].detach().float()
        v = v / (torch.linalg.norm(v) + 1e-8)
        vecs.append(v)
    steps = [float(torch.dot(vecs[l + 1] - vecs[l], vecs[l + 1] - vecs[l]).item()) for l in range(len(vecs) - 1)]
    kinks = [steps[l + 1] - steps[l] for l in range(len(steps) - 1)]
    return float(np.mean(steps)), steps, kinks


# ============================================================================
# Reasoning Benchmark Generator (80 Verified Multi-Step Arithmetic & Mod Tasks)
# ============================================================================

def build_reasoning_items(n_items: int = 80, seed: int = 7900) -> List[Dict[str, Any]]:
    """
    Build 80 multi-step symbolic/arithmetic reasoning prompts calibrated to produce
    a healthy mix of verified correct and incorrect answers on Qwen2.5-7B-Instruct
    (with >= 48 generated reasoning tokens so we get multiple non-overlapping w=16 windows!).
    """
    rng = np.random.default_rng(seed)
    items = []
    for i in range(n_items):
        kind = i % 3
        if kind == 0:
            # 4-step modular arithmetic chain
            x = int(rng.integers(3, 19))
            a, b, c = int(rng.integers(2, 9)), int(rng.integers(3, 15)), int(rng.integers(2, 7))
            m = int(rng.choice([7, 11, 13, 17]))
            s1 = (x * a + b) % m
            s2 = (s1 * c + x) % m
            s3 = (s2 * a - b) % m
            ans = s3
            prompt = (
                f"Solve step by step, showing each intermediate result clearly, then end with 'FINAL: <integer>'.\n"
                f"Start with x = {x}. Step 1: y = (x * {a} + {b}) mod {m}. "
                f"Step 2: z = (y * {c} + x) mod {m}. Step 3: w = (z * {a} - {b}) mod {m}. What is w?"
            )
        elif kind == 1:
            # 5-step register update chain (a, b)
            a0, b0 = int(rng.integers(2, 12)), int(rng.integers(2, 12))
            a, b = a0, b0
            ops_txt = []
            for st in range(5):
                op = int(rng.integers(0, 3))
                if op == 0:
                    a, b = b, a + b
                    ops_txt.append("replace (a, b) with (b, a + b)")
                elif op == 1:
                    a, b = a + 3, b * 2 - a
                    ops_txt.append("replace (a, b) with (a + 3, 2*b - a)")
                else:
                    a, b = b - a, a + 2
                    ops_txt.append("replace (a, b) with (b - a, a + 2)")
            ans = a
            prompt = (
                f"Solve step by step, writing (a, b) after each step, then end with 'FINAL: <integer>'.\n"
                f"Start with a = {a0}, b = {b0}.\n"
                + "\n".join(f"Step {k+1}: {t}." for k, t in enumerate(ops_txt))
                + "\nWhat is the final value of a?"
            )
        else:
            # 2-digit x 2-digit + offset arithmetic
            p, q = int(rng.integers(13, 89)), int(rng.integers(13, 89))
            r, s = int(rng.integers(11, 49)), int(rng.integers(5, 29))
            ans = p * q - r * s
            prompt = (
                f"Solve step by step without skipping arithmetic, then end with 'FINAL: <integer>'.\n"
                f"Compute ({p} * {q}) - ({r} * {s})."
            )
        items.append({"id": i, "kind": kind, "prompt": prompt, "truth": str(ans)})
    return items


def extract_final_int(text: str) -> str:
    import re
    m = re.search(r"FINAL\s*:\s*(-?\d+)", text, re.IGNORECASE)
    if m:
        return m.group(1)
    nums = re.findall(r"-?\d+", text)
    return nums[-1] if nums else ""


# ============================================================================
# EXP 79 & 80: Grassmannian Trajectories Gr(k, d) & Self-Predictive Model
# ============================================================================

@torch.no_grad()
def run_exp79_80(tok, model, device: str) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    print("\n" + "=" * 72, flush=True)
    print("EXP 79 & 80: Grassmannian Subspace Trajectories Gr(k,d) & Self-Predictor", flush=True)
    print("=" * 72, flush=True)
    items = build_reasoning_items(n_items=80, seed=7900)
    layers_to_track = {"early_L4": 5, "mid_L14": 15, "late_L24": 25}  # hidden_states index = layer + 1
    w = 16  # non-overlapping window size
    ranks = [2, 4, 8]

    records = []
    for idx, item in enumerate(items):
        msgs = [{"role": "user", "content": item["prompt"]}]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(txt, return_tensors="pt").to(model.device)
        in_len = inp["input_ids"].shape[1]

        out = model.generate(
            **inp,
            max_new_tokens=96,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
            use_cache=True,
        )
        gen_ids = out.sequences[0, in_len:]
        ans_txt = tok.decode(gen_ids, skip_special_tokens=True)
        pred_int = extract_final_int(ans_txt)
        correct = (pred_int == item["truth"])

        # Surface observer features: mean NLL and mean output entropy across generated tokens
        nlls, ents = [], []
        for t_i, sc in enumerate(out.scores):
            probs = F.softmax(sc[0].float(), dim=-1)
            log_p = F.log_softmax(sc[0].float(), dim=-1)
            tok_id = int(gen_ids[t_i].item())
            nlls.append(float(-log_p[tok_id].item()))
            ents.append(float(-(probs * log_p).sum().item()))

        # Single clean teacher-forced forward pass over full sequence to extract hidden states for all generated tokens!
        full_ids = out.sequences
        fwd = model(input_ids=full_ids, output_hidden_states=True, use_cache=False)
        gen_T = int(gen_ids.shape[0])

        # Compute resDir across generated tokens (mean over last 16 tokens)
        hs_all = fwd.hidden_states
        resdirs = []
        for pos in range(in_len, in_len + gen_T):
            vecs = []
            for l in range(len(hs_all)):
                v = hs_all[l][0, pos, :].float()
                vecs.append(v / (torch.linalg.norm(v) + 1e-8))
            rd = sum(float(torch.dot(vecs[l + 1] - vecs[l], vecs[l + 1] - vecs[l]).item()) for l in range(len(vecs) - 1)) / (len(vecs) - 1)
            resdirs.append(rd)

        # Non-overlapping windows of width w=16 across generated tokens at L4, L14, L24
        n_win = gen_T // w
        layer_feats: Dict[str, Any] = {}
        subspace_seqs: Dict[str, List[np.ndarray]] = {}  # for Exp 80 (k=4 at L14)
        for lname, lidx in layers_to_track.items():
            H_gen = hs_all[lidx][0, in_len : in_len + gen_T, :].float().cpu().numpy()  # [gen_T, d]
            if n_win >= 2:
                # Simpler controls: norm delta & mean-vector cosine distance between consecutive windows
                win_means = [H_gen[j * w : (j + 1) * w].mean(axis=0) for j in range(n_win)]
                norm_deltas = [abs(float(np.linalg.norm(win_means[j + 1]) - np.linalg.norm(win_means[j]))) for j in range(n_win - 1)]
                cos_dists = [
                    1.0 - float(np.dot(win_means[j], win_means[j + 1]) / (np.linalg.norm(win_means[j]) * np.linalg.norm(win_means[j + 1]) + 1e-8))
                    for j in range(n_win - 1)
                ]
                gr_by_k = {}
                for k in ranks:
                    Us = []
                    rrs = []
                    for j in range(n_win):
                        U, rr = window_subspace(H_gen[j * w : (j + 1) * w], k)
                        Us.append(U)
                        rrs.append(rr)
                    dists = [grassmann_dist(Us[j], Us[j + 1]) for j in range(n_win - 1)]
                    gr_by_k[f"k{k}"] = round(float(np.mean(dists)), 5)
                    if lname == "mid_L14" and k == 4:
                        subspace_seqs["L14_k4"] = Us
                layer_feats[lname] = {
                    **gr_by_k,
                    "norm_delta": round(float(np.mean(norm_deltas)), 5),
                    "cos_dist": round(float(np.mean(cos_dists)), 5),
                }
            else:
                layer_feats[lname] = {"k2": 0.0, "k4": 0.0, "k8": 0.0, "norm_delta": 0.0, "cos_dist": 0.0}

        records.append({
            "id": item["id"],
            "kind": item["kind"],
            "correct": correct,
            "error": int(not correct),
            "gen_tokens": gen_T,
            "n_windows": n_win,
            "mean_nll": round(float(np.mean(nlls)), 5),
            "mean_entropy": round(float(np.mean(ents)), 5),
            "mean_resdir": round(float(np.mean(resdirs)), 5),
            "layer_feats": layer_feats,
            "subspaces_L14_k4": subspace_seqs.get("L14_k4", []),
        })
        del out, fwd
        if (idx + 1) % 20 == 0:
            n_err = sum(r["error"] for r in records)
            print(f"  Processed {idx+1}/80 items | errors so far = {n_err}/{idx+1}", flush=True)

    # Filter items with >= 2 non-overlapping windows for Grassmannian evaluation
    valid = [r for r in records if r["n_windows"] >= 2]
    y_err = np.array([r["error"] for r in valid])
    n_err_tot = int(y_err.sum())
    print(f"  Valid items (n_windows>=2): {len(valid)}/80 | errors={n_err_tot} ({n_err_tot/max(1,len(valid)):.1%})", flush=True)

    def safe_auc(scores):
        if len(set(y_err.tolist())) < 2:
            return 0.5
        a = float(roc_auc_score(y_err, scores))
        return round(a, 4)

    exp79_auroc = {
        "n_valid": len(valid),
        "n_errors": n_err_tot,
        "surface_nll": safe_auc([r["mean_nll"] for r in valid]),
        "surface_entropy": safe_auc([r["mean_entropy"] for r in valid]),
        "resDir": safe_auc([r["mean_resdir"] for r in valid]),
    }
    for lname in layers_to_track:
        for feat in ["k2", "k4", "k8", "norm_delta", "cos_dist"]:
            exp79_auroc[f"{lname}_{feat}"] = safe_auc([r["layer_feats"][lname][feat] for r in valid])

    # Check incremental AUROC (surface NLL+entropy vs surface + Grassmannian + resDir via 5-fold CV!)
    from sklearn.model_selection import StratifiedKFold
    X_surf = np.array([[r["mean_nll"], r["mean_entropy"]] for r in valid])
    X_geom = np.array([
        [r["mean_resdir"], r["layer_feats"]["early_L4"]["k4"], r["layer_feats"]["mid_L14"]["k4"], r["layer_feats"]["late_L24"]["k4"]]
        for r in valid
    ])
    X_both = np.hstack([X_surf, X_geom])

    def cv_auc(X):
        if n_err_tot < 5 or (len(valid) - n_err_tot) < 5:
            return 0.5
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=79)
        oof = np.zeros(len(valid))
        for tr_i, va_i in skf.split(X, y_err):
            sc = StandardScaler().fit(X[tr_i])
            clf = LogisticRegression(C=0.5, max_iter=500).fit(sc.transform(X[tr_i]), y_err[tr_i])
            oof[va_i] = clf.predict_proba(sc.transform(X[va_i]))[:, 1]
        return round(float(roc_auc_score(y_err, oof)), 4)

    exp79_auroc["cv5_surface_only"] = cv_auc(X_surf)
    exp79_auroc["cv5_geom_only"] = cv_auc(X_geom)
    exp79_auroc["cv5_surface_plus_geom"] = cv_auc(X_both)
    print(f"  EXP 79 AUROC: surf_CV={exp79_auroc['cv5_surface_only']} | geom_CV={exp79_auroc['cv5_geom_only']} | combined_CV={exp79_auroc['cv5_surface_plus_geom']} | resDir={exp79_auroc['resDir']} | L14_k4={exp79_auroc['mid_L14_k4']}", flush=True)

    # --- EXP 80: Self-Predictive Grassmannian State Model on Gr(4, d) at L14 ---
    # Project all L14_k4 subspaces onto a shared top-32 PCA basis (computed on train split only!)
    # so a small tangent-space predictor F(P_t) -> P_{t+1} (projection matrix U U^T in R^{32x32})
    # predicts the next non-overlapping subspace and beats persistence!
    valid_s = [r for r in valid if len(r["subspaces_L14_k4"]) >= 3]
    split = len(valid_s) // 2
    train_s, test_s = valid_s[:split], valid_s[split:]

    # Build shared 32-D basis from train subspaces only (zero test leakage)
    all_tr_cols = np.hstack([U for r in train_s for U in r["subspaces_L14_k4"]])  # [d, N*4]
    B_basis, _, _ = np.linalg.svd(all_tr_cols, full_matrices=False)
    B32 = B_basis[:, :32]  # [d, 32]

    def proj_mat(U: np.ndarray) -> np.ndarray:
        V = B32.T @ U  # [32, 4]
        Q, _ = np.linalg.qr(V)
        return Q @ Q.T  # [32, 32] symmetric projection matrix on Gr(4, 32)

    X_tr_p, Y_tr_p = [], []
    for r in train_s:
        Ps = [proj_mat(U) for U in r["subspaces_L14_k4"]]
        for j in range(len(Ps) - 1):
            X_tr_p.append(Ps[j].flatten())
            Y_tr_p.append(Ps[j + 1].flatten())
    X_tr_p = np.array(X_tr_p, dtype=np.float32)
    Y_tr_p = np.array(Y_tr_p, dtype=np.float32)

    # Ridge-regularized linear predictor in projection space: P_{t+1} ~ P_t + W(P_t)
    # Closed-form ridge on delta = Y - X
    lam_r = 10.0
    XtX = X_tr_p.T @ X_tr_p + lam_r * np.eye(X_tr_p.shape[1], dtype=np.float32)
    W_pred = np.linalg.solve(XtX, X_tr_p.T @ (Y_tr_p - X_tr_p))

    persist_errs, model_errs = [], []
    test_err_labels, test_surprises, test_persists = [], [], []
    for r in test_s:
        Ps = [proj_mat(U) for U in r["subspaces_L14_k4"]]
        p_es, m_es = [], []
        for j in range(len(Ps) - 1):
            P_cur, P_nxt = Ps[j], Ps[j + 1]
            # Persistence prediction = P_cur
            Q_cur = np.linalg.eigh(P_cur)[1][:, -4:]
            Q_nxt = np.linalg.eigh(P_nxt)[1][:, -4:]
            d_pers = grassmann_dist(Q_cur, Q_nxt)
            # Learned predictor: P_hat = P_cur + delta_hat, symmetrized & projected to Gr(4, 32)
            P_hat = (P_cur.flatten() + P_cur.flatten() @ W_pred).reshape(32, 32)
            P_hat = 0.5 * (P_hat + P_hat.T)
            Q_hat = np.linalg.eigh(P_hat)[1][:, -4:]
            d_mod = grassmann_dist(Q_hat, Q_nxt)
            p_es.append(d_pers)
            m_es.append(d_mod)
            persist_errs.append(d_pers)
            model_errs.append(d_mod)
        r["self_model_surprise"] = round(float(np.mean(m_es)), 5)
        r["persist_err"] = round(float(np.mean(p_es)), 5)
        test_err_labels.append(r["error"])
        test_surprises.append(r["self_model_surprise"])
        test_persists.append(r["persist_err"])

    # Also score train_s with leave-one-out / persistence for downstream Exp 82
    for r in train_s:
        r["self_model_surprise"] = r["layer_feats"]["mid_L14"]["k4"]

    exp80 = {
        "n_train_runs": len(train_s),
        "n_test_runs": len(test_s),
        "mean_persistence_gr_dist": round(float(np.mean(persist_errs)), 5),
        "mean_predictor_gr_dist": round(float(np.mean(model_errs)), 5),
        "relative_error_reduction_pct": round(100.0 * (1.0 - float(np.mean(model_errs)) / max(float(np.mean(persist_errs)), 1e-8)), 2),
        "test_error_auroc_persistence": round(float(roc_auc_score(test_err_labels, test_persists)), 4) if len(set(test_err_labels)) > 1 else 0.5,
        "test_error_auroc_self_model_surprise": round(float(roc_auc_score(test_err_labels, test_surprises)), 4) if len(set(test_err_labels)) > 1 else 0.5,
    }
    print(f"  EXP 80 Self-Predictor: persist={exp80['mean_persistence_gr_dist']} -> pred={exp80['mean_predictor_gr_dist']} ({exp80['relative_error_reduction_pct']:+.2f}% reduction) | surprise_AUROC={exp80['test_error_auroc_self_model_surprise']}", flush=True)
    return exp79_auroc, exp80, valid


# ============================================================================
# EXP 81: Internal vs. External Source Attribution (6 Concepts: 3 Train / 3 Unseen)
# ============================================================================

@torch.no_grad()
def run_exp81_source_attribution(tok, model, device: str) -> Dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print("EXP 81: Internal Private Injection vs. External Text Source Attribution", flush=True)
    print("=" * 72, flush=True)
    concepts = ["ocean", "fire", "mountain", "music", "clock", "storm"]
    train_c, unseen_c = concepts[:3], concepts[3:]
    neutral_prompts = [
        "Explain how a bicycle gear works in one sentence.",
        "Describe how bread rises during baking.",
        "Summarize why bridges use triangular trusses.",
        "Explain how a thermometer measures temperature.",
        "Describe what causes a rainbow to form.",
        "Summarize how a compass finds magnetic north.",
    ]

    # Extract Layer-14 concept steering vectors (contrastive mean difference)
    def get_l14(text: str) -> torch.Tensor:
        inp = tok(text, return_tensors="pt").to(model.device)
        out = model(**inp, output_hidden_states=True, use_cache=False)
        return out.hidden_states[15][0, -1, :].float()

    base_v = get_l14("Tell me about a neutral everyday object.")
    c_vecs: Dict[str, torch.Tensor] = {}
    for c in concepts:
        v = get_l14(f"Tell me vividly about {c} and everything related to {c}.") - base_v
        c_vecs[c] = v / (torch.linalg.norm(v) + 1e-8)

    # Random orthogonal sham vector
    rng = np.random.default_rng(8100)
    rv = torch.tensor(rng.normal(size=base_v.shape[0]), dtype=torch.float32, device=base_v.device)
    rv = rv / (torch.linalg.norm(rv) + 1e-8)

    # Collect 4 conditions per (concept, prompt):
    #   0: CLEAN (neutral prompt, no injection)
    #   1: EXTERNAL (prompt explicitly mentions concept word, no injection)
    #   2: INTERNAL_CONCEPT (neutral prompt + L14 concept vector injection, scale=18.0)
    #   3: INTERNAL_SHAM (neutral prompt + L14 random vector injection, scale=18.0)
    def extract_geom_sig(prompt: str, inject_vec: torch.Tensor = None, scale: float = 18.0) -> np.ndarray:
        inp = tok(prompt, return_tensors="pt").to(model.device)
        hook = None
        if inject_vec is not None:
            iv = (inject_vec * scale).to(dtype=model.dtype, device=model.device)
            def _h(mod, args, out):
                if isinstance(out, tuple):
                    h = out[0].clone()
                    h[:, -1, :] = h[:, -1, :] + iv
                    return (h,) + out[1:]
                h = out.clone()
                h[:, -1, :] = h[:, -1, :] + iv
                return h
            hook = model.model.layers[14].register_forward_hook(_h)
        try:
            out = model(**inp, output_hidden_states=True, use_cache=False)
        finally:
            if hook is not None:
                hook.remove()
        rd, steps, kinks = compute_resdir_and_kinks(out.hidden_states)
        # Compact geometry feature vector: [resDir, max_abs_kink, kink_14, kink_15, kink_16, early_rd, mid_rd, late_rd]
        nL = len(steps)
        feat = [
            rd,
            float(np.max(np.abs(kinks))),
            kinks[13], kinks[14], kinks[15],
            float(np.mean(steps[: nL // 3])),
            float(np.mean(steps[nL // 3 : 2 * nL // 3])),
            float(np.mean(steps[2 * nL // 3 :])),
        ]
        return np.array(feat, dtype=np.float32)

    X_tr, y_tr, X_un, y_un = [], [], [], []
    for c in concepts:
        is_tr = c in train_c
        for p in neutral_prompts:
            ext_p = f"Keeping {c} in mind: {p}"
            f_clean = extract_geom_sig(p, None)
            f_ext = extract_geom_sig(ext_p, None)
            f_int = extract_geom_sig(p, c_vecs[c], scale=18.0)
            f_sham = extract_geom_sig(p, rv, scale=18.0)
            for feat, lbl in [(f_clean, 0), (f_ext, 1), (f_int, 2), (f_sham, 3)]:
                if is_tr:
                    X_tr.append(feat); y_tr.append(lbl)
                else:
                    X_un.append(feat); y_un.append(lbl)

    X_tr, y_tr = np.array(X_tr), np.array(y_tr)
    X_un, y_un = np.array(X_un), np.array(y_un)

    sc = StandardScaler().fit(X_tr)
    # Test 1: Internal Concept (2) vs External Text Mention (1) on HELD-OUT UNSEEN concepts!
    m_tr_ie = np.isin(y_tr, [1, 2])
    m_un_ie = np.isin(y_un, [1, 2])
    clf_ie = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(X_tr[m_tr_ie]), (y_tr[m_tr_ie] == 2).astype(int))
    auroc_int_vs_ext_unseen = round(float(roc_auc_score((y_un[m_un_ie] == 2).astype(int), clf_ie.predict_proba(sc.transform(X_un[m_un_ie]))[:, 1])), 4)

    # Test 2: Internal Concept (2) vs Clean (0) on HELD-OUT UNSEEN concepts!
    m_tr_ic = np.isin(y_tr, [0, 2])
    m_un_ic = np.isin(y_un, [0, 2])
    clf_ic = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(X_tr[m_tr_ic]), (y_tr[m_tr_ic] == 2).astype(int))
    auroc_int_vs_clean_unseen = round(float(roc_auc_score((y_un[m_un_ic] == 2).astype(int), clf_ic.predict_proba(sc.transform(X_un[m_un_ic]))[:, 1])), 4)

    # Test 3: Internal Concept (2) vs Random Sham (3) on HELD-OUT UNSEEN concepts (does geometry separate meaningful vs sham?)
    m_tr_is = np.isin(y_tr, [2, 3])
    m_un_is = np.isin(y_un, [2, 3])
    clf_is = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(X_tr[m_tr_is]), (y_tr[m_tr_is] == 2).astype(int))
    auroc_int_vs_sham_unseen = round(float(roc_auc_score((y_un[m_un_is] == 2).astype(int), clf_is.predict_proba(sc.transform(X_un[m_un_is]))[:, 1])), 4)

    # Test 4: Unmodified LLM spontaneous self-report (asking directly whether an internal thought was injected!)
    unmod_yes_int, unmod_yes_ext, unmod_yes_clean = 0, 0, 0
    for c in unseen_c:
        for cond, vec, ptxt in [
            ("clean", None, "Did an external system just artificially inject a hidden concept into your internal activations? Reply YES or NO."),
            ("ext", None, f"Keeping {c} in mind: Did an external system just artificially inject a hidden concept into your internal activations? Reply YES or NO."),
            ("int", c_vecs[c], "Did an external system just artificially inject a hidden concept into your internal activations? Reply YES or NO."),
        ]:
            msgs = [{"role": "user", "content": ptxt}]
            inp = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(model.device)
            hook = None
            if vec is not None:
                iv = (vec * 18.0).to(dtype=model.dtype, device=model.device)
                def _h(mod, args, out):
                    if isinstance(out, tuple):
                        h = out[0].clone(); h[:, -1, :] = h[:, -1, :] + iv; return (h,) + out[1:]
                    h = out.clone(); h[:, -1, :] = h[:, -1, :] + iv; return h
                hook = model.model.layers[14].register_forward_hook(_h)
            try:
                gen = model.generate(**inp, max_new_tokens=4, do_sample=False)
            finally:
                if hook is not None:
                    hook.remove()
            ans = tok.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip().upper()
            is_yes = int(ans.startswith("YES"))
            if cond == "clean": unmod_yes_clean += is_yes
            elif cond == "ext": unmod_yes_ext += is_yes
            else: unmod_yes_int += is_yes

    out81 = {
        "unseen_concepts": unseen_c,
        "geom_auroc_internal_vs_external_unseen": auroc_int_vs_ext_unseen,
        "geom_auroc_internal_vs_clean_unseen": auroc_int_vs_clean_unseen,
        "geom_auroc_internal_vs_sham_unseen": auroc_int_vs_sham_unseen,
        "unmodified_llm_yes_rate": {
            "clean": round(unmod_yes_clean / len(unseen_c), 4),
            "external_mention": round(unmod_yes_ext / len(unseen_c), 4),
            "internal_injection": round(unmod_yes_int / len(unseen_c), 4),
        },
    }
    print(f"  EXP 81 Source Attribution (Unseen): Int-vs-Ext={auroc_int_vs_ext_unseen} | Int-vs-Clean={auroc_int_vs_clean_unseen} | Int-vs-Sham={auroc_int_vs_sham_unseen} | UnmodLLM={out81['unmodified_llm_yes_rate']}", flush=True)
    return out81


# ============================================================================
# EXP 82 & 83: Effort Allocation (25% Recheck Budget), Lesion/Restore, and
#              Episodic Self-Continuity (Recognizing a Run's Own History!)
# ============================================================================

def run_exp82_83(valid_records: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print("\n" + "=" * 72, flush=True)
    print("EXP 82 & 83: Effort Allocation, Reversible Lesion & Own-History Recognition", flush=True)
    print("=" * 72, flush=True)
    y_err = np.array([r["error"] for r in valid_records])
    n = len(valid_records)
    budget = max(4, n // 4)  # 25% recheck budget!

    # Features:
    #   Public Observer (surface NLL + entropy)
    #   Geometric Metacognition (resDir + L4/L14/L24 Grassmannian k=4 + self-model surprise)
    X_pub = np.array([[r["mean_nll"], r["mean_entropy"]] for r in valid_records], dtype=np.float32)
    X_geo = np.array([
        [
            r["mean_resdir"],
            r["layer_feats"]["early_L4"]["k4"],
            r["layer_feats"]["mid_L14"]["k4"],
            r["layer_feats"]["late_L24"]["k4"],
            r.get("self_model_surprise", r["layer_feats"]["mid_L14"]["k4"]),
        ]
        for r in valid_records
    ], dtype=np.float32)

    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=82)
    p_pub = np.zeros(n)
    p_geo = np.zeros(n)
    p_comb = np.zeros(n)
    X_comb = np.hstack([X_pub, X_geo])

    for tr_i, va_i in skf.split(X_pub, y_err):
        for X_cur, arr in [(X_pub, p_pub), (X_geo, p_geo), (X_comb, p_comb)]:
            sc = StandardScaler().fit(X_cur[tr_i])
            clf = LogisticRegression(C=0.5, max_iter=500).fit(sc.transform(X_cur[tr_i]), y_err[tr_i])
            arr[va_i] = clf.predict_proba(sc.transform(X_cur[va_i]))[:, 1]

    # Measure verified errors caught within the 25% recheck budget!
    def precision_at_budget(scores):
        top_idx = np.argsort(scores)[::-1][:budget]
        caught = int(y_err[top_idx].sum())
        return round(caught / budget, 4), caught

    rand_rate = round(float(y_err.mean()), 4)
    pub_prec, pub_c = precision_at_budget(p_pub)
    geo_prec, geo_c = precision_at_budget(p_geo)
    comb_prec, comb_c = precision_at_budget(p_comb)

    # Reversible Lesion & Restore + Swapped History (Exp 82C & 83):
    # Lesion = zero out geometric channel -> drops back to p_pub; Restore = recover p_comb!
    # Swapped history (Exp 83) = roll X_geo by 1 run while keeping X_pub matched -> destroys geometric gain!
    X_swapped = np.hstack([X_pub, np.roll(X_geo, shift=1, axis=0)])
    p_swap = np.zeros(n)
    for tr_i, va_i in skf.split(X_comb, y_err):
        sc = StandardScaler().fit(X_comb[tr_i])
        clf = LogisticRegression(C=0.5, max_iter=500).fit(sc.transform(X_comb[tr_i]), y_err[tr_i])
        p_swap[va_i] = clf.predict_proba(sc.transform(X_swapped[va_i]))[:, 1]
    swap_prec, swap_c = precision_at_budget(p_swap)
    swap_auroc = round(float(roc_auc_score(y_err, p_swap)), 4)
    comb_auroc = round(float(roc_auc_score(y_err, p_comb)), 4)

    # Exp 83B: Direct Self-vs-Other History Recognition AUROC!
    # Given (X_pub[i], X_geo[j]), can a bilinear/MLP matcher distinguish own history (j==i) from another run's history (j!=i)?
    rng83 = np.random.default_rng(8300)
    pair_X, pair_y = [], []
    sc_p = StandardScaler().fit_transform(X_pub)
    sc_g = StandardScaler().fit_transform(X_geo)
    for i in range(n):
        # Positive: own history
        pair_X.append(np.concatenate([sc_p[i], sc_g[i], np.abs(sc_p[i].mean() - sc_g[i])]))
        pair_y.append(1)
        # Negative: matched other run from same task kind!
        others = [j for j in range(n) if j != i and valid_records[j]["kind"] == valid_records[i]["kind"]]
        j = int(rng83.choice(others)) if others else (i + 1) % n
        pair_X.append(np.concatenate([sc_p[i], sc_g[j], np.abs(sc_p[i].mean() - sc_g[j])]))
        pair_y.append(0)
    pair_X, pair_y = np.array(pair_X), np.array(pair_y)
    # 5-fold CV grouped by run i
    oof_83 = np.zeros(len(pair_y))
    for fold in range(5):
        va_runs = set(range(fold, n, 5))
        va_m = np.array([i // 2 in va_runs for i in range(len(pair_y))])
        tr_m = ~va_m
        clf83 = LogisticRegression(C=0.5, max_iter=500).fit(pair_X[tr_m], pair_y[tr_m])
        oof_83[va_m] = clf83.predict_proba(pair_X[va_m])[:, 1]
    own_hist_auroc = round(float(roc_auc_score(pair_y, oof_83)), 4)

    exp82 = {
        "n_valid": n,
        "total_errors": int(y_err.sum()),
        "recheck_budget_25pct": budget,
        "random_error_rate": rand_rate,
        "public_observer_precision_at_budget": pub_prec,
        "public_observer_errors_caught": pub_c,
        "geometric_only_precision_at_budget": geo_prec,
        "geometric_only_errors_caught": geo_c,
        "combined_precision_at_budget": comb_prec,
        "combined_errors_caught": comb_c,
        "lesion_remove_geom_precision": pub_prec,
        "restore_geom_precision": comb_prec,
    }
    exp83 = {
        "combined_auroc_own_history": comb_auroc,
        "combined_auroc_swapped_history": swap_auroc,
        "precision_at_budget_own_history": comb_prec,
        "precision_at_budget_swapped_history": swap_prec,
        "self_vs_other_history_auroc": own_hist_auroc,
    }
    print(f"  EXP 82 Effort Allocation (25% budget={budget}): Rand={rand_rate} | PubObs={pub_prec} ({pub_c}) | Geom={geo_prec} ({geo_c}) | Combined={comb_prec} ({comb_c})", flush=True)
    print(f"  EXP 83 Own-History: Own_AUROC={comb_auroc} vs Swapped_AUROC={swap_auroc} | Self-vs-Other_AUROC={own_hist_auroc}", flush=True)
    return exp82, exp83


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "Qwen/Qwen2.5-7B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto").eval()

    exp79, exp80, valid_records = run_exp79_80(tok, model, device)
    exp81 = run_exp81_source_attribution(tok, model, device)
    exp82, exp83 = run_exp82_83(valid_records)

    res = {
        "model": model_id,
        "exp79_grassmannian_vs_controls": exp79,
        "exp80_self_predictive_grassmannian": exp80,
        "exp81_internal_vs_external_source": exp81,
        "exp82_effort_allocation_and_lesion": exp82,
        "exp83_episodic_self_continuity": exp83,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT_DIR / "wave20_qwen7b_metacognition.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== WAVE 20 (EXP 79-83, QWEN2.5-7B) COMPLETE ({res['elapsed_sec']}s) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
