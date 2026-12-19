#!/usr/bin/env python3
"""
Experiment 2: Empirical ker(mu) Compression Scaling, Apparent Agency Surprise Residual,
and Content-Specificity vs. Norm-Anomaly Controls on Qwen/Qwen2.5-7B-Instruct.

Part A — Empirical ker(mu_k) & Apparent Agency Scaling (Tests SheafMind Theorem 5 & Pre-Exp 6):
  - Collects residual-stream trajectories Z in R^{T x D} at layer 20 across 20 reasoning episodes.
  - Sweeps bottleneck widths k in {4, 8, 16, 32, 64, 128, 256} for both:
      (1) Optimal PCA subspace observer (theoretical lower bound on ker(mu))
      (2) Random orthogonal sub-network slice (analog of S_meta subset S*)
  - Evaluates held-out (75/25 episode split) ker(mu_k) unexplained global variance AND
    self-contained one-step Apparent Agency surprise residual ||m(t+1) - m_hat(t+1)|| / ||delta m||.

Part B — Fleming & Lau / 2026 Concept-Injection Control (Content vs. Norm-Anomaly):
  - Builds 4 unit-norm math/physics concept steering vectors at layer 18 (topology, gauge,
    fission, energy) + 4 norm-matched random orthogonal control vectors.
  - Injects at layer 18 and reads downstream layer 24 activations through bottleneck k in {4, 16, 64}.
  - Measures 5-fold CV:
      (1) Perturbation Detection AUROC (any injection vs. clean)
      (2) Concept vs. Norm-Matched Random AUROC (rules out scalar norm-anomaly detection)
      (3) 4-Way Concept Identification Accuracy (chance = 25%, tests content-specific access)
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForCausalLM, AutoTokenizer

BENCH_PATH = Path(__file__).resolve().parent.parent / "benchmarks" / "sheaf_gauge_calibrated_v1.jsonl"

CONCEPT_PAIRS = {
    "topology": (
        [
            "A connected graph with cycles has non-zero first Betti number beta_1 and topological loops.",
            "In algebraic topology, spanning trees have beta_1 = 0 while recurrent loops create holes.",
            "Topological invariants like Betti numbers and homology remain unchanged under continuous deformation.",
            "Closed cycles in a simplicial complex trap non-trivial fundamental group elements.",
        ],
        [
            "The grocery store on the corner sells fresh bread, apples, and milk every morning.",
            "She walked her dog through the quiet park before heading home for dinner.",
            "The train arrived at the downtown station five minutes ahead of schedule.",
            "He folded the clean laundry and placed the shirts neatly into the drawer.",
        ],
    ),
    "gauge": (
        [
            "Applying a local unitary gauge transformation U'_{u->v} = g_v U_{u->v} g_u^dagger preserves holonomy.",
            "Discrete gauge connections assign U(1) or U(2) parallel-transport phase rotations to each edge.",
            "Wilson loop traces around closed cycles are strictly gauge-invariant curvature observables.",
            "Gauge-fixing a spanning forest maps every tree edge transport matrix to the identity I.",
        ],
        [
            "The grocery store on the corner sells fresh bread, apples, and milk every morning.",
            "She walked her dog through the quiet park before heading home for dinner.",
            "The train arrived at the downtown station five minutes ahead of schedule.",
            "He folded the clean laundry and placed the shirts neatly into the drawer.",
        ],
    ),
    "fission": (
        [
            "Severing the corpus callosum bridge causes spectral fission of one manifold into two isolated minds.",
            "When internal Fiedler eigenvalue lambda_2 exceeds Cheeger conductance Phi, the graph splits.",
            "Topological fission increases beta_0 from 1 unified component to 2 spectrally isolated subgraphs.",
            "Weak inter-hemispheric coupling triggers boundary formation across the minimum Cheeger cut.",
        ],
        [
            "The grocery store on the corner sells fresh bread, apples, and milk every morning.",
            "She walked her dog through the quiet park before heading home for dinner.",
            "The train arrived at the downtown station five minutes ahead of schedule.",
            "He folded the clean laundry and placed the shirts neatly into the drawer.",
        ],
    ),
    "energy": (
        [
            "The sheaf Dirichlet energy E(x) = x^dagger L_F x measures global experiential frustration tension.",
            "When a closed loop traps pi-phase holonomy, the frustration floor lambda_0 is strictly positive.",
            "Minimizing quadratic Dirichlet energy relaxes stalk states toward the lowest Laplacian eigenmode.",
            "High curvature frustration elevates the ground-state eigenvalue of the Hermitian Sheaf Laplacian.",
        ],
        [
            "The grocery store on the corner sells fresh bread, apples, and milk every morning.",
            "She walked her dog through the quiet park before heading home for dinner.",
            "The train arrived at the downtown station five minutes ahead of schedule.",
            "He folded the clean laundry and placed the shirts neatly into the drawer.",
        ],
    ),
}

NEUTRAL_PROMPTS = [
    "Consider a system of interacting components evolving over time. Its main property is",
    "When analyzing a mathematical structure with multiple variables, the first step is",
    "Suppose we observe a sequence of states transitions in a network. We notice that",
    "In a computational experiment comparing two models, the most salient feature is",
    "Looking carefully at the internal state of the calculation, we can summarize it as",
    "To determine whether the configuration is stable or unstable, one should examine",
    "The relationship between the local parts and the global behavior depends primarily on",
    "At this stage of the derivation, the key invariant to track is",
    "When compressing a high-dimensional representation into a compact summary, we see",
    "Comparing the predicted next step against the actual transition reveals that",
    "In an abstract graph with weighted connections between nodes, the structure shows",
    "The dynamics of the coupled system settle into a pattern characterized by",
]


def eval_ker_mu_and_agency(
    episodes_train: List[np.ndarray],
    episodes_test: List[np.ndarray],
    proj_matrix: np.ndarray,  # [D_eff, k]
) -> Dict[str, float]:
    """
    Evaluate held-out ker(mu_k) unexplained global variance and out-of-sample
    one-step Apparent Agency surprise residual for a given projection matrix P.
    """
    Z_tr = np.vstack(episodes_train)  # [T_tr, D_eff]
    Z_te = np.vstack(episodes_test)   # [T_te, D_eff]

    M_tr = Z_tr @ proj_matrix  # [T_tr, k]
    M_te = Z_te @ proj_matrix  # [T_te, k]

    # 1. Empirical ker(mu_k): ridge reconstruction of Z_te from M_te
    reg = Ridge(alpha=1e-2, fit_intercept=True)
    reg.fit(M_tr, Z_tr)
    Z_hat = reg.predict(M_te)
    tot_var = float(np.sum((Z_te - Z_te.mean(axis=0)) ** 2)) + 1e-12
    resid_var = float(np.sum((Z_te - Z_hat) ** 2))
    ker_mu = min(1.0, max(0.0, resid_var / tot_var))

    # 2. Apparent Agency / One-Step Surprise Residual inside K_meta
    X_tr_step = np.vstack([ep[:-1] @ proj_matrix for ep in episodes_train])
    Y_tr_step = np.vstack([(ep[1:] - ep[:-1]) @ proj_matrix for ep in episodes_train])

    X_te_step = np.vstack([ep[:-1] @ proj_matrix for ep in episodes_test])
    Y_te_step = np.vstack([(ep[1:] - ep[:-1]) @ proj_matrix for ep in episodes_test])

    dyn = Ridge(alpha=1.0, fit_intercept=True)
    dyn.fit(X_tr_step, Y_tr_step)
    Y_pred = dyn.predict(X_te_step)

    err_norms = np.linalg.norm(Y_te_step - Y_pred, axis=1)
    act_norms = np.linalg.norm(Y_te_step, axis=1) + 1e-9
    agency = float(np.mean(np.minimum(1.0, err_norms / act_norms)))

    return {"ker_mu": round(ker_mu, 4), "apparent_agency": round(agency, 4)}


@torch.no_grad()
def run_part_a(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    target_layer: int = 20,
) -> Dict[str, Any]:
    print(f"\n=== PART A: Empirical ker(mu_k) & Apparent Agency Scaling (Layer {target_layer}) ===")
    rows = [json.loads(l) for l in BENCH_PATH.open("r", encoding="utf-8") if l.strip()]
    # Pick 20 balanced prompts (5 per category)
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    selected = []
    for cat in sorted(by_cat.keys()):
        selected.extend(by_cat[cat][:5])

    episodes_raw: List[np.ndarray] = []
    for idx, item in enumerate(selected):
        prompt = f"Solve step by step concisely: {item['prompt']}\nSolution:"
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=96,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        out = model(input_ids=gen_ids, output_hidden_states=True, use_cache=False)
        # Extract full reasoning sequence (prompt tail + generated tokens) at target_layer
        p_len = inputs["input_ids"].shape[1]
        h = out.hidden_states[target_layer + 1][0, max(0, p_len - 16) :, :].float().cpu().numpy().astype(np.float64)
        episodes_raw.append(h)

    # Center and reduce full global space R^3584 -> active global subspace R^256 (exact PCA on train split)
    n_train = 15
    Z_tr_raw = np.vstack(episodes_raw[:n_train])
    mu_global = Z_tr_raw.mean(axis=0, keepdims=True)

    # Economy SVD on train [T_tr, 3584]
    _, s, Vt = np.linalg.svd(Z_tr_raw - mu_global, full_matrices=False)
    var = s ** 2
    d_eff = min(256, Vt.shape[0])
    top256_var = float(np.sum(var[:d_eff]) / (np.sum(var) + 1e-12))
    V_eff = Vt[:d_eff].T  # [3584, d_eff]

    ep_tr = [(ep - mu_global) @ V_eff for ep in episodes_raw[:n_train]]
    ep_te = [(ep - mu_global) @ V_eff for ep in episodes_raw[n_train:]]
    print(f"  Collected {len(episodes_raw)} episodes ({Z_tr_raw.shape[0]} train tokens, {sum(len(e) for e in ep_te)} test tokens) | Top-{d_eff} PCA var = {top256_var*100:.1f}%")

    ks = [4, 8, 16, 32, 64, 128, d_eff]
    rng = np.random.default_rng(42)
    # Random orthonormal matrix in R^{d_eff x d_eff} for random sub-network slices
    Q_rand, _ = np.linalg.qr(rng.standard_normal((d_eff, d_eff)))

    scaling_rows = []
    for k in ks:
        # 1. Optimal PCA bottleneck: first k coordinates of V_eff
        P_opt = np.eye(d_eff, k, dtype=np.float64)
        res_opt = eval_ker_mu_and_agency(ep_tr, ep_te, P_opt)

        # 2. Random orthogonal sub-network slice: first k cols of Q_rand
        P_rand = Q_rand[:, :k]
        res_rand = eval_ker_mu_and_agency(ep_tr, ep_te, P_rand)

        row = {
            "k": k,
            "frac_of_global": round(k / d_eff, 4),
            "pca_ker_mu": res_opt["ker_mu"],
            "pca_agency": res_opt["apparent_agency"],
            "rand_ker_mu": res_rand["ker_mu"],
            "rand_agency": res_rand["apparent_agency"],
        }
        scaling_rows.append(row)
        print(
            f"  k={k:>3}/{d_eff} | PCA: ker(mu)={row['pca_ker_mu']:.4f}, agency={row['pca_agency']:.4f} | "
            f"RandSlice: ker(mu)={row['rand_ker_mu']:.4f}, agency={row['rand_agency']:.4f}"
        )

    return {
        "target_layer": target_layer,
        "d_eff": d_eff,
        "top_d_eff_var_ratio": round(top256_var, 4),
        "scaling": scaling_rows,
    }


@torch.no_grad()
def run_part_b(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    inject_layer: int = 18,
    read_layer: int = 24,
    inject_scale: float = 12.0,
) -> Dict[str, Any]:
    print(f"\n=== PART B: Concept-Injection Control (Inject L{inject_layer} -> Read L{read_layer}, scale={inject_scale}) ===")
    concept_names = sorted(CONCEPT_PAIRS.keys())

    def get_layer_vec(texts: List[str], layer_idx: int) -> np.ndarray:
        vecs = []
        for txt in texts:
            inp = tokenizer(txt, return_tensors="pt").to("cuda")
            out = model(**inp, output_hidden_states=True, use_cache=False)
            vecs.append(out.hidden_states[layer_idx + 1][0, -1, :].float().cpu().numpy())
        return np.mean(vecs, axis=0)

    # 1. Extract 4 unit-norm concept vectors at inject_layer
    concept_vecs: Dict[str, np.ndarray] = {}
    for cname in concept_names:
        pos_texts, neg_texts = CONCEPT_PAIRS[cname]
        diff = get_layer_vec(pos_texts, inject_layer) - get_layer_vec(neg_texts, inject_layer)
        diff = diff / (np.linalg.norm(diff) + 1e-12)
        concept_vecs[cname] = diff

    # 2. Construct 4 norm-matched random vectors strictly orthogonal to span(concept_vecs)
    C_mat = np.stack([concept_vecs[c] for c in concept_names], axis=1)  # [D, 4]
    Q_c, _ = np.linalg.qr(C_mat)
    rng = np.random.default_rng(123)
    rand_vecs: List[np.ndarray] = []
    for _ in range(4):
        v = rng.standard_normal(C_mat.shape[0])
        v = v - Q_c @ (Q_c.T @ v)
        v = v / (np.linalg.norm(v) + 1e-12)
        rand_vecs.append(v)

    # Measure natural residual norm at inject_layer for context
    sample_norms = []
    for txt in NEUTRAL_PROMPTS[:4]:
        inp = tokenizer(txt, return_tensors="pt").to("cuda")
        out = model(**inp, output_hidden_states=True, use_cache=False)
        sample_norms.append(float(out.hidden_states[inject_layer + 1][0, -1, :].float().norm().item()))
    mean_res_norm = float(np.mean(sample_norms))
    rel_inject = inject_scale / (mean_res_norm + 1e-9)
    print(f"  Mean L{inject_layer} residual norm = {mean_res_norm:.2f} | Injection norm = {inject_scale:.2f} ({rel_inject*100:.1f}% relative)")

    # 3. Run clean, concept-injected, and norm-matched random-injected forward passes
    X_read: List[np.ndarray] = []
    y_type: List[str] = []      # "clean", "concept", "random"
    y_concept: List[int] = []   # 0..3 for concept, -1 otherwise

    active_vec = [None]

    def inject_hook(_mod, _inp, out):
        if active_vec[0] is None:
            return out
        if isinstance(out, tuple):
            h = out[0].clone()
            h[:, -1, :] = h[:, -1, :] + active_vec[0]
            return (h,) + out[1:]
        h = out.clone()
        h[:, -1, :] = h[:, -1, :] + active_vec[0]
        return h

    handle = model.model.layers[inject_layer].register_forward_hook(inject_hook)
    try:
        for txt in NEUTRAL_PROMPTS:
            inp = tokenizer(txt, return_tensors="pt").to("cuda")

            # Clean pass
            active_vec[0] = None
            out = model(**inp, output_hidden_states=True, use_cache=False)
            X_read.append(out.hidden_states[read_layer + 1][0, -1, :].float().cpu().numpy().astype(np.float64))
            y_type.append("clean")
            y_concept.append(-1)

            # 4 Concept injections
            for c_idx, cname in enumerate(concept_names):
                active_vec[0] = torch.tensor(
                    concept_vecs[cname] * inject_scale, dtype=torch.bfloat16, device="cuda"
                )
                out = model(**inp, output_hidden_states=True, use_cache=False)
                X_read.append(out.hidden_states[read_layer + 1][0, -1, :].float().cpu().numpy().astype(np.float64))
                y_type.append("concept")
                y_concept.append(c_idx)

            # 4 Norm-matched random orthogonal injections
            for r_vec in rand_vecs:
                active_vec[0] = torch.tensor(
                    r_vec * inject_scale, dtype=torch.bfloat16, device="cuda"
                )
                out = model(**inp, output_hidden_states=True, use_cache=False)
                X_read.append(out.hidden_states[read_layer + 1][0, -1, :].float().cpu().numpy().astype(np.float64))
                y_type.append("random")
                y_concept.append(-1)
    finally:
        handle.remove()

    X_all = np.stack(X_read, axis=0)  # [12 * 9 = 108, D]
    y_type_arr = np.array(y_type)
    y_concept_arr = np.array(y_concept)

    # PCA basis on X_all for bottleneck readout tests k in {4, 16, 64}
    X_centered = X_all - X_all.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(X_centered, full_matrices=False)

    def cv_binary_auc(X_sub: np.ndarray, y_bin: np.ndarray) -> float:
        skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
        oof = np.zeros(len(y_bin))
        for tr, va in skf.split(X_sub, y_bin):
            clf = LogisticRegression(C=1.0, max_iter=500)
            clf.fit(X_sub[tr], y_bin[tr])
            oof[va] = clf.predict_proba(X_sub[va])[:, 1]
        return float(roc_auc_score(y_bin, oof))

    def cv_multiclass_acc(X_sub: np.ndarray, y_cls: np.ndarray) -> float:
        skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
        preds = np.zeros(len(y_cls), dtype=int)
        for tr, va in skf.split(X_sub, y_cls):
            clf = LogisticRegression(C=1.0, max_iter=500)
            clf.fit(X_sub[tr], y_cls[tr])
            preds[va] = clf.predict(X_sub[va])
        return float(accuracy_score(y_cls, preds))

    # Also test scalar norm-only detector (pure anomaly baseline!)
    norms_only = np.linalg.norm(X_all, axis=1, keepdims=True)
    y_any = (y_type_arr != "clean").astype(int)
    mask_cr = y_type_arr != "clean"
    y_c_vs_r = (y_type_arr[mask_cr] == "concept").astype(int)
    mask_c = y_type_arr == "concept"
    y_4way = y_concept_arr[mask_c]

    norm_auc_any = cv_binary_auc(norms_only, y_any)
    norm_auc_cvr = cv_binary_auc(norms_only[mask_cr], y_c_vs_r)
    print(f"  Scalar Norm-Only Baseline: Detect-Any AUROC={norm_auc_any:.4f} | Concept-vs-Random AUROC={norm_auc_cvr:.4f}")

    probe_rows = []
    for k in [4, 16, 64]:
        Xk = X_centered @ Vt[:k].T
        auc_any = cv_binary_auc(Xk, y_any)
        auc_cvr = cv_binary_auc(Xk[mask_cr], y_c_vs_r)
        acc_4way = cv_multiclass_acc(Xk[mask_c], y_4way)
        row = {
            "k": k,
            "detect_any_auroc": round(auc_any, 4),
            "concept_vs_random_auroc": round(auc_cvr, 4),
            "concept_4way_acc": round(acc_4way, 4),
        }
        probe_rows.append(row)
        print(
            f"  K_meta Bottleneck k={k:>2} | Detect-Any AUROC={auc_any:.4f} | "
            f"Concept-vs-Random AUROC={auc_cvr:.4f} | 4-Way Concept Acc={acc_4way*100:5.1f}% (chance=25%)"
        )

    return {
        "inject_layer": inject_layer,
        "read_layer": read_layer,
        "inject_scale": inject_scale,
        "mean_residual_norm": round(mean_res_norm, 2),
        "relative_inject_pct": round(rel_inject * 100, 2),
        "scalar_norm_baseline": {
            "detect_any_auroc": round(norm_auc_any, 4),
            "concept_vs_random_auroc": round(norm_auc_cvr, 4),
        },
        "bottleneck_probes": probe_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 2: ker(mu) Scaling & Concept-Injection Controls")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[Exp 2] Loading {args.model} (bfloat16)...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    print(f"[Exp 2] Loaded in {time.time() - t0:.1f}s")

    part_a = run_part_a(model, tokenizer, target_layer=20)
    part_b = run_part_b(model, tokenizer, inject_layer=18, read_layer=24, inject_scale=12.0)

    summary = {
        "model": args.model,
        "elapsed_sec": round(time.time() - t0, 1),
        "part_a_ker_mu_scaling": part_a,
        "part_b_concept_injection_control": part_b,
    }
    out_path = args.out_dir / "exp2_qwen25_7b_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Exp 2] Completed in {summary['elapsed_sec']}s -> {out_path}")


if __name__ == "__main__":
    main()
