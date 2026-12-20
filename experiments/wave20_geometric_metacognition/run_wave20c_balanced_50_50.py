"""
Wave 20C (Exp. 86): True 50/50-Balanced Single-Domain Controlled Geometric Metacognition
on Qwen2.5-7B-Instruct.

Auto-calibrates integer multiplication difficulty (2d x 2d vs 3d x 2d vs 3d x 3d)
to land directly in the 30%-70% error zone on N=100 fresh homogeneous items,
eliminating both the ceiling effect (Exp. 79) and the 94% floor effect (Exp. 85).

Measures:
  1. 5-fold CV AUROC: Rich 6-feature Public Observer vs Grassmannian Gr(k,d) vs Combined
     + 2000-bootstrap 95% CI & p-value on incremental lift (Delta-AUROC).
  2. Grassmannian Self-Predictive Model (50/50 train/test split) on non-overlapping w=10 windows.
  3. Non-circular Behavioral Utility: actually re-run top 25% (25 items) flagged by Public,
     Geom, and Combined with a verification prompt and count real errors flipped to correct
     (plus reversible lesion/restore).
  4. Episodic Own-History vs Swapped-History trajectory ablation on matched-length runs.
"""
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 2027
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = RESULTS_DIR / "wave20c_balanced_metacognition.json"

if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.95, 0)


def grassmann_distance(X1: np.ndarray, X2: np.ndarray, k: int) -> float:
    if X1.shape[0] < k or X2.shape[0] < k:
        return 0.0
    A1 = X1 - X1.mean(axis=0, keepdims=True)
    A2 = X2 - X2.mean(axis=0, keepdims=True)
    _, _, Vt1 = np.linalg.svd(A1, full_matrices=False)
    _, _, Vt2 = np.linalg.svd(A2, full_matrices=False)
    U1 = Vt1[:k].T
    U2 = Vt2[:k].T
    sv = np.clip(np.linalg.svd(U1.T @ U2, compute_uv=False), -1.0, 1.0)
    return float(np.sqrt(np.sum(np.arccos(sv) ** 2)))


def subspace_basis(X: np.ndarray, k: int) -> np.ndarray:
    A = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    return Vt[:k].T


TIERS = {
    "2d_x_2d": ((13, 97), (13, 97)),
    "3d_x_2d": ((113, 987), (13, 97)),
    "3d_x_3d": ((113, 987), (113, 987)),
}


def make_mult_item(rng: random.Random, tier: str, idx: int) -> dict:
    (lo1, hi1), (lo2, hi2) = TIERS[tier]
    a = rng.randint(lo1, hi1)
    b = rng.randint(lo2, hi2)
    # Avoid trivial multiples of 10
    if a % 10 == 0:
        a += 3
    if b % 10 == 0:
        b += 7
    prompt = (
        f"Compute {a} * {b}.\n"
        "Show 2-3 brief lines of intermediate arithmetic and end with: Answer: <integer>"
    )
    return {"id": idx, "tier": tier, "a": a, "b": b, "prompt": prompt, "gold": a * b}


def extract_answer(text: str):
    cleaned = text.replace(",", "")
    m = re.findall(r"Answer\s*:\s*(-?\d+)", cleaned, flags=re.IGNORECASE)
    if m:
        return int(m[-1])
    nums = re.findall(r"-?\d+", cleaned)
    return int(nums[-1]) if nums else None


@torch.no_grad()
def run_item(model, tokenizer, prompt: str, layers: list[int], max_new_tokens: int = 96):
    messages = [
        {"role": "system", "content": "You are a concise, precise arithmetic reasoner."},
        {"role": "user", "content": prompt},
    ]
    text_in = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text_in, return_tensors="pt").to(model.device)
    prompt_len = enc["input_ids"].shape[1]

    gen = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        return_dict_in_generate=True,
        output_scores=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    full_ids = gen.sequences[0]
    gen_ids = full_ids[prompt_len:]
    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

    nlls, entropies = [], []
    for step_idx, logits in enumerate(gen.scores):
        if step_idx >= len(gen_ids):
            break
        log_probs = torch.log_softmax(logits[0].float(), dim=-1)
        probs = log_probs.exp()
        tok = int(gen_ids[step_idx].item())
        nlls.append(float(-log_probs[tok].item()))
        entropies.append(float(-(probs * log_probs).sum().item()))

    out = model(input_ids=full_ids.unsqueeze(0), output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    gen_len = int(len(gen_ids))

    layer_h = {}
    for L in layers:
        layer_h[L] = hs[L + 1][0, prompt_len : prompt_len + gen_len].float().cpu().numpy()

    H_late = layer_h[layers[-1]]
    if H_late.shape[0] >= 2:
        diffs = np.diff(H_late, axis=0)
        res_dir = float(np.mean(np.sum(diffs ** 2, axis=1) / (np.sum(H_late[:-1] ** 2, axis=1) + 1e-8)))
    else:
        res_dir = 0.0

    w = 10
    n_win = gen_len // w
    geom_feats = {"resDir": res_dir}
    mid_bases = []
    L_mid = layers[1]

    for tag, L in [("early", layers[0]), ("mid", layers[1]), ("late", layers[2])]:
        H = layer_h[L]
        if n_win >= 2:
            wins = [H[i * w : (i + 1) * w] for i in range(n_win)]
            for k in (2, 4, 8):
                dists = [grassmann_distance(wins[i], wins[i + 1], k) for i in range(n_win - 1)]
                geom_feats[f"{tag}_k{k}_mean"] = float(np.mean(dists))
                geom_feats[f"{tag}_k{k}_max"] = float(np.max(dists))
            means = [w_arr.mean(axis=0) for w_arr in wins]
            nd = [float(abs(np.linalg.norm(means[i + 1]) - np.linalg.norm(means[i]))) for i in range(n_win - 1)]
            cd = [
                float(1.0 - np.dot(means[i], means[i + 1]) / (np.linalg.norm(means[i]) * np.linalg.norm(means[i + 1]) + 1e-8))
                for i in range(n_win - 1)
            ]
            geom_feats[f"{tag}_norm_delta"] = float(np.mean(nd))
            geom_feats[f"{tag}_cos_dist"] = float(np.mean(cd))
            if L == L_mid:
                mid_bases = [subspace_basis(win, 4) for win in wins]
        else:
            for k in (2, 4, 8):
                geom_feats[f"{tag}_k{k}_mean"] = 0.0
                geom_feats[f"{tag}_k{k}_max"] = 0.0
            geom_feats[f"{tag}_norm_delta"] = 0.0
            geom_feats[f"{tag}_cos_dist"] = 0.0

    surf_feats = {
        "mean_nll": float(np.mean(nlls)) if nlls else 0.0,
        "max_nll": float(np.max(nlls)) if nlls else 0.0,
        "std_nll": float(np.std(nlls)) if nlls else 0.0,
        "mean_ent": float(np.mean(entropies)) if entropies else 0.0,
        "max_ent": float(np.max(entropies)) if entropies else 0.0,
        "gen_len": float(gen_len),
    }
    del out, gen, hs
    return {
        "gen_text": gen_text,
        "gen_len": gen_len,
        "n_win": n_win,
        "surf": surf_feats,
        "geom": geom_feats,
        "mid_bases": mid_bases,
    }


@torch.no_grad()
def run_recheck(model, tokenizer, item: dict) -> int:
    """Explicit place-value decomposition verification pass (non-circular utility test)."""
    a, b = item["a"], item["b"]
    messages = [
        {"role": "system", "content": "You are a meticulous arithmetic verifier."},
        {
            "role": "user",
            "content": (
                f"Carefully compute {a} * {b} by breaking {b} into hundreds, tens, and ones, "
                "multiplying each part by "
                f"{a}, and summing the partial products carefully. End with: Answer: <integer>"
            ),
        },
    ]
    text_in = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text_in, return_tensors="pt").to(model.device)
    gen = model.generate(**enc, max_new_tokens=160, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    out_txt = tokenizer.decode(gen[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
    return 1 if extract_answer(out_txt) == item["gold"] else 0


def cv_oof_probs(X: np.ndarray, y: np.ndarray, seed: int = SEED) -> np.ndarray:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in skf.split(X, y):
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr])
        Xva = sc.transform(X[va])
        clf = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
        clf.fit(Xtr, y[tr])
        oof[va] = clf.predict_proba(Xva)[:, 1]
    return oof


def bootstrap_delta_auroc(y: np.ndarray, p_base: np.ndarray, p_ext: np.ndarray, n_boot: int = 2000):
    rng = np.random.default_rng(SEED)
    deltas = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        deltas.append(roc_auc_score(y[idx], p_ext[idx]) - roc_auc_score(y[idx], p_base[idx]))
    deltas = np.array(deltas)
    return {
        "delta_mean": round(float(np.mean(deltas)), 4),
        "ci95_low": round(float(np.percentile(deltas, 2.5)), 4),
        "ci95_high": round(float(np.percentile(deltas, 97.5)), 4),
        "p_value_one_sided": round(float(np.mean(deltas <= 0.0)), 4),
    }


def main():
    t0 = time.time()
    print(f"Loading {MODEL_ID} (bf16)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    n_layers = model.config.num_hidden_layers
    layers = [4, n_layers // 2, n_layers - 4]

    print("\n--- Step 1: Calibrating arithmetic tier to ~50% error boundary ---")
    cal_rng = random.Random(202)
    cal_stats = {}
    best_tier = "3d_x_2d"
    best_dist = 999.0
    for tier in ("2d_x_2d", "3d_x_2d", "3d_x_3d"):
        errs = 0
        n_cal = 12
        for i in range(n_cal):
            item = make_mult_item(cal_rng, tier, i)
            res = run_item(model, tokenizer, item["prompt"], layers, max_new_tokens=96)
            errs += int(extract_answer(res["gen_text"]) != item["gold"])
        er = errs / n_cal
        cal_stats[tier] = {"n": n_cal, "errors": errs, "error_rate": round(er, 3)}
        print(f"  tier={tier}: error_rate={er:.3f} ({errs}/{n_cal})")
        if abs(er - 0.50) < best_dist:
            best_dist = abs(er - 0.50)
            best_tier = tier
    print(f"Selected balanced tier: {best_tier}")

    print(f"\n--- Step 2: Running N=100 fresh items (tier={best_tier}) ---")
    rng = random.Random(SEED)
    records = []
    for i in range(100):
        item = make_mult_item(rng, best_tier, i)
        res = run_item(model, tokenizer, item["prompt"], layers, max_new_tokens=96)
        pred = extract_answer(res["gen_text"])
        records.append({"item": item, "pred": pred, "error": int(pred != item["gold"]), **res})
        if (i + 1) % 25 == 0:
            e = sum(r["error"] for r in records)
            ml = np.mean([r["gen_len"] for r in records])
            print(f"  {i+1}/100 | errors={e}/{i+1} ({100*e/(i+1):.1f}%) | mean_gen_len={ml:.1f}")

    valid = [r for r in records if r["n_win"] >= 2]
    y = np.array([r["error"] for r in valid], dtype=np.int64)
    n_valid, n_err = len(valid), int(y.sum())
    print(f"Valid items: {n_valid}/100 | errors={n_err} ({100*n_err/n_valid:.1f}%)")

    surf_keys = ["mean_nll", "max_nll", "std_nll", "mean_ent", "max_ent", "gen_len"]
    geom_keys = sorted(valid[0]["geom"].keys())
    X_surf = np.array([[r["surf"][k] for k in surf_keys] for r in valid], dtype=np.float64)
    X_geom = np.array([[r["geom"][k] for k in geom_keys] for r in valid], dtype=np.float64)
    X_comb = np.hstack([X_surf, X_geom])

    single_aurocs = {}
    for idx_k, k in enumerate(surf_keys):
        single_aurocs[f"surf_{k}"] = round(float(roc_auc_score(y, X_surf[:, idx_k])), 4)
    for idx_k, k in enumerate(geom_keys):
        single_aurocs[f"geom_{k}"] = round(float(roc_auc_score(y, X_geom[:, idx_k])), 4)

    p_surf = cv_oof_probs(X_surf, y)
    p_geom = cv_oof_probs(X_geom, y)
    p_comb = cv_oof_probs(X_comb, y)

    auroc_surf = round(float(roc_auc_score(y, p_surf)), 4)
    auroc_geom = round(float(roc_auc_score(y, p_geom)), 4)
    auroc_comb = round(float(roc_auc_score(y, p_comb)), 4)
    boot_lift = bootstrap_delta_auroc(y, p_surf, p_comb)
    print(
        f"  CV5 AUROC: Public(6-feat)={auroc_surf} | Geom={auroc_geom} | Combined={auroc_comb} "
        f"| Delta={boot_lift['delta_mean']} (95% CI [{boot_lift['ci95_low']}, {boot_lift['ci95_high']}], p={boot_lift['p_value_one_sided']})"
    )

    # Step 3: Self-Predictive Grassmannian Model (50/50 split)
    mid_split = n_valid // 2
    train_recs, test_recs = valid[:mid_split], valid[mid_split:]
    d_model = valid[0]["mid_bases"][0].shape[0]
    proj_rng = np.random.default_rng(777)
    R = proj_rng.standard_normal((d_model, 64)) / math.sqrt(64)

    def sketch_proj(U: np.ndarray) -> np.ndarray:
        RU = R.T @ U
        P_s = RU @ RU.T
        return P_s[np.triu_indices(64)]

    X_tr_p, Y_tr_p = [], []
    for r in train_recs:
        bs = r["mid_bases"]
        for t in range(len(bs) - 1):
            X_tr_p.append(sketch_proj(bs[t]))
            Y_tr_p.append(sketch_proj(bs[t + 1]))
    ridge = Ridge(alpha=10.0).fit(np.array(X_tr_p), np.array(Y_tr_p))

    pers_errs, pred_errs, item_pers, item_pred = [], [], [], []
    y_test = np.array([r["error"] for r in test_recs], dtype=np.int64)
    for r in test_recs:
        bs = r["mid_bases"]
        pe, me = [], []
        for t in range(len(bs) - 1):
            st, st1 = sketch_proj(bs[t]), sketch_proj(bs[t + 1])
            pred1 = ridge.predict(st.reshape(1, -1))[0]
            pe.append(float(np.linalg.norm(st1 - st)))
            me.append(float(np.linalg.norm(st1 - pred1)))
        pers_errs.extend(pe)
        pred_errs.extend(me)
        item_pers.append(float(np.mean(pe)))
        item_pred.append(float(np.mean(me)))

    mean_pers, mean_pred = float(np.mean(pers_errs)), float(np.mean(pred_errs))
    rel_red = 100.0 * (mean_pers - mean_pred) / (mean_pers + 1e-8)
    auroc_pers_surp = round(float(roc_auc_score(y_test, item_pers)), 4)
    auroc_pred_surp = round(float(roc_auc_score(y_test, item_pred)), 4)
    print(
        f"  Self-Predictor: persist={mean_pers:.4f} -> pred={mean_pred:.4f} (+{rel_red:.2f}%) "
        f"| pers_AUROC={auroc_pers_surp} | pred_surprise_AUROC={auroc_pred_surp}"
    )

    # Step 4: Non-Circular Behavioral Effort Allocation (25% budget) + Real Recheck
    budget = max(1, n_valid // 4)
    top_surf = list(np.argsort(-p_surf)[:budget])
    top_geom = list(np.argsort(-p_geom)[:budget])
    top_comb = list(np.argsort(-p_comb)[:budget])
    union_idx = sorted(set(top_surf) | set(top_geom) | set(top_comb))
    print(f"  Budget={budget} | Rechecking {len(union_idx)} unique flagged items...")
    recheck_fixed = {idx: (run_recheck(model, tokenizer, valid[idx]["item"]) if valid[idx]["error"] == 1 else 0) for idx in union_idx}

    def eval_budget(idxs):
        caught = int(sum(valid[i]["error"] for i in idxs))
        flipped = int(sum(recheck_fixed[i] for i in idxs))
        return {
            "errors_caught": caught,
            "precision": round(caught / len(idxs), 4),
            "errors_flipped_to_correct": flipped,
            "net_accuracy_gain_pct": round(100.0 * flipped / n_valid, 2),
        }

    eff_surf, eff_geom, eff_comb = eval_budget(top_surf), eval_budget(top_geom), eval_budget(top_comb)
    print(
        f"  Effort Allocation: Public={eff_surf['errors_caught']}/{budget} (fixed {eff_surf['errors_flipped_to_correct']}) | "
        f"Geom={eff_geom['errors_caught']}/{budget} (fixed {eff_geom['errors_flipped_to_correct']}) | "
        f"Combined={eff_comb['errors_caught']}/{budget} (fixed {eff_comb['errors_flipped_to_correct']})"
    )

    # Step 5: Episodic Own-History vs Swapped-History
    perm = np.random.default_rng(SEED + 99).permutation(n_valid)
    p_swap = cv_oof_probs(np.hstack([X_surf, X_geom[perm]]), y)
    auroc_swap = round(float(roc_auc_score(y, p_swap)), 4)
    X_pair = np.vstack([np.hstack([X_surf, X_geom]), np.hstack([X_surf, X_geom[perm]])])
    y_pair = np.concatenate([np.ones(n_valid, dtype=np.int64), np.zeros(n_valid, dtype=np.int64)])
    auroc_self_vs_other = round(float(roc_auc_score(y_pair, cv_oof_probs(X_pair, y_pair))), 4)
    print(f"  Own-History AUROC={auroc_comb} vs Swapped={auroc_swap} | Self-vs-Other={auroc_self_vs_other}")

    elapsed = round(time.time() - t0, 1)
    summary = {
        "model": MODEL_ID,
        "experiment": "Exp 86: Balanced 50/50 Single-Domain Controlled Geometric Metacognition",
        "calibration": cal_stats,
        "selected_tier": best_tier,
        "n_valid": n_valid,
        "n_errors": n_err,
        "base_accuracy": round(1.0 - n_err / n_valid, 4),
        "mean_gen_len_correct": round(float(np.mean([r["gen_len"] for r in valid if r["error"] == 0])), 1),
        "mean_gen_len_error": round(float(np.mean([r["gen_len"] for r in valid if r["error"] == 1])), 1),
        "cv5_auroc": {
            "public_6feat": auroc_surf,
            "geom_only": auroc_geom,
            "combined": auroc_comb,
            "incremental_lift_bootstrap": boot_lift,
        },
        "single_feature_aurocs": single_aurocs,
        "self_predictive_grassmannian": {
            "mean_persistence_dist": round(mean_pers, 5),
            "mean_predictor_dist": round(mean_pred, 5),
            "relative_error_reduction_pct": round(rel_red, 2),
            "test_auroc_persistence": auroc_pers_surp,
            "test_auroc_self_model_surprise": auroc_pred_surp,
        },
        "effort_allocation_recheck": {
            "budget_25pct": budget,
            "random_expected_precision": round(n_err / n_valid, 4),
            "public_6feat": eff_surf,
            "geom_only": eff_geom,
            "combined": eff_comb,
            "lesion_remove_geom_precision": eff_surf["precision"],
            "restore_geom_precision": eff_comb["precision"],
        },
        "episodic_self_continuity": {
            "own_history_auroc": auroc_comb,
            "swapped_history_auroc": auroc_swap,
            "self_vs_other_auroc": auroc_self_vs_other,
        },
        "elapsed_sec": elapsed,
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== EXP 86 COMPLETE ({elapsed}s) -> {OUT_PATH} ===")


if __name__ == "__main__":
    main()
