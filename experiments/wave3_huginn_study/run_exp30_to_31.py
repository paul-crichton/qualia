#!/usr/bin/env python3
"""
Wave 3 Suite B — Experiments 30 and 31 on Huginn-3.5B (tomg-group-umd/huginn-0125):

  Exp. 30: Adaptive Compute Early-Stopping via Internal Drift on Huginn-3.5B
           Evaluating whether stopping at step K* in {4, 8, 16, 32} when internal
           relative drift drops below a threshold beats fixed-depth compute budgets.
  Exp. 31: Anti-Contractive Unitary Perturbation Test on Huginn-3.5B
           Injecting a strictly norm-preserving orthogonal rotation R(eps) = exp(eps * A)
           into the recurrent core at each step for eps in {0.0, 0.01, 0.03, 0.08, 0.15},
           measuring orbit_decay, sheaf holonomy lambda_0, NonUnitarity, and few-shot accuracy.
"""

import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "exp3_huginn_holonomy"))
sys.path.insert(0, str(EXP_ROOT / "wave2_huginn_study"))
from run_exp3 import analyze_trajectory_holonomy  # noqa: E402
from run_exp20_to_21 import make_completion_items  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_huginn():
    import transformers.modeling_utils as _mu
    _orig_tied = _mu.PreTrainedModel.get_expanded_tied_weights_keys

    def _patched_tied(self, all_submodels=False):
        if hasattr(self, "_tied_weights_keys") and isinstance(self._tied_weights_keys, list):
            self._tied_weights_keys = {k: k for k in self._tied_weights_keys}
        return _orig_tied(self, all_submodels=all_submodels)

    _mu.PreTrainedModel.get_expanded_tied_weights_keys = _patched_tied

    hf_cache = os.environ.get("HF_HOME", r"E:\Qualia\hf_cache")
    model_id = "tomg-group-umd/huginn-0125"
    print(f"Loading {model_id} (cache={hf_cache}) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, cache_dir=hf_cache)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map="cuda",
        cache_dir=hf_cache,
    )
    model.eval()
    return model, tok


# ============================================================================
# EXP 30: Adaptive Compute Early-Stopping via Internal Drift (K* in {4,8,16,32})
# ============================================================================

@torch.no_grad()
def run_exp30(model, tokenizer) -> Dict[str, Any]:
    print("\n=== EXP 30: Huginn-3.5B Adaptive Compute Early-Stopping via Internal Drift ===")
    items = make_completion_items(n=60, seed=303030)
    digit_tokens = [tokenizer.encode(f" {d}", add_special_tokens=False)[-1] for d in range(10)]
    core_mod = model.transformer.core_block
    target_hook = core_mod[-1] if isinstance(core_mod, torch.nn.ModuleList) else core_mod

    ks = [4, 8, 16, 32]
    # Collect per-item predictions and step-drift at each K
    per_item = [{} for _ in items]

    for K in ks:
        captured: List[torch.Tensor] = []

        def hook_fn(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            captured.append(h[0, -1, :].detach().float())

        handle = target_hook.register_forward_hook(hook_fn)
        try:
            for idx, item in enumerate(items):
                captured.clear()
                inp = tokenizer(item["prompt"], return_tensors="pt").to("cuda")
                out = model(**inp, num_steps=K, use_cache=False)
                logits = out.logits[0, -1, :].float()
                d_logits = logits[digit_tokens]
                d_probs = F.softmax(d_logits, dim=-1)
                pred = int(d_logits.argmax().item())
                ok = (pred == int(item["answer"]))
                conf = float(d_probs[pred].item())

                if len(captured) >= 2:
                    H = torch.stack(captured, dim=0)
                    step_rel = (H[1:] - H[:-1]).norm(dim=-1) / (H[:-1].norm(dim=-1) + 1e-9)
                    last_drift = float(step_rel[-1].item())
                    mean_drift = float(step_rel.mean().item())
                else:
                    last_drift = 1.0
                    mean_drift = 1.0

                per_item[idx][K] = {
                    "correct": ok,
                    "pred": pred,
                    "conf": conf,
                    "last_drift": last_drift,
                    "mean_drift": mean_drift,
                }
        finally:
            handle.remove()

        acc_k = float(np.mean([per_item[i][K]["correct"] for i in range(len(items))]))
        avg_drift = float(np.mean([per_item[i][K]["last_drift"] for i in range(len(items))]))
        print(f"  Fixed K={K:2d}: acc={acc_k:.4f} | mean_last_drift={avg_drift:.4f}", flush=True)

    fixed_summary = {
        str(K): {
            "avg_steps": float(K),
            "accuracy": round(float(np.mean([per_item[i][K]["correct"] for i in range(len(items))])), 4),
            "mean_last_drift": round(float(np.mean([per_item[i][K]["last_drift"] for i in range(len(items))])), 5),
        }
        for K in ks
    }

    # Evaluate adaptive stopping policies: stop at earliest K in {4, 8, 16, 32} where last_drift <= thresh
    drifts_at_4 = [per_item[i][4]["last_drift"] for i in range(len(items))]
    drifts_at_8 = [per_item[i][8]["last_drift"] for i in range(len(items))]
    all_drifts = drifts_at_4 + drifts_at_8
    quantiles = np.quantile(all_drifts, [0.15, 0.30, 0.50, 0.70, 0.85])

    adaptive_drift_policies = []
    for q, th in zip([0.15, 0.30, 0.50, 0.70, 0.85], quantiles):
        chosen_k, chosen_ok = [], []
        for i in range(len(items)):
            k_sel = 32
            for K in ks:
                if per_item[i][K]["last_drift"] <= th:
                    k_sel = K
                    break
            chosen_k.append(k_sel)
            chosen_ok.append(per_item[i][k_sel]["correct"])
        row = {
            "policy": f"drift_q{int(q*100)}",
            "threshold": round(float(th), 5),
            "avg_steps": round(float(np.mean(chosen_k)), 2),
            "accuracy": round(float(np.mean(chosen_ok)), 4),
        }
        adaptive_drift_policies.append(row)
        print(f"  Adaptive {row['policy']:10s} (th={row['threshold']:.4f}): avg_K={row['avg_steps']:5.2f} | acc={row['accuracy']:.4f}", flush=True)

    # Compare against surface-confidence early-stopping baseline (stop when conf >= c_th)
    confs_all = [per_item[i][K]["conf"] for i in range(len(items)) for K in [4, 8]]
    c_quants = np.quantile(confs_all, [0.30, 0.50, 0.70, 0.85])
    adaptive_conf_policies = []
    for q, cth in zip([0.30, 0.50, 0.70, 0.85], c_quants):
        chosen_k, chosen_ok = [], []
        for i in range(len(items)):
            k_sel = 32
            for K in ks:
                if per_item[i][K]["conf"] >= cth:
                    k_sel = K
                    break
            chosen_k.append(k_sel)
            chosen_ok.append(per_item[i][k_sel]["correct"])
        row = {
            "policy": f"conf_q{int(q*100)}",
            "threshold": round(float(cth), 5),
            "avg_steps": round(float(np.mean(chosen_k)), 2),
            "accuracy": round(float(np.mean(chosen_ok)), 4),
        }
        adaptive_conf_policies.append(row)
        print(f"  ConfBase {row['policy']:10s} (th={row['threshold']:.4f}): avg_K={row['avg_steps']:5.2f} | acc={row['accuracy']:.4f}", flush=True)

    # Oracle ceiling (best K per item)
    oracle_acc = float(np.mean([any(per_item[i][K]["correct"] for K in ks) for i in range(len(items))]))
    print(f"  Oracle any-K ceiling: {oracle_acc:.4f}", flush=True)

    return {
        "n_items": len(items),
        "fixed_depths": fixed_summary,
        "adaptive_drift_policies": adaptive_drift_policies,
        "adaptive_conf_policies": adaptive_conf_policies,
        "oracle_any_k_accuracy": round(oracle_acc, 4),
    }


# ============================================================================
# EXP 31: Anti-Contractive Unitary Perturbation Test on Huginn-3.5B
# ============================================================================

@torch.no_grad()
def run_exp31(model, tokenizer) -> Dict[str, Any]:
    print("\n=== EXP 31: Huginn-3.5B Anti-Contractive Unitary Perturbation Test ===")
    items = make_completion_items(n=30, seed=313131)
    digit_tokens = [tokenizer.encode(f" {d}", add_special_tokens=False)[-1] for d in range(10)]
    core_mod = model.transformer.core_block
    target_hook = core_mod[-1] if isinstance(core_mod, torch.nn.ModuleList) else core_mod

    # Probe hidden dimension D once
    inp0 = tokenizer(items[0]["prompt"], return_tensors="pt").to("cuda")
    probe_dim = [0]

    def dim_hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        probe_dim[0] = h.shape[-1]

    hd = target_hook.register_forward_hook(dim_hook)
    _ = model(**inp0, num_steps=2, use_cache=False)
    hd.remove()
    D = probe_dim[0]
    print(f"  Huginn recurrent core hidden dim D={D}", flush=True)

    # Construct a fast, exact, strictly norm-preserving block-2x2 orthogonal rotation R(eps)
    # Rotating pairs (2j, 2j+1) by angle eps * omega_j -> strictly ||R(eps) h|| == ||h||!
    rng = np.random.default_rng(3131)
    omegas = torch.tensor(rng.uniform(-1.0, 1.0, size=(D // 2,)), dtype=torch.float32, device="cuda")

    sweep = []
    for eps in [0.0, 0.01, 0.03, 0.08, 0.15]:
        cos_w = torch.cos(eps * omegas).to(torch.bfloat16)
        sin_w = torch.sin(eps * omegas).to(torch.bfloat16)

        captured: List[torch.Tensor] = []

        def rot_hook(_m, _i, out):
            is_tup = isinstance(out, tuple)
            h = out[0] if is_tup else out
            if eps > 0.0:
                h_even = h[..., 0::2]
                h_odd = h[..., 1::2]
                r_even = cos_w * h_even - sin_w * h_odd
                r_odd = sin_w * h_even + cos_w * h_odd
                h_new = torch.empty_like(h)
                h_new[..., 0::2] = r_even
                h_new[..., 1::2] = r_odd
            else:
                h_new = h
            captured.append(h_new[0, -1, :].detach().float().cpu())
            return (h_new,) + out[1:] if is_tup else h_new

        handle = target_hook.register_forward_hook(rot_hook)
        correct_list = []
        orbit_decays, lam0s, r2s, nus = [], [], [], []
        gate_passes = 0

        try:
            for idx, item in enumerate(items):
                captured.clear()
                inp = tokenizer(item["prompt"], return_tensors="pt").to("cuda")
                out = model(**inp, num_steps=16, use_cache=False)
                logits = out.logits[0, -1, :].float()
                pred = int(logits[digit_tokens].argmax().item())
                correct_list.append(pred == int(item["answer"]))

                # Compute trajectory holonomy & orbit decay on first 12 items for speed
                if idx < 12 and len(captured) >= 12:
                    traj = torch.stack(captured, dim=0).numpy()  # [K, D]
                    diffs = np.linalg.norm(traj[1:] - traj[:-1], axis=1)
                    decay = float(diffs[-1] / (diffs[0] + 1e-9))
                    orbit_decays.append(decay)
                    hol = analyze_trajectory_holonomy(traj)
                    lam0s.append(float(hol["lambda0"]))
                    r2s.append(float(hol["mean_r2"]))
                    nus.append(float(hol["mean_non_unitarity"]))
                    if hol.get("passes_gate1_r2") and hol.get("passes_gate2_nonu") and hol.get("passes_gate3_lam0"):
                        gate_passes += 1
        finally:
            handle.remove()

        row = {
            "eps": eps,
            "accuracy": round(float(np.mean(correct_list)), 4),
            "mean_orbit_decay": round(float(np.mean(orbit_decays)), 5),
            "mean_lambda0": round(float(np.mean(lam0s)), 5),
            "mean_r2": round(float(np.mean(r2s)), 5),
            "mean_non_unitarity": round(float(np.mean(nus)), 5),
            "three_gate_pass_12": gate_passes,
        }
        sweep.append(row)
        print(
            f"  eps={eps:4.2f} | acc={row['accuracy']:.4f} | decay={row['mean_orbit_decay']:.4f} | "
            f"lam0={row['mean_lambda0']:.4f} | R2={row['mean_r2']:.4f} | NonU={row['mean_non_unitarity']:.4f} | 3-Gate={gate_passes}/12",
            flush=True,
        )

    return {"n_items": len(items), "sweep": sweep}


def main() -> None:
    t0 = time.time()
    model, tok = load_huginn()
    summary = {
        "model": "tomg-group-umd/huginn-0125",
        "exp30_adaptive_compute": run_exp30(model, tok),
        "exp31_anti_contractive_unitary": run_exp31(model, tok),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = OUT_DIR / "wave3_suiteB_exp30_to_31.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== WAVE 3 SUITE B COMPLETE ({summary['elapsed_sec']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
