#!/usr/bin/env python3
"""
Experiment 3: Latent Holonomy, Non-Unitarity & Orbit Geometry in Recurrent-Depth Transformers
(tomg-group-umd/huginn-0125, 3.5B) vs. Feed-Forward Control (Qwen/Qwen2.5-7B-Instruct).

Applies the exact 3-gate pipeline validated in Pre-Exp 1 & Pre-Exp 5:
  1. Capture per-iteration hidden states h^(0), ..., h^(K-1) (K=32) from Huginn's shared
     recurrent core block on 24 prompts (12 SheafMind reasoning + 12 simple factual controls).
  2. Unsupervised PCA projection R^D -> C^2 (top-4 PCs paired into 2 complex coordinates).
  3. Construct 4-phase recurrent cycle (P0->P1->P2->P3->P0) with strictly TIME-LAGGED
     closing chord P3[t] -> P0[t+1] (preventing simultaneous-inversion cancellation).
  4. Fit complex linear transport T_{u->v}, perform exact Polar Decomposition T = U P,
     and evaluate:
       - Gate 1: Mean R^2 > 0.50 (rejects uncorrelated random walks)
       - Gate 2: Mean Non-Unitarity < 0.30 (rejects dissipative LayerNorm stretch)
       - Gate 3: Sheaf Laplacian frustration floor lambda_0 > 0.05 (exceeds p95 null)
       - Wilson loop curvature C_gamma = Re Tr(I_2 - H_gamma)
       - Orbit step-decay ||h^(k+1) - h^(k)|| / ||h^(k)||
  5. Compare against a matched 28-layer feed-forward control (Qwen2.5-7B-Instruct) on the
     exact same 24 prompts.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BENCH_PATH = Path(__file__).resolve().parent.parent / "benchmarks" / "sheaf_gauge_calibrated_v1.jsonl"

SIMPLE_CONTROL_PROMPTS = [
    "The capital of France is",
    "Water freezes at zero degrees",
    "The color of a clear daytime sky is",
    "Two plus two equals",
    "The largest planet in the solar system is",
    "Monday, Tuesday, Wednesday, Thursday,",
    "The sun rises in the east and sets in the",
    "A triangle has three sides and a square has",
    "January, February, March, April,",
    "The chemical symbol for gold is",
    "One, two, three, four, five,",
    "The Earth orbits around the",
]


# ============================================================================
# Exact Python Port of SheafMind's Verified Polar / Holonomy / Laplacian Engine
# ============================================================================

def polar_decompose_u2(T: np.ndarray) -> Dict[str, Any]:
    """Exact Polar Decomposition T = U P for 2x2 complex matrix T."""
    frob = float(np.linalg.norm(T, "fro"))
    rms_scale = frob / math.sqrt(2.0)
    if frob < 1e-12:
        return {
            "U": np.eye(2, dtype=np.complex128),
            "singular_values": [0.0, 0.0],
            "non_unitarity": 1.0,
            "cond": float("inf"),
        }
    U_svd, s, Vh = np.linalg.svd(T)
    U = U_svd @ Vh
    T_norm = T / rms_scale
    non_u = min(1.0, float(np.linalg.norm(T_norm - U, "fro")) / math.sqrt(2.0))
    cond = float(s[0] / s[1]) if s[1] > 1e-12 else float("inf")
    return {
        "U": U,
        "singular_values": [float(s[0]), float(s[1])],
        "non_unitarity": 0.0 if non_u < 1e-13 else non_u,
        "cond": cond,
    }


def fit_complex_transport(xu: np.ndarray, xv: np.ndarray, ridge: float = 1e-5) -> Tuple[np.ndarray, float]:
    """
    Fit 2x2 complex linear transport T such that T @ x_u[t] ~ x_v[t].
    xu, xv: [N, 2] complex128 arrays. Returns (T, R^2).
    """
    # Rows are samples, so solve xv ≈ xu @ T.T by least squares:
    #   T.T = (xu^H xu)^-1 xu^H xv   =>   T = (xv^T conj(xu)) (xu^T conj(xu))^-1
    # Fixed 2026-12-20: the previous version computed (xv^H xu)(xu^H xu)^-1, which
    # is conj(T). Exact complex transports then scored R^2 = 0, and the R^2-weighted
    # sheaf Laplacian dropped every edge (lambda0 = 0). This affected Exp 3 and Exp 18.
    # Regression test: research/tests/test_fit_complex_transport.py
    G = xu.T @ xu.conj() + ridge * np.eye(2, dtype=np.complex128)
    C = xv.T @ xu.conj()
    T = C @ np.linalg.inv(G)
    pred = (T @ xu.T).T
    ss_res = float(np.sum(np.abs(xv - pred) ** 2))
    ss_tot = float(np.sum(np.abs(xv) ** 2))
    r2 = max(0.0, min(1.0, 1.0 - ss_res / ss_tot)) if ss_tot > 1e-12 else 0.0
    return T, r2


def sheaf_cycle_invariants(Us: List[np.ndarray], weights: List[float]) -> Dict[str, float]:
    """
    Compute exact Sheaf Laplacian frustration floor lambda_0 and Wilson loop curvature
    C_gamma = Re Tr(I_2 - H_gamma) for a 4-node U(2) cycle with edge transports Us[0..3].
    """
    n = 4
    d = 2
    N = n * d
    L = np.zeros((N, N), dtype=np.complex128)
    for idx in range(n):
        u = idx
        v = (idx + 1) % n
        w = weights[idx]
        U = Us[idx]
        if w <= 0:
            continue
        L[u * d : (u + 1) * d, u * d : (u + 1) * d] += w * np.eye(d)
        L[v * d : (v + 1) * d, v * d : (v + 1) * d] += w * np.eye(d)
        L[v * d : (v + 1) * d, u * d : (u + 1) * d] -= w * U
        L[u * d : (u + 1) * d, v * d : (v + 1) * d] -= w * U.conj().T

    eigs = np.linalg.eigvalsh(L)
    lambda0 = max(0.0, float(eigs[0]))
    gap = max(0.0, float(eigs[2] - eigs[0])) if len(eigs) > 2 else 0.0

    # Wilson loop holonomy H = U_3 @ U_2 @ U_1 @ U_0
    H = Us[3] @ Us[2] @ Us[1] @ Us[0]
    tr_H = np.trace(H)
    curvature = max(0.0, float(2.0 - np.real(tr_H)))

    return {
        "lambda0": lambda0,
        "spectral_gap": gap,
        "curvature": curvature,
        "trace_re": float(np.real(tr_H)),
        "trace_im": float(np.imag(tr_H)),
    }


def analyze_trajectory_holonomy(traj: np.ndarray) -> Dict[str, Any]:
    """
    Given a sequence of hidden states traj: [K, D] (float64) from K recurrent steps (or layers):
      1. Compute orbit step-decay norms ||h^(k+1) - h^(k)|| / ||h^(k)||.
      2. Unsupervised PCA R^D -> C^2 (top-4 PCs paired into 2 complex dims).
      3. Partition into 4 cyclic phases P0..P3 and fit:
           - Forward edges P0[t]->P1[t], P1[t]->P2[t], P2[t]->P3[t]
           - Strictly TIME-LAGGED closing chord P3[t]->P0[t+1]
      4. Compute 3-gate holonomy diagnostics.
    """
    K, D = traj.shape
    # Step-decay metrics (early vs late orbit settling)
    norms = np.linalg.norm(traj, axis=1) + 1e-12
    step_rel = np.linalg.norm(traj[1:] - traj[:-1], axis=1) / norms[:-1]
    early_step = float(np.mean(step_rel[: max(1, len(step_rel) // 4)]))
    late_step = float(np.mean(step_rel[-max(1, len(step_rel) // 4) :]))
    decay_ratio = late_step / (early_step + 1e-12)

    # Center and PCA via SVD on [K, D] (fast since K <= 64)
    centered = traj - traj.mean(axis=0, keepdims=True)
    _, s, Vt = np.linalg.svd(centered, full_matrices=False)
    var = s ** 2
    tot_var = float(np.sum(var)) + 1e-12
    top4_var_ratio = float(np.sum(var[:4]) / tot_var)

    # Project to top-4 real PCs -> C^2
    proj4 = centered @ Vt[:4].T  # [K, 4]
    z = np.stack([proj4[:, 0] + 1j * proj4[:, 1], proj4[:, 2] + 1j * proj4[:, 3]], axis=-1)  # [K, 2]

    # Build 4-phase cycle with M complete turns (M = K // 4)
    M = K // 4
    if M < 3:
        return {"error": f"Need K >= 12 steps, got {K}"}

    P = [z[m : M * 4 : 4] for m in range(4)]  # each [M, 2]
    # Forward edges on [0..M-2] and time-lagged closing chord P3[0..M-2] -> P0[1..M-1]
    pairs = [
        (P[0][:-1], P[1][:-1]),
        (P[1][:-1], P[2][:-1]),
        (P[2][:-1], P[3][:-1]),
        (P[3][:-1], P[0][1:]),  # TIME-LAGGED CAUSAL CHORD!
    ]

    Us, r2s, non_us, conds = [], [], [], []
    for xu, xv in pairs:
        Tmat, r2 = fit_complex_transport(xu, xv)
        pol = polar_decompose_u2(Tmat)
        Us.append(pol["U"])
        r2s.append(r2)
        non_us.append(pol["non_unitarity"])
        conds.append(pol["cond"])

    inv = sheaf_cycle_invariants(Us, r2s)
    mean_r2 = float(np.mean(r2s))
    mean_non_u = float(np.mean(non_us))

    passes_gate1 = mean_r2 > 0.50
    passes_gate2 = mean_non_u < 0.30
    passes_gate3 = inv["lambda0"] > 0.05
    passes_all_gates = passes_gate1 and passes_gate2 and passes_gate3

    return {
        "K": K,
        "top4_var_ratio": round(top4_var_ratio, 4),
        "early_step_rel": round(early_step, 4),
        "late_step_rel": round(late_step, 4),
        "orbit_decay_ratio": round(decay_ratio, 4),
        "mean_r2": round(mean_r2, 4),
        "mean_non_unitarity": round(mean_non_u, 4),
        "lambda0": round(inv["lambda0"], 5),
        "curvature": round(inv["curvature"], 5),
        "trace_re": round(inv["trace_re"], 4),
        "trace_im": round(inv["trace_im"], 4),
        "passes_gate1_r2": passes_gate1,
        "passes_gate2_nonu": passes_gate2,
        "passes_gate3_lam0": passes_gate3,
        "passes_all_3_gates": passes_all_gates,
    }


def load_prompts(n_reason: int = 12) -> List[Dict[str, str]]:
    prompts: List[Dict[str, str]] = []
    if BENCH_PATH.exists():
        rows = [json.loads(l) for l in BENCH_PATH.open("r", encoding="utf-8") if l.strip()]
        # 3 from each of the 4 categories = 12 reasoning prompts
        by_cat: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            by_cat.setdefault(r["category"], []).append(r)
        per_cat = max(1, n_reason // max(1, len(by_cat)))
        for cat in sorted(by_cat.keys()):
            for r in by_cat[cat][:per_cat]:
                prompts.append({"id": r["id"], "group": "reasoning", "text": r["prompt"]})

    for i, txt in enumerate(SIMPLE_CONTROL_PROMPTS[: len(prompts)]):
        prompts.append({"id": f"ctrl_{i:02d}", "group": "control", "text": txt})
    return prompts


def run_huginn(prompts: List[Dict[str, str]], num_steps: int, hf_home: str) -> List[Dict[str, Any]]:
    os.environ["HF_HOME"] = hf_home
    # Compatibility shim for transformers 5.x loading 4.x custom models whose _tied_weights_keys is a list
    from transformers.modeling_utils import PreTrainedModel

    if not getattr(PreTrainedModel, "_sheafmind_tied_patched", False):
        _orig_tied = PreTrainedModel.get_expanded_tied_weights_keys

        def _compat_tied(self, all_submodels=False):
            tk = getattr(self, "_tied_weights_keys", None)
            if isinstance(tk, list):
                self._tied_weights_keys = {k: "transformer.wte.weight" for k in tk}
            return _orig_tied(self, all_submodels=all_submodels)

        PreTrainedModel.get_expanded_tied_weights_keys = _compat_tied
        PreTrainedModel._sheafmind_tied_patched = True

    model_id = "tomg-group-umd/huginn-0125"
    print(f"\n[Exp 3] Loading {model_id} (bfloat16, K={num_steps}) with HF_HOME={hf_home}...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()
    print(f"[Exp 3] Loaded Huginn in {time.time() - t0:.1f}s")

    # Locate the shared recurrent core block (typically model.transformer.core_block)
    core_module = None
    if hasattr(model, "transformer") and hasattr(model.transformer, "core_block"):
        core_module = model.transformer.core_block
        print("[Exp 3] Hooked model.transformer.core_block")
    else:
        # Fallback search by name
        for name, mod in model.named_modules():
            if "core_block" in name and name.count(".") <= 2:
                core_module = mod
                print(f"[Exp 3] Hooked {name}")
                break
    if core_module is None:
        raise RuntimeError("Could not locate Huginn core_block module to hook!")

    # Determine if core_block is a ModuleList (iterate over sub-layers) or single module
    captured: List[np.ndarray] = []

    def hook_fn(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        # h: [1, seq_len, d_model] -> grab last token vector
        captured.append(h[0, -1, :].detach().float().cpu().numpy().astype(np.float64))

    target_hook_mod = core_module[-1] if isinstance(core_module, torch.nn.ModuleList) else core_module
    handle = target_hook_mod.register_forward_hook(hook_fn)

    results = []
    try:
        for idx, item in enumerate(prompts):
            captured.clear()
            inputs = tokenizer(item["text"], return_tensors="pt").to("cuda")
            with torch.no_grad():
                try:
                    model(**inputs, num_steps=num_steps, use_cache=False)
                except TypeError:
                    model(input_ids=inputs["input_ids"], num_steps=num_steps)

            traj = np.stack(captured, axis=0)  # [K, D]
            metrics = analyze_trajectory_holonomy(traj)
            rec = {
                "model": "huginn-0125",
                "id": item["id"],
                "group": item["group"],
                "seq_len": int(inputs["input_ids"].shape[1]),
                **metrics,
            }
            results.append(rec)
            print(
                f"  [Huginn {idx+1:>2}/{len(prompts)}] {item['id']:<14} ({item['group']:<9}) | "
                f"K={metrics.get('K')} | R2={metrics.get('mean_r2',0):.3f} | "
                f"NonU={metrics.get('mean_non_unitarity',0):.3f} | lam0={metrics.get('lambda0',0):.4f} | "
                f"C={metrics.get('curvature',0):.3f} | decay={metrics.get('orbit_decay_ratio',0):.3f} | "
                f"3-gate={'PASS' if metrics.get('passes_all_3_gates') else 'FAIL'}"
            )
    finally:
        handle.remove()
        del model
        torch.cuda.empty_cache()

    return results


def run_qwen_ff_control(prompts: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    # Reset HF_HOME to default so already-cached Qwen2.5-7B-Instruct loads in ~11s
    os.environ.pop("HF_HOME", None)
    model_id = "Qwen/Qwen2.5-7B-Instruct"
    print(f"\n[Exp 3] Loading Feed-Forward Control {model_id} (bfloat16, 28 layers)...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    print(f"[Exp 3] Loaded Qwen2.5-7B in {time.time() - t0:.1f}s")

    results = []
    for idx, item in enumerate(prompts):
        inputs = tokenizer(item["text"], return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True, use_cache=False)
        # Stack layer outputs 1..28 at last token -> [28, D]
        traj = np.stack(
            [h[0, -1, :].detach().float().cpu().numpy().astype(np.float64) for h in out.hidden_states[1:]],
            axis=0,
        )
        metrics = analyze_trajectory_holonomy(traj)
        rec = {
            "model": "qwen2.5-7b-ff",
            "id": item["id"],
            "group": item["group"],
            "seq_len": int(inputs["input_ids"].shape[1]),
            **metrics,
        }
        results.append(rec)
        print(
            f"  [QwenFF {idx+1:>2}/{len(prompts)}] {item['id']:<14} ({item['group']:<9}) | "
            f"L={metrics.get('K')} | R2={metrics.get('mean_r2',0):.3f} | "
            f"NonU={metrics.get('mean_non_unitarity',0):.3f} | lam0={metrics.get('lambda0',0):.4f} | "
            f"C={metrics.get('curvature',0):.3f} | decay={metrics.get('orbit_decay_ratio',0):.3f} | "
            f"3-gate={'PASS' if metrics.get('passes_all_3_gates') else 'FAIL'}"
        )

    del model
    torch.cuda.empty_cache()
    return results


def summarize_group(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid = [r for r in rows if "lambda0" in r]
    if not valid:
        return {}
    return {
        "n": len(valid),
        "mean_top4_var": round(float(np.mean([r["top4_var_ratio"] for r in valid])), 4),
        "mean_r2": round(float(np.mean([r["mean_r2"] for r in valid])), 4),
        "mean_non_unitarity": round(float(np.mean([r["mean_non_unitarity"] for r in valid])), 4),
        "mean_lambda0": round(float(np.mean([r["lambda0"] for r in valid])), 5),
        "mean_curvature": round(float(np.mean([r["curvature"] for r in valid])), 5),
        "mean_orbit_decay": round(float(np.mean([r["orbit_decay_ratio"] for r in valid])), 4),
        "pass_3_gates_count": sum(1 for r in valid if r["passes_all_3_gates"]),
        "pass_3_gates_rate": round(sum(1 for r in valid if r["passes_all_3_gates"]) / len(valid), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 3: Huginn-3.5B Latent Holonomy")
    parser.add_argument("--num-steps", type=int, default=32)
    parser.add_argument("--hf-home", type=str, default=r"E:\Qualia\hf_cache")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(n_reason=12)

    huginn_rows = run_huginn(prompts, num_steps=args.num_steps, hf_home=args.hf_home)
    qwen_rows = run_qwen_ff_control(prompts)

    all_rows = huginn_rows + qwen_rows
    items_path = args.out_dir / "exp3_holonomy_items.jsonl"
    with items_path.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")

    summary = {
        "huginn_all": summarize_group(huginn_rows),
        "huginn_reasoning": summarize_group([r for r in huginn_rows if r["group"] == "reasoning"]),
        "huginn_control": summarize_group([r for r in huginn_rows if r["group"] == "control"]),
        "qwen_ff_all": summarize_group(qwen_rows),
        "qwen_ff_reasoning": summarize_group([r for r in qwen_rows if r["group"] == "reasoning"]),
        "qwen_ff_control": summarize_group([r for r in qwen_rows if r["group"] == "control"]),
    }

    summary_path = args.out_dir / "exp3_holonomy_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== EXPERIMENT 3 SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k:<20} {json.dumps(v)}")
    print(f"\nSaved to {summary_path}")


if __name__ == "__main__":
    main()
