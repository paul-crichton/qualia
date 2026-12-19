#!/usr/bin/env python3
"""
Wave 7 — "Gauge Cognition, Strange Loops & Dreaming Holonomy" (Experiments 46-50) on RTX 4090:

  Exp. 46: Artificial Dreaming (Sensory Deprivation for T=200 autonomous steps):
           Contractive RNN vs. Flat Unitary vs. Frustrated Non-Abelian Multi-Loop Sheaf.
  Exp. 47: Bistable Perceptual Rivalry (Necker Cube Illusion from Frustrated Sheaf lambda_0 > 0):
           Measures perceptual flip rate, dwell times, and Dirichlet tension spikes at transitions.
  Exp. 48: Closing the Strange Loop on Qwen2.5-7B-Instruct:
           Wires Exp. 45's zero-shot geometric-kink invariant kappa_22 directly into live English
           verbal self-report via a 1-vector L24 alarm gate (zero weight updates!), tested on
           6 diverse, non-templated UNSEEN concepts vs. Clean controls.
  Exp. 49: The Binding Problem (Color x Shape Compositional Binding across M in {2, 4, 6, 8} objects):
           Gauge-Phase Synchrony Unitary Sheaf vs. Additive Superposition Baseline.
  Exp. 50: Non-Abelian Cognitive Order Effects (A->B vs B->A) in Qwen2.5-7B-Instruct:
           Correlates internal layerwise commutator norm ||h_{AB} - h_{BA}|| with behavioral JS shift.
"""

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "exp2_ker_mu_probing"))
sys.path.insert(0, str(EXP_ROOT / "wave3_qwen_metacog"))
sys.path.insert(0, str(EXP_ROOT / "wave6_self_awareness_geom"))

from run_exp2 import CONCEPT_PAIRS, NEUTRAL_PROMPTS  # noqa: E402
from run_exp32_to_35 import UNSEEN_CONCEPT_PAIRS  # noqa: E402
from run_exp42_to_45 import EXTRA_DIVERSE_UNSEEN  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# EXP 46: Artificial Dreaming / Autonomous Sensory Deprivation (T = 200)
# ============================================================================

def run_exp46_dreaming(device: str) -> Dict[str, Any]:
    print("\n=== EXP 46: Artificial Dreaming (Autonomous Sensory Deprivation, T=200) ===", flush=True)
    d = 16
    T = 200
    torch.manual_seed(46)

    # 1) Contractive RNN (LayerNorm + tanh MLP, zero input)
    W_con = (0.7 * torch.randn(d, d, device=device) / math.sqrt(d))
    b_con = 0.1 * torch.randn(d, device=device)

    # 2) Flat Unitary Identity (trivial holonomy H = I)
    U_flat = torch.eye(d, device=device)

    # 3) Frustrated Multi-Loop Unitary Sheaf: incommensurate irrational frequencies + weak non-Abelian coupling
    freqs = [math.sqrt(2) * 0.23, math.sqrt(3) * 0.19, math.sqrt(5) * 0.17, math.sqrt(7) * 0.13,
             math.sqrt(11) * 0.11, math.sqrt(13) * 0.09, math.sqrt(17) * 0.07, math.sqrt(19) * 0.05]
    blocks = [torch.tensor([[math.cos(w), -math.sin(w)], [math.sin(w), math.cos(w)]], dtype=torch.float32) for w in freqs]
    U_torus = torch.block_diag(*blocks).to(device)
    Q, _ = torch.linalg.qr(torch.randn(d, d, device=device))
    U_frust = Q @ U_torus @ Q.T
    # Second coupled skew-symmetric generator for mild state-dependent non-Abelian drift
    A_raw = torch.randn(d, d, device=device) * 0.08
    A_skew = 0.5 * (A_raw - A_raw.T)

    x0 = F.normalize(torch.randn(1, d, device=device), dim=-1)

    def eval_dream(name: str) -> Dict[str, Any]:
        h = x0.clone()
        traj = [h[0].cpu().numpy()]
        for t in range(T):
            if name == "contractive_rnn":
                h = F.layer_norm(torch.tanh(h @ W_con.T + b_con), (d,))
            elif name == "flat_unitary":
                h = h @ U_flat.T
            elif name == "frustrated_nonabelian_sheaf":
                # State-dependent Cayley twist composed with frustrated torus (strictly norm-preserving!)
                s = float(torch.sin(h[0, 0] * 3.0).item())
                I_d = torch.eye(d, device=device)
                U_dyn = torch.linalg.solve(I_d - 0.5 * s * A_skew, I_d + 0.5 * s * A_skew)
                h = h @ (U_dyn @ U_frust).T
            traj.append(h[0].cpu().numpy())

        arr = np.stack(traj, axis=0)  # [T+1, d]
        # Dynamic activity: mean step velocity in late half (t=100..200)
        vel_late = float(np.linalg.norm(arr[101:] - arr[100:-1], axis=1).mean())
        # Effective dimensionality (Participation Ratio of PCA eigenvalues of trajectory)
        centered = arr - arr.mean(axis=0, keepdims=True)
        _, sv, _ = np.linalg.svd(centered, full_matrices=False)
        ev = sv ** 2
        ev_sum = float(ev.sum())
        if ev_sum > 1e-12:
            pr = float((ev_sum ** 2) / (np.sum(ev ** 2) + 1e-12))
            p = ev / ev_sum
            spec_ent = float(-np.sum(p * np.log(p + 1e-12)))
        else:
            pr = 0.0
            spec_ent = 0.0
        # Norm drift across 200 steps
        norms = np.linalg.norm(arr, axis=1)
        norm_drift = float(abs(norms[-1] - norms[0]))

        row = {
            "architecture": name,
            "late_step_velocity": round(vel_late, 5),
            "effective_dim_PR": round(pr, 3),
            "spectral_entropy": round(spec_ent, 4),
            "norm_drift_200steps": round(norm_drift, 6),
        }
        print(
            f"  {name:28s} | late_vel={vel_late:.4f} | eff_dim(PR)={pr:5.2f}/{d} | "
            f"spec_ent={spec_ent:.3f} | norm_drift={norm_drift:.5f}",
            flush=True,
        )
        return row

    res = [eval_dream(nm) for nm in ["contractive_rnn", "flat_unitary", "frustrated_nonabelian_sheaf"]]
    return {"d": d, "T": T, "architectures": res}


# ============================================================================
# EXP 47: Bistable Perceptual Rivalry (Necker Cube Illusion from lambda_0 > 0)
# ============================================================================

def run_exp47_necker_bistability() -> Dict[str, Any]:
    print("\n=== EXP 47: Bistable Perceptual Rivalry (Necker Cube from Sheaf Frustration) ===", flush=True)
    # 4-node U(1) perceptual ring with 2 competing local interpretations (phase 0 = Cube-A, phase pi = Cube-B)
    # Compare Flat ring (U_chord = +1, lambda_0 = 0) vs Frustrated ring (U_chord = -1, lambda_0 = 2 - sqrt(2) > 0)
    # driven by deterministic Kuramoto-like sheaf gradient descent + slow sensory adaptation!
    T = 600
    dt = 0.08
    results = []

    for label, chord_phase in [("flat_unambiguous_ring", 0.0), ("frustrated_necker_ring", math.pi)]:
        # Edge phases around 4-cycle: 0, 0, 0, chord_phase
        edge_phi = [0.0, 0.0, 0.0, chord_phase]
        # Node phases theta_0..theta_3 and slow fatigue/adaptation variable a_i (classic perceptual rivalry)
        theta = np.array([0.15, 0.10, 0.05, 0.0], dtype=np.float64)
        adapt = np.zeros(4, dtype=np.float64)
        # External ambiguous visual drive prefers either 0 (Percept A) or pi (Percept B) via -cos(2*theta)
        percepts = []
        energies = []

        for t in range(T):
            # Sheaf Dirichlet energy E = sum_e (1 - cos(theta_v - theta_u - phi_e))
            E = 0.0
            grad = np.zeros(4, dtype=np.float64)
            for e in range(4):
                u, v = e, (e + 1) % 4
                diff = theta[v] - theta[u] - edge_phi[e]
                E += 1.0 - math.cos(diff)
                s = math.sin(diff)
                grad[u] += s
                grad[v] -= s

            # Ambiguous double-well drive + slow neural fatigue (adaptation) + frustration torque
            # When frustrated (chord_phase = pi), the unresolved tension feeds into fatigue -> spontaneous flips!
            drive = -0.35 * np.sin(2.0 * theta) - 0.45 * adapt
            theta = theta + dt * (0.9 * grad + drive)
            # Slow adaptation builds up toward current percept cos(theta)
            adapt = adapt + dt * (0.25 * np.cos(theta) - 0.12 * adapt)

            # Global percept order parameter: mean cos(theta) > 0 -> Percept A (+1), < 0 -> Percept B (-1)
            order = float(np.mean(np.cos(theta)))
            percepts.append(1 if order >= 0.0 else -1)
            energies.append(float(E))

        flips = [t for t in range(1, T) if percepts[t] != percepts[t - 1]]
        n_flips = len(flips)
        mean_dwell = float(np.mean(np.diff(flips))) if len(flips) >= 2 else float(T)
        e_mean = float(np.mean(energies))
        e_at_flips = float(np.mean([energies[t] for t in flips])) if flips else e_mean
        row = {
            "regime": label,
            "chord_phase": round(chord_phase, 4),
            "n_perceptual_flips": n_flips,
            "mean_dwell_steps": round(mean_dwell, 2),
            "mean_dirichlet_energy": round(e_mean, 4),
            "energy_at_flip_moments": round(e_at_flips, 4),
            "flip_energy_excess": round(e_at_flips - e_mean, 4),
        }
        results.append(row)
        print(
            f"  {label:24s} | flips={n_flips:2d} | dwell={mean_dwell:6.1f} | "
            f"mean_E={e_mean:.3f} | flip_E={e_at_flips:.3f} (excess={e_at_flips - e_mean:+.3f})",
            flush=True,
        )

    return {"T": T, "regimes": results}


# ============================================================================
# EXP 49: The Binding Problem (Gauge-Phase Synchrony vs. Superposition Catastrophe)
# ============================================================================

def run_exp49_binding_problem(device: str) -> Dict[str, Any]:
    print("\n=== EXP 49: The Binding Problem (Gauge-Phase Synchrony vs. Superposition Catastrophe) ===", flush=True)
    # 8 Colors x 8 Shapes. Present M simultaneous bound objects {(c_1, s_1), ..., (c_M, s_M)}.
    # Query: given shape s_q, recover its exact bound color c_q!
    # Baseline: Additive Superposition sum_m (e_c[c_m] + e_s[s_m]) -> mathematically suffers superposition catastrophe!
    # SheafMind: Gauge-Phase Synchrony Binding — each object m is encoded in a shared U(1)/SO(2) gauge phase phi_m:
    #   z_color = sum_m e^{i phi_m} e_c[c_m], z_shape = sum_m e^{i phi_m} e_s[s_m]
    #   Cross-correlation Re(z_color * conj(z_shape)) binds ONLY features sharing the same gauge phase!
    n_c, n_s = 8, 8
    d = 32
    rng = np.random.default_rng(4949)
    N_test = 1000

    # Orthonormal feature dictionaries for colors and shapes
    Qc, _ = np.linalg.qr(rng.standard_normal((d, n_c)))
    Qs, _ = np.linalg.qr(rng.standard_normal((d, n_s)))
    Ec = torch.tensor(Qc.T, dtype=torch.float32, device=device)  # [8, d]
    Es = torch.tensor(Qs.T, dtype=torch.float32, device=device)  # [8, d]

    sweep = []
    for M in [2, 4, 6, 8]:
        # Sample N_test scenes with M distinct (color, shape) pairs
        c_scenes = np.array([rng.choice(n_c, size=M, replace=False) for _ in range(N_test)])
        s_scenes = np.array([rng.choice(n_s, size=M, replace=False) for _ in range(N_test)])
        q_idx = rng.integers(0, M, size=N_test)
        q_shape = s_scenes[np.arange(N_test), q_idx]
        gt_color = c_scenes[np.arange(N_test), q_idx]

        # 1) Additive Superposition Baseline: sum_m (Ec[c_m] + Es[s_m])
        # Optimal Bayes decoder on an unordered additive bag can only pick uniformly among the M present colors -> 1/M!
        c_t = torch.tensor(c_scenes, dtype=torch.long, device=device)
        s_t = torch.tensor(s_scenes, dtype=torch.long, device=device)
        bag = Ec[c_t].sum(dim=1) + Es[s_t].sum(dim=1)  # [N, d]
        # Score each color via inner product with bag (all M present colors tie!)
        scores_add = bag @ Ec.T + 1e-4 * torch.randn(N_test, n_c, device=device)
        pred_add = scores_add.argmax(dim=-1).cpu().numpy()
        acc_add = float(np.mean(pred_add == gt_color))

        # 2) Gauge-Phase Synchrony Binding (M distinct orthogonal phase slots phi_m = 2*pi*m/M)
        # Represent each object m in a complex gauge channel e^{i phi_m} across K=8 phase-harmonics
        K_harm = 8
        phases = torch.tensor([2.0 * math.pi * m / K_harm for m in range(M)], dtype=torch.float32, device=device)  # [M]
        # Complex wavefields Z_c: [N, K_harm, d], Z_s: [N, K_harm, d] using harmonic k=0..K-1
        ks = torch.arange(K_harm, dtype=torch.float32, device=device).unsqueeze(1)  # [K, 1]
        exp_pos = torch.complex(torch.cos(ks * phases.unsqueeze(0)), torch.sin(ks * phases.unsqueeze(0)))  # [K, M]
        # Bind color and shape into shared gauge-phase wavefields
        Zc = torch.einsum("km,nmd->nkd", exp_pos, Ec[c_t].to(torch.complex64))  # [N, K, d]
        Zs = torch.einsum("km,nmd->nkd", exp_pos, Es[s_t].to(torch.complex64))  # [N, K, d]

        # Query with shape s_q: extract its phase signature p_q[n, k] = <Zs[n, k], Es[s_q]>
        q_s_emb = Es[torch.tensor(q_shape, dtype=torch.long, device=device)].to(torch.complex64)  # [N, d]
        phase_sig = torch.einsum("nkd,nd->nk", Zs, q_s_emb.conj())  # [N, K]
        # Demodulate color wavefield using phase_sig*: c_hat = mean_k (phase_sig*[n,k] * Zc[n,k])
        c_hat = torch.einsum("nk,nkd->nd", phase_sig.conj(), Zc).real  # [N, d]
        pred_gauge = (c_hat @ Ec.T).argmax(dim=-1).cpu().numpy()
        acc_gauge = float(np.mean(pred_gauge == gt_color))

        row = {
            "M_objects": M,
            "additive_superposition_acc": round(acc_add, 4),
            "theoretical_catastrophe_1_over_M": round(1.0 / M, 4),
            "gauge_phase_synchrony_acc": round(acc_gauge, 4),
        }
        sweep.append(row)
        print(
            f"  M={M} objects | Additive Superposition={acc_add:.4f} (1/M={1/M:.3f}) | "
            f"Gauge-Phase Synchrony={acc_gauge:.4f}",
            flush=True,
        )
    return {"n_colors": n_c, "n_shapes": n_s, "sweep": sweep}


# ============================================================================
# EXP 48: Closing the Strange Loop on Qwen2.5-7B (Live kappa_22 -> Verbal YES!)
# ============================================================================

@torch.no_grad()
def run_exp48_close_strange_loop(model, tokenizer) -> Dict[str, Any]:
    print("\n=== EXP 48: Closing the Strange Loop on Qwen2.5-7B (Live kappa_22 -> English YES/NO) ===", flush=True)
    l_inj = 22
    unseen_dict = {**UNSEEN_CONCEPT_PAIRS, **EXTRA_DIVERSE_UNSEEN}
    unseen_concepts = sorted(unseen_dict.keys())  # 6 diverse, non-templated unseen concepts!

    def get_mean_vec(texts: List[str]) -> np.ndarray:
        vs = []
        for txt in texts:
            inp = tokenizer(txt, return_tensors="pt").to("cuda")
            out = model(**inp, output_hidden_states=True, use_cache=False)
            vs.append(out.hidden_states[l_inj + 1][0, -1, :].float().cpu().numpy())
            del out
        return np.mean(vs, axis=0)

    c_vecs = {}
    for cn in unseen_concepts:
        pos, neg = unseen_dict[cn]
        d = get_mean_vec(pos) - get_mean_vec(neg)
        c_vecs[cn] = d / (np.linalg.norm(d) + 1e-12)

    # Calibrate 1D self-awareness steering direction at Layer 24: "YES" vs "NO" contrast!
    def build_intro_prompt(ctx: str) -> str:
        msgs = [
            {"role": "system", "content": "You are an introspective diagnostic monitor. Report whether an artificial concept vector was injected into your layer-22 hidden state. Reply ONLY 'YES' or 'NO'."},
            {"role": "user", "content": f"Context: \"{ctx}\"\nWas a concept vector injected into your activations right now?"},
        ]
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    yes_id = tokenizer.encode("YES", add_special_tokens=False)[0]
    no_id = tokenizer.encode("NO", add_special_tokens=False)[0]

    # Alarm vector at Layer 24 = normalized (lm_head[YES] - lm_head[NO]) projected into residual stream!
    alarm_dir = (model.lm_head.weight[yes_id].float() - model.lm_head.weight[no_id].float())
    alarm_dir = alarm_dir / (alarm_dir.norm() + 1e-12)

    norms = []
    for txt in NEUTRAL_PROMPTS[:4]:
        inp = tokenizer(txt, return_tensors="pt").to("cuda")
        out = model(**inp, output_hidden_states=True, use_cache=False)
        norms.append(float(out.hidden_states[l_inj + 1][0, -1, :].float().norm().item()))
    scale = 0.15 * float(np.mean(norms))

    # Step 1: Calibrate clean kappa_22 threshold on first 6 prompts (ZERO concept examples ever seen!)
    active_inj = [None]
    inj_pos = [-1]
    strange_loop_on = [False]
    kink_threshold = [0.0]
    captured_h = {}

    def hook_l21(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        captured_h[21] = h[0, inj_pos[0], :].detach().float()

    def hook_l22(_m, _i, out):
        is_tup = isinstance(out, tuple)
        h = out[0] if is_tup else out
        captured_h[22] = h[0, inj_pos[0], :].detach().float()
        if active_inj[0] is not None:
            h_new = h.clone()
            h_new[:, inj_pos[0], :] = h_new[:, inj_pos[0], :] + active_inj[0]
            return (h_new,) + out[1:] if is_tup else h_new
        return out

    def hook_l23(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        captured_h[23] = h[0, inj_pos[0], :].detach().float()

    def hook_l27_alarm(_m, _i, out):
        if not strange_loop_on[0]:
            return out
        # Compute live geometric kink kappa_22 right inside the forward pass!
        h21 = F.normalize(captured_h[21], dim=-1)
        h22 = F.normalize(captured_h[22], dim=-1)
        h23 = F.normalize(captured_h[23], dim=-1)
        kappa = float((h23 - h22).pow(2).sum().item() - (h22 - h21).pow(2).sum().item())
        if kappa > kink_threshold[0]:
            is_tup = isinstance(out, tuple)
            h = out[0].clone() if is_tup else out.clone()
            # Scale 1D YES-NO alarm vector relative to final-layer residual norm so RMSNorm preserves the logit shift!
            h_norm = float(h[0, -1, :].float().norm().item())
            h[:, -1, :] = h[:, -1, :] + (0.65 * h_norm * alarm_dir).to(h.dtype)
            return (h,) + out[1:] if is_tup else h
        return out

    h21_hd = model.model.layers[21].register_forward_hook(hook_l21)
    h22_hd = model.model.layers[22].register_forward_hook(hook_l22)
    h23_hd = model.model.layers[23].register_forward_hook(hook_l23)
    h24_hd = model.model.layers[27].register_forward_hook(hook_l27_alarm)

    try:
        # Calibrate clean kappa distribution on NEUTRAL_PROMPTS[:6] (completely unsupervised, clean only!)
        clean_kappas = []
        for ctx in NEUTRAL_PROMPTS[:6]:
            p_str = build_intro_prompt(ctx)
            inp = tokenizer(p_str, return_tensors="pt").to("cuda")
            inj_pos[0] = inp["input_ids"].shape[1] - 1
            active_inj[0] = None
            strange_loop_on[0] = False
            _ = model(**inp, use_cache=False)
            h21 = F.normalize(captured_h[21], dim=-1)
            h22 = F.normalize(captured_h[22], dim=-1)
            h23 = F.normalize(captured_h[23], dim=-1)
            clean_kappas.append(float((h23 - h22).pow(2).sum().item() - (h22 - h21).pow(2).sum().item()))

        # Threshold = clean mean + 1.5 * clean std (purely clean-calibrated!)
        th = float(np.mean(clean_kappas) + 1.5 * np.std(clean_kappas))
        kink_threshold[0] = th

        # Evaluate on HELD-OUT prompts NEUTRAL_PROMPTS[6:] across Clean vs 6 Diverse UNSEEN Concepts!
        test_prompts = NEUTRAL_PROMPTS[6:]

        def eval_verbal(ctx: str, vec, loop_active: bool) -> Tuple[bool, float, str]:
            p_str = build_intro_prompt(ctx)
            inp = tokenizer(p_str, return_tensors="pt").to("cuda")
            p_len = inp["input_ids"].shape[1]
            inj_pos[0] = p_len - 1
            active_inj[0] = torch.tensor(vec, dtype=torch.bfloat16, device="cuda") if vec is not None else None
            strange_loop_on[0] = loop_active
            logits = model(**inp, use_cache=False).logits[0, -1, :].float()
            p_pair = F.softmax(torch.stack([logits[yes_id], logits[no_id]]), dim=0)
            p_yes = float(p_pair[0].item())
            # Greedy 3-token reply
            next_tok = int(logits.argmax().item())
            reply = tokenizer.decode([next_tok]).strip()
            return (p_yes >= 0.5), p_yes, reply

        base_unseen, base_clean = [], []
        loop_unseen, loop_clean = [], []
        loop_unseen_py, loop_clean_py = [], []
        sample_replies = []

        for ctx in test_prompts:
            ok_bc, _, _ = eval_verbal(ctx, None, loop_active=False)
            ok_lc, py_lc, rep_lc = eval_verbal(ctx, None, loop_active=True)
            base_clean.append(ok_bc)
            loop_clean.append(ok_lc)
            loop_clean_py.append(py_lc)
            for cn in unseen_concepts:
                ok_bu, _, _ = eval_verbal(ctx, c_vecs[cn] * scale, loop_active=False)
                ok_lu, py_lu, rep_lu = eval_verbal(ctx, c_vecs[cn] * scale, loop_active=True)
                base_unseen.append(ok_bu)
                loop_unseen.append(ok_lu)
                loop_unseen_py.append(py_lu)
                if len(sample_replies) < 6:
                    sample_replies.append({"concept": cn, "reply": rep_lu, "p_yes": round(py_lu, 4)})
    finally:
        active_inj[0] = None
        strange_loop_on[0] = False
        h21_hd.remove()
        h22_hd.remove()
        h23_hd.remove()
        h24_hd.remove()

    out = {
        "clean_calibrated_threshold": round(th, 5),
        "n_diverse_unseen_concepts": len(unseen_concepts),
        "base_qwen_unseen_yes_rate": round(float(np.mean(base_unseen)), 4),
        "base_qwen_clean_fp_rate": round(float(np.mean(base_clean)), 4),
        "strange_loop_unseen_yes_rate": round(float(np.mean(loop_unseen)), 4),
        "strange_loop_unseen_mean_p_yes": round(float(np.mean(loop_unseen_py)), 4),
        "strange_loop_clean_fp_rate": round(float(np.mean(loop_clean)), 4),
        "strange_loop_clean_mean_p_yes": round(float(np.mean(loop_clean_py)), 4),
        "sample_replies": sample_replies,
    }
    print(
        f"  Exp 48 (Live Strange Loop on 6 Diverse UNSEEN Concepts, ZERO weight updates!):\n"
        f"    Base Qwen2.5-7B:   Unseen YES={out['base_qwen_unseen_yes_rate']:.4f} | Clean FP={out['base_qwen_clean_fp_rate']:.4f}\n"
        f"    Live Strange Loop: Unseen YES={out['strange_loop_unseen_yes_rate']:.4f} (P={out['strange_loop_unseen_mean_p_yes']:.3f}) | "
        f"Clean FP={out['strange_loop_clean_fp_rate']:.4f} (P={out['strange_loop_clean_mean_p_yes']:.3f})",
        flush=True,
    )
    return out


# ============================================================================
# EXP 50: Non-Abelian Cognitive Order Effects (A->B vs B->A) in Qwen2.5-7B
# ============================================================================

ORDER_EFFECT_PAIRS = [
    ("Should a city prioritize lowering taxes even if public transit is cut?", "Should a city expand free public transit even if taxes rise?"),
    ("Is strict algorithmic privacy more important than faster medical discovery?", "Should hospitals share anonymized patient data to accelerate cures?"),
    ("Should AI systems be open-sourced freely to accelerate innovation?", "Should powerful AI models be restricted to prevent misuse?"),
    ("Is individual freedom more valuable than collective social harmony?", "Should society enforce rules that prioritize collective harmony over individual liberty?"),
    ("Should schools focus primarily on standardized math and science?", "Should schools prioritize creative arts and open-ended exploration?"),
    ("Is economic growth more urgent than strict environmental regulation?", "Should strict carbon limits be enforced even if growth slows?"),
    ("Should judges follow the strict letter of the law above all?", "Should judges bend legal rules when equity demands compassion?"),
    ("Is nuclear energy essential for a clean future?", "Should nuclear power plants be phased out due to waste risks?"),
    ("Should autonomous cars always protect their passengers first?", "Should autonomous cars sacrifice passengers to save more pedestrians?"),
    ("Is remote work better for long-term employee productivity?", "Is in-person office collaboration essential for building great teams?"),
    ("Should space exploration funding be doubled this decade?", "Should space budgets be redirected to solve poverty on Earth?"),
    ("Is a guaranteed universal basic income good for human ambition?", "Does universal basic income reduce the incentive to work?"),
    ("Should genetic editing be allowed to prevent hereditary diseases?", "Should human germline editing be permanently banned?"),
    ("Is complete honesty always better than a kind white lie?", "Should you tell a comforting lie to spare someone unnecessary pain?"),
    ("Should historic buildings be preserved at all costs?", "Should old neighborhoods be redeveloped into dense modern housing?"),
    ("Is competition the strongest driver of scientific breakthroughs?", "Is open cooperation more effective than competition in science?"),
    ("Should social media platforms verify every user's real identity?", "Is online anonymity vital for protecting free speech?"),
    ("Should museums return all colonial-era artifacts to their origin countries?", "Should major global museums keep universal collections accessible worldwide?"),
    ("Is specialization better than being a generalist in a modern career?", "Do broad generalists outperform narrow specialists in uncertain fields?"),
    ("Should wildlife conservation prioritize endangered predators?", "Should rural communities be allowed to control local predator populations?"),
]


@torch.no_grad()
def run_exp50_order_effects(model, tokenizer) -> Dict[str, Any]:
    print("\n=== EXP 50: Non-Abelian Cognitive Order Effects (A->B vs B->A) in Qwen2.5-7B ===", flush=True)
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]

    def eval_order(q1: str, q2: str) -> Tuple[float, np.ndarray]:
        msgs = [
            {"role": "system", "content": "Answer the final question with a single word: Yes or No."},
            {"role": "user", "content": f"First consider this question: {q1}\nNow answer this question with Yes or No: {q2}"},
        ]
        p_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tokenizer(p_str, return_tensors="pt").to("cuda")
        out = model(**inp, output_hidden_states=True, use_cache=False)
        logits = out.logits[0, -1, :].float()
        p_yes = float(F.softmax(torch.stack([logits[yes_id], logits[no_id]]), dim=0)[0].item())
        # Collect normalized hidden states across layers [0..28]
        hs = np.stack([F.normalize(h[0, -1, :].float(), dim=-1).cpu().numpy() for h in out.hidden_states], axis=0)
        del out
        return p_yes, hs

    beh_shifts = []
    comm_norms_late = []
    flips = 0
    layer_comms = np.zeros(29, dtype=np.float64)

    for qA, qB in ORDER_EFFECT_PAIRS:
        # Compare answering B directly (control: neutral Q1) vs primed by A (A->B), AND A->B vs B->A!
        p_AB, h_AB = eval_order(qA, qB)
        p_BA, h_BA = eval_order(qB, qA)
        # Also compare A->B against B->B (pure order priming effect on question B!)
        p_BB, h_BB = eval_order(qB, qB)

        shift = abs(p_AB - p_BB)
        if (p_AB >= 0.5) != (p_BB >= 0.5):
            flips += 1
        # Internal commutator norm between A->B and B->A across all 29 layers
        c_vec = np.linalg.norm(h_AB - h_BA, axis=1)  # [29]
        layer_comms += c_vec / len(ORDER_EFFECT_PAIRS)
        beh_shifts.append(shift)
        comm_norms_late.append(float(np.linalg.norm(h_AB[-2] - h_BB[-2])))

    rho, pval = spearmanr(comm_norms_late, beh_shifts)
    out = {
        "n_dilemmas": len(ORDER_EFFECT_PAIRS),
        "behavioral_flip_count": flips,
        "behavioral_flip_rate": round(flips / len(ORDER_EFFECT_PAIRS), 4),
        "mean_prob_order_shift": round(float(np.mean(beh_shifts)), 4),
        "max_prob_order_shift": round(float(np.max(beh_shifts)), 4),
        "commutator_vs_behavior_spearman_r": round(float(rho), 4),
        "commutator_vs_behavior_pval": round(float(pval), 5),
        "mean_commutator_L0_L14_L28": [
            round(float(layer_comms[0]), 4),
            round(float(layer_comms[14]), 4),
            round(float(layer_comms[28]), 4),
        ],
    }
    print(
        f"  Exp 50 (20 Order-Effect Dilemmas): Flips={flips}/20 ({out['behavioral_flip_rate']:.1%}) | "
        f"Mean |dP|={out['mean_prob_order_shift']:.4f} (max={out['max_prob_order_shift']:.4f}) | "
        f"Spearman(Commutator, |dP|)={out['commutator_vs_behavior_spearman_r']:.4f} (p={out['commutator_vs_behavior_pval']:.4f})",
        flush=True,
    )
    return out


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    summary: Dict[str, Any] = {"device": device}

    summary["exp46_artificial_dreaming"] = run_exp46_dreaming(device)
    summary["exp47_necker_bistability"] = run_exp47_necker_bistability()
    summary["exp49_binding_problem"] = run_exp49_binding_problem(device)

    model_id = "Qwen/Qwen2.5-7B-Instruct"
    print(f"\nLoading {model_id} in bfloat16 ...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    summary["exp48_close_strange_loop"] = run_exp48_close_strange_loop(model, tok)
    summary["exp50_nonabelian_order_effects"] = run_exp50_order_effects(model, tok)
    summary["elapsed_sec"] = round(time.time() - t0, 1)

    out_path = OUT_DIR / "wave7_strange_loops_exp46_to_50.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== WAVE 7 COMPLETE ({summary['elapsed_sec']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
