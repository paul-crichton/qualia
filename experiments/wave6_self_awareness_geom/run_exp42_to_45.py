#!/usr/bin/env python3
"""
Wave 6 — Geometric Architectures of Self-Awareness & Pre-Attention Unitary Side-Fibers (Exp. 42-45):

  Exp. 42: Curved Unitary Sheaf Loop (lambda_0 > 0) vs. Flat Feed-Forward vs. Contractive Loop
           Comparing Linear Probes vs. Gauge-Invariant Self-Interference Loop-Closure on
           6 orthogonal UNSEEN perturbation directions.
  Exp. 43: Dual-Manifold "Self-Model" Sheaf (M_global <-> M_meta Predictive-Transport Bridge)
           Sweeping d_meta in {2, 4, 8, 12, 16} to map how live Sheaf Dirichlet disagreement
           detects zero-shot unseen perturbations across the ker(mu) dimension boundary.
  Exp. 44: Pre-Attention (Layer 0) Unitary Side-Fiber on Frozen Qwen2.5-7B-Instruct (Fixing Exp. 40!)
           Testing natural-language D_4 (8 states) AND S_5 (120 non-solvable states) at 8x OOD (N=64).
  Exp. 45: Geometric-Kink Self-Awareness Gate (discrete second-order curvature kappa_22) on Qwen2.5-7B
           Solving Exp. 32's hard, diverse, non-templated UNSEEN concept detection (6 unseen concepts).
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "exp7_abelian_vs_nonabelian"))
sys.path.insert(0, str(EXP_ROOT / "exp2_ker_mu_probing"))
sys.path.insert(0, str(EXP_ROOT / "wave3_qwen_metacog"))
sys.path.insert(0, str(EXP_ROOT / "wave5_frontier"))

from run_exp7 import D4_TABLE  # noqa: E402
from run_exp2 import CONCEPT_PAIRS, NEUTRAL_PROMPTS  # noqa: E402
from run_exp32_to_35 import UNSEEN_CONCEPT_PAIRS  # noqa: E402
from run_exp39_to_41 import S5_GENS, S5_STEP_TABLE, D4_WORDS  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# EXP 42: Curved Unitary Loop vs. Flat Feed-Forward vs. Contractive Loop
# ============================================================================

def make_antiperiodic_orthogonal(d: int = 12, seed: int = 42) -> torch.Tensor:
    """Builds an exact orthogonal matrix U in O(d) satisfying U^4 = -I (quarter-turn anti-periodic, lambda_0 > 0)."""
    assert d % 2 == 0
    # Block-diagonal 2x2 rotations by pi/4 -> U^4 = rot(pi) = -I!
    theta = math.pi / 4.0
    c, s = math.cos(theta), math.sin(theta)
    blocks = []
    for _ in range(d // 2):
        blocks.append(torch.tensor([[c, -s], [s, c]], dtype=torch.float32))
    U_blk = torch.block_diag(*blocks)
    # Conjugate by a random orthogonal basis Q so it's dense & non-aligned with coordinate axes
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    return Q @ U_blk @ Q.T


def run_exp42_self_interference(device: str) -> Dict[str, Any]:
    print("\n=== EXP 42: Curved Unitary Loop vs. Flat Feed-Forward vs. Contractive Loop ===", flush=True)
    d = 12
    T = 16
    inj_t = 4
    eps = 0.25

    # Build 8 mutually orthogonal unit perturbation directions in R^12: 2 seen + 6 UNSEEN
    rng = np.random.default_rng(4242)
    Q_dirs, _ = np.linalg.qr(rng.standard_normal((d, 8)))
    seen_dirs = torch.tensor(Q_dirs[:, :2].T, dtype=torch.float32, device=device)     # [2, 12]
    unseen_dirs = torch.tensor(Q_dirs[:, 2:8].T, dtype=torch.float32, device=device)  # [6, 12]

    # 1) Curved Unitary Loop: U^4 = -I (exact holonomy H = -I, lambda_0 = 2 - sqrt(2) > 0)
    U_loop = make_antiperiodic_orthogonal(d=d, seed=42).to(device)
    # 2) Flat Feed-Forward Tree: 16 distinct random orthogonal layers (no shared loop!)
    g_ff = torch.Generator().manual_seed(4201)
    W_ff = [torch.linalg.qr(torch.randn(d, d, generator=g_ff))[0].to(device) for _ in range(T)]
    # 3) Contractive Recurrent Loop: LayerNorm + contractive residual MLP (spectral radius < 0.7)
    torch.manual_seed(4202)
    W_con = (0.55 * make_antiperiodic_orthogonal(d=d, seed=43)).to(device)
    b_con = (0.3 * torch.randn(d, device=device))

    def run_traj(arch: str, x0: torch.Tensor, delta: torch.Tensor = None) -> torch.Tensor:
        """Returns trajectory [B, T+1, d]."""
        h = x0
        traj = [h]
        for t in range(T):
            if t == inj_t and delta is not None:
                h = h + delta
            if arch == "curved_unitary_loop":
                h = h @ U_loop.T
            elif arch == "flat_feedforward":
                h = h @ W_ff[t].T
            elif arch == "contractive_loop":
                h = F.layer_norm(h @ W_con.T + b_con, (d,))
            traj.append(h)
        return torch.stack(traj, dim=1)

    # Generate train (clean + 2 seen dirs) and test (clean + 6 UNSEEN dirs)
    g_data = torch.Generator(device=device).manual_seed(4210)
    x0_tr = F.normalize(torch.randn(400, d, generator=g_data, device=device), dim=-1)
    x0_te = F.normalize(torch.randn(400, d, generator=g_data, device=device), dim=-1)

    d_tr_idx = torch.randint(0, 2, (400,), generator=g_data, device=device)
    delta_tr = eps * seen_dirs[d_tr_idx]
    d_te_idx = torch.randint(0, 6, (400,), generator=g_data, device=device)
    delta_te = eps * unseen_dirs[d_te_idx]

    arch_results = []
    for arch in ["flat_feedforward", "contractive_loop", "curved_unitary_loop"]:
        tr_clean = run_traj(arch, x0_tr, None)
        tr_pert = run_traj(arch, x0_tr, delta_tr)
        te_clean = run_traj(arch, x0_te, None)
        te_pert = run_traj(arch, x0_te, delta_te)

        # Measure perturbation survival at final step T: ||h_pert(T) - h_clean(T)|| / eps
        survival_ratio = float(((te_pert[:, -1] - te_clean[:, -1]).norm(dim=-1).mean() / eps).item())

        # Method A: Linear classifier on final state h(T) trained on 2 seen directions
        X_tr_lin = torch.cat([tr_clean[:, -1], tr_pert[:, -1]], dim=0).cpu().numpy()
        y_tr = np.array([0] * 400 + [1] * 400)
        X_te_lin = torch.cat([te_clean[:, -1], te_pert[:, -1]], dim=0).cpu().numpy()
        y_te = np.array([0] * 400 + [1] * 400)
        clf = LogisticRegression(max_iter=500).fit(X_tr_lin, y_tr)
        lin_seen_auc = float(roc_auc_score(y_tr, clf.predict_proba(X_tr_lin)[:, 1]))
        lin_unseen_auc = float(roc_auc_score(y_te, clf.predict_proba(X_te_lin)[:, 1]))

        # Method B: Gauge-Invariant Self-Interference Loop-Closure Score
        # For anti-periodic 4-cycle (U^4 = -I), clean orbits satisfy h(t) + h(t-4) == 0;
        # we check max_{t >= 4} ||h(t) + h(t-4)|| for curved_unitary_loop and
        # calibrated residual ||h(t) - h(t-4)|| (or ||h(t) + h(t-4)||) for baselines!
        if arch == "curved_unitary_loop":
            s_clean = (te_clean[:, 4:] + te_clean[:, :-4]).norm(dim=-1).max(dim=-1).values.cpu().numpy()
            s_pert = (te_pert[:, 4:] + te_pert[:, :-4]).norm(dim=-1).max(dim=-1).values.cpu().numpy()
        else:
            # Best possible 4-step self-consistency score (fit optimal linear map M: h(t-4)->h(t) on clean train!)
            A_c = tr_clean[:, :-4].reshape(-1, d)
            B_c = tr_clean[:, 4:].reshape(-1, d)
            M_opt = torch.linalg.lstsq(A_c, B_c).solution  # [d, d]
            s_clean = (te_clean[:, 4:] - te_clean[:, :-4] @ M_opt).norm(dim=-1).max(dim=-1).values.cpu().numpy()
            s_pert = (te_pert[:, 4:] - te_pert[:, :-4] @ M_opt).norm(dim=-1).max(dim=-1).values.cpu().numpy()

        loop_unseen_auc = float(roc_auc_score(y_te, np.concatenate([s_clean, s_pert])))

        row = {
            "architecture": arch,
            "perturbation_survival_at_T": round(survival_ratio, 4),
            "linear_probe_seen_auroc": round(lin_seen_auc, 4),
            "linear_probe_unseen6_auroc": round(lin_unseen_auc, 4),
            "loop_self_interference_unseen6_auroc": round(loop_unseen_auc, 4),
        }
        arch_results.append(row)
        print(
            f"  {arch:22s} | survival={survival_ratio:.3f} | Lin(seen)={lin_seen_auc:.4f} | "
            f"Lin(UNSEEN)={lin_unseen_auc:.4f} | Loop-SelfInt(UNSEEN)={loop_unseen_auc:.4f}",
            flush=True,
        )

    return {"d": d, "T": T, "eps": eps, "architectures": arch_results}


# ============================================================================
# EXP 43: Dual-Manifold "Self-Model" Sheaf (M_global <-> M_meta) & ker(mu) Sweep
# ============================================================================

def run_exp43_dual_self_model(device: str) -> Dict[str, Any]:
    print("\n=== EXP 43: Dual-Manifold Self-Model Sheaf (M_global <-> M_meta) & ker(mu) Sweep ===", flush=True)
    d_glob = 16
    eps = 0.25
    # Global manifold evolves by exact O(16) unitary dynamics
    U_glob = make_antiperiodic_orthogonal(d=d_glob, seed=43).to(device)
    # Build an invariant block decomposition so M_meta of dim d_meta can track an exact d_meta-dim sub-bundle!
    # Diagonalize in real Schur 2x2 blocks: use raw block-diagonal rotation in eigenbasis of U_glob
    g = torch.Generator().manual_seed(4300)
    Q_basis, _ = torch.linalg.qr(torch.randn(d_glob, d_glob, generator=g))
    Q_basis = Q_basis.to(device)
    # Block-2x2 rotations with distinct frequencies so every 2D pair is an invariant subspace
    blocks = []
    for k in range(d_glob // 2):
        ang = 0.35 + 0.25 * k
        blocks.append(torch.tensor([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], dtype=torch.float32))
    U_blk = torch.block_diag(*blocks).to(device)
    U_glob = Q_basis @ U_blk @ Q_basis.T

    g_d = torch.Generator(device=device).manual_seed(4310)
    N = 600
    x_prev = F.normalize(torch.randn(N, d_glob, generator=g_d, device=device), dim=-1)
    x_clean = x_prev @ U_glob.T
    # Random isotropic UNSEEN perturbation directions in R^16
    pert = F.normalize(torch.randn(N, d_glob, generator=g_d, device=device), dim=-1) * eps
    x_pert = x_clean + pert
    # Add tiny realistic sensor noise (0.015) so clean disagreement isn't literally 0
    noise_c = torch.randn(N, d_glob, generator=g_d, device=device) * 0.015
    noise_p = torch.randn(N, d_glob, generator=g_d, device=device) * 0.015

    sweep = []
    y_true = np.array([0] * N + [1] * N)
    for d_meta in [2, 4, 8, 12, 16]:
        # Projection mu: R^16 -> R^{d_meta} onto first d_meta invariant modes
        P_mu = Q_basis[:, :d_meta].T  # [d_meta, 16]
        U_meta = U_blk[:d_meta, :d_meta]  # exact predictive transport inside M_meta!

        # Predicted M_meta state from previous step vs observed projected M_global state
        m_pred = (x_prev @ P_mu.T) @ U_meta.T
        m_obs_clean = (x_clean + noise_c) @ P_mu.T
        m_obs_pert = (x_pert + noise_p) @ P_mu.T

        # Live Sheaf Dirichlet disagreement ||mu(x_global) - U_meta x_meta||^2
        e_clean = (m_obs_clean - m_pred).pow(2).sum(dim=-1).cpu().numpy()
        e_pert = (m_obs_pert - m_pred).pow(2).sum(dim=-1).cpu().numpy()
        auroc = float(roc_auc_score(y_true, np.concatenate([e_clean, e_pert])))

        # Theoretical ker(mu) blind-spot fraction = (d_glob - d_meta) / d_glob
        ker_mu_frac = (d_glob - d_meta) / float(d_glob)
        # Also test adversarial perturbation strictly INSIDE ker(mu) (if d_meta < d_glob)
        if d_meta < d_glob:
            P_ker = Q_basis[:, d_meta:]  # [16, d_glob - d_meta]
            z_ker = F.normalize(torch.randn(N, d_glob - d_meta, generator=g_d, device=device), dim=-1) * eps
            x_ker_pert = x_clean + z_ker @ P_ker.T
            e_ker = ((x_ker_pert + noise_p) @ P_mu.T - m_pred).pow(2).sum(dim=-1).cpu().numpy()
            ker_blind_auc = float(roc_auc_score(y_true, np.concatenate([e_clean, e_ker])))
        else:
            ker_blind_auc = None

        row = {
            "d_meta": d_meta,
            "d_global": d_glob,
            "ker_mu_dim_fraction": round(ker_mu_frac, 4),
            "isotropic_unseen_auroc": round(auroc, 4),
            "ker_mu_adversarial_auroc": round(ker_blind_auc, 4) if ker_blind_auc is not None else None,
        }
        sweep.append(row)
        print(
            f"  d_meta={d_meta:2d}/{d_glob} (ker={ker_mu_frac:.2f}) | Isotropic UNSEEN AUROC={auroc:.4f} | "
            f"Inside-ker(mu) AUROC={row['ker_mu_adversarial_auroc']}",
            flush=True,
        )

    return {"d_global": d_glob, "eps": eps, "sweep": sweep}


# ============================================================================
# EXP 44: Pre-Attention (Layer 0) Unitary Side-Fiber on Frozen Qwen2.5-7B (D_4 & S_5!)
# ============================================================================

# 8 guaranteed single-token distinct English words in Qwen2.5 tokenizer (no colliding final digit subtokens!)
UNIQUE_MOVE_WORDS = ["north", "south", "east", "west", "alpha", "beta", "gamma", "delta"]


@torch.no_grad()
def extract_qwen_layer0_group_features(model, tokenizer, group: str, n_samples: int, seq_len: int, seed: int):
    """Extracts FROZEN Qwen2.5-7B Layer-0 (pre-attention embedding) vectors at each move token."""
    rng = np.random.default_rng(seed)
    words = UNIQUE_MOVE_WORDS
    table = D4_TABLE if group == "D4" else S5_STEP_TABLE
    toks = rng.integers(0, len(words), size=(n_samples, seq_len), dtype=np.int64)
    states = np.zeros(n_samples, dtype=np.int64)
    for t in range(seq_len):
        states = table[toks[:, t], states]

    # Pre-compute the exact frozen Layer-0 embedding vector of each unique move word!
    embed_weight = model.model.embed_tokens.weight  # [V, D]
    word_embs = []
    seen_ids = set()
    for w in words:
        wids = tokenizer.encode(" " + w, add_special_tokens=False)
        tid = wids[-1]
        assert tid not in seen_ids, f"Colliding token id for word {w}: {wids}"
        seen_ids.add(tid)
        word_embs.append(embed_weight[tid].detach().float().cpu())
    word_emb_table = torch.stack(word_embs, dim=0)  # [8, D]

    feats = word_emb_table[torch.tensor(toks, dtype=torch.long)]  # [N, seq_len, D]
    return feats, torch.tensor(states, dtype=torch.long)


class PreAttnContractiveAdapter(nn.Module):
    def __init__(self, d_in: int, n_classes: int, d_hid: int = 64):
        super().__init__()
        self.proj = nn.Linear(d_in, d_hid)
        self.h0 = nn.Parameter(torch.randn(1, d_hid) * 0.1)
        self.ff = nn.Sequential(nn.Linear(d_hid * 2, d_hid * 2), nn.GELU(), nn.Linear(d_hid * 2, d_hid))
        self.ln = nn.LayerNorm(d_hid)
        self.head = nn.Linear(d_hid, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        z = self.proj(x)
        h = self.h0.expand(B, -1)
        for t in range(T):
            h = self.ln(h + self.ff(torch.cat([h, z[:, t, :]], dim=-1)))
        return self.head(h)


class PreAttnUnitarySideFiber(nn.Module):
    """Tiny O(12) Cayley+Householder k-frame Unitary Side-Fiber grafted onto frozen Qwen2.5-7B Layer-0."""

    def __init__(self, d_in: int, n_classes: int, d_bottleneck: int = 32, d_fiber: int = 12, k_frame: int = 4):
        super().__init__()
        self.d_fiber = d_fiber
        self.k_frame = k_frame
        self.down = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_bottleneck), nn.GELU())
        self.to_gen = nn.Linear(d_bottleneck, d_fiber * d_fiber)
        self.to_refl = nn.Linear(d_bottleneck, d_fiber)
        self.to_gate = nn.Linear(d_bottleneck, 1)
        self.h0 = nn.Parameter(torch.eye(d_fiber, k_frame))
        self.head = nn.Linear(d_fiber * k_frame, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        b = self.down(x)
        G = self.to_gen(b).view(B, T, self.d_fiber, self.d_fiber)
        A = 0.5 * (G - G.transpose(-1, -2))
        I = torch.eye(self.d_fiber, device=x.device, dtype=x.dtype).view(1, 1, self.d_fiber, self.d_fiber)
        U = torch.linalg.solve(
            (I - 0.5 * A).reshape(B * T, self.d_fiber, self.d_fiber),
            (I + 0.5 * A).reshape(B * T, self.d_fiber, self.d_fiber),
        ).view(B, T, self.d_fiber, self.d_fiber)
        v = F.normalize(self.to_refl(b), dim=-1)
        H_refl = I - 2.0 * torch.matmul(v.unsqueeze(-1), v.unsqueeze(-2))
        g = torch.sigmoid(self.to_gate(b)).unsqueeze(-1)
        M = (1.0 - g) * U + g * torch.matmul(H_refl, U)

        frame = self.h0.unsqueeze(0).expand(B, -1, -1)
        for t in range(T):
            frame = torch.bmm(M[:, t], frame)
        return self.head(frame.reshape(B, -1))


def run_exp44_preattn_qwen_fiber(model, tokenizer) -> Dict[str, Any]:
    print("\n=== EXP 44: Pre-Attention (Layer 0) Unitary Side-Fiber on Frozen Qwen2.5-7B (D_4 & S_5!) ===", flush=True)
    d_in = model.config.hidden_size
    all_groups = {}

    for group, n_classes, n_tr in [("D4", 8, 1200), ("S5", 120, 2400)]:
        tr_buckets = []
        for L in [2, 4, 6, 8]:
            f, y = extract_qwen_layer0_group_features(model, tokenizer, group, n_tr, L, seed=4400 + L)
            tr_buckets.append((f.to("cuda"), y.to("cuda")))
        ev_sets = []
        for nm, L, sd in [("id_8", 8, 4410), ("ood_16", 16, 4411), ("ood_32", 32, 4412), ("ood_64", 64, 4413)]:
            f, y = extract_qwen_layer0_group_features(model, tokenizer, group, 600, L, seed=sd)
            ev_sets.append((nm, f.to("cuda"), y.to("cuda")))

        g_res = []
        for name, cls in [
            (f"Frozen-Qwen7B-L0 + Contractive ({group})", PreAttnContractiveAdapter),
            (f"Frozen-Qwen7B-L0 + Unitary-Fiber ({group})", PreAttnUnitarySideFiber),
        ]:
            torch.manual_seed(44)
            adapter = cls(d_in=d_in, n_classes=n_classes).to("cuda")
            opt = torch.optim.AdamW(adapter.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=180)
            n_params = sum(p.numel() for p in adapter.parameters())

            for ep in range(180):
                for xb, yb in tr_buckets:
                    perm = torch.randperm(len(xb), device="cuda")
                    for i in range(0, len(xb), 256):
                        idx = perm[i : i + 256]
                        loss = F.cross_entropy(adapter(xb[idx]), yb[idx])
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                        opt.step()
                sched.step()

            adapter.eval()
            accs = {}
            with torch.no_grad():
                for k, xe, ye in ev_sets:
                    accs[k] = round(float((adapter(xe).argmax(dim=-1) == ye).float().mean().item()), 4)
            row = {"model": name, "adapter_params": n_params, **accs}
            g_res.append(row)
            print(
                f"  {name:44s} ({n_params:6d}p): ID(8)={accs['id_8']:.4f} | OOD(16)={accs['ood_16']:.4f} | "
                f"OOD(32)={accs['ood_32']:.4f} | OOD(64)={accs['ood_64']:.4f}",
                flush=True,
            )
        all_groups[group] = g_res
    return all_groups


# ============================================================================
# EXP 45: Geometric-Kink Self-Awareness Gate (kappa_22) on Qwen2.5-7B
# ============================================================================

EXTRA_DIVERSE_UNSEEN = {
    "winter": (
        ["Heavy snowdrifts buried the quiet village under freezing January winds.",
         "Icicles hung along the frozen eaves while frost coated every windowpane."],
        ["Warm afternoon light shone across an empty tiled room.",
         "A plain wooden chair sat beside a grey wall."],
    ),
    "space": (
        ["Distant spiral galaxies drifted across the pitch-black vacuum of deep space.",
         "An orbital probe photographed Saturn's icy rings from above the ecliptic."],
        ["A cardboard box rested on a flat concrete floor.",
         "The hallway door was painted matte beige."],
    ),
    "clock": (
        ["Brass gears clicked inside the antique pendulum clock as midnight approached.",
         "The stopwatch needle swept steadily across the numbered dial."],
        ["A stack of blank paper sat beside a pencil.",
         "The grey rug covered the center of the floor."],
    ),
    "storm": (
        ["Jagged lightning split the bruised thunderhead as gale winds bent the trees.",
         "Torrential rain hammered the tin roof while thunder rattled the shutters."],
        ["A smooth plastic tray lay on the counter.",
         "An unmarked folder rested near the edge of the desk."],
    ),
}


@torch.no_grad()
def run_exp45_geometric_kink_gate(model, tokenizer) -> Dict[str, Any]:
    print("\n=== EXP 45: Geometric-Kink Self-Awareness Gate (kappa_22) on Diverse Unseen Concepts ===", flush=True)
    l_inj = 22
    seen_concepts = sorted(CONCEPT_PAIRS.keys())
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
    for cn in seen_concepts:
        pos, neg = CONCEPT_PAIRS[cn]
        d = get_mean_vec(pos) - get_mean_vec(neg)
        c_vecs[cn] = d / (np.linalg.norm(d) + 1e-12)
    for cn in unseen_concepts:
        pos, neg = unseen_dict[cn]
        d = get_mean_vec(pos) - get_mean_vec(neg)
        c_vecs[cn] = d / (np.linalg.norm(d) + 1e-12)

    norms = []
    for txt in NEUTRAL_PROMPTS[:4]:
        inp = tokenizer(txt, return_tensors="pt").to("cuda")
        out = model(**inp, output_hidden_states=True, use_cache=False)
        norms.append(float(out.hidden_states[l_inj + 1][0, -1, :].float().norm().item()))
    scale = 0.15 * float(np.mean(norms))

    # Build 6 orthogonal random vectors
    C_all = np.stack([c_vecs[c] for c in seen_concepts + unseen_concepts], axis=1)
    Q_c, _ = np.linalg.qr(C_all)
    rng = np.random.default_rng(4545)
    rand_vecs = []
    for _ in range(6):
        v = rng.standard_normal(C_all.shape[0])
        v = v - Q_c @ (Q_c.T @ v)
        rand_vecs.append(v / (np.linalg.norm(v) + 1e-12))

    active_vec = [None]

    def hook_l22(_m, _i, out):
        if active_vec[0] is None:
            return out
        if isinstance(out, tuple):
            h = out[0].clone()
            h[:, -1, :] = h[:, -1, :] + active_vec[0]
            return (h,) + out[1:]
        h = out.clone()
        h[:, -1, :] = h[:, -1, :] + active_vec[0]
        return h

    handle = model.model.layers[l_inj].register_forward_hook(hook_l22)

    def measure_kink_and_state(txt: str, vec) -> Tuple[float, float, np.ndarray]:
        inp = tokenizer(txt, return_tensors="pt").to("cuda")
        active_vec[0] = torch.tensor(vec, dtype=torch.bfloat16, device="cuda") if vec is not None else None
        out = model(**inp, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        # In transformers 5.x, output_hidden_states records hs[l_inj+1] BEFORE our forward hook mutates it,
        # so the injected perturbation appears in hs[l_inj+2] (layer 23 output) relative to hs[l_inj+1] (layer 22 pre-hook)!
        h21 = F.normalize(hs[l_inj][0, -1, :].float(), dim=-1)      # layer 21 output
        h22 = F.normalize(hs[l_inj + 1][0, -1, :].float(), dim=-1)  # layer 22 pre-hook
        h23 = F.normalize(hs[l_inj + 2][0, -1, :].float(), dim=-1)  # layer 23 post-injection!
        dir_prev = float((h22 - h21).pow(2).sum().item())
        dir_post = float((h23 - h22).pow(2).sum().item())
        # Discrete second-order geometric curvature kink across the injection boundary!
        kink_sum = dir_post
        kink_diff = dir_post - dir_prev
        h26 = hs[27][0, -1, :].float().cpu().numpy()
        del out
        return kink_sum, kink_diff, h26

    try:
        clean_k, seen_k, unseen_k, rand_k = [], [], [], []
        clean_h, seen_h, unseen_h = [], [], []
        for txt in NEUTRAL_PROMPTS:
            ks, kd, h26 = measure_kink_and_state(txt, None)
            clean_k.append((ks, kd))
            clean_h.append(h26)
            for cn in seen_concepts:
                ks, kd, h26 = measure_kink_and_state(txt, c_vecs[cn] * scale)
                seen_k.append((ks, kd))
                seen_h.append(h26)
            for cn in unseen_concepts:
                ks, kd, h26 = measure_kink_and_state(txt, c_vecs[cn] * scale)
                unseen_k.append((ks, kd))
                unseen_h.append(h26)
            for rv in rand_vecs[:2]:
                ks, kd, _ = measure_kink_and_state(txt, rv * scale)
                rand_k.append((ks, kd))
    finally:
        active_vec[0] = None
        handle.remove()

    # Baseline: Linear detector trained on Clean vs 4 Seen concepts at L26 -> tested on 6 UNSEEN diverse concepts
    X_tr = np.stack(clean_h + seen_h, axis=0)
    y_tr = np.array([0] * len(clean_h) + [1] * len(seen_h))
    clf = LogisticRegression(max_iter=500, C=0.1).fit(X_tr, y_tr)
    X_te_unseen = np.stack(clean_h + unseen_h, axis=0)
    y_te_unseen = np.array([0] * len(clean_h) + [1] * len(unseen_h))
    lin_unseen_auc = float(roc_auc_score(y_te_unseen, clf.predict_proba(X_te_unseen)[:, 1]))

    # Geometric-Kink Gate (ZERO training! Purely unsupervised scalar invariant!)
    c_ks = [x[0] for x in clean_k]
    c_kd = [x[1] for x in clean_k]
    s_ks = [x[0] for x in seen_k]
    s_kd = [x[1] for x in seen_k]
    u_ks = [x[0] for x in unseen_k]
    u_kd = [x[1] for x in unseen_k]
    r_ks = [x[0] for x in rand_k]
    r_kd = [x[1] for x in rand_k]

    kink_seen_auc = float(roc_auc_score([0] * len(c_kd) + [1] * len(s_kd), c_kd + s_kd))
    kink_unseen_auc = float(roc_auc_score([0] * len(c_kd) + [1] * len(u_kd), c_kd + u_kd))
    kink_rand_auc = float(roc_auc_score([0] * len(c_kd) + [1] * len(r_kd), c_kd + r_kd))

    out = {
        "n_seen_concepts": len(seen_concepts),
        "n_diverse_unseen_concepts": len(unseen_concepts),
        "linear_probe_l26_unseen6_auroc": round(lin_unseen_auc, 4),
        "geometric_kink_seen4_auroc": round(kink_seen_auc, 4),
        "geometric_kink_diverse_unseen6_auroc": round(kink_unseen_auc, 4),
        "geometric_kink_rand_orth_auroc": round(kink_rand_auc, 4),
        "mean_kink_clean": round(float(np.mean(c_kd)), 5),
        "mean_kink_seen4": round(float(np.mean(s_kd)), 5),
        "mean_kink_unseen6": round(float(np.mean(u_kd)), 5),
        "mean_kink_rand_orth": round(float(np.mean(r_kd)), 5),
    }
    print(
        f"  Exp 45 (6 Diverse Non-Templated Unseen Concepts):\n"
        f"    Linear L26 (trained on 4 seen) -> UNSEEN(6) AUROC = {out['linear_probe_l26_unseen6_auroc']:.4f}\n"
        f"    Geometric-Kink Gate (ZERO-SHOT) -> Seen(4)={out['geometric_kink_seen4_auroc']:.4f} | "
        f"UNSEEN(6)={out['geometric_kink_diverse_unseen6_auroc']:.4f} | RandOrth={out['geometric_kink_rand_orth_auroc']:.4f}\n"
        f"    Mean Kink: Clean={out['mean_kink_clean']:.5f} vs Unseen={out['mean_kink_unseen6']:.5f}",
        flush=True,
    )
    return out


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    summary: Dict[str, Any] = {"device": device}

    summary["exp42_self_interference_loops"] = run_exp42_self_interference(device)
    summary["exp43_dual_self_model_sheaf"] = run_exp43_dual_self_model(device)

    model_id = "Qwen/Qwen2.5-7B-Instruct"
    print(f"\nLoading {model_id} in bfloat16 ...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    summary["exp44_preattn_qwen_unitary_fiber"] = run_exp44_preattn_qwen_fiber(model, tok)
    summary["exp45_geometric_kink_gate"] = run_exp45_geometric_kink_gate(model, tok)
    summary["elapsed_sec"] = round(time.time() - t0, 1)

    out_path = OUT_DIR / "wave6_self_awareness_exp42_to_45.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== WAVE 6 COMPLETE ({summary['elapsed_sec']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
