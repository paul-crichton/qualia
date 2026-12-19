#!/usr/bin/env python3
"""
Wave 3 Suite A — Experiments 26, 27, 28, and 29 (Unitary, Gauge & Transformer Architectures):

  Exp. 26: Engineering True 24/24 3-Gate-Passing Neural Holonomy (fixing Exp. 18 transpose
           convention and sweeping target holonomy theta in {0, pi/2, pi}).
  Exp. 27: Continuous SU(3) (8-Generator Gell-Mann / Yang-Mills) Wilson-Loop Holonomy at 8x OOD (N=64).
  Exp. 28: Unitary-Residual Transformer vs. Standard LayerNorm Transformer on Non-Abelian D_4 OOD Tracking.
  Exp. 29: Split-Brain Connected-Sum Fusion (M_1 # M_2) & Cross-Hemisphere Recovery Dynamics.
"""

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "exp3_huginn_holonomy"))
sys.path.insert(0, str(EXP_ROOT / "exp7_abelian_vs_nonabelian"))
from run_exp3 import polar_decompose_u2, sheaf_cycle_invariants, fit_complex_transport  # noqa: E402
from run_exp7 import D4_TABLE  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# EXP 26: 24/24 3-Gate-Passing Neural Holonomy (Fixed Left-Multiplication)
# ============================================================================

def cayley_u2_complex(A_real: torch.Tensor, A_imag: torch.Tensor) -> torch.Tensor:
    """Exact 2x2 complex unitary matrix via Cayley transform of skew-Hermitian H."""
    H_r = 0.5 * (A_real - A_real.transpose(-1, -2))
    H_i = 0.5 * (A_imag + A_imag.transpose(-1, -2))
    H = torch.complex(H_r, H_i)
    I = torch.eye(2, device=H.device, dtype=H.dtype)
    return torch.linalg.solve(I - 0.5 * H, I + 0.5 * H)


class CoupledCycleUnitaryNetFixed(nn.Module):
    """4-node cycle of U(2) transport edges with consistent left-multiplication h <- U_e @ h."""

    def __init__(self, n_nodes: int = 4):
        super().__init__()
        self.n_nodes = n_nodes
        self.A_r = nn.Parameter(torch.randn(n_nodes, 2, 2) * 0.4)
        self.A_i = nn.Parameter(torch.randn(n_nodes, 2, 2) * 0.4)

    def get_edge_unitaries(self) -> List[torch.Tensor]:
        return [cayley_u2_complex(self.A_r[e], self.A_i[e]) for e in range(self.n_nodes)]

    def forward_states(self, x0: torch.Tensor) -> List[torch.Tensor]:
        """x0: [B, 2] complex64. Returns list of [B, 2] states for nodes 0,1,2,3 and return 4."""
        Us = self.get_edge_unitaries()
        h = x0
        states = [h]
        for e in range(self.n_nodes):
            # Consistent left-multiplication: (U_e @ h^T)^T
            h = torch.matmul(Us[e], h.unsqueeze(-1)).squeeze(-1)
            states.append(h)
        return states


def run_exp26(device: str) -> Dict[str, Any]:
    print("\n=== EXP 26: Engineering True 24/24 3-Gate-Passing Neural Holonomy ===")
    regimes = [
        ("flat_theta_0", 0.0),
        ("quarter_theta_pi2", math.pi / 2.0),
        ("antiferro_theta_pi", math.pi),
    ]
    regime_results = []

    for label, theta_target in regimes:
        torch.manual_seed(2600 + int(round(theta_target * 100)))
        net = CoupledCycleUnitaryNetFixed(n_nodes=4).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=3e-2)
        target_phase = complex(math.cos(theta_target), math.sin(theta_target))
        target_t = torch.tensor(target_phase, dtype=torch.complex64, device=device)

        for step in range(450):
            x0 = torch.complex(torch.randn(64, 2, device=device), torch.randn(64, 2, device=device))
            x0 = x0 / (x0.abs().pow(2).sum(dim=-1, keepdim=True).sqrt() + 1e-8)
            states = net.forward_states(x0)
            # Enforce holonomy H * x0 = e^{i theta_target} * x0
            loss = (states[-1] - target_t * x0).abs().pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            Us_np = [U.detach().cpu().numpy().astype(np.complex128) for U in net.get_edge_unitaries()]
            # Exact holonomy H = U_3 U_2 U_1 U_0
            H_exact = np.eye(2, dtype=np.complex128)
            for U in Us_np:
                H_exact = U @ H_exact
            exact_curv = float(np.real(np.trace(np.eye(2) - H_exact)))

            # Evaluate 24 independent trajectory windows using the EXACT Exp. 3 3-Gate evaluator!
            rng = np.random.default_rng(2626)
            pass_count = 0
            r2_vals, nu_vals, lam0_vals, curv_vals = [], [], [], []
            for _ in range(24):
                # Generate 12-sample probe cloud around a trajectory to fit each edge T_e via least-squares
                z0 = (rng.standard_normal((16, 2)) + 1j * rng.standard_normal((16, 2))).astype(np.complex128)
                z0 /= np.linalg.norm(z0, axis=1, keepdims=True) + 1e-12
                # Add tiny realistic observation noise (1e-3)
                z_nodes = [z0]
                cur = z0
                for e in range(4):
                    cur = (Us_np[e] @ cur.T).T + 1e-3 * (rng.standard_normal(cur.shape) + 1j * rng.standard_normal(cur.shape))
                    z_nodes.append(cur)

                Us_fit = []
                edge_r2s, edge_nus = [], []
                for e in range(4):
                    # Exact complex least-squares: minimize ||T x_u - x_v||^2 -> T = X_v X_u^H (X_u X_u^H + ridge I)^-1
                    Xu = z_nodes[e].T  # [2, N]
                    Xv = z_nodes[e + 1].T  # [2, N]
                    G = Xu @ Xu.conj().T + 1e-6 * np.eye(2, dtype=np.complex128)
                    T_e = (Xv @ Xu.conj().T) @ np.linalg.inv(G)
                    pred = T_e @ Xu
                    ss_res = float(np.sum(np.abs(Xv - pred) ** 2))
                    ss_tot = float(np.sum(np.abs(Xv) ** 2)) + 1e-12
                    r2_e = max(0.0, min(1.0, 1.0 - ss_res / ss_tot))
                    pol = polar_decompose_u2(T_e)
                    Us_fit.append(pol["U"])
                    edge_r2s.append(float(r2_e))
                    edge_nus.append(float(pol["non_unitarity"]))

                inv = sheaf_cycle_invariants(Us_fit, [1.0, 1.0, 1.0, 1.0])
                mean_r2 = float(np.mean(edge_r2s))
                mean_nu = float(np.mean(edge_nus))
                lam0 = float(inv["lambda0"])
                curv = float(inv["curvature"])
                passed = (mean_r2 > 0.50) and (mean_nu < 0.30) and (lam0 > 0.05)
                if passed:
                    pass_count += 1
                r2_vals.append(mean_r2)
                nu_vals.append(mean_nu)
                lam0_vals.append(lam0)
                curv_vals.append(curv)

        row = {
            "regime": label,
            "theta_target": round(theta_target, 4),
            "exact_curvature": round(exact_curv, 5),
            "measured_curvature_mean": round(float(np.mean(curv_vals)), 5),
            "mean_r2": round(float(np.mean(r2_vals)), 5),
            "mean_non_unitarity": round(float(np.mean(nu_vals)), 5),
            "mean_lambda0": round(float(np.mean(lam0_vals)), 5),
            "three_gate_pass_count": pass_count,
            "three_gate_total": 24,
        }
        regime_results.append(row)
        print(
            f"  {label:20s}: exact_C={row['exact_curvature']:.4f} | "
            f"R2={row['mean_r2']:.4f} | NonU={row['mean_non_unitarity']:.4f} | "
            f"lam0={row['mean_lambda0']:.4f} | 3-Gate={pass_count}/24",
            flush=True,
        )

    return {"regimes": regime_results}


# ============================================================================
# EXP 27: Continuous SU(3) (8-Generator Yang-Mills) Holonomy at 8x OOD (N=64)
# ============================================================================

def get_gell_mann_matrices() -> np.ndarray:
    """Returns the 8 Hermitian traceless 3x3 Gell-Mann matrices (SU(3) generators)."""
    l1 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=np.complex128)
    l2 = np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], dtype=np.complex128)
    l3 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=np.complex128)
    l4 = np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=np.complex128)
    l5 = np.array([[0, 0, -1j], [0, 0, 0], [1j, 0, 0]], dtype=np.complex128)
    l6 = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.complex128)
    l7 = np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], dtype=np.complex128)
    l8 = np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]], dtype=np.complex128) / math.sqrt(3.0)
    return np.stack([l1, l2, l3, l4, l5, l6, l7, l8], axis=0)  # [8, 3, 3]


GELL_MANN_NP = get_gell_mann_matrices()


def make_su3_dataset(n: int, seq_len: int, seed: int, device: str):
    """Generates sequences of 8D su(3) Lie algebra vectors and exact SU(3) Wilson curvature."""
    rng = np.random.default_rng(seed)
    alphas = rng.uniform(-0.7, 0.7, size=(n, seq_len, 8)).astype(np.float32)
    alpha_t = torch.tensor(alphas, dtype=torch.float32, device=device)
    gm_t = torch.tensor(GELL_MANN_NP, dtype=torch.complex64, device=device)  # [8, 3, 3]

    # Exact matrix exponential via torch.linalg.matrix_exp on GPU
    # H = 0.5j * sum_a alpha_a * lambda_a  (skew-Hermitian, traceless -> exp(H) in SU(3))
    with torch.no_grad():
        H = 0.5j * torch.einsum("bta,aij->btij", alpha_t.to(torch.complex64), gm_t)
        U_steps = torch.linalg.matrix_exp(H)  # [B, T, 3, 3]
        W = torch.eye(3, dtype=torch.complex64, device=device).unsqueeze(0).expand(n, -1, -1).clone()
        for t in range(seq_len):
            W = torch.bmm(U_steps[:, t], W)
        # Gauge-invariant Wilson loop curvature Re Tr(I - W) in [0, 4.5]
        curv = 3.0 - (W[:, 0, 0].real + W[:, 1, 1].real + W[:, 2, 2].real)
    return alpha_t, curv


class ContinuousSU3GaugeNet(nn.Module):
    """Learns a linear map from R^8 to traceless skew-Hermitian su(3) and transports a 3x3 frame."""

    def __init__(self):
        super().__init__()
        self.register_buffer("gm", torch.tensor(GELL_MANN_NP, dtype=torch.complex64))
        # Learnable 8x8 linear map (bias=False, small init to avoid periodic wrap-around local minima)
        self.mix = nn.Linear(8, 8, bias=False)
        nn.init.normal_(self.mix.weight, mean=0.0, std=0.08)
        self.head = nn.Linear(2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        c = self.mix(x)  # [B, T, 8]
        H = 1j * torch.einsum("bta,aij->btij", c.to(torch.complex64), self.gm)
        U = torch.linalg.matrix_exp(H)
        W = torch.eye(3, dtype=torch.complex64, device=x.device).unsqueeze(0).expand(B, -1, -1).clone()
        for t in range(T):
            W = torch.bmm(U[:, t], W)
        tr_re = W[:, 0, 0].real + W[:, 1, 1].real + W[:, 2, 2].real
        tr_im = W[:, 0, 0].imag + W[:, 1, 1].imag + W[:, 2, 2].imag
        feats = torch.stack([tr_re, tr_im], dim=-1)
        return self.head(feats).squeeze(-1)


class ContinuousContractiveSU3Net(nn.Module):
    def __init__(self, d_model: int = 32):
        super().__init__()
        self.h0 = nn.Parameter(torch.randn(1, d_model) * 0.2)
        self.ff = nn.Sequential(nn.Linear(d_model + 8, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        h = self.h0.expand(B, -1)
        for t in range(T):
            h = self.norm(h + self.ff(torch.cat([h, x[:, t, :]], dim=-1)))
        return self.head(h).squeeze(-1)


def r2_score_t(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    ss_res = ((y_true - y_pred) ** 2).sum().item()
    ss_tot = ((y_true - y_true.mean()) ** 2).sum().item() + 1e-12
    return float(1.0 - ss_res / ss_tot)


def run_exp27(device: str) -> Dict[str, Any]:
    print("\n=== EXP 27: Continuous SU(3) (8-Generator Yang-Mills) Holonomy at 8x OOD (N=64) ===")
    x_tr, y_tr = make_su3_dataset(3000, 8, seed=2701, device=device)
    x_id, y_id = make_su3_dataset(600, 8, seed=2702, device=device)
    x_ood32, y_ood32 = make_su3_dataset(600, 32, seed=2703, device=device)
    x_ood64, y_ood64 = make_su3_dataset(600, 64, seed=2704, device=device)

    results = []
    for name, cls in [("Contractive-MLP-SU3", ContinuousContractiveSU3Net), ("Continuous-SU3-Gauge", ContinuousSU3GaugeNet)]:
        torch.manual_seed(27)
        model = cls().to(device)
        lr = 2e-2 if "Gauge" in name else 5e-3
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=320)
        n_params = sum(p.numel() for p in model.parameters())

        for epoch in range(320):
            perm = torch.randperm(len(x_tr), device=device)
            for i in range(0, len(x_tr), 128):
                idx = perm[i : i + 128]
                pred = model(x_tr[idx])
                loss = F.mse_loss(pred, y_tr[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            r2_id = r2_score_t(y_id, model(x_id))
            r2_32 = r2_score_t(y_ood32, model(x_ood32))
            r2_64 = r2_score_t(y_ood64, model(x_ood64))
            mae_64 = float((y_ood64 - model(x_ood64)).abs().mean().item())

        row = {
            "model": name,
            "n_params": n_params,
            "r2_id_8": round(r2_id, 4),
            "r2_ood_32": round(r2_32, 4),
            "r2_ood_64": round(r2_64, 4),
            "mae_ood_64": round(mae_64, 4),
        }
        results.append(row)
        print(
            f"  {name:22s} ({n_params:4d}p): R2 ID(8)={r2_id:.4f} | OOD(32)={r2_32:.4f} | OOD(64)={r2_64:.4f} | MAE(64)={mae_64:.4f}",
            flush=True,
        )
    return {"models": results}


# ============================================================================
# EXP 28: Unitary-Residual Transformer vs. Standard LayerNorm Transformer (D_4 OOD)
# ============================================================================

def make_d4_seq(n: int, seq_len: int, seed: int):
    rng = np.random.default_rng(seed)
    toks = rng.integers(0, 8, size=(n, seq_len), dtype=np.int64)
    state = np.zeros(n, dtype=np.int64)
    for t in range(seq_len):
        state = D4_TABLE[toks[:, t], state]
    return torch.tensor(toks, dtype=torch.long), torch.tensor(state, dtype=torch.long)


class StandardCausalTransformer(nn.Module):
    """Standard 2-layer causal Transformer with LayerNorm + additive residual stream."""

    def __init__(self, d_model: int = 32, n_heads: int = 4, max_len: int = 128):
        super().__init__()
        self.emb = nn.Embedding(8, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        pos_ids = torch.arange(T, device=x.device).unsqueeze(0) % self.pos.num_embeddings
        h = self.emb(x) + self.pos(pos_ids)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.enc(h, mask=mask)
        return self.head(self.ln(h[:, -1, :]))


class UnitaryTransportTransformer(nn.Module):
    """
    Hybrid Transformer with an explicit Parallel-Transport Gauge Residual Stream:
    Self-attention attends over contextualized token representations, then drives
    a causal O(d) Cayley parallel-transport fiber along the sequence!
    """

    def __init__(self, d_model: int = 32, d_fiber: int = 12, n_heads: int = 4):
        super().__init__()
        self.d_fiber = d_fiber
        self.emb = nn.Embedding(8, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.attn = nn.TransformerEncoder(enc_layer, num_layers=1)
        # Map each contextualized token state -> skew-symmetric generator + Householder reflection
        self.to_gen = nn.Linear(d_model, d_fiber * d_fiber)
        self.to_refl = nn.Linear(d_model, d_fiber)
        self.to_gate = nn.Linear(d_model, 1)
        self.h0 = nn.Parameter(F.normalize(torch.randn(1, d_fiber), dim=-1))
        self.head = nn.Linear(d_fiber, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        # Residual mix of local token embedding + causal attention (so model can preserve Markov group generators!)
        e = self.emb(x)
        ctx = e + 0.1 * self.attn(e, mask=torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1))
        G = self.to_gen(ctx).view(B, T, self.d_fiber, self.d_fiber)
        A = 0.5 * (G - G.transpose(-1, -2))
        I = torch.eye(self.d_fiber, device=x.device, dtype=ctx.dtype).view(1, 1, self.d_fiber, self.d_fiber)
        # Batched Cayley solve across B*T
        U = torch.linalg.solve((I - 0.5 * A).reshape(B * T, self.d_fiber, self.d_fiber),
                               (I + 0.5 * A).reshape(B * T, self.d_fiber, self.d_fiber)).view(B, T, self.d_fiber, self.d_fiber)
        v = F.normalize(self.to_refl(ctx), dim=-1)
        H = I - 2.0 * torch.matmul(v.unsqueeze(-1), v.unsqueeze(-2))
        g = torch.sigmoid(self.to_gate(ctx)).unsqueeze(-1)
        M = (1.0 - g) * U + g * torch.matmul(H, U)

        h = F.normalize(self.h0, dim=-1).expand(B, -1)
        for t in range(T):
            h = torch.bmm(M[:, t], h.unsqueeze(-1)).squeeze(-1)
        return self.head(h)


def run_exp28(device: str) -> Dict[str, Any]:
    print("\n=== EXP 28: Unitary-Residual Transformer vs. Standard Transformer on D_4 OOD ===")
    # Mixed-length training curriculum T in {2, 4, 6, 8} so both Transformers can learn D_4 composition!
    train_buckets = [make_d4_seq(1500, L, seed=2800 + L) for L in [2, 4, 6, 8]]
    train_buckets = [(x.to(device), y.to(device)) for x, y in train_buckets]
    x_id, y_id = make_d4_seq(600, 8, seed=2802)
    x_16, y_16 = make_d4_seq(600, 16, seed=2803)
    x_32, y_32 = make_d4_seq(600, 32, seed=2804)
    x_64, y_64 = make_d4_seq(600, 64, seed=2805)
    eval_sets = [
        ("id_8", x_id.to(device), y_id.to(device)),
        ("ood_16", x_16.to(device), y_16.to(device)),
        ("ood_32", x_32.to(device), y_32.to(device)),
        ("ood_64", x_64.to(device), y_64.to(device)),
    ]

    results = []
    for name, cls in [("Standard-LayerNorm-Transformer", StandardCausalTransformer), ("Unitary-Residual-Transformer", UnitaryTransportTransformer)]:
        torch.manual_seed(28)
        model = cls().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=220)
        n_params = sum(p.numel() for p in model.parameters())

        for epoch in range(220):
            for xb, yb in train_buckets:
                perm = torch.randperm(len(xb), device=device)
                for i in range(0, len(xb), 256):
                    idx = perm[i : i + 256]
                    loss = F.cross_entropy(model(xb[idx]), yb[idx])
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
            sched.step()

        model.eval()
        accs = {}
        with torch.no_grad():
            for k, xe, ye in eval_sets:
                accs[k] = round(float((model(xe).argmax(dim=-1) == ye).float().mean().item()), 4)
        row = {"model": name, "n_params": n_params, **accs}
        results.append(row)
        print(
            f"  {name:30s} ({n_params:5d}p): ID(8)={accs['id_8']:.4f} | OOD(16)={accs['ood_16']:.4f} | OOD(32)={accs['ood_32']:.4f} | OOD(64)={accs['ood_64']:.4f}",
            flush=True,
        )
    return {"models": results}


# ============================================================================
# EXP 29: Split-Brain Connected-Sum Fusion (M_1 # M_2) & Recovery Dynamics
# ============================================================================

class TwoHemisphereFusionNet(nn.Module):
    """Two independent SO(2)^6 hemispheres that can be surgically fused via a bridge of weight w_b."""

    def __init__(self, m: int = 6):
        super().__init__()
        self.m = m
        d = 2 * m
        self.ang_L = nn.Parameter(torch.randn(8, m) * 0.5)
        self.ang_R = nn.Parameter(torch.randn(8, m) * 0.5)
        self.h0_L = nn.Parameter(F.normalize(torch.randn(1, m, 2), dim=-1))
        self.h0_R = nn.Parameter(F.normalize(torch.randn(1, m, 2), dim=-1))
        # Individual hemisphere heads (used during pretraining)
        self.head_L = nn.Linear(d, 8)
        self.head_R = nn.Linear(d, 8)
        # Learnable bridge projection + fused joint readout (used during fusion M_1 # M_2)
        self.bridge_L2R = nn.Linear(d, d)
        self.bridge_R2L = nn.Linear(d, d)
        self.fused_mlp = nn.Sequential(nn.Linear(2 * d, 32), nn.GELU(), nn.Linear(32, 8))

    def _run_hemi(self, tok: torch.Tensor, angles: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
        B, T = tok.shape
        h = F.normalize(h0, dim=-1).expand(B, -1, -1)
        c_all, s_all = torch.cos(angles), torch.sin(angles)
        for t in range(T):
            c, s = c_all[tok[:, t]], s_all[tok[:, t]]
            h0c, h1c = h[..., 0], h[..., 1]
            h = torch.stack([c * h0c - s * h1c, s * h0c + c * h1c], dim=-1)
        return h.reshape(B, -1)

    def forward_separate(self, tok_L: torch.Tensor, tok_R: torch.Tensor):
        fL = self._run_hemi(tok_L, self.ang_L, self.h0_L)
        fR = self._run_hemi(tok_R, self.ang_R, self.h0_R)
        return self.head_L(fL), self.head_R(fR)

    def forward_fused(self, tok_L: torch.Tensor, tok_R: torch.Tensor, w_bridge: float) -> torch.Tensor:
        fL = self._run_hemi(tok_L, self.ang_L, self.h0_L)
        fR = self._run_hemi(tok_R, self.ang_R, self.h0_R)
        # Cross-hemisphere coupling scaled by bridge bandwidth w_bridge
        fused_R = torch.tanh(fR + w_bridge * self.bridge_L2R(fL))
        fused_L = torch.tanh(fL + w_bridge * self.bridge_R2L(fR))
        # Readout lives on the unified bridge channel (scales with w_bridge so w_b=0 cannot see L)
        joint_feat = torch.cat([w_bridge * fused_L, fused_R], dim=-1)
        return self.fused_mlp(joint_feat)


def run_exp29(device: str) -> Dict[str, Any]:
    print("\n=== EXP 29: Split-Brain Connected-Sum Fusion (M_1 # M_2) & Recovery Dynamics ===")
    rng = np.random.default_rng(2901)
    n_tr, n_te, T = 3000, 600, 8
    tokL_tr = torch.tensor(rng.integers(0, 8, size=(n_tr, T)), dtype=torch.long, device=device)
    tokR_tr = torch.tensor(rng.integers(0, 8, size=(n_tr, T)), dtype=torch.long, device=device)
    yL_tr = tokL_tr.sum(dim=1) % 8
    yR_tr = tokR_tr.sum(dim=1) % 8
    yJ_tr = (yL_tr + yR_tr) % 8

    tokL_te = torch.tensor(rng.integers(0, 8, size=(n_te, T)), dtype=torch.long, device=device)
    tokR_te = torch.tensor(rng.integers(0, 8, size=(n_te, T)), dtype=torch.long, device=device)
    yL_te = tokL_te.sum(dim=1) % 8
    yR_te = tokR_te.sum(dim=1) % 8
    yJ_te = (yL_te + yR_te) % 8

    # Phase 1: Train two COMPLETELY SEPARATE hemispheres (M_1 and M_2) with mini-batches (mixed T=2,4,8)
    torch.manual_seed(29)
    base_net = TwoHemisphereFusionNet().to(device)
    opt_pre = torch.optim.AdamW(base_net.parameters(), lr=8e-3, weight_decay=1e-4)
    for ep in range(200):
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, 256):
            idx = perm[i : i + 256]
            # Use T=2 prefix half the time so angle generators lock onto 2*pi*k/8 cleanly!
            t_cur = 2 if (ep < 60 and (i // 256) % 2 == 0) else T
            tL = tokL_tr[idx, :t_cur]
            tR = tokR_tr[idx, :t_cur]
            lL, lR = base_net.forward_separate(tL, tR)
            loss = F.cross_entropy(lL, tL.sum(dim=1) % 8) + F.cross_entropy(lR, tR.sum(dim=1) % 8)
            opt_pre.zero_grad()
            loss.backward()
            opt_pre.step()
    with torch.no_grad():
        lL, lR = base_net.forward_separate(tokL_te, tokR_te)
        pre_acc_L = float((lL.argmax(-1) == yL_te).float().mean().item())
        pre_acc_R = float((lR.argmax(-1) == yR_te).float().mean().item())
    print(f"  Pretrained independent hemispheres: M_1 acc={pre_acc_L:.4f}, M_2 acc={pre_acc_R:.4f}", flush=True)
    base_state = {k: v.detach().clone() for k, v in base_net.state_dict().items()}

    # Phase 2: Surgically fuse M_1 # M_2 across bridge bandwidths w_b (freezing hemisphere encoders!)
    sweep = []
    for wb in [0.0, 0.05, 0.15, 0.35, 0.70, 1.0]:
        net = TwoHemisphereFusionNet().to(device)
        net.load_state_dict(base_state)
        # Freeze internal hemisphere weights so ONLY the corpus callosum bridge + fused head adapt!
        for p in [net.ang_L, net.ang_R, net.h0_L, net.h0_R]:
            p.requires_grad_(False)
        opt_f = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=2e-2)

        steps_to_80 = None
        steps_to_95 = None
        gstep = 0
        for ep in range(80):
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, 256):
                idx = perm[i : i + 256]
                gstep += 1
                logits = net.forward_fused(tokL_tr[idx], tokR_tr[idx], w_bridge=wb)
                loss = F.cross_entropy(logits, yJ_tr[idx])
                opt_f.zero_grad()
                loss.backward()
                opt_f.step()
                if gstep % 10 == 0:
                    with torch.no_grad():
                        acc = float((net.forward_fused(tokL_te, tokR_te, w_bridge=wb).argmax(-1) == yJ_te).float().mean().item())
                    if steps_to_80 is None and acc >= 0.80:
                        steps_to_80 = gstep
                    if steps_to_95 is None and acc >= 0.95:
                        steps_to_95 = gstep

        with torch.no_grad():
            final_acc = float((net.forward_fused(tokL_te, tokR_te, w_bridge=wb).argmax(-1) == yJ_te).float().mean().item())
        row = {
            "w_bridge": wb,
            "final_fused_acc": round(final_acc, 4),
            "steps_to_80pct": steps_to_80,
            "steps_to_95pct": steps_to_95,
        }
        sweep.append(row)
        print(
            f"  w_bridge={wb:4.2f} -> fused_acc={final_acc:.4f} | steps_to_80%={steps_to_80} | steps_to_95%={steps_to_95}",
            flush=True,
        )

    return {
        "pretrained_M1_acc": round(pre_acc_L, 4),
        "pretrained_M2_acc": round(pre_acc_R, 4),
        "fusion_sweep": sweep,
    }


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Wave 3 Suite A (Exp 26-29) on device={device}", flush=True)

    summary = {
        "device": device,
        "exp26_3gate_holonomy": run_exp26(device),
        "exp27_continuous_su3": run_exp27(device),
        "exp28_unitary_transformer": run_exp28(device),
        "exp29_split_brain_fusion": run_exp29(device),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = OUT_DIR / "wave3_suiteA_exp26_to_29.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== WAVE 3 SUITE A COMPLETE ({summary['elapsed_sec']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
