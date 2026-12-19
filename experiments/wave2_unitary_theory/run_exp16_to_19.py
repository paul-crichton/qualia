#!/usr/bin/env python3
"""
Wave 2 Suite A — Experiments 16, 17, 18, and 19 (Unitary & Sheaf Neural Architectures):

  Exp. 16: Factorized Hybrid Sheaf-Gauge Block on Z_8 x D_4 (64 joint states, 8x OOD N=64)
  Exp. 17: Continuous U(2)/SU(2) Spinor Holonomy Recurrence (continuous 3D rotation Wilson loops)
  Exp. 18: Engineering True 3-Gate-Passing Holonomy (lambda_0 > 0.05) in a Coupled Sheaf Net
  Exp. 19: Neural Split-Brain Fission (Two Coupled Unitary Hemispheres vs. Bridge Weight w_b)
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

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "exp3_huginn_holonomy"))
sys.path.insert(0, str(EXP_ROOT / "exp7_abelian_vs_nonabelian"))
from run_exp3 import analyze_trajectory_holonomy, polar_decompose_u2, sheaf_cycle_invariants, fit_complex_transport  # noqa: E402
from run_exp7 import D4_TABLE  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# EXP 16: Factorized Hybrid Sheaf-Gauge Block on Z_8 x D_4 (64 States)
# ============================================================================

def make_z8_d4_factorized(n: int, seq_len: int, seed: int):
    rng = np.random.default_rng(seed)
    z_tok = rng.integers(0, 8, size=(n, seq_len), dtype=np.int64)
    d_tok = rng.integers(0, 8, size=(n, seq_len), dtype=np.int64)
    y_z = np.sum(z_tok, axis=1) % 8
    d_state = np.zeros(n, dtype=np.int64)
    for t in range(seq_len):
        d_state = D4_TABLE[d_tok[:, t], d_state]
    return (
        torch.tensor(z_tok, dtype=torch.long),
        torch.tensor(d_tok, dtype=torch.long),
        torch.tensor(y_z, dtype=torch.long),
        torch.tensor(d_state, dtype=torch.long),
    )


class FactorizedHybridGaugeNet(nn.Module):
    """Parallel Abelian SO(2)^6 + Non-Abelian O(12) fibers with factorized dual readouts."""

    def __init__(self, d_ab: int = 12, d_na: int = 12):
        super().__init__()
        self.m = d_ab // 2
        self.d_na = d_na
        self.angles = nn.Parameter(torch.randn(8, self.m) * 0.5)
        self.h0_ab = nn.Parameter(F.normalize(torch.randn(1, self.m, 2), dim=-1))

        self.gen_raw = nn.Parameter(torch.randn(8, d_na, d_na) * 0.2)
        self.refl_vec = nn.Parameter(torch.randn(8, d_na) * 0.2)
        self.refl_gate = nn.Parameter(torch.zeros(8))
        self.h0_na = nn.Parameter(F.normalize(torch.randn(1, d_na), dim=-1))

        self.head_z = nn.Linear(d_ab, 8)
        self.head_d = nn.Linear(d_na, 8)

    def get_na_mats(self) -> torch.Tensor:
        A = 0.5 * (self.gen_raw - self.gen_raw.transpose(-1, -2))
        I = torch.eye(self.d_na, device=A.device, dtype=A.dtype).unsqueeze(0)
        U = torch.linalg.solve(I - 0.5 * A, I + 0.5 * A)
        v = F.normalize(self.refl_vec, dim=-1)
        H = I - 2.0 * torch.bmm(v.unsqueeze(-1), v.unsqueeze(-2))
        g = torch.sigmoid(self.refl_gate).view(-1, 1, 1)
        return (1.0 - g) * U + g * torch.bmm(H, U)

    def forward(self, z_tok: torch.Tensor, d_tok: torch.Tensor):
        B, T = z_tok.shape
        h_ab = F.normalize(self.h0_ab, dim=-1).expand(B, -1, -1)
        h_na = F.normalize(self.h0_na, dim=-1).expand(B, -1)
        cos_all, sin_all = torch.cos(self.angles), torch.sin(self.angles)
        U_na = self.get_na_mats()
        for t in range(T):
            c, s = cos_all[z_tok[:, t]], sin_all[z_tok[:, t]]
            h0, h1 = h_ab[..., 0], h_ab[..., 1]
            h_ab = torch.stack([c * h0 - s * h1, s * h0 + c * h1], dim=-1)
            h_na = torch.bmm(U_na[d_tok[:, t]], h_na.unsqueeze(-1)).squeeze(-1)
        return self.head_z(h_ab.reshape(B, -1)), self.head_d(h_na)


class FactorizedContractiveBaseline(nn.Module):
    def __init__(self, d_model: int = 24):
        super().__init__()
        self.ez = nn.Embedding(8, d_model // 2)
        self.ed = nn.Embedding(8, d_model // 2)
        self.h0 = nn.Parameter(torch.randn(1, d_model) * 0.2)
        self.ff = nn.Sequential(nn.Linear(d_model * 2, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))
        self.norm = nn.LayerNorm(d_model)
        self.head_z = nn.Linear(d_model, 8)
        self.head_d = nn.Linear(d_model, 8)

    def forward(self, z_tok: torch.Tensor, d_tok: torch.Tensor):
        B, T = z_tok.shape
        h = self.h0.expand(B, -1)
        emb = torch.cat([self.ez(z_tok), self.ed(d_tok)], dim=-1)
        for t in range(T):
            h = self.norm(h + self.ff(torch.cat([h, emb[:, t, :]], dim=-1)))
        return self.head_z(h), self.head_d(h)


def run_exp16(device: str) -> Dict[str, Any]:
    print("\n=== EXP 16: Factorized Hybrid Sheaf-Gauge Block on Z_8 x D_4 (64 Joint States) ===")
    results = []
    for name, cls in [("Contractive-DualHead", FactorizedContractiveBaseline), ("Hybrid-Sheaf-DualHead", FactorizedHybridGaugeNet)]:
        torch.manual_seed(42)
        model = cls().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-4)
        trains = [make_z8_d4_factorized(1200, L, seed=100 + L) for L in [3, 4, 6, 8]]
        t0 = time.time()
        for _ in range(130):
            model.train()
            for zt, dt, yz, yd in trains:
                perm = torch.randperm(len(zt))
                for i in range(0, len(zt), 256):
                    idx = perm[i : i + 256]
                    opt.zero_grad()
                    lz, ld = model(zt[idx].to(device), dt[idx].to(device))
                    loss = F.cross_entropy(lz, yz[idx].to(device)) + F.cross_entropy(ld, yd[idx].to(device))
                    loss.backward()
                    opt.step()
        model.eval()
        accs = {}
        with torch.no_grad():
            for L in [8, 16, 32, 64]:
                zt, dt, yz, yd = make_z8_d4_factorized(500, L, seed=900 + L)
                lz, ld = model(zt.to(device), dt.to(device))
                pz, pd = lz.argmax(-1).cpu(), ld.argmax(-1).cpu()
                joint_acc = float(((pz == yz) & (pd == yd)).float().mean().item())
                accs[f"joint_acc_len_{L}"] = round(joint_acc, 4)
        row = {"arch": name, "params": sum(p.numel() for p in model.parameters()), "sec": round(time.time() - t0, 1), **accs}
        results.append(row)
        print(
            f"  [{name:<22}] Joint64 ID(8)={accs['joint_acc_len_8']*100:5.1f}% | "
            f"OOD(16)={accs['joint_acc_len_16']*100:5.1f}% | OOD(32)={accs['joint_acc_len_32']*100:5.1f}% | "
            f"OOD(64)={accs['joint_acc_len_64']*100:5.1f}%"
        )
    return {"results": results}


# ============================================================================
# EXP 17: Continuous SU(2) / U(2) Spinor Holonomy Recurrence
# ============================================================================

def su2_from_axis_angle(axis_angles: np.ndarray) -> np.ndarray:
    """axis_angles: [..., 3] (ax, ay, az) -> SU(2) matrix [..., 2, 2] complex128."""
    theta = np.linalg.norm(axis_angles, axis=-1, keepdims=True)
    u = axis_angles / np.maximum(theta, 1e-12)
    c = np.cos(0.5 * theta)[..., 0]
    s = np.sin(0.5 * theta)[..., 0]
    ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]
    # exp(-i (theta/2) (u . sigma)) = c I - i s (ux X + uy Y + uz Z)
    U = np.zeros(axis_angles.shape[:-1] + (2, 2), dtype=np.complex128)
    U[..., 0, 0] = c - 1j * s * uz
    U[..., 0, 1] = -s * uy - 1j * s * ux
    U[..., 1, 0] = s * uy - 1j * s * ux
    U[..., 1, 1] = c + 1j * s * uz
    return U


def make_su2_dataset(n: int, seq_len: int, seed: int):
    rng = np.random.default_rng(seed)
    vecs = rng.normal(0.0, 0.7, size=(n, seq_len, 3)).astype(np.float32)
    Us = su2_from_axis_angle(vecs.astype(np.float64))  # [n, T, 2, 2]
    H = np.broadcast_to(np.eye(2, dtype=np.complex128), (n, 2, 2)).copy()
    for t in range(seq_len):
        H = Us[:, t] @ H
    # Target: gauge-invariant Wilson loop curvature C = 2 - Re(Tr(H)) in [0, 4]
    curv = (2.0 - np.real(H[:, 0, 0] + H[:, 1, 1])).astype(np.float32)
    return torch.tensor(vecs), torch.tensor(curv)


class ContinuousContractiveMLP(nn.Module):
    def __init__(self, d: int = 32):
        super().__init__()
        self.h0 = nn.Parameter(torch.randn(1, d) * 0.2)
        self.ff = nn.Sequential(nn.Linear(d + 3, 64), nn.GELU(), nn.Linear(64, d))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        h = self.h0.expand(B, -1)
        for t in range(T):
            h = self.norm(h + self.ff(torch.cat([h, x[:, t]], dim=-1)))
        return self.head(h).squeeze(-1)


class ContinuousSU2CayleyNet(nn.Module):
    """
    Continuous Lie-algebra Cayley U(2) transport network:
    Maps continuous 3D input vector x_t -> skew-Hermitian su(2) generator via learned linear map,
    evolves a 2x2 unitary state matrix H_t via exact SU(2) exponential/Cayley transport,
    and reads out Wilson-loop trace curvature.
    """

    def __init__(self):
        super().__init__()
        # Learned 3x3 linear map from input R^3 to su(2) Pauli basis coefficients (a_x, a_y, a_z)
        self.lin = nn.Linear(3, 3, bias=False)
        self.head = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        # Represent 2x2 complex state as real 4x4 symplectic matrix (exact isomorphism C^2 <-> R^4)
        # Or directly complex64 torch tensors!
        coeffs = self.lin(x)  # [B, T, 3]
        ax, ay, az = coeffs[..., 0], coeffs[..., 1], coeffs[..., 2]
        # Skew-Hermitian generator A = -i * (ax X + ay Y + az Z) / 2
        # Exact Cayley map U = (I - A/2)^{-1}(I + A/2) in SU(2) (closed form via quaternion!)
        # For A/2 = -i (q . sigma), U = ((1 - |q|^2) I - 2i (q . sigma)) / (1 + |q|^2)
        qx, qy, qz = 0.25 * ax, 0.25 * ay, 0.25 * az
        q2 = qx * qx + qy * qy + qz * qz
        inv = 1.0 / (1.0 + q2)
        c = (1.0 - q2) * inv
        sx, sy, sz = 2.0 * qx * inv, 2.0 * qy * inv, 2.0 * qz * inv

        # Maintain SU(2) quaternion state (w, ix, iy, iz) initialized to identity (1, 0, 0, 0)
        w = torch.ones(B, device=x.device)
        ix = torch.zeros(B, device=x.device)
        iy = torch.zeros(B, device=x.device)
        iz = torch.zeros(B, device=x.device)

        for t in range(T):
            ct, sxt, syt, szt = c[:, t], sx[:, t], sy[:, t], sz[:, t]
            # Quaternion multiplication (ct, -sxt, -syt, -szt) * (w, ix, iy, iz)
            nw = ct * w + sxt * ix + syt * iy + szt * iz
            nx = ct * ix - sxt * w - syt * iz + szt * iy
            ny = ct * iy + sxt * iz - syt * w - szt * ix
            nz = ct * iz - sxt * iy + syt * ix - szt * w
            w, ix, iy, iz = nw, nx, ny, nz

        feat = torch.stack([w, ix, iy, iz, w * w, ix * ix, iy * iy, iz * iz], dim=-1)
        return self.head(feat).squeeze(-1)


def run_exp17(device: str) -> Dict[str, Any]:
    print("\n=== EXP 17: Continuous SU(2) Spinor Holonomy Regression (8x OOD Length) ===")
    results = []
    for name, cls in [("Contractive-MLP", ContinuousContractiveMLP), ("Continuous-SU2-Cayley", ContinuousSU2CayleyNet)]:
        torch.manual_seed(42)
        model = cls().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
        trains = [make_su2_dataset(1000, L, seed=400 + L) for L in [4, 6, 8]]
        t0 = time.time()
        for _ in range(120):
            model.train()
            for xb, yb in trains:
                perm = torch.randperm(len(xb))
                for i in range(0, len(xb), 256):
                    idx = perm[i : i + 256]
                    opt.zero_grad()
                    loss = F.mse_loss(model(xb[idx].to(device)), yb[idx].to(device))
                    loss.backward()
                    opt.step()
        model.eval()
        r2s = {}
        with torch.no_grad():
            for L in [8, 16, 32, 64]:
                xv, yv = make_su2_dataset(400, L, seed=900 + L)
                pred = model(xv.to(device)).cpu().numpy()
                yt = yv.numpy()
                r2 = 1.0 - float(np.sum((yt - pred) ** 2) / (np.sum((yt - yt.mean()) ** 2) + 1e-12))
                r2s[f"r2_len_{L}"] = round(r2, 4)
        row = {"arch": name, "params": sum(p.numel() for p in model.parameters()), "sec": round(time.time() - t0, 1), **r2s}
        results.append(row)
        print(
            f"  [{name:<22}] R2 ID(8)={r2s['r2_len_8']:.4f} | OOD(16)={r2s['r2_len_16']:.4f} | "
            f"OOD(32)={r2s['r2_len_32']:.4f} | OOD(64)={r2s['r2_len_64']:.4f}"
        )
    return {"results": results}


# ============================================================================
# EXP 18: Engineering True 3-Gate-Passing Holonomy (lambda_0 > 0.05) in a Neural Net
# ============================================================================

def run_exp18(device: str) -> Dict[str, Any]:
    print("\n=== EXP 18: Engineering True 3-Gate-Passing Holonomy in a Coupled Unitary Sheaf Net ===")
    # Build a 4-node coupled U(2) neural network trained to maintain a frustrated pi-holonomy
    # parity oscillation (x_{t+1} = U_edge x_t around a 4-cycle where target flips sign every full lap!)
    torch.manual_seed(42)

    class CoupledCycleUnitaryNet(nn.Module):
        """4 coupled nodes with learned U(2) Cayley transport matrices on edges 0->1->2->3->0."""
        def __init__(self):
            super().__init__()
            # 4 skew-Hermitian 2x2 generators (real + imag)
            self.A_re = nn.Parameter(torch.randn(4, 2, 2) * 0.3)
            self.A_im = nn.Parameter(torch.randn(4, 2, 2) * 0.3)

        def get_Us(self) -> torch.Tensor:
            # Skew-Hermitian: A^dagger = -A => A_re skew-symmetric, A_im symmetric
            re = 0.5 * (self.A_re - self.A_re.transpose(-1, -2))
            im = 0.5 * (self.A_im + self.A_im.transpose(-1, -2))
            A = torch.complex(re, im)
            I = torch.eye(2, dtype=torch.complex64, device=A.device).unsqueeze(0)
            return torch.linalg.solve(I - 0.5 * A, I + 0.5 * A)  # [4, 2, 2] in U(2)

        def forward(self, x0: torch.Tensor, laps: int = 1) -> torch.Tensor:
            Us = self.get_Us()
            h = x0
            for _ in range(laps):
                for e in range(4):
                    h = torch.matmul(h, Us[e].T)
            return h

    net = CoupledCycleUnitaryNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=2e-2)
    # Task: after 1 full lap around the 4-node neural cycle, state MUST invert sign (H = -I_2)!
    for _ in range(300):
        x0_re = torch.randn(128, 2, device=device)
        x0_im = torch.randn(128, 2, device=device)
        x0 = F.normalize(torch.complex(x0_re, x0_im), dim=-1)
        pred = net(x0, laps=1)
        # Target is -x0 (anti-periodic frustrated loop!)
        loss = (pred + x0).abs().pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    # Now probe the trained neural network's trajectories with our exact 3-gate holonomy detector!
    net.eval()
    Us = net.get_Us().detach().cpu().numpy().astype(np.complex128)
    rng = np.random.default_rng(18)
    T = 64
    pass_cnt = 0
    lam0s, curvs, r2s, nonus = [], [], [], []
    for tr in range(24):
        s0 = rng.normal(size=2) + 1j * rng.normal(size=2)
        s0 /= np.linalg.norm(s0)
        trajs = [[], [], [], []]
        for t in range(T + 1):
            s1 = Us[0] @ s0 + 0.08 * (rng.normal(size=2) + 1j * rng.normal(size=2))
            s2 = Us[1] @ s1 + 0.08 * (rng.normal(size=2) + 1j * rng.normal(size=2))
            s3 = Us[2] @ s2 + 0.08 * (rng.normal(size=2) + 1j * rng.normal(size=2))
            trajs[0].append(s0); trajs[1].append(s1); trajs[2].append(s2); trajs[3].append(s3)
            s0 = Us[3] @ s3 + 0.08 * (rng.normal(size=2) + 1j * rng.normal(size=2))
            s0 /= np.linalg.norm(s0)
        P = [np.array(x) for x in trajs]
        pairs = [(P[0][:-1], P[1][:-1]), (P[1][:-1], P[2][:-1]), (P[2][:-1], P[3][:-1]), (P[3][:-1], P[0][1:])]
        U_inf, r2_l, nu_l = [], [], []
        for xu, xv in pairs:
            Tm, r2 = fit_complex_transport(xu, xv)
            pol = polar_decompose_u2(Tm)
            U_inf.append(pol["U"]); r2_l.append(r2); nu_l.append(pol["non_unitarity"])
        inv = sheaf_cycle_invariants(U_inf, r2_l)
        mr2, mnu, l0 = float(np.mean(r2_l)), float(np.mean(nu_l)), inv["lambda0"]
        if mr2 > 0.50 and mnu < 0.30 and l0 > 0.05:
            pass_cnt += 1
        lam0s.append(l0); curvs.append(inv["curvature"]); r2s.append(mr2); nonus.append(mnu)

    res = {
        "final_train_loss": round(float(loss.item()), 6),
        "mean_r2": round(float(np.mean(r2s)), 4),
        "mean_non_unitarity": round(float(np.mean(nonus)), 4),
        "mean_lambda0": round(float(np.mean(lam0s)), 4),
        "mean_curvature": round(float(np.mean(curvs)), 4),
        "pass_3_gates": f"{pass_cnt}/24",
    }
    print(f"  [Coupled U(2) Sheaf Net] R2={res['mean_r2']:.3f} | NonU={res['mean_non_unitarity']:.3f} | lam0={res['mean_lambda0']:.4f} | C={res['mean_curvature']:.3f} | 3-gate={res['pass_3_gates']}")
    return res


# ============================================================================
# EXP 19: Neural Split-Brain Fission (Two Coupled Hemispheres vs. Bridge Weight w_b)
# ============================================================================

def run_exp19(device: str) -> Dict[str, Any]:
    print("\n=== EXP 19: Neural Split-Brain Fission (Two Coupled Hemispheres vs. Bridge w_b) ===")
    # Left hemisphere receives x_L in Z_8, Right hemisphere receives x_R in Z_8.
    # Joint task: Right hemisphere must output (x_L + x_R) mod 8 (requires cross-hemisphere binding!),
    # while Left hemisphere outputs x_L mod 8 (local task).
    # Two 6-node hemispheres (internal weight 1.0) linked by 2 bridge channels scaled by w_bridge in [0, 1].
    torch.manual_seed(42)

    class SplitBrainNet(nn.Module):
        def __init__(self, d: int = 16):
            super().__init__()
            self.emb_l = nn.Embedding(8, d)
            self.emb_r = nn.Embedding(8, d)
            self.W_ll = nn.Linear(d, d)
            self.W_rr = nn.Linear(d, d)
            self.W_lr = nn.Linear(d, d)  # Corpus Callosum L -> R
            self.W_rl = nn.Linear(d, d)  # Corpus Callosum R -> L
            self.head_local = nn.Linear(d, 8)
            self.head_bound = nn.Linear(d, 8)

        def forward(self, xl: torch.Tensor, xr: torch.Tensor, w_bridge: float = 1.0):
            hl = self.emb_l(xl)
            hr = self.emb_r(xr)
            for _ in range(4):
                nl = torch.tanh(self.W_ll(hl) + w_bridge * self.W_rl(hr))
                nr = torch.tanh(self.W_rr(hr) + w_bridge * self.W_lr(hl))
                hl, hr = nl, nr
            return self.head_local(hl), self.head_bound(hr)

    model = SplitBrainNet(d=24).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3)
    rng = np.random.default_rng(19)
    xl_tr = torch.tensor(rng.integers(0, 8, size=2000), device=device)
    xr_tr = torch.tensor(rng.integers(0, 8, size=2000), device=device)
    yb_tr = (xl_tr + xr_tr) % 8

    # Train intact brain (w_bridge = 1.0)
    for _ in range(250):
        opt.zero_grad()
        ll, lb = model(xl_tr, xr_tr, w_bridge=1.0)
        loss = F.cross_entropy(ll, xl_tr) + F.cross_entropy(lb, yb_tr)
        loss.backward()
        opt.step()

    # Sweep Corpus Callosum lesion w_bridge from 1.0 -> 0.0 and compare against exact spectral isolation ratio!
    model.eval()
    xl_te = torch.tensor(rng.integers(0, 8, size=1000), device=device)
    xr_te = torch.tensor(rng.integers(0, 8, size=1000), device=device)
    yb_te = (xl_te + xr_te) % 8

    sweep = []
    # Two K6 hemispheres (vol_int = 30, lambda_2 = 1.2) + 2 bridge edges of weight w_b
    with torch.no_grad():
        for wb in [1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.08, 0.03, 0.0]:
            ll, lb = model(xl_te, xr_te, w_bridge=wb)
            acc_local = float((ll.argmax(-1) == xl_te).float().mean().item())
            acc_bound = float((lb.argmax(-1) == yb_te).float().mean().item())
            cut = 2.0 * wb
            phi = cut / (30.0 + cut) if cut > 0 else 0.0
            iso_ratio = (1.2 / phi) if phi > 0 else float("inf")
            row = {
                "w_bridge": wb,
                "isolation_ratio": round(iso_ratio, 2) if math.isfinite(iso_ratio) else "Inf",
                "local_hemisphere_acc": round(acc_local, 4),
                "cross_hemisphere_bound_acc": round(acc_bound, 4),
            }
            sweep.append(row)
            print(
                f"  w_bridge={wb:4.2f} | lam2/Phi={str(row['isolation_ratio']):>6} | "
                f"LocalAcc={acc_local*100:5.1f}% | BoundAcc={acc_bound*100:5.1f}%"
            )
    return {"sweep": sweep}


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    summary = {
        "device": device,
        "exp16_factorized_z8_d4": run_exp16(device),
        "exp17_continuous_su2": run_exp17(device),
        "exp18_engineered_3gate_holonomy": run_exp18(device),
        "exp19_neural_split_brain": run_exp19(device),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = OUT_DIR / "wave2_exp16_to_19_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Wave 2 Suite A] Completed in {summary['elapsed_sec']}s -> {out_path}")


if __name__ == "__main__":
    main()
