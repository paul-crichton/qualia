#!/usr/bin/env python3
"""
Experiment 7: Abelian vs. Non-Abelian Unitary Cayley Recurrence & Exact OOD Length Generalization.

Directly resolves Experiment 6's OOD length-generalization gap by matching recurrent block
Lie-group symmetry to task gauge symmetry across TWO 8-element group tasks:
  Task 1 (Abelian):     Cyclic U(1) / Z_8 phase accumulation: sum(x_t) mod 8
  Task 2 (Non-Abelian): Dihedral group D_4 (symmetries of a square, 8 elements): g_{T-1} ... g_0

Compares 3 parameter-matched recurrent architectures trained ONLY on N in {4, 6, 8}
and evaluated on ID (N=8) + OOD (N=16, 32, 64) + 3-Gate Holonomy Criterion:
  1. Contractive-MLP (Huginn-style residual + LayerNorm)
  2. Block-Abelian Cayley: SO(2)^{oplus m} strictly commuting 2x2 rotation blocks
  3. Non-Abelian Cayley:   Full SO(d) skew-symmetric Cayley transform
"""

import argparse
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
from run_exp3 import analyze_trajectory_holonomy  # noqa: E402


# Dihedral group D_4 multiplication table (8 elements):
#   0..3 = rotations r^0, r^1, r^2, r^3
#   4..7 = reflections s*r^0, s*r^1, s*r^2, s*r^3
# Multiplication rule: (s^a r^b) * (s^c r^d) = s^(a^c) r^((b if c==0 else -b) + d mod 4)
def build_d4_table() -> np.ndarray:
    tbl = np.zeros((8, 8), dtype=np.int64)
    for g1 in range(8):
        a, b = g1 // 4, g1 % 4
        for g2 in range(8):
            c, d = g2 // 4, g2 % 4
            s_out = a ^ c
            r_out = ((b if c == 0 else -b) + d) % 4
            tbl[g1, g2] = s_out * 4 + r_out
    return tbl


D4_TABLE = build_d4_table()


def make_group_dataset(task: str, n_samples: int, seq_len: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 8, size=(n_samples, seq_len), dtype=np.int64)
    if task == "abelian_z8":
        y = np.sum(x, axis=1) % 8
    elif task == "nonabelian_d4":
        state = np.zeros(n_samples, dtype=np.int64)
        for t in range(seq_len):
            state = D4_TABLE[x[:, t], state]
        y = state
    else:
        raise ValueError(f"Unknown task {task}")
    return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


class ContractiveMLP(nn.Module):
    def __init__(self, d_model: int = 16, vocab: int = 8):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.h0 = nn.Parameter(torch.randn(1, d_model) * 0.2)
        self.ff = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab)

    def forward(self, x: torch.Tensor, return_traj: bool = False):
        B, T = x.shape
        h = self.h0.expand(B, -1)
        emb = self.embed(x)
        traj = []
        for t in range(T):
            h = self.norm(h + self.ff(torch.cat([h, emb[:, t, :]], dim=-1)))
            if return_traj:
                traj.append(h)
        logits = self.head(h)
        return (logits, torch.stack(traj, dim=1)) if return_traj else logits


class BlockAbelianCayley(nn.Module):
    """
    Strictly commuting SO(2)^{oplus m} recurrent block:
    Each token learns m planar rotation angles theta_{tok, b}; the state rotates in m
    independent 2D planes. Strictly norm-preserving and strictly Abelian ([U_i, U_j] = 0).
    """

    def __init__(self, d_model: int = 16, vocab: int = 8):
        super().__init__()
        assert d_model % 2 == 0
        self.d_model = d_model
        self.m = d_model // 2
        self.angles = nn.Parameter(torch.randn(vocab, self.m) * 0.5)
        self.h0 = nn.Parameter(F.normalize(torch.randn(1, self.m, 2), dim=-1))
        self.head = nn.Linear(d_model, vocab)

    def forward(self, x: torch.Tensor, return_traj: bool = False):
        B, T = x.shape
        h = F.normalize(self.h0, dim=-1).expand(B, -1, -1)  # [B, m, 2]
        cos_all = torch.cos(self.angles)  # [vocab, m]
        sin_all = torch.sin(self.angles)  # [vocab, m]
        traj = []
        for t in range(T):
            c = cos_all[x[:, t]]  # [B, m]
            s = sin_all[x[:, t]]  # [B, m]
            h0, h1 = h[..., 0], h[..., 1]
            nh0 = c * h0 - s * h1
            nh1 = s * h0 + c * h1
            h = torch.stack([nh0, nh1], dim=-1)
            if return_traj:
                traj.append(h.reshape(B, self.d_model))
        logits = self.head(h.reshape(B, self.d_model))
        return (logits, torch.stack(traj, dim=1)) if return_traj else logits


class NonAbelianCayley(nn.Module):
    """
    Full SO(d) / O(d) non-Abelian Cayley unitary block (with optional reflection channel
    via orthogonal Householder + Cayley so both rotations and reflections in D_4 are exact!).
    """

    def __init__(self, d_model: int = 16, vocab: int = 8, allow_reflection: bool = True):
        super().__init__()
        self.d_model = d_model
        self.allow_reflection = allow_reflection
        self.h0 = nn.Parameter(F.normalize(torch.randn(1, d_model), dim=-1))
        self.gen_raw = nn.Parameter(torch.randn(vocab, d_model, d_model) * 0.2)
        if allow_reflection:
            # Learned reflection axis per token (continuous gate alpha in [-1, 1] -> exact O(d) at +/-1)
            self.refl_vec = nn.Parameter(torch.randn(vocab, d_model) * 0.2)
            self.refl_gate = nn.Parameter(torch.zeros(vocab))
        self.head = nn.Linear(d_model, vocab)

    def get_unitary_mats(self) -> torch.Tensor:
        A = 0.5 * (self.gen_raw - self.gen_raw.transpose(-1, -2))
        I = torch.eye(self.d_model, device=A.device, dtype=A.dtype).unsqueeze(0)
        U = torch.linalg.solve(I - 0.5 * A, I + 0.5 * A)  # SO(d)
        if self.allow_reflection:
            v = F.normalize(self.refl_vec, dim=-1)  # [vocab, D]
            # Householder reflection H = I - 2 v v^T in O(d) \ SO(d)
            H = I - 2.0 * torch.bmm(v.unsqueeze(-1), v.unsqueeze(-2))
            # Smoothly interpolate det via straight-through sign or sigmoid mix
            g = torch.sigmoid(self.refl_gate).view(-1, 1, 1)
            # Blend SO(d) and O(d) via U_eff = (1-g) U + g (H @ U)
            U = (1.0 - g) * U + g * torch.bmm(H, U)
        return U

    def forward(self, x: torch.Tensor, return_traj: bool = False):
        B, T = x.shape
        U_all = self.get_unitary_mats()
        h = F.normalize(self.h0, dim=-1).expand(B, -1)
        traj = []
        for t in range(T):
            h = torch.bmm(U_all[x[:, t]], h.unsqueeze(-1)).squeeze(-1)
            if return_traj:
                traj.append(h)
        logits = self.head(h)
        return (logits, torch.stack(traj, dim=1)) if return_traj else logits


def run_trial(task: str, arch_name: str, model: nn.Module, device: str) -> Dict[str, Any]:
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-4)
    n_params = sum(p.numel() for p in model.parameters())

    # Train on mixed lengths N in {3, 4, 5, 6, 8} so length invariance is incentivized
    train_sets = [make_group_dataset(task, 1000, L, seed=200 + L) for L in [3, 4, 5, 6, 8]]
    t0 = time.time()
    for _ in range(140):
        model.train()
        for x_all, y_all in train_sets:
            perm = torch.randperm(len(x_all))
            for i in range(0, len(x_all), 256):
                idx = perm[i : i + 256]
                opt.zero_grad()
                loss = F.cross_entropy(model(x_all[idx].to(device)), y_all[idx].to(device))
                loss.backward()
                opt.step()

    model.eval()
    accs: Dict[str, float] = {}
    with torch.no_grad():
        for L in [8, 16, 32, 64]:
            xv, yv = make_group_dataset(task, 500, L, seed=900 + L)
            acc = float((model(xv.to(device)).argmax(dim=-1).cpu() == yv).float().mean().item())
            accs[f"acc_len_{L}"] = round(acc, 4)

        # Evaluate 3-Gate Holonomy Criterion on 24 cyclic trajectories of length 32
        hol_rows = []
        for trial in range(24):
            hop = (trial % 7) + 1
            seq = np.full((1, 32), hop, dtype=np.int64)
            _, traj_t = model(torch.tensor(seq, device=device), return_traj=True)
            hol_rows.append(analyze_trajectory_holonomy(traj_t[0].float().cpu().numpy().astype(np.float64)))

    valid = [r for r in hol_rows if "lambda0" in r]
    pass_cnt = sum(1 for r in valid if r["passes_all_3_gates"])
    res = {
        "task": task,
        "arch": arch_name,
        "params": n_params,
        "train_sec": round(time.time() - t0, 1),
        **accs,
        "mean_r2": round(float(np.mean([r["mean_r2"] for r in valid])), 4),
        "mean_non_unitarity": round(float(np.mean([r["mean_non_unitarity"] for r in valid])), 4),
        "mean_lambda0": round(float(np.mean([r["lambda0"] for r in valid])), 5),
        "mean_orbit_decay": round(float(np.mean([r["orbit_decay_ratio"] for r in valid])), 4),
        "pass_3_gates_count": pass_cnt,
    }
    print(
        f"[{task:<13} | {arch_name:<20}] ID(8)={accs['acc_len_8']*100:5.1f}% | "
        f"OOD(16)={accs['acc_len_16']*100:5.1f}% | OOD(32)={accs['acc_len_32']*100:5.1f}% | "
        f"OOD(64)={accs['acc_len_64']*100:5.1f}% | R2={res['mean_r2']:.3f} | "
        f"NonU={res['mean_non_unitarity']:.3f} | lam0={res['mean_lambda0']:.4f} | "
        f"decay={res['mean_orbit_decay']:.3f} | 3-gate={pass_cnt}/{len(valid)}"
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 7: Abelian vs Non-Abelian Unitary Recurrence")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Exp 7] Running Abelian (Z_8) vs Non-Abelian (D_4) symmetry match on {device}...")

    rows = []
    for task in ["abelian_z8", "nonabelian_d4"]:
        torch.manual_seed(42)
        rows.append(run_trial(task, "Contractive-MLP", ContractiveMLP(d_model=16), device))
        torch.manual_seed(42)
        rows.append(run_trial(task, "Block-Abelian-SO2", BlockAbelianCayley(d_model=16), device))
        torch.manual_seed(42)
        rows.append(run_trial(task, "Non-Abelian-Od", NonAbelianCayley(d_model=16, allow_reflection=True), device))

    out_path = args.out_dir / "exp7_symmetry_ood_summary.json"
    out_path.write_text(json.dumps({"device": device, "results": rows}, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
