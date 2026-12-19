#!/usr/bin/env python3
"""
Experiment 6 (Follow-Up to Exp. 3): Contractive vs. Unitary (Cayley Skew-Symmetric)
Recurrent-Depth Models on Cyclic U(1) Gauge Accumulation.

Directly tests the architectural prediction from Experiment 3 (where Huginn-3.5B collapsed
to a contractive fixed-point attractor with orbit_decay=0.034 and 0/24 3-gate holonomy):

  Model A (Contractive Baseline — Huginn-style):
      h_{k+1} = LayerNorm(h_k + MLP(h_k + x_k))
  Model B (Unitary / Skew-Hermitian Cayley Block — SheafMind architecture):
      A_k = (W(x_k) - W(x_k)^T) / 2   (strictly skew-symmetric generator)
      h_{k+1} = (I - 0.5 A_k)^{-1} (I + 0.5 A_k) h_k   (exact orthogonal/unitary transport!)

Task:
  Cyclic U(1) holonomy / phase accumulation: given a sequence of N discrete phase hops
  k_j in {-3..4} (multiples of pi/4), compute the exact wrapped net phase sum (mod 8)
  and Wilson loop curvature C_gamma.
  - Train on N in {4, 6, 8} (2,400 samples)
  - Evaluate In-Distribution (N = 8) AND Out-of-Distribution length generalization (N = 16, 32!)
  - Measure our exact pre-registered 3-Gate Holonomy Criterion on the hidden trajectory {h_k}!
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


def make_dataset(
    n_samples: int,
    seq_len: int,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate cyclic U(1) phase accumulation sequences of length seq_len.
    Tokens are discrete phase hops in {0..7} representing k_j * (pi/4) mod 2*pi.
    Target is exact net phase sum (sum(k_j) mod 8) in {0..7}.
    """
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 8, size=(n_samples, seq_len), dtype=np.int64)
    y = np.sum(x, axis=1) % 8
    return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


class ContractiveRecurrentModel(nn.Module):
    """Huginn-style unconstrained residual + LayerNorm recurrent block."""

    def __init__(self, d_model: int = 64, vocab: int = 8):
        super().__init__()
        self.d_model = d_model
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
        emb = self.embed(x)  # [B, T, D]
        traj = []
        for t in range(T):
            inp = torch.cat([h, emb[:, t, :]], dim=-1)
            h = self.norm(h + self.ff(inp))
            if return_traj:
                traj.append(h)
        logits = self.head(h)
        if return_traj:
            return logits, torch.stack(traj, dim=1)  # [B, T, D]
        return logits


class UnitaryCayleyRecurrentModel(nn.Module):
    """
    SheafMind Unitary / Skew-Symmetric Cayley Recurrent Block:
    Each token selects a learned skew-symmetric generator A(token) = W - W^T,
    and transports the hidden state via the exact Cayley orthogonal/unitary map:
        h_{t+1} = (I - 0.5 A)^{-1} (I + 0.5 A) h_t
    Strict norm preservation ||h_{t+1}|| = ||h_t|| -> zero contractive collapse!
    """

    def __init__(self, d_model: int = 64, vocab: int = 8):
        super().__init__()
        self.d_model = d_model
        self.vocab = vocab
        self.h0 = nn.Parameter(F.normalize(torch.randn(1, d_model), dim=-1))
        # Per-token skew-symmetric generator parameters (low-rank / block-skew for speed & elegance)
        # Full d_model x d_model skew generator per token (8 * 64 * 64 = 32k params, comparable to MLP!)
        self.gen_raw = nn.Parameter(torch.randn(vocab, d_model, d_model) * 0.15)
        self.head = nn.Linear(d_model, vocab)

    def get_unitary_mats(self) -> torch.Tensor:
        # Antisymmetrize: A = 0.5 * (W - W^T)
        A = 0.5 * (self.gen_raw - self.gen_raw.transpose(-1, -2))
        I = torch.eye(self.d_model, device=A.device, dtype=A.dtype).unsqueeze(0)
        # Cayley transform: U = (I - 0.5 A)^{-1} (I + 0.5 A)  in SO(d_model)
        U = torch.linalg.solve(I - 0.5 * A, I + 0.5 * A)
        return U  # [vocab, D, D]

    def forward(self, x: torch.Tensor, return_traj: bool = False):
        B, T = x.shape
        U_all = self.get_unitary_mats()  # [vocab, D, D]
        h = F.normalize(self.h0, dim=-1).expand(B, -1)  # [B, D]
        traj = []
        for t in range(T):
            Ut = U_all[x[:, t]]  # [B, D, D]
            h = torch.bmm(Ut, h.unsqueeze(-1)).squeeze(-1)
            if return_traj:
                traj.append(h)
        logits = self.head(h)
        if return_traj:
            return logits, torch.stack(traj, dim=1)  # [B, T, D]
        return logits


def train_and_eval(
    model: nn.Module,
    name: str,
    device: str = "cuda",
    epochs: int = 35,
    lr: float = 3e-3,
) -> Dict[str, Any]:
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n_params = sum(p.numel() for p in model.parameters())

    # Train on mixed sequence lengths N in {4, 6, 8}
    train_sets = [make_dataset(1200, L, seed=100 + L) for L in [4, 6, 8]]
    t0 = time.time()
    batch_size = 128

    for ep in range(epochs):
        model.train()
        for x_all, y_all in train_sets:
            perm = torch.randperm(len(x_all))
            for i in range(0, len(x_all), batch_size):
                idx = perm[i : i + batch_size]
                xb = x_all[idx].to(device)
                yb = y_all[idx].to(device)
                opt.zero_grad()
                loss = F.cross_entropy(model(xb), yb)
                loss.backward()
                opt.step()

    train_sec = round(time.time() - t0, 1)
    model.eval()

    # Evaluate In-Distribution (N=8) and OOD Length Generalization (N=16, N=32)
    accs: Dict[str, float] = {}
    with torch.no_grad():
        for L in [8, 16, 32]:
            xv, yv = make_dataset(500, L, seed=900 + L)
            logits = model(xv.to(device))
            acc = float((logits.argmax(dim=-1).cpu() == yv).float().mean().item())
            accs[f"acc_len_{L}"] = round(acc, 4)

        # Probe 3-gate holonomy on 24 cyclic trajectories of length K=32
        # Use structured cyclic hop sequences (e.g., constant hop k_j = 1 or alternating [1, 2])
        # so any genuine rotational geometry is cleanly exposed across 8 full 4-step turns!
        hol_rows = []
        rng = np.random.default_rng(777)
        for trial in range(24):
            hop = (trial % 7) + 1  # non-trivial hop 1..7 (so net rotation != 0)
            seq = np.full((1, 32), hop, dtype=np.int64)
            # Add occasional jitter on half the trials to test robustness
            if trial >= 12:
                seq[0, ::4] = (hop + int(rng.integers(1, 3))) % 8
            _, traj_t = model(torch.tensor(seq, device=device), return_traj=True)
            traj_np = traj_t[0].float().cpu().numpy().astype(np.float64)
            hol_rows.append(analyze_trajectory_holonomy(traj_np))

    valid = [r for r in hol_rows if "lambda0" in r]
    pass_cnt = sum(1 for r in valid if r["passes_all_3_gates"])
    res = {
        "model": name,
        "params": n_params,
        "train_sec": train_sec,
        **accs,
        "mean_r2": round(float(np.mean([r["mean_r2"] for r in valid])), 4),
        "mean_non_unitarity": round(float(np.mean([r["mean_non_unitarity"] for r in valid])), 4),
        "mean_lambda0": round(float(np.mean([r["lambda0"] for r in valid])), 5),
        "mean_curvature": round(float(np.mean([r["curvature"] for r in valid])), 4),
        "mean_orbit_decay": round(float(np.mean([r["orbit_decay_ratio"] for r in valid])), 4),
        "pass_3_gates_count": pass_cnt,
        "pass_3_gates_rate": round(pass_cnt / max(1, len(valid)), 4),
    }
    print(
        f"[{name:<26}] params={n_params:>6} | ID(8)={accs['acc_len_8']*100:5.1f}% | "
        f"OOD(16)={accs['acc_len_16']*100:5.1f}% | OOD(32)={accs['acc_len_32']*100:5.1f}% | "
        f"R2={res['mean_r2']:.3f} | NonU={res['mean_non_unitarity']:.3f} | "
        f"lam0={res['mean_lambda0']:.4f} | decay={res['mean_orbit_decay']:.3f} | "
        f"3-gate={pass_cnt}/{len(valid)}"
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 6: Unitary Cayley vs Contractive Recurrence")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Exp 6] Running on {device}...")

    res_contractive = train_and_eval(ContractiveRecurrentModel(d_model=16), "Contractive-MLP (Huginn)", device=device, epochs=120, lr=5e-3)
    res_unitary = train_and_eval(UnitaryCayleyRecurrentModel(d_model=16), "Unitary-Cayley (SheafMind)", device=device, epochs=120, lr=5e-3)

    summary = {
        "device": device,
        "contractive_baseline": res_contractive,
        "unitary_cayley_sheafmind": res_unitary,
    }
    out_path = args.out_dir / "exp6_unitary_vs_contractive.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
