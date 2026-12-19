#!/usr/bin/env python3
"""
Experiment 13: Hybrid Gauge-Decomposed Unitary Block (Abelian SO(2) + Non-Abelian O(d))
on Direct-Product Group Composition Z_8 x D_4 (64 States!) & 8x OOD Length Generalization.

Directly extends Experiment 7's double dissociation:
  - Block-Abelian-SO2 nailed Z_8 (99.8% at N=64) but failed D_4 (18.8%)
  - Non-Abelian-Od nailed D_4 (98.2% at N=64) but degraded on Z_8 at N=64 (38.0%)

Tests whether a Hybrid Gauge-Decomposed Block (parallel commuting SO(2)^m channel +
non-Abelian O(d) channel) achieves near-100% OOD(64) on ALL THREE tasks:
  1. Abelian Z_8 (8 states)
  2. Non-Abelian D_4 (8 states)
  3. Direct-Product Group Z_8 x D_4 (64 joint states!)
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "exp7_abelian_vs_nonabelian"))
from run_exp7 import (  # noqa: E402
    BlockAbelianCayley,
    ContractiveMLP,
    D4_TABLE,
    NonAbelianCayley,
    make_group_dataset,
)


def make_product_dataset(n_samples: int, seq_len: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Direct product group Z_8 x D_4: 64 possible joint tokens & 64 joint states."""
    rng = np.random.default_rng(seed)
    z_tok = rng.integers(0, 8, size=(n_samples, seq_len), dtype=np.int64)
    d_tok = rng.integers(0, 8, size=(n_samples, seq_len), dtype=np.int64)
    x = z_tok * 8 + d_tok  # token in [0..63]

    z_out = np.sum(z_tok, axis=1) % 8
    d_state = np.zeros(n_samples, dtype=np.int64)
    for t in range(seq_len):
        d_state = D4_TABLE[d_tok[:, t], d_state]
    y = z_out * 8 + d_state  # target in [0..63]
    return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


class HybridSheafGaugeBlock(nn.Module):
    """
    Parallel direct-sum Lie-group recurrent block:
      - Subspace 1 (d_ab): Strictly Abelian SO(2)^{oplus (d_ab/2)} planar rotations
      - Subspace 2 (d_na): Full Non-Abelian O(d_na) Cayley + Householder orthogonal transport
    Concatenated state [h_ab, h_na] preserves exact norm on both fibers simultaneously.
    """

    def __init__(self, d_ab: int = 12, d_na: int = 12, vocab: int = 8):
        super().__init__()
        self.d_ab = d_ab
        self.d_na = d_na
        self.m = d_ab // 2

        # Abelian SO(2)^m fiber
        self.angles = nn.Parameter(torch.randn(vocab, self.m) * 0.5)
        self.h0_ab = nn.Parameter(F.normalize(torch.randn(1, self.m, 2), dim=-1))

        # Non-Abelian O(d_na) fiber
        self.gen_raw = nn.Parameter(torch.randn(vocab, d_na, d_na) * 0.2)
        self.refl_vec = nn.Parameter(torch.randn(vocab, d_na) * 0.2)
        self.refl_gate = nn.Parameter(torch.zeros(vocab))
        self.h0_na = nn.Parameter(F.normalize(torch.randn(1, d_na), dim=-1))

        # Bilinear + linear readout to capture product states cleanly
        self.head = nn.Sequential(
            nn.Linear(d_ab + d_na, 64),
            nn.GELU(),
            nn.Linear(64, vocab),
        )

    def get_na_mats(self) -> torch.Tensor:
        A = 0.5 * (self.gen_raw - self.gen_raw.transpose(-1, -2))
        I = torch.eye(self.d_na, device=A.device, dtype=A.dtype).unsqueeze(0)
        U = torch.linalg.solve(I - 0.5 * A, I + 0.5 * A)
        v = F.normalize(self.refl_vec, dim=-1)
        H = I - 2.0 * torch.bmm(v.unsqueeze(-1), v.unsqueeze(-2))
        g = torch.sigmoid(self.refl_gate).view(-1, 1, 1)
        return (1.0 - g) * U + g * torch.bmm(H, U)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        h_ab = F.normalize(self.h0_ab, dim=-1).expand(B, -1, -1)
        h_na = F.normalize(self.h0_na, dim=-1).expand(B, -1)
        cos_all = torch.cos(self.angles)
        sin_all = torch.sin(self.angles)
        U_na = self.get_na_mats()

        for t in range(T):
            tok = x[:, t]
            c, s = cos_all[tok], sin_all[tok]
            h0, h1 = h_ab[..., 0], h_ab[..., 1]
            h_ab = torch.stack([c * h0 - s * h1, s * h0 + c * h1], dim=-1)
            h_na = torch.bmm(U_na[tok], h_na.unsqueeze(-1)).squeeze(-1)

        feat = torch.cat([h_ab.reshape(B, self.d_ab), h_na], dim=-1)
        return self.head(feat)


def eval_arch(task: str, arch_name: str, model: nn.Module, vocab: int, device: str, epochs: int = 150) -> Dict[str, Any]:
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-4)
    n_params = sum(p.numel() for p in model.parameters())

    def get_ds(n: int, L: int, seed: int):
        if task == "product_z8_d4":
            return make_product_dataset(n, L, seed)
        return make_group_dataset(task, n, L, seed)

    n_train = 2000 if vocab == 64 else 1000
    train_sets = [get_ds(n_train, L, seed=300 + L) for L in [3, 4, 5, 6, 8]]
    t0 = time.time()
    for _ in range(epochs):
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
            xv, yv = get_ds(500, L, seed=900 + L)
            acc = float((model(xv.to(device)).argmax(dim=-1).cpu() == yv).float().mean().item())
            accs[f"acc_len_{L}"] = round(acc, 4)

    row = {
        "task": task,
        "arch": arch_name,
        "vocab": vocab,
        "params": n_params,
        "train_sec": round(time.time() - t0, 1),
        **accs,
    }
    print(
        f"[{task:<13} | {arch_name:<18}] ID(8)={accs['acc_len_8']*100:5.1f}% | "
        f"OOD(16)={accs['acc_len_16']*100:5.1f}% | OOD(32)={accs['acc_len_32']*100:5.1f}% | "
        f"OOD(64)={accs['acc_len_64']*100:5.1f}%"
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 13: Hybrid Sheaf-Gauge Block on Z_8, D_4, and Z_8 x D_4")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Exp 13] Running Hybrid Sheaf-Gauge Block benchmark on {device}...")

    rows = []
    for task, vocab in [("abelian_z8", 8), ("nonabelian_d4", 8), ("product_z8_d4", 64)]:
        torch.manual_seed(42)
        rows.append(eval_arch(task, "Contractive-MLP", ContractiveMLP(d_model=24, vocab=vocab), vocab, device))
        torch.manual_seed(42)
        rows.append(eval_arch(task, "Block-Abelian-SO2", BlockAbelianCayley(d_model=24, vocab=vocab), vocab, device))
        torch.manual_seed(42)
        rows.append(eval_arch(task, "Non-Abelian-Od", NonAbelianCayley(d_model=24, vocab=vocab, allow_reflection=True), vocab, device))
        torch.manual_seed(42)
        rows.append(eval_arch(task, "Hybrid-Sheaf-Gauge", HybridSheafGaugeBlock(d_ab=12, d_na=12, vocab=vocab), vocab, device))

    out_path = args.out_dir / "exp13_hybrid_gauge_summary.json"
    out_path.write_text(json.dumps({"device": device, "results": rows}, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
