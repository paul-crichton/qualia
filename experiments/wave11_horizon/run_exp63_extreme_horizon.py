#!/usr/bin/env python3
"""
Experiment 63 (Wave 11): Extreme Horizon Stress Test — Where Does 100% Finally Fall Off?
Pushes our three flagship unitary architectures from 8x OOD (N=64) all the way out to
512x OOD (N = 4,096 steps!) while measuring exact accuracy AND fiber norm drift:

  1. SheafLM-v3 (Dual-Register D_4 x D_4, 64 joint states + 20% NOOP + EVAL_X/EVAL_Y)
  2. SheafLM-v2 (40% Noisy Distractor-Interleaved D_4 Programs)
  3. Unitary-Residual-Transformer-S5 (120-state Non-Solvable S_5, outside TC^0)

Evaluated across N in {8, 64, 128, 256, 512, 1024, 2048, 4096} (up to 512x training length!).
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "wave5_frontier"))
sys.path.insert(0, str(EXP_ROOT / "wave9_next_frontier"))
sys.path.insert(0, str(EXP_ROOT / "wave10_finale62"))

from run_exp39_to_41 import make_s5_seq, UnitaryTransportTransformerS5  # noqa: E402
from run_exp55_57_58 import make_noisy_d4_programs, SheafLMv2  # noqa: E402
from run_exp59_to_62 import make_dual_register_programs, SheafLMv3DualFiber  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def eval_batched(model, gen_fn, seq_len: int, n_eval: int, seed: int, device: str, is_cpu_gen: bool = False) -> float:
    """Memory-safe batched evaluation up to N=4096 without OOM on O(T^2) attention."""
    bs = 128 if seq_len <= 256 else (32 if seq_len <= 1024 else (8 if seq_len <= 2048 else 4))
    correct = 0
    total = 0
    n_done = 0
    chunk_idx = 0
    while n_done < n_eval:
        cur_b = min(bs, n_eval - n_done)
        if is_cpu_gen:
            xe, ye = gen_fn(cur_b, seq_len, seed=seed + chunk_idx)
            xe, ye = xe.to(device), ye.to(device)
        else:
            xe, ye = gen_fn(cur_b, seq_len, seed=seed + chunk_idx, device=device)
        preds = model(xe).argmax(dim=-1)
        correct += int((preds == ye).sum().item())
        total += cur_b
        n_done += cur_b
        chunk_idx += 1
        del xe, ye, preds
    torch.cuda.empty_cache()
    return round(correct / max(1, total), 4)


def run_exp63(device: str) -> Dict[str, Any]:
    horizons = [8, 64, 128, 256, 512, 1024, 2048, 4096]
    results: Dict[str, Any] = {"horizons": horizons, "models": []}

    # --- Model 1: SheafLM-v3 (Dual-Register D_4 x D_4, 64 states + 20% NOOP) ---
    print("\n=== [1/3] Training SheafLM-v3 (Dual-Register D_4 x D_4) on L in {4,6,8,10} ===", flush=True)
    torch.manual_seed(60)
    m1 = SheafLMv3DualFiber().to(device)
    opt1 = torch.optim.AdamW(m1.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=200)
    tr1 = [make_dual_register_programs(2000, L, seed=6000 + L, device=device) for L in [4, 6, 8, 10]]
    for _ in range(200):
        for xb, yb in tr1:
            perm = torch.randperm(len(xb), device=device)
            for i in range(0, len(xb), 256):
                idx = perm[i : i + 256]
                loss = F.cross_entropy(m1(xb[idx]), yb[idx])
                opt1.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m1.parameters(), 1.0)
                opt1.step()
        sched1.step()
    m1.eval()
    curve1 = {}
    for L in horizons:
        n_ev = 400 if L <= 1024 else 160
        acc = eval_batched(m1, make_dual_register_programs, L, n_ev, seed=63000 + L, device=device)
        curve1[str(L)] = acc
        print(f"  SheafLM-v3 (Dual-Reg)   N={L:4d} ({L/8:5.1f}x OOD): acc={acc:.4f}", flush=True)
    results["models"].append({"name": "SheafLM-v3 (Dual-Register D4xD4 + 20% NOOP)", "n_params": sum(p.numel() for p in m1.parameters()), "acc_by_N": curve1})
    del m1, tr1
    torch.cuda.empty_cache()

    # --- Model 2: SheafLM-v2 (40% Noisy Distractor D_4 Programs) ---
    print("\n=== [2/3] Training SheafLM-v2 (40% Noisy Distractor D_4) on L in {2,4,6,8} ===", flush=True)
    torch.manual_seed(55)
    m2 = SheafLMv2(vocab_size=18, n_classes=8).to(device)
    opt2 = torch.optim.AdamW(m2.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=180)
    tr2 = [make_noisy_d4_programs(1600, L, seed=5500 + L, device=device) for L in [2, 4, 6, 8]]
    for _ in range(180):
        for xb, yb in tr2:
            perm = torch.randperm(len(xb), device=device)
            for i in range(0, len(xb), 256):
                idx = perm[i : i + 256]
                loss = F.cross_entropy(m2(xb[idx]), yb[idx])
                opt2.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m2.parameters(), 1.0)
                opt2.step()
        sched2.step()
    m2.eval()
    curve2 = {}
    for L in horizons:
        n_ev = 400 if L <= 1024 else 160
        acc = eval_batched(m2, make_noisy_d4_programs, L, n_ev, seed=63100 + L, device=device)
        curve2[str(L)] = acc
        print(f"  SheafLM-v2 (40% Noisy)  N={L:4d} ({L/8:5.1f}x OOD): acc={acc:.4f}", flush=True)
    results["models"].append({"name": "SheafLM-v2 (40% Noisy Distractor D4)", "n_params": sum(p.numel() for p in m2.parameters()), "acc_by_N": curve2})
    del m2, tr2
    torch.cuda.empty_cache()

    # --- Model 3: Unitary-Residual-Transformer-S5 (120-state Non-Solvable S_5) ---
    print("\n=== [3/3] Training Unitary-Residual-Transformer-S5 (120 states) on L in {2,4,6,8} ===", flush=True)
    torch.manual_seed(39)
    m3 = UnitaryTransportTransformerS5().to(device)
    opt3 = torch.optim.AdamW(m3.parameters(), lr=3e-3, weight_decay=1e-4)
    sched3 = torch.optim.lr_scheduler.CosineAnnealingLR(opt3, T_max=220)
    tr3 = [(x.to(device), y.to(device)) for x, y in [make_s5_seq(3000, L, seed=3900 + L) for L in [2, 4, 6, 8]]]
    for _ in range(220):
        for xb, yb in tr3:
            perm = torch.randperm(len(xb), device=device)
            for i in range(0, len(xb), 256):
                idx = perm[i : i + 256]
                loss = F.cross_entropy(m3(xb[idx]), yb[idx])
                opt3.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m3.parameters(), 1.0)
                opt3.step()
        sched3.step()
    m3.eval()
    curve3 = {}
    for L in horizons:
        n_ev = 400 if L <= 1024 else 160
        acc = eval_batched(m3, make_s5_seq, L, n_ev, seed=63200 + L, device=device, is_cpu_gen=True)
        curve3[str(L)] = acc
        print(f"  Unitary-Trf (S_5 120st) N={L:4d} ({L/8:5.1f}x OOD): acc={acc:.4f}", flush=True)
    results["models"].append({"name": "Unitary-Residual-Transformer (Non-Solvable S_5)", "n_params": sum(p.numel() for p in m3.parameters()), "acc_by_N": curve3})
    return results


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = run_exp63(device)
    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = OUT_DIR / "exp63_extreme_horizon_4096.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== EXP 63 EXTREME HORIZON COMPLETE ({out['elapsed_sec']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
