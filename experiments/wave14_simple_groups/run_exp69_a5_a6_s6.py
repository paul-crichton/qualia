#!/usr/bin/env python3
"""
Experiment 69 (Wave 14): Non-Abelian Simple & High-Order Group Scaling Ladder
  - A_5 (60 states): Smallest non-Abelian SIMPLE group; NC^1-complete via Barrington's Theorem!
  - A_6 (360 states): Second-smallest non-Abelian SIMPLE group (3x larger than S_5).
  - S_6 (720 states): 6x larger than S_5 (unique symmetric group with an outer automorphism!).

All three trained ONLY on short sequences (N <= 8 for A_5; N <= 10 for A_6, S_6) using
Exact MatrixExp-SO(d) SheafLM-v4.5 + Stage-2 Precision Polish, then tested cold all the way
to N = 8,192 (819x - 1,024x OOD!) with exact orthogonality & RMS path-spread telemetry.
"""

import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "wave12_exact_horizon"))
sys.path.insert(0, str(EXP_ROOT / "wave13_matrixexp_llm3d"))

from run_exp64_to_66 import StandardMiniGPT  # noqa: E402
from run_exp67_68 import SheafLMv45Single, eval_horizon, train_precision_polish  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# Exact Permutation Group Table Builders (A_5, A_6, S_6)
# ============================================================================

def perm_parity(p: Tuple[int, ...]) -> int:
    """Return 0 for even permutation, 1 for odd permutation."""
    inv = 0
    n = len(p)
    for i in range(n):
        for j in range(i + 1, n):
            if p[i] > p[j]:
                inv += 1
    return inv % 2


def compose_perm(p: Tuple[int, ...], q: Tuple[int, ...]) -> Tuple[int, ...]:
    return tuple(p[q[i]] for i in range(len(p)))


def build_group_table(n: int, even_only: bool, gens: List[Tuple[int, ...]]) -> Tuple[np.ndarray, int]:
    elems = [p for p in itertools.permutations(range(n)) if (not even_only) or perm_parity(p) == 0]
    to_idx = {p: i for i, p in enumerate(elems)}
    table = np.zeros((len(gens), len(elems)), dtype=np.int64)
    for gi, g in enumerate(gens):
        assert g in to_idx, f"Generator {g} not in group!"
        for si, s in enumerate(elems):
            table[gi, si] = to_idx[compose_perm(g, s)]
    return table, len(elems)


def make_group_gen_fn(table: np.ndarray):
    n_gens = table.shape[0]

    def gen_fn(n_samples: int, seq_len: int, seed: int):
        rng = np.random.default_rng(seed)
        toks = rng.integers(0, n_gens, size=(n_samples, seq_len), dtype=np.int64)
        state = np.zeros(n_samples, dtype=np.int64)
        for t in range(seq_len):
            state = table[toks[:, t], state]
        return torch.tensor(toks, dtype=torch.long), torch.tensor(state, dtype=torch.long)

    return gen_fn


# Generators
A5_GENS = [
    (0, 1, 2, 3, 4),  # e
    (1, 2, 0, 3, 4),  # (0 1 2)
    (0, 2, 3, 1, 4),  # (1 2 3)
    (0, 1, 3, 4, 2),  # (2 3 4)
    (1, 2, 3, 4, 0),  # (0 1 2 3 4)
    (4, 0, 1, 2, 3),  # (0 4 3 2 1)
]

A6_GENS = [
    (0, 1, 2, 3, 4, 5),  # e
    (1, 2, 0, 3, 4, 5),  # (0 1 2)
    (0, 2, 3, 1, 4, 5),  # (1 2 3)
    (0, 1, 3, 4, 2, 5),  # (2 3 4)
    (0, 1, 2, 4, 5, 3),  # (3 4 5)
    (1, 2, 3, 4, 0, 5),  # (0 1 2 3 4)
    (0, 2, 3, 4, 5, 1),  # (1 2 3 4 5)
]

S6_GENS = [
    (0, 1, 2, 3, 4, 5),  # e
    (1, 0, 2, 3, 4, 5),  # (0 1)
    (0, 2, 1, 3, 4, 5),  # (1 2)
    (0, 1, 3, 2, 4, 5),  # (2 3)
    (0, 1, 2, 4, 3, 5),  # (3 4)
    (0, 1, 2, 3, 5, 4),  # (4 5)
    (1, 2, 3, 4, 5, 0),  # (0 1 2 3 4 5)
    (1, 2, 0, 3, 4, 5),  # (0 1 2)
]


def run_exp69(device: str) -> Dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print("EXP 69: Simple & High-Order Group Scaling Ladder (A5, A6, S6 -> N=8,192)", flush=True)
    print("=" * 72, flush=True)
    horizons = [8, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    results: Dict[str, Any] = {"horizons": horizons, "groups": []}

    specs = [
        ("A_5 (Simple, NC^1-Complete, 60 states)", 5, True, A5_GENS, 10, [2, 4, 6, 8], 3000, 140, 200, 6901),
        ("A_6 (Simple, NC^1-Complete, 360 states)", 6, True, A6_GENS, 12, [4, 6, 8, 10], 6000, 160, 220, 6902),
        ("S_6 (Non-Solvable, 720 states)", 6, False, S6_GENS, 14, [4, 6, 8, 10], 8000, 180, 220, 6903),
    ]

    for g_name, n_sym, even_only, gens, d_fib, tr_lens, n_per_len, ep1, ep2, seed in specs:
        table, n_states = build_group_table(n_sym, even_only, gens)
        gen_fn = make_group_gen_fn(table)
        print(f"\n--- {g_name} | |G|={n_states} | vocab={len(gens)} | d_fiber=SO({d_fib}) ---", flush=True)

        # Quick Standard-MiniGPT baseline on A_5 for direct NC^1 contrast
        gpt_res = None
        if n_states == 60:
            torch.manual_seed(seed)
            gpt = StandardMiniGPT(vocab_size=len(gens), n_classes=n_states, d_model=64, n_layers=2).to(device)
            tr_g = [(x.to(device), y.to(device)) for x, y in [gen_fn(n_per_len, L, seed=seed * 10 + L) for L in tr_lens]]
            opt_g = torch.optim.AdamW(gpt.parameters(), lr=2.5e-3, weight_decay=1e-4)
            sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=120)
            for _ in range(120):
                gpt.train()
                for xb, yb in tr_g:
                    perm = torch.randperm(len(xb), device=device)
                    for i in range(0, len(xb), 256):
                        idx = perm[i : i + 256]
                        loss = F.cross_entropy(gpt(xb[idx]), yb[idx])
                        opt_g.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(gpt.parameters(), 1.0)
                        opt_g.step()
                sched_g.step()
            gpt.eval()
            gpt_res = {
                "n_params": sum(p.numel() for p in gpt.parameters()),
                "acc_8": eval_horizon(gpt, gen_fn, 8, 400, seed=seed * 100 + 8, device=device, is_cpu_gen=True),
                "acc_64": eval_horizon(gpt, gen_fn, 64, 400, seed=seed * 100 + 64, device=device, is_cpu_gen=True),
            }
            print(f"  Standard-MiniGPT ({gpt_res['n_params']}p) on A_5: N=8 -> {gpt_res['acc_8']:.4f} | N=64 -> {gpt_res['acc_64']:.4f}", flush=True)
            del gpt, tr_g
            torch.cuda.empty_cache()

        # Train Exact MatrixExp-SO(d_fib) SheafLM-v4.5!
        torch.manual_seed(seed)
        model = SheafLMv45Single(vocab_size=len(gens), n_classes=n_states, d_emb=48, d_fiber=d_fib, use_act_gate=False).to(device)
        tr_buckets = [(x.to(device), y.to(device)) for x, y in [gen_fn(n_per_len, L, seed=seed * 10 + L) for L in tr_lens]]
        rms = train_precision_polish(model, tr_buckets, ep_stage1=ep1, ep_polish=ep2, lr=3.0e-3, device=device)
        orth_err = model.fiber.measure_orth_err(model.tok_emb(torch.arange(len(gens), device=device)))
        n_params = sum(p.numel() for p in model.parameters())

        curve = {}
        max_tr = max(tr_lens)
        for L in horizons:
            n_ev = 400 if L <= 1024 else 160
            curve[str(L)] = eval_horizon(model, gen_fn, L, n_ev, seed=seed * 1000 + L, device=device, is_cpu_gen=True)
            print(f"  MatrixExp-SO({d_fib:2d}) {g_name[:3]} N={L:4d} ({L/max_tr:6.1f}x): acc={curve[str(L)]:.4f}", flush=True)
        print(f"  -> {g_name[:3]} ({n_params}p): RMS spread={rms} | orth_err={orth_err} | chance={1/n_states:.5f}", flush=True)

        row: Dict[str, Any] = {
            "group": g_name,
            "n_states": n_states,
            "chance": round(1.0 / n_states, 5),
            "d_fiber": d_fib,
            "train_max_L": max_tr,
            "n_params": n_params,
            "rms_path_spread": rms,
            "orth_err": orth_err,
            "acc_by_N": curve,
        }
        if gpt_res is not None:
            row["standard_minigpt"] = gpt_res
        results["groups"].append(row)
        del model, tr_buckets
        torch.cuda.empty_cache()

    return results


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = run_exp69(device)
    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = OUT_DIR / "exp69_a5_a6_s6_8192.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== EXP 69 (A5, A6, S6 -> N=8,192) COMPLETE ({out['elapsed_sec']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
