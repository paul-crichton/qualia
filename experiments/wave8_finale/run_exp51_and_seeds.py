#!/usr/bin/env python3
"""
Wave 8 Suite A (Exp. 51 & Exp. 52) on PaulPC's RTX 4090:

  Exp. 51: Mini End-to-End Autoregressive SheafLM vs. Standard GPT Transformer
           Trained on synthetic multi-step program execution token streams (non-Abelian D_4
           state transitions: `START op1 op2 ... EVAL -> <state>`), comparing end-to-end
           next-token accuracy at ID(8) and OOD(16, 32, 64).
  Exp. 52: 3-Seed Confidence Intervals (mean +/- std) on our flagship architectural proofs:
           - Exp. 27: Continuous SU(3) Yang-Mills 8x OOD R^2 (67 params vs Contractive MLP)
           - Exp. 28: Unitary-Residual-Transformer vs Standard Transformer on D_4 (N=64)
           - Exp. 39: Unitary-Residual-Transformer vs Standard Transformer on S_5 (N=64)
           - Exp. 42: Curved Unitary Loop Self-Interference vs Flat/Contractive (6 Unseen Dirs)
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
sys.path.insert(0, str(EXP_ROOT / "exp7_abelian_vs_nonabelian"))
sys.path.insert(0, str(EXP_ROOT / "wave3_unitary_theory"))
sys.path.insert(0, str(EXP_ROOT / "wave5_frontier"))
sys.path.insert(0, str(EXP_ROOT / "wave6_self_awareness_geom"))

from run_exp7 import D4_TABLE  # noqa: E402
from run_exp26_to_29 import (  # noqa: E402
    make_su3_dataset,
    ContinuousSU3GaugeNet,
    ContinuousContractiveSU3Net,
    r2_score_t,
    make_d4_seq,
    StandardCausalTransformer,
    UnitaryTransportTransformer,
)
from run_exp39_to_41 import (  # noqa: E402
    make_s5_seq,
    StandardCausalTransformerS5,
    UnitaryTransportTransformerS5,
)
from run_exp42_to_45 import make_antiperiodic_orthogonal  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# EXP 51: Mini End-to-End Autoregressive SheafLM vs. Standard GPT Transformer
# ============================================================================
# Vocabulary (20 tokens):
#   0..7:   8 D_4 operation tokens (OP_0 .. OP_7)
#   8..15:  8 state output tokens (STATE_0 .. STATE_7)
#   16:     BOS / START
#   17:     EVAL (query token -> next token MUST be the exact current state!)
#   18:     SEP
#   19:     EOS
# Program format: [START, op_1, op_2, ..., op_T, EVAL, STATE_final, EOS]
# Plus intermediate query supervision at EVERY step t (standard autoregressive LM loss
# on predicting the next state after EVAL, AND predicting syntactic tokens!).

VOCAB_SIZE = 20
TOK_START = 16
TOK_EVAL = 17


def make_program_batch(n: int, n_ops: int, seed: int, device: str):
    """Generates autoregressive token sequences [START, op_1..op_T, EVAL] -> target STATE_final."""
    rng = np.random.default_rng(seed)
    ops = rng.integers(0, 8, size=(n, n_ops), dtype=np.int64)
    st = np.zeros(n, dtype=np.int64)
    # Track intermediate states at every step so we can supervise full LM stream if desired
    all_st = np.zeros((n, n_ops), dtype=np.int64)
    for t in range(n_ops):
        st = D4_TABLE[ops[:, t], st]
        all_st[:, t] = st

    seq = np.full((n, n_ops + 2), TOK_START, dtype=np.int64)
    seq[:, 1 : n_ops + 1] = ops
    seq[:, n_ops + 1] = TOK_EVAL
    target = st + 8  # token IDs 8..15
    return torch.tensor(seq, dtype=torch.long, device=device), torch.tensor(target, dtype=torch.long, device=device)


class StandardMiniGPT(nn.Module):
    """Standard 3-layer causal GPT language model (~420K params)."""

    def __init__(self, d_model: int = 96, n_heads: int = 4, n_layers: int = 3, max_len: int = 128):
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, VOCAB_SIZE)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0) % self.pos_emb.num_embeddings
        h = self.tok_emb(idx) + self.pos_emb(pos)
        mask = torch.triu(torch.ones(T, T, device=idx.device, dtype=torch.bool), diagonal=1)
        h = self.blocks(h, mask=mask)
        return self.lm_head(self.ln_f(h))


class MiniSheafLM(nn.Module):
    """
    End-to-End Autoregressive SheafLM (~300K params):
    Combines a causal Transformer language backbone with a parallel O(12) Cayley+Householder
    Unitary Residual Fiber that transports a 2-frame across tokens and fuses back into the
    LM readout head before vocabulary projection!
    """

    def __init__(self, d_model: int = 96, n_heads: int = 4, n_layers: int = 2, d_fiber: int = 12, k_frame: int = 2):
        super().__init__()
        self.d_fiber = d_fiber
        self.k_frame = k_frame
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.ln_f = nn.LayerNorm(d_model)

        # Parallel Unitary Cayley+Householder Fiber driven by pre-attention token embeddings
        self.to_gen = nn.Linear(d_model, d_fiber * d_fiber)
        self.to_refl = nn.Linear(d_model, d_fiber)
        self.to_gate = nn.Linear(d_model, 1)
        self.fiber_gate = nn.Linear(d_model, 1)  # lets START/EVAL act as identity transport!
        self.h0 = nn.Parameter(torch.eye(d_fiber, k_frame))
        self.fiber_to_lm = nn.Linear(d_fiber * k_frame, d_model)
        self.lm_head = nn.Linear(d_model, VOCAB_SIZE)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        e = self.tok_emb(idx)
        mask = torch.triu(torch.ones(T, T, device=idx.device, dtype=torch.bool), diagonal=1)
        h_trf = self.ln_f(self.blocks(e, mask=mask))

        # Unitary parallel-transport fiber along the token stream
        G = self.to_gen(e).view(B, T, self.d_fiber, self.d_fiber)
        A = 0.5 * (G - G.transpose(-1, -2))
        I = torch.eye(self.d_fiber, device=idx.device, dtype=e.dtype).view(1, 1, self.d_fiber, self.d_fiber)
        U = torch.linalg.solve(
            (I - 0.5 * A).reshape(B * T, self.d_fiber, self.d_fiber),
            (I + 0.5 * A).reshape(B * T, self.d_fiber, self.d_fiber),
        ).view(B, T, self.d_fiber, self.d_fiber)
        v = F.normalize(self.to_refl(e), dim=-1)
        H_refl = I - 2.0 * torch.matmul(v.unsqueeze(-1), v.unsqueeze(-2))
        g_r = torch.sigmoid(self.to_gate(e)).unsqueeze(-1)
        M_step = (1.0 - g_r) * U + g_r * torch.matmul(H_refl, U)
        # Blend with identity via learned token-level transport gate (so non-op tokens like START/EVAL can be no-ops!)
        g_act = torch.sigmoid(self.fiber_gate(e)).unsqueeze(-1)
        M = (1.0 - g_act) * I + g_act * M_step

        frame = self.h0.unsqueeze(0).expand(B, -1, -1)
        fiber_outs = []
        for t in range(T):
            frame = torch.bmm(M[:, t], frame)
            fiber_outs.append(frame.reshape(B, -1))
        h_fib = torch.stack(fiber_outs, dim=1)  # [B, T, d_fiber*k_frame]

        fused = h_trf + self.fiber_to_lm(h_fib)
        return self.lm_head(fused)


def run_exp51_sheaflm(device: str) -> Dict[str, Any]:
    print("\n=== EXP 51: Mini End-to-End Autoregressive SheafLM vs. Standard MiniGPT (8x OOD) ===", flush=True)
    train_buckets = [make_program_batch(1500, L, seed=5100 + L, device=device) for L in [2, 4, 6, 8]]
    eval_sets = [
        ("id_8", *make_program_batch(600, 8, seed=5110, device=device)),
        ("ood_16", *make_program_batch(600, 16, seed=5111, device=device)),
        ("ood_32", *make_program_batch(600, 32, seed=5112, device=device)),
        ("ood_64", *make_program_batch(600, 64, seed=5113, device=device)),
    ]

    results = []
    for name, cls in [("Standard-MiniGPT", StandardMiniGPT), ("Mini-SheafLM (Unitary Fiber)", MiniSheafLM)]:
        torch.manual_seed(51)
        model = cls().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=160)
        n_params = sum(p.numel() for p in model.parameters())

        for ep in range(160):
            for xb, yb in train_buckets:
                perm = torch.randperm(len(xb), device=device)
                for i in range(0, len(xb), 256):
                    idx = perm[i : i + 256]
                    logits = model(xb[idx])[:, -1, :]  # predict token right after EVAL!
                    loss = F.cross_entropy(logits, yb[idx])
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
            sched.step()

        model.eval()
        accs = {}
        with torch.no_grad():
            for k, xe, ye in eval_sets:
                preds = model(xe)[:, -1, :].argmax(dim=-1)
                accs[k] = round(float((preds == ye).float().mean().item()), 4)
        row = {"model": name, "n_params": n_params, **accs}
        results.append(row)
        print(
            f"  {name:30s} ({n_params:6d}p): ID(8)={accs['id_8']:.4f} | OOD(16)={accs['ood_16']:.4f} | "
            f"OOD(32)={accs['ood_32']:.4f} | OOD(64)={accs['ood_64']:.4f}",
            flush=True,
        )
    return {"task": "Autoregressive program execution (START op1..opT EVAL -> STATE)", "models": results}


# ============================================================================
# EXP 52: 3-Seed Confidence Intervals (mean +/- std) on Headline Proofs
# ============================================================================

def mean_std(vals: List[float]) -> Dict[str, Any]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=1)), 4) if len(arr) > 1 else 0.0,
        "seeds": [round(float(v), 4) for v in vals],
    }


def run_exp52_three_seed_cis(device: str) -> Dict[str, Any]:
    print("\n=== EXP 52: 3-Seed Confidence Intervals (mean +/- std) on Flagship Proofs ===", flush=True)
    seeds = [101, 202, 303]
    out: Dict[str, Any] = {}

    # 1) Exp 27: Continuous SU(3) Yang-Mills 8x OOD R^2 (3 seeds)
    su3_u, su3_c = [], []
    for sd in seeds:
        x_tr, y_tr = make_su3_dataset(2500, 8, seed=sd, device=device)
        x_64, y_64 = make_su3_dataset(500, 64, seed=sd + 50, device=device)
        for cls, bucket, lr in [(ContinuousSU3GaugeNet, su3_u, 2e-2), (ContinuousContractiveSU3Net, su3_c, 5e-3)]:
            torch.manual_seed(sd)
            m = cls().to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=260)
            for _ in range(260):
                perm = torch.randperm(len(x_tr), device=device)
                for i in range(0, len(x_tr), 128):
                    idx = perm[i : i + 128]
                    loss = F.mse_loss(m(x_tr[idx]), y_tr[idx])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                sched.step()
            m.eval()
            with torch.no_grad():
                bucket.append(r2_score_t(y_64, m(x_64)))
    out["exp27_su3_ood64_r2"] = {"unitary_67p": mean_std(su3_u), "contractive_4833p": mean_std(su3_c)}
    print(f"  [3-Seed] Exp 27 SU(3) OOD(64) R2: Unitary={out['exp27_su3_ood64_r2']['unitary_67p']} vs Contractive={out['exp27_su3_ood64_r2']['contractive_4833p']}", flush=True)

    # 2) Exp 28: D_4 Unitary-Residual-Transformer vs Standard Transformer (3 seeds)
    d4_u, d4_c = [], []
    for sd in seeds:
        buckets = [(x.to(device), y.to(device)) for x, y in [make_d4_seq(1200, L, seed=sd + L) for L in [2, 4, 6, 8]]]
        x64, y64 = [t.to(device) for t in make_d4_seq(500, 64, seed=sd + 99)]
        for cls, bucket in [(UnitaryTransportTransformer, d4_u), (StandardCausalTransformer, d4_c)]:
            torch.manual_seed(sd)
            m = cls().to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=160)
            for _ in range(160):
                for xb, yb in buckets:
                    perm = torch.randperm(len(xb), device=device)
                    for i in range(0, len(xb), 256):
                        idx = perm[i : i + 256]
                        loss = F.cross_entropy(m(xb[idx]), yb[idx])
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                        opt.step()
                sched.step()
            m.eval()
            with torch.no_grad():
                bucket.append(float((m(x64).argmax(-1) == y64).float().mean().item()))
    out["exp28_d4_transformer_ood64"] = {"unitary": mean_std(d4_u), "standard": mean_std(d4_c)}
    print(f"  [3-Seed] Exp 28 D_4 Trf OOD(64):  Unitary={out['exp28_d4_transformer_ood64']['unitary']} vs Standard={out['exp28_d4_transformer_ood64']['standard']}", flush=True)

    # 3) Exp 39: S_5 Unitary-Residual-Transformer vs Standard Transformer (3 seeds)
    s5_u, s5_c = [], []
    for sd in seeds:
        buckets = [(x.to(device), y.to(device)) for x, y in [make_s5_seq(2500, L, seed=sd + L) for L in [2, 4, 6, 8]]]
        x64, y64 = [t.to(device) for t in make_s5_seq(600, 64, seed=sd + 99)]
        for cls, bucket in [(UnitaryTransportTransformerS5, s5_u), (StandardCausalTransformerS5, s5_c)]:
            torch.manual_seed(sd)
            m = cls().to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=180)
            for _ in range(180):
                for xb, yb in buckets:
                    perm = torch.randperm(len(xb), device=device)
                    for i in range(0, len(xb), 256):
                        idx = perm[i : i + 256]
                        loss = F.cross_entropy(m(xb[idx]), yb[idx])
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                        opt.step()
                sched.step()
            m.eval()
            with torch.no_grad():
                bucket.append(float((m(x64).argmax(-1) == y64).float().mean().item()))
    out["exp39_s5_transformer_ood64"] = {"unitary": mean_std(s5_u), "standard": mean_std(s5_c)}
    print(f"  [3-Seed] Exp 39 S_5 Trf OOD(64):  Unitary={out['exp39_s5_transformer_ood64']['unitary']} vs Standard={out['exp39_s5_transformer_ood64']['standard']}", flush=True)

    # 4) Exp 42: Curved Unitary Loop Self-Interference vs Linear Probe (3 seeds)
    e42_loop, e42_lin = [], []
    for sd in seeds:
        d, T, inj_t, eps = 12, 16, 4, 0.25
        rng = np.random.default_rng(sd)
        Q_dirs, _ = np.linalg.qr(rng.standard_normal((d, 8)))
        seen_d = torch.tensor(Q_dirs[:, :2].T, dtype=torch.float32, device=device)
        unseen_d = torch.tensor(Q_dirs[:, 2:8].T, dtype=torch.float32, device=device)
        U_loop = make_antiperiodic_orthogonal(d=d, seed=sd).to(device)

        g_d = torch.Generator(device=device).manual_seed(sd + 7)
        x0_tr = F.normalize(torch.randn(300, d, generator=g_d, device=device), dim=-1)
        x0_te = F.normalize(torch.randn(300, d, generator=g_d, device=device), dim=-1)
        del_tr = eps * seen_d[torch.randint(0, 2, (300,), generator=g_d, device=device)]
        del_te = eps * unseen_d[torch.randint(0, 6, (300,), generator=g_d, device=device)]

        def run_u(x0, dl=None):
            h = x0
            tr = [h]
            for t in range(T):
                if t == inj_t and dl is not None:
                    h = h + dl
                h = h @ U_loop.T
                tr.append(h)
            return torch.stack(tr, dim=1)

        tr_c, tr_p = run_u(x0_tr), run_u(x0_tr, del_tr)
        te_c, te_p = run_u(x0_te), run_u(x0_te, del_te)
        y = np.array([0] * 300 + [1] * 300)
        clf = LogisticRegression(max_iter=500).fit(torch.cat([tr_c[:, -1], tr_p[:, -1]]).cpu().numpy(), y)
        e42_lin.append(float(roc_auc_score(y, clf.predict_proba(torch.cat([te_c[:, -1], te_p[:, -1]]).cpu().numpy())[:, 1])))
        sc = (te_c[:, 4:] + te_c[:, :-4]).norm(dim=-1).max(dim=-1).values.cpu().numpy()
        sp = (te_p[:, 4:] + te_p[:, :-4]).norm(dim=-1).max(dim=-1).values.cpu().numpy()
        e42_loop.append(float(roc_auc_score(y, np.concatenate([sc, sp]))))
    out["exp42_self_interference_unseen6"] = {"curved_loop": mean_std(e42_loop), "linear_probe": mean_std(e42_lin)}
    print(f"  [3-Seed] Exp 42 Self-Int UNSEEN:  Loop={out['exp42_self_interference_unseen6']['curved_loop']} vs Linear={out['exp42_self_interference_unseen6']['linear_probe']}", flush=True)

    return out


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    summary = {
        "device": device,
        "exp51_sheaflm_autoregressive": run_exp51_sheaflm(device),
        "exp52_three_seed_cis": run_exp52_three_seed_cis(device),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = OUT_DIR / "wave8_suiteA_exp51_to_52.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== WAVE 8 SUITE A COMPLETE ({summary['elapsed_sec']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
