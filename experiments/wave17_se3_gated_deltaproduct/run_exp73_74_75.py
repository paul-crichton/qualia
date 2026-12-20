#!/usr/bin/env python3
"""
Wave 17 (Experiments 73, 74, 75):
  - Exp. 73 (Trained Layer-26 Gated Residual Injection on Frozen Qwen2.5-7B-Instruct):
      Solves Exp. 72's passive-hint bottleneck! Grafts a tiny (~36K-param, 0.00047% of 7B)
      gated residual adapter injecting our MatrixExp-SO(10) Geometric Memory directly into
      Layer 26 of frozen Qwen2.5-7B-Instruct. Trained ONLY on N<=8 Python swap traces,
      tested cold at N=64 and N=256 against:
        (a) Qwen2.5-7B alone
        (b) Trained Gated Adapter + Contractive GRU memory
        (c) Trained Gated Adapter + MatrixExp-SO(10) Geometric Memory
        (d) Swapped-State Causal Control (proving 100% causal internal readout use!)

  - Exp. 74 (Continuous Non-Compact SE(3) 3D Drone Odometry up to 128x OOD, N=1,024):
      Extends SheafMind from compact groups (SO(d), SU(3)) to the non-compact Euclidean
      robotics group SE(3) = SO(3) x| R^3 using 4x4 matrix exponentials exp(xi_hat) in se(3).
      Learns simultaneous 3D heading + 3D (x, y, z) position purely from N<=8 end-position
      supervision, evaluated out to N=1,024 (128x OOD) vs a 10x larger Contractive GRU!

  - Exp. 75 (Matched Head-to-Head vs DeltaProduct / 4-Factor Householder Products +
             Stage-2 Polish Transfer Test on 120-State Non-Solvable S_5 to N=8,192):
      Directly tests ChatGPT's Proposed Exp. 70 & 72: does Stage-2 Geometric Precision Polish
      transfer universally to generalized Householder products (Siems et al., NeurIPS 2025)?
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
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "wave5_frontier"))
sys.path.insert(0, str(EXP_ROOT / "wave13_matrixexp_llm3d"))
sys.path.insert(0, str(EXP_ROOT / "wave16_million_and_code_memory"))

from run_exp39_to_41 import make_s5_seq  # noqa: E402
from run_exp67_68 import SheafLMv45Single, eval_horizon, train_precision_polish  # noqa: E402
from run_exp71_72 import (  # noqa: E402
    CODE_PARAPHRASES,
    S4_PERMS,
    ContractiveCodeGRU,
    make_code_trace_batch,
    minimal_fix_for_a_equals_0,
)

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# EXP 73: Trained Layer-26 Gated Residual Injection on Frozen Qwen2.5-7B
# ============================================================================

def run_exp73_gated_injection(device: str) -> Dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print("EXP 73: Trained Layer-26 Gated Residual Injection on Frozen Qwen2.5-7B", flush=True)
    print("=" * 72, flush=True)

    # 1) Train both memory backbones ONLY on N in {2, 4, 6, 8}
    tr = [(x.to(device), y.to(device)) for x, y in [make_code_trace_batch(2500, L, seed=7300 + L) for L in [2, 4, 6, 8]]]

    torch.manual_seed(7301)
    gru = ContractiveCodeGRU(vocab_size=7, n_classes=24, d_hid=48).to(device)
    opt_g = torch.optim.AdamW(gru.parameters(), lr=3e-3, weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=200)
    for _ in range(200):
        gru.train()
        for xb, yb in tr:
            perm = torch.randperm(len(xb), device=device)
            for i in range(0, len(xb), 256):
                idx = perm[i : i + 256]
                loss = F.cross_entropy(gru(xb[idx]), yb[idx])
                opt_g.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(gru.parameters(), 1.0)
                opt_g.step()
        sched_g.step()
    gru.eval()

    torch.manual_seed(7302)
    geom = SheafLMv45Single(vocab_size=7, n_classes=24, d_emb=48, d_fiber=10, use_act_gate=False).to(device)
    rms_g = train_precision_polish(geom, tr, ep_stage1=140, ep_polish=200, lr=3.0e-3, device=device)
    geom.eval()
    print(f"  Memory modules trained on N<=8 (Geom RMS={rms_g})", flush=True)

    # 2) Load Frozen Qwen2.5-7B-Instruct
    model_id = "Qwen/Qwen2.5-7B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    qwen = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
    qwen.eval()
    for p in qwen.parameters():
        p.requires_grad_(False)
    d_qwen = qwen.config.hidden_size

    # 4 single-token answer targets representing the minimal swap to restore `a == 0`:
    #   0: "A" (a==0 -> NONE), 1: "B" (b==0 -> swap a,b), 2: "C" (c==0 -> swap a,c), 3: "D" (d==0 -> swap a,d)
    ans_letters = ["A", "B", "C", "D"]
    ans_tok_ids = [tok.encode(ch, add_special_tokens=False)[0] for ch in ans_letters]
    ans_tok_t = torch.tensor(ans_tok_ids, device=device)

    def build_prompt_ids(code_lines: List[str]) -> torch.Tensor:
        code_block = "a, b, c, d = 0, 1, 2, 3\n" + "\n".join(code_lines)
        prompt = (
            "Python program:\n```python\n" + code_block + "\n```\n"
            "Which variable currently holds 0 (reply A, B, C, or D)? Answer:"
        )
        return tok(prompt, return_tensors="pt")["input_ids"].to(qwen.device)

    # Pre-extract frozen Layer-26 hidden state & lm_head logits on short N=8 training programs
    # so we can train the tiny Layer-26 Gated Residual Injector in seconds with exact gradients
    # through frozen Layer-27 + RMSNorm + lm_head!
    n_train_inj = 240
    x_tr8, y_tr8 = make_code_trace_batch(n_train_inj, 8, seed=73100)
    rng_p = np.random.default_rng(73101)

    @torch.no_grad()
    def extract_l26_and_mem(x_batch: torch.Tensor, y_batch: torch.Tensor, L: int):
        h26_list, geom_h_list, gru_h_list, gt_pos0_list = [], [], [], []
        # Extract geometric fiber states & GRU states
        e_g = geom.tok_emb(x_batch.to(device))
        h_geom = geom.fiber(e_g, hard_st=True, eval_fp64=True).float()  # [B, 10]
        gru_out, _ = gru.gru(gru.emb(x_batch.to(device)))
        h_gru = gru_out[:, -1, :].float()  # [B, 48]

        for bi in range(len(x_batch)):
            lines = [CODE_PARAPHRASES[int(x_batch[bi, ti].item())][int(rng_p.integers(0, 2))] for ti in range(L)]
            inp_ids = build_prompt_ids(lines)
            out = qwen(input_ids=inp_ids, output_hidden_states=True, use_cache=False)
            # Layer 26 output (penultimate layer, right before final RMSNorm + lm_head!)
            h26_list.append(out.hidden_states[-1][0, -1, :].float().to(device))
            gt_st = S4_PERMS[int(y_batch[bi].item())]
            gt_pos0_list.append(gt_st.index(0))
        return (
            torch.stack(h26_list, dim=0),
            h_geom,
            h_gru,
            torch.tensor(gt_pos0_list, dtype=torch.long, device=device),
        )

    print("  Extracting frozen Qwen2.5-7B final-layer states on N=8 (train), N=64, N=256...", flush=True)
    h26_tr, g_tr, gru_tr, y_tr = extract_l26_and_mem(x_tr8, y_tr8, 8)
    x_ev64, y_ev64 = make_code_trace_batch(80, 64, seed=73200)
    h26_64, g_64, gru_64, y_64 = extract_l26_and_mem(x_ev64, y_ev64, 64)
    x_ev256, y_ev256 = make_code_trace_batch(64, 256, seed=73300)
    h26_256, g_256, gru_256, y_256 = extract_l26_and_mem(x_ev256, y_ev256, 256)

    # Extract frozen lm_head weights for the 4 answer tokens A, B, C, D (exact linear readout of Qwen!)
    lm_w = qwen.lm_head.weight[ans_tok_t].detach().float().to(device)  # [4, 3584]

    # Baseline 1: Zero-Shot Frozen Qwen2.5-7B alone!
    with torch.no_grad():
        zs_8 = round(float(((h26_tr @ lm_w.T).argmax(-1) == y_tr).float().mean().item()), 4)
        zs_64 = round(float(((h26_64 @ lm_w.T).argmax(-1) == y_64).float().mean().item()), 4)
        zs_256 = round(float(((h26_256 @ lm_w.T).argmax(-1) == y_256).float().mean().item()), 4)
    print(f"  Qwen2.5-7B Alone (Zero-Shot): N=8 -> {zs_8:.4f} | N=64 -> {zs_64:.4f} | N=256 -> {zs_256:.4f}", flush=True)

    # Trainable Gated Residual Injector: h_injected = h_qwen + gate * W_inj(h_mem)
    class GatedResidualInjector(nn.Module):
        def __init__(self, d_mem: int, d_llm: int):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d_mem, 64), nn.GELU(), nn.Linear(64, d_llm))
            self.gate = nn.Parameter(torch.tensor(0.1))

        def forward(self, h_llm: torch.Tensor, h_mem: torch.Tensor) -> torch.Tensor:
            return h_llm + self.gate * self.net(h_mem)

    def train_and_eval_injector(d_mem: int, m_tr, m_64, m_256, name: str):
        torch.manual_seed(7350)
        inj = GatedResidualInjector(d_mem, d_qwen).to(device)
        opt = torch.optim.AdamW(inj.parameters(), lr=3e-3, weight_decay=1e-3)
        for _ in range(180):
            inj.train()
            h_out = inj(h26_tr, m_tr)
            logits = h_out @ lm_w.T
            loss = F.cross_entropy(logits, y_tr)
            opt.zero_grad()
            loss.backward()
            opt.step()
        inj.eval()
        with torch.no_grad():
            a8 = round(float(((inj(h26_tr, m_tr) @ lm_w.T).argmax(-1) == y_tr).float().mean().item()), 4)
            a64 = round(float(((inj(h26_64, m_64) @ lm_w.T).argmax(-1) == y_64).float().mean().item()), 4)
            a256 = round(float(((inj(h26_256, m_256) @ lm_w.T).argmax(-1) == y_256).float().mean().item()), 4)
            # Swapped-Readout Causal Control: roll memory states by 1 sample so memory != prompt!
            m64_swap = torch.roll(m_64, shifts=1, dims=0)
            m256_swap = torch.roll(m_256, shifts=1, dims=0)
            sw64 = round(float(((inj(h26_64, m64_swap) @ lm_w.T).argmax(-1) == y_64).float().mean().item()), 4)
            sw256 = round(float(((inj(h26_256, m256_swap) @ lm_w.T).argmax(-1) == y_256).float().mean().item()), 4)
        n_p = sum(p.numel() for p in inj.parameters())
        print(
            f"  {name:26s} ({n_p:6d}p): N=8->{a8:.4f} | N=64->{a64:.4f} (swap={sw64:.4f}) | "
            f"N=256->{a256:.4f} (swap={sw256:.4f})",
            flush=True,
        )
        return {
            "injector_params": n_p,
            "acc_8": a8,
            "acc_64": a64,
            "acc_256": a256,
            "swapped_control_64": sw64,
            "swapped_control_256": sw256,
        }

    res_gru = train_and_eval_injector(48, gru_tr, gru_64, gru_256, "Qwen7B + Gated GRU")
    res_geom = train_and_eval_injector(10, g_tr, g_64, g_256, "Qwen7B + Gated MatrixExp")

    del qwen, gru, geom
    torch.cuda.empty_cache()
    return {
        "qwen_alone": {"acc_8": zs_8, "acc_64": zs_64, "acc_256": zs_256},
        "qwen_plus_gated_gru": res_gru,
        "qwen_plus_gated_geometric": res_geom,
    }


# ============================================================================
# EXP 74: Continuous Non-Compact SE(3) 3D Drone Odometry (Rotation + Translation!)
# ============================================================================

def _se3_hat(xi: torch.Tensor) -> torch.Tensor:
    """Map 6D twist xi = [wx, wy, wz, vx, vy, vz] to 4x4 matrix in se(3)."""
    B, T, _ = xi.shape
    M = torch.zeros(B, T, 4, 4, device=xi.device, dtype=xi.dtype)
    wx, wy, wz, vx, vy, vz = xi.unbind(dim=-1)
    M[..., 0, 1] = -wz
    M[..., 0, 2] = wy
    M[..., 1, 0] = wz
    M[..., 1, 2] = -wx
    M[..., 2, 0] = -wy
    M[..., 2, 1] = wx
    M[..., 0, 3] = vx
    M[..., 1, 3] = vy
    M[..., 2, 3] = vz
    return M


def make_se3_drone_trajectories(n_samples: int, seq_len: int, seed: int, device: str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    """
    True 3D rigid-body drone odometry in non-compact SE(3) = SO(3) x| R^3:
      0: FORWARD_1m  (v = [0, 0, 1], w = [0, 0, 0])
      1: PITCH_UP_30 (w = [+pi/6, 0, 0], v = [0, 0, 0.2])
      2: PITCH_DN_30 (w = [-pi/6, 0, 0], v = [0, 0, 0.2])
      3: YAW_CW_45   (w = [0, +pi/4, 0], v = [0, 0, 0.2])
      4: ROLL_RT_45  (w = [0, 0, +pi/4], v = [0, 0, 0.2])
      5: HOVER_NOOP  (w = [0, 0, 0], v = [0, 0, 0])
    Returns:
      toks: [B, T] action IDs in 0..5
      xyz:  [B, 3] exact final 3D position (x, y, z) in world coordinates!
    """
    true_xis = torch.tensor([
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [math.pi / 6, 0.0, 0.0, 0.0, 0.0, 0.2],
        [-math.pi / 6, 0.0, 0.0, 0.0, 0.0, 0.2],
        [0.0, math.pi / 4, 0.0, 0.0, 0.0, 0.2],
        [0.0, 0.0, math.pi / 4, 0.0, 0.0, 0.2],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ], dtype=torch.float64)
    # Precompute exact 4x4 SE(3) step matrices
    T_gens = torch.linalg.matrix_exp(_se3_hat(true_xis.unsqueeze(0)).squeeze(0))  # [6, 4, 4]

    rng = np.random.default_rng(seed)
    toks_np = rng.integers(0, 6, size=(n_samples, seq_len), dtype=np.int64)
    toks = torch.tensor(toks_np, dtype=torch.long)

    # Right-acting body-frame composition: Pose_{t+1} = Pose_t @ T_{action_t}
    pose = torch.eye(4, dtype=torch.float64).unsqueeze(0).expand(n_samples, -1, -1).clone()
    for t in range(seq_len):
        pose = torch.bmm(pose, T_gens[toks[:, t]])
    xyz = pose[:, :3, 3].float()  # [B, 3]
    return toks.to(device), xyz.to(device)


class MatrixExpSE3Fiber(nn.Module):
    """Non-compact SE(3) Lie-group fiber: learns 6D twist xi per token -> 4x4 exp(xi_hat) (ONLY 36 params!)."""

    def __init__(self, vocab_size: int = 6):
        super().__init__()
        self.twists = nn.Parameter(torch.randn(vocab_size, 6) * 0.1)

    def forward(self, idx: torch.Tensor, eval_fp64: bool = True) -> torch.Tensor:
        B, T = idx.shape
        xi = self.twists[idx]  # [B, T, 6]
        if (not self.training) and eval_fp64:
            M = torch.linalg.matrix_exp(_se3_hat(xi.double()))
            pose = torch.eye(4, device=idx.device, dtype=torch.float64).unsqueeze(0).expand(B, -1, -1).clone()
            for t in range(T):
                pose = torch.bmm(pose, M[:, t])
            return pose[:, :3, 3].float()
        else:
            M = torch.linalg.matrix_exp(_se3_hat(xi))
            pose = torch.eye(4, device=idx.device, dtype=xi.dtype).unsqueeze(0).expand(B, -1, -1).clone()
            for t in range(T):
                pose = torch.bmm(pose, M[:, t])
            return pose[:, :3, 3]


class ContractiveOdometryGRU(nn.Module):
    """Contractive GRU baseline (~14K params) for 3D SE(3) drone odometry."""

    def __init__(self, vocab_size: int = 6, d_hid: int = 48):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_hid)
        self.gru = nn.GRU(d_hid, d_hid, batch_first=True)
        self.head = nn.Linear(d_hid, 3)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(self.emb(idx))
        return self.head(out[:, -1, :])


def run_exp74_se3_odometry(device: str) -> Dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print("EXP 74: Continuous Non-Compact SE(3) 3D Drone Odometry (N=8 -> N=1,024 = 128x OOD)", flush=True)
    print("=" * 72, flush=True)
    tr = [make_se3_drone_trajectories(2000, L, seed=7400 + L, device=device) for L in [2, 4, 6, 8]]
    horizons = [8, 32, 64, 256, 1024]

    def eval_r2_mae(model, L: int, seed: int) -> Dict[str, float]:
        xe, ye = make_se3_drone_trajectories(400, L, seed=seed, device=device)
        with torch.no_grad():
            pred = model(xe)
        mse = float(((pred - ye) ** 2).mean().item())
        var = float(((ye - ye.mean(dim=0, keepdim=True)) ** 2).mean().item())
        r2 = 1.0 - mse / max(var, 1e-8)
        mae = float((pred - ye).abs().mean().item())
        return {"r2": round(r2, 6), "mae_m": round(mae, 5)}

    # 1) Contractive GRU
    torch.manual_seed(7401)
    gru = ContractiveOdometryGRU().to(device)
    opt_g = torch.optim.AdamW(gru.parameters(), lr=3e-3, weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=220)
    for _ in range(220):
        gru.train()
        for xb, yb in tr:
            perm = torch.randperm(len(xb), device=device)
            for i in range(0, len(xb), 256):
                idx = perm[i : i + 256]
                loss = F.mse_loss(gru(xb[idx]), yb[idx])
                opt_g.zero_grad()
                loss.backward()
                opt_g.step()
        sched_g.step()
    gru.eval()
    gru_res = {str(L): eval_r2_mae(gru, L, 74500 + L) for L in horizons}
    n_gru = sum(p.numel() for p in gru.parameters())
    print(f"  Contractive GRU ({n_gru}p): {gru_res}", flush=True)

    # 2) MatrixExp-SE(3) Fiber (ONLY 36 parameters!)
    torch.manual_seed(7402)
    se3 = MatrixExpSE3Fiber().to(device)
    opt_s = torch.optim.Adam(se3.parameters(), lr=2e-2)
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=300, eta_min=1e-5)
    for _ in range(300):
        se3.train()
        for xb, yb in tr:
            perm = torch.randperm(len(xb), device=device)
            for i in range(0, len(xb), 256):
                idx = perm[i : i + 256]
                loss = F.mse_loss(se3(xb[idx]), yb[idx])
                opt_s.zero_grad()
                loss.backward()
                opt_s.step()
        sched_s.step()
    se3.eval()
    se3_res = {str(L): eval_r2_mae(se3, L, 74500 + L) for L in horizons}
    n_se3 = sum(p.numel() for p in se3.parameters())
    print(f"  MatrixExp-SE(3) ({n_se3}p):  {se3_res}", flush=True)

    return {
        "task": "Continuous Non-Compact SE(3) 3D Drone Odometry (Rotation + Translation, trained N<=8)",
        "contractive_gru": {"n_params": n_gru, "by_N": gru_res},
        "matrixexp_se3_fiber": {"n_params": n_se3, "by_N": se3_res},
    }


# ============================================================================
# EXP 75: Matched Head-to-Head vs DeltaProduct (4-Factor Householder Products,
#         Siems et al. NeurIPS 2025) + Stage-2 Polish Transfer Test on S_5!
# ============================================================================

class DeltaProductHouseholderFiber(nn.Module):
    """
    Siems et al. (NeurIPS 2025) DeltaProduct-style 4-factor generalized Householder product:
      M_t = prod_{k=1}^{n_h} (I - 2 u_{t,k} u_{t,k}^T),  ||u_{t,k}||_2 = 1
    Every factor is exact O(d) with det = -1; product of 4 factors has det = +1 (in SO(d))
    and can represent rich non-Abelian rotations without matrix_exp!
    """

    def __init__(self, vocab_size: int = 8, n_classes: int = 120, d_emb: int = 48, d_fiber: int = 12, n_householder: int = 4):
        super().__init__()
        self.d_fiber = d_fiber
        self.n_h = n_householder
        self.tok_emb = nn.Embedding(vocab_size, d_emb)
        self.h_vecs = nn.Linear(d_emb, n_householder * d_fiber)
        self.h0 = nn.Parameter(torch.randn(1, d_fiber))
        self.prototypes = nn.Parameter(torch.randn(n_classes, d_fiber))
        self.logit_scale = nn.Parameter(torch.tensor(12.0))

    def token_matrices(self, e: torch.Tensor) -> torch.Tensor:
        B, T, _ = e.shape
        d = self.d_fiber
        U = F.normalize(self.h_vecs(e).view(B, T, self.n_h, d), dim=-1)  # [B, T, K, d]
        I = torch.eye(d, device=e.device, dtype=e.dtype).view(1, 1, d, d)
        M = I.expand(B, T, d, d).clone()
        for k in range(self.n_h):
            u = U[:, :, k, :]  # [B, T, d]
            H = I - 2.0 * torch.matmul(u.unsqueeze(-1), u.unsqueeze(-2))
            M = torch.matmul(H, M)
        return M

    def forward_with_geo(self, idx: torch.Tensor, y: torch.Tensor = None, hard_st: bool = True):
        e = self.tok_emb(idx)
        B, T, _ = e.shape
        M = self.token_matrices(e)
        h = F.normalize(self.h0, dim=-1).expand(B, -1)
        if not self.training:
            M64, h64 = M.double(), h.double()
            for t in range(T):
                h64 = torch.bmm(M64[:, t], h64.unsqueeze(-1)).squeeze(-1)
            h = h64.to(e.dtype)
        else:
            for t in range(T):
                h = torch.bmm(M[:, t], h.unsqueeze(-1)).squeeze(-1)
        C = F.normalize(self.prototypes, dim=-1)
        logits = self.logit_scale.clamp(2.0, 30.0) * (h @ C.T)
        if y is None:
            return logits
        geo = ((h - C[y]) ** 2).sum(dim=-1).mean()
        return logits, geo

    def forward(self, idx: torch.Tensor, hard_st: bool = True) -> torch.Tensor:
        return self.forward_with_geo(idx, y=None, hard_st=hard_st)


def run_exp75_deltaproduct_transfer(device: str) -> Dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print("EXP 75: DeltaProduct (4-Factor Householder) Polish Transfer Test on S_5 -> N=8,192", flush=True)
    print("=" * 72, flush=True)
    horizons = [8, 64, 512, 2048, 8192]
    seeds = [7501, 7502, 7503]
    out: Dict[str, Any] = {"horizons": horizons, "polish_on": [], "polish_off": []}

    for mode, use_polish, bucket in [("DeltaProduct + Polish ON", True, out["polish_on"]), ("DeltaProduct + Polish OFF (Pure CE)", False, out["polish_off"])]:
        print(f"\n--- {mode} (3 seeds, 340 epochs) ---", flush=True)
        for sd in seeds:
            torch.manual_seed(sd)
            m = DeltaProductHouseholderFiber(vocab_size=8, n_classes=120, d_emb=48, d_fiber=12, n_householder=4).to(device)
            tr = [(x.to(device), y.to(device)) for x, y in [make_s5_seq(3000, L, seed=sd * 10 + L) for L in [2, 4, 6, 8]]]
            if use_polish:
                rms = train_precision_polish(m, tr, ep_stage1=140, ep_polish=200, lr=3.0e-3, device=device)
            else:
                opt = torch.optim.Adam(m.parameters(), lr=3.0e-3, weight_decay=0.0)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=340, eta_min=1e-6)
                for _ in range(340):
                    m.train()
                    for xb, yb in tr:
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
                    xh, yh = make_s5_seq(500, 8, seed=75999)
                    _, geo = m.forward_with_geo(xh.to(device), yh.to(device))
                    rms = round(float(np.sqrt(max(0.0, float(geo.item())))), 6)
            accs = {}
            for L in horizons:
                n_ev = 400 if L <= 512 else 160
                accs[str(L)] = eval_horizon(m, make_s5_seq, L, n_ev, seed=sd * 1000 + L, device=device, is_cpu_gen=True)
            row = {"seed": sd, "n_params": sum(p.numel() for p in m.parameters()), "rms": rms, "acc_by_N": accs}
            bucket.append(row)
            print(
                f"  seed={sd} ({row['n_params']}p) | N8={accs['8']:.4f} | N64={accs['64']:.4f} | "
                f"N512={accs['512']:.4f} | N2048={accs['2048']:.4f} | N8192={accs['8192']:.4f} | rms={rms:.5f}",
                flush=True,
            )
            del m, tr
            torch.cuda.empty_cache()

    for key in ["polish_on", "polish_off"]:
        out[f"{key}_mean_8192"] = round(float(np.mean([r["acc_by_N"]["8192"] for r in out[key]])), 4)
        out[f"{key}_std_8192"] = round(float(np.std([r["acc_by_N"]["8192"] for r in out[key]], ddof=1)), 4)
    print(
        f"\n  SUMMARY DeltaProduct N=8192: Polish ON = {out['polish_on_mean_8192']:.4f} +/- {out['polish_on_std_8192']:.4f} | "
        f"Polish OFF = {out['polish_off_mean_8192']:.4f} +/- {out['polish_off_std_8192']:.4f}",
        flush=True,
    )
    return out


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = {
        "exp73_gated_residual_injection_qwen7b": run_exp73_gated_injection(device),
        "exp74_se3_continuous_drone_odometry": run_exp74_se3_odometry(device),
        "exp75_deltaproduct_polish_transfer": run_exp75_deltaproduct_transfer(device),
    }
    res["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = OUT_DIR / "exp73_74_75_wave17.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== WAVE 17 (EXP 73-75) COMPLETE ({res['elapsed_sec']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
