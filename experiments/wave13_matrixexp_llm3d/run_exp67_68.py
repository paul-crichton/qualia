#!/usr/bin/env python3
"""
Wave 13 (Experiments 67 & 68):
  - Exp. 67: Exact MatrixExp-SO(d) SheafLM-v4.5 (surjective onto all of SO(d), smooth
             180-deg reflections with zero discrete reflection gate + Normalized Prototype
             Tightening + precision polish) pushing BOTH:
               (a) 120-State Non-Solvable S_5 (outside TC^0)
               (b) Dual-Register D_4 x D_4 (64 states + 20% NOOP + EVAL_X/EVAL_Y)
             all the way to N = 8,192 (1,024x OOD!).

  - Exp. 68: Real Natural-Language 3D Spatial Navigation on Frozen Qwen2.5-7B-Instruct!
             Grafts a tiny Exact-MatrixExp-SO(6) Unitary Side-Fiber (~0.0003% of 7B) onto
             frozen Qwen2.5-7B Layer-0 embeddings of plain-English 3D navigation sentences
             (including 30% real English weather/telemetry distractor sentences + held-out
             unseen English paraphrases!). Trained ONLY on N<=8 sentences, tested cold up to
             N = 4,096 sentences (512x OOD, ~32,000 English words!) vs Contractive Adapter
             and Zero-Shot Qwen2.5-7B-Instruct.
"""

import json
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
sys.path.insert(0, str(EXP_ROOT / "wave10_finale62"))
sys.path.insert(0, str(EXP_ROOT / "wave12_exact_horizon"))

from run_exp39_to_41 import make_s5_seq  # noqa: E402
from run_exp59_to_62 import make_dual_register_programs  # noqa: E402
from run_exp64_to_66 import SO3_MUL_TABLE, SlidingWindowCausalBlock  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# Exact MatrixExp-SO(d) Fiber (Smooth, Surjective, Zero Reflection Gate!)
# ============================================================================

class MatrixExpSOFiber(nn.Module):
    """
    Pure SO(d) parallel-transport fiber using torch.linalg.matrix_exp(g_act * A)
    for skew-symmetric A = 0.5*(G - G^T).
    Why MatrixExp instead of Cayley + Reflection Gate?
      1. Every reflection in O(d-1) embeds smoothly as a 180-deg rotation in SO(d)
         with finite Lie-algebra norm ||A|| = pi (Cayley has a pole at -1!).
      2. Zero discrete reflection gate -> completely smooth optimization landscape!
      3. Machine-precision orthogonality ||M^T M - I||_F < 1e-6 at every step!
      4. Straight-through binary NOOP gate g_act in {0, 1} maps distractors to exact I_d.
    """

    def __init__(self, d_emb: int, d_fiber: int, use_act_gate: bool = True):
        super().__init__()
        self.d_fiber = d_fiber
        self.use_act_gate = use_act_gate
        self.gen = nn.Linear(d_emb, d_fiber * d_fiber)
        if use_act_gate:
            self.act_gate = nn.Linear(d_emb, 1)
        self.h0 = nn.Parameter(torch.randn(1, d_fiber))
        nn.init.normal_(self.gen.weight, std=0.15)
        nn.init.zeros_(self.gen.bias)

    def token_matrices(self, e: torch.Tensor, hard_st: bool = True) -> torch.Tensor:
        B, T, _ = e.shape
        d = self.d_fiber
        if self.use_act_gate:
            g_soft = torch.sigmoid(self.act_gate(e)).unsqueeze(-1)
            if hard_st:
                g_act = (g_soft > 0.5).to(e.dtype) + (g_soft - g_soft.detach())
            else:
                g_act = g_soft
        else:
            g_act = torch.ones(B, T, 1, 1, device=e.device, dtype=e.dtype)

        G = self.gen(e).view(B, T, d, d)
        A = 0.5 * (G - G.transpose(-1, -2)) * g_act
        M = torch.linalg.matrix_exp(A.reshape(B * T, d, d)).view(B, T, d, d)
        return M

    def forward(self, e: torch.Tensor, hard_st: bool = True, eval_fp64: bool = True) -> torch.Tensor:
        B, T, _ = e.shape
        M = self.token_matrices(e, hard_st=hard_st)
        h = F.normalize(self.h0, dim=-1).expand(B, -1)
        if (not self.training) and eval_fp64:
            M64 = M.double()
            h64 = h.double()
            for t in range(T):
                h64 = torch.bmm(M64[:, t], h64.unsqueeze(-1)).squeeze(-1)
            return h64.to(e.dtype)
        else:
            for t in range(T):
                h = torch.bmm(M[:, t], h.unsqueeze(-1)).squeeze(-1)
            return h

    @torch.no_grad()
    def measure_orth_err(self, e_tokens: torch.Tensor) -> float:
        M = self.token_matrices(e_tokens.unsqueeze(0), hard_st=True).squeeze(0).double()
        I = torch.eye(self.d_fiber, device=M.device, dtype=torch.float64)
        return round(max(float(torch.linalg.norm(M[k].T @ M[k] - I).item()) for k in range(M.shape[0])), 8)


class SheafLMv45Single(nn.Module):
    def __init__(self, vocab_size: int, n_classes: int, d_emb: int = 48, d_fiber: int = 12, use_act_gate: bool = False):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_emb)
        self.fiber = MatrixExpSOFiber(d_emb, d_fiber, use_act_gate=use_act_gate)
        self.prototypes = nn.Parameter(torch.randn(n_classes, d_fiber))
        self.logit_scale = nn.Parameter(torch.tensor(12.0))

    def forward_with_geo(self, idx: torch.Tensor, y: torch.Tensor = None, hard_st: bool = True):
        e = self.tok_emb(idx)
        h = self.fiber(e, hard_st=hard_st, eval_fp64=True)
        C = F.normalize(self.prototypes, dim=-1)
        logits = self.logit_scale.clamp(2.0, 30.0) * (h @ C.T)
        if y is None:
            return logits
        geo_loss = ((h - C[y]) ** 2).sum(dim=-1).mean()
        return logits, geo_loss

    def forward(self, idx: torch.Tensor, hard_st: bool = True) -> torch.Tensor:
        return self.forward_with_geo(idx, y=None, hard_st=hard_st)


class SheafLMv45DualRegister(nn.Module):
    def __init__(self, vocab_size: int = 20, n_classes: int = 8, d_emb: int = 48, d_fiber: int = 8):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_emb)
        self.tail_trf = SlidingWindowCausalBlock(d_model=d_emb, n_heads=4, window=16)
        self.fiberA = MatrixExpSOFiber(d_emb, d_fiber, use_act_gate=True)
        self.fiberB = MatrixExpSOFiber(d_emb, d_fiber, use_act_gate=True)
        self.query_router = nn.Linear(d_emb, 2)
        self.protoA = nn.Parameter(torch.randn(n_classes, d_fiber))
        self.protoB = nn.Parameter(torch.randn(n_classes, d_fiber))
        self.logit_scale = nn.Parameter(torch.tensor(12.0))

    def forward_with_geo(self, idx: torch.Tensor, y: torch.Tensor = None, hard_st: bool = True):
        e = self.tok_emb(idx)
        h_last = self.tail_trf.forward_last(e)
        hA = self.fiberA(e, hard_st=hard_st, eval_fp64=True)
        hB = self.fiberB(e, hard_st=hard_st, eval_fp64=True)
        CA = F.normalize(self.protoA, dim=-1)
        CB = F.normalize(self.protoB, dim=-1)
        sc = self.logit_scale.clamp(2.0, 30.0)
        w = F.softmax(self.query_router(e[:, -1, :] + h_last), dim=-1)
        logits = w[:, 0:1] * (sc * (hA @ CA.T)) + w[:, 1:2] * (sc * (hB @ CB.T))
        if y is None:
            return logits
        geoA = ((hA - CA[y]) ** 2).sum(dim=-1)
        geoB = ((hB - CB[y]) ** 2).sum(dim=-1)
        geo_loss = (w[:, 0] * geoA + w[:, 1] * geoB).mean()
        return logits, geo_loss

    def forward(self, idx: torch.Tensor, hard_st: bool = True) -> torch.Tensor:
        return self.forward_with_geo(idx, y=None, hard_st=hard_st)


@torch.no_grad()
def eval_horizon(model: nn.Module, gen_fn, seq_len: int, n_eval: int, seed: int, device: str, is_cpu_gen: bool = False) -> float:
    bs = 256 if seq_len <= 512 else (64 if seq_len <= 2048 else 32)
    correct, total, n_done, chunk = 0, 0, 0, 0
    while n_done < n_eval:
        cur_b = min(bs, n_eval - n_done)
        if is_cpu_gen:
            xe, ye = gen_fn(cur_b, seq_len, seed=seed + chunk)
            xe, ye = xe.to(device), ye.to(device)
        else:
            xe, ye = gen_fn(cur_b, seq_len, seed=seed + chunk, device=device)
        preds = model(xe).argmax(dim=-1)
        correct += int((preds == ye).sum().item())
        total += cur_b
        n_done += cur_b
        chunk += 1
        del xe, ye, preds
    torch.cuda.empty_cache()
    return round(correct / max(1, total), 4)


def train_precision_polish(model: nn.Module, tr_buckets, ep_stage1: int, ep_polish: int, lr: float, device: str) -> float:
    """
    Stage 1: Discovery (CE + moderate geometric tightening, soft act gate)
    Stage 2: Precision Polish (hard ST act gate + 10x geometric tightening + ultra-fine LR -> 1e-6)
    """
    opt1 = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=ep_stage1, eta_min=lr * 0.1)
    for _ in range(ep_stage1):
        model.train()
        for xb, yb in tr_buckets:
            perm = torch.randperm(len(xb), device=device)
            for i in range(0, len(xb), 256):
                idx = perm[i : i + 256]
                logits, geo = model.forward_with_geo(xb[idx], yb[idx], hard_st=False)
                loss = F.cross_entropy(logits, yb[idx]) + 2.0 * geo
                opt1.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt1.step()
        sched1.step()

    # Stage 2: High-precision geometric polish!
    opt2 = torch.optim.Adam(model.parameters(), lr=lr * 0.3, weight_decay=0.0)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=ep_polish, eta_min=1e-6)
    last_geo = 0.0
    for _ in range(ep_polish):
        model.train()
        for xb, yb in tr_buckets:
            perm = torch.randperm(len(xb), device=device)
            for i in range(0, len(xb), 256):
                idx = perm[i : i + 256]
                logits, geo = model.forward_with_geo(xb[idx], yb[idx], hard_st=True)
                loss = F.cross_entropy(logits, yb[idx]) + 12.0 * geo
                opt2.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt2.step()
                last_geo = float(geo.item())
        sched2.step()
    model.eval()
    return round(float(np.sqrt(max(0.0, last_geo))), 6)


# ============================================================================
# EXP 67: MatrixExp-SO(d) Pushing Non-Solvable S5 & Dual-Reg D4xD4 to N=8,192!
# ============================================================================

def run_exp67(device: str) -> Dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print("EXP 67: Exact MatrixExp-SO(d) SheafLM-v4.5 -- S5 & Dual-Reg to N=8,192", flush=True)
    print("=" * 72, flush=True)
    horizons = [8, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    out: Dict[str, Any] = {"horizons": horizons, "models": []}

    # 1) 120-State Non-Solvable S_5 in smooth SO(12) (no reflection gate!)
    print("\n--- [1/2] MatrixExp-SO(12) on 120-State Non-Solvable S5 ---", flush=True)
    torch.manual_seed(6701)
    m_s5 = SheafLMv45Single(vocab_size=8, n_classes=120, d_emb=48, d_fiber=12, use_act_gate=False).to(device)
    tr_s5 = [(x.to(device), y.to(device)) for x, y in [make_s5_seq(3000, L, seed=6700 + L) for L in [2, 4, 6, 8]]]
    rms_s5 = train_precision_polish(m_s5, tr_s5, ep_stage1=140, ep_polish=200, lr=3.0e-3, device=device)
    orth_s5 = m_s5.fiber.measure_orth_err(m_s5.tok_emb(torch.arange(8, device=device)))
    c_s5 = {}
    for L in horizons:
        n_ev = 400 if L <= 1024 else 160
        c_s5[str(L)] = eval_horizon(m_s5, make_s5_seq, L, n_ev, seed=67100 + L, device=device, is_cpu_gen=True)
        print(f"  MatrixExp-SO(12) S5       N={L:4d} ({L/8:6.1f}x): acc={c_s5[str(L)]:.4f}", flush=True)
    print(f"  S5 RMS spread={rms_s5} | orth_err={orth_s5}", flush=True)
    out["models"].append({
        "name": "SheafLM-v4.5 MatrixExp-SO(12) (120-State Non-Solvable S5)",
        "n_params": sum(p.numel() for p in m_s5.parameters()),
        "rms_path_spread": rms_s5,
        "orth_err": orth_s5,
        "acc_by_N": c_s5,
    })
    del m_s5, tr_s5
    torch.cuda.empty_cache()

    # 2) Dual-Register D_4 x D_4 (64 states + 20% NOOP + EVAL_X/EVAL_Y) in smooth SO(8)
    print("\n--- [2/2] MatrixExp-SO(8) Dual-Register (D4 x D4 + 20% NOOP) ---", flush=True)
    torch.manual_seed(6702)
    m_dr = SheafLMv45DualRegister(vocab_size=20, n_classes=8, d_emb=48, d_fiber=8).to(device)
    tr_dr = [make_dual_register_programs(2000, L, seed=6720 + L, device=device) for L in [4, 6, 8, 10]]
    rms_dr = train_precision_polish(m_dr, tr_dr, ep_stage1=140, ep_polish=200, lr=3.0e-3, device=device)
    orth_dr = max(
        m_dr.fiberA.measure_orth_err(m_dr.tok_emb(torch.arange(20, device=device))),
        m_dr.fiberB.measure_orth_err(m_dr.tok_emb(torch.arange(20, device=device))),
    )
    c_dr = {}
    for L in horizons:
        n_ev = 400 if L <= 1024 else 160
        c_dr[str(L)] = eval_horizon(m_dr, make_dual_register_programs, L, n_ev, seed=67200 + L, device=device)
        print(f"  MatrixExp-SO(8) Dual-Reg  N={L:4d} ({L/8:6.1f}x): acc={c_dr[str(L)]:.4f}", flush=True)
    print(f"  Dual-Reg RMS spread={rms_dr} | orth_err={orth_dr}", flush=True)
    out["models"].append({
        "name": "SheafLM-v4.5 MatrixExp-SO(8) (Dual-Reg D4xD4 + 20% NOOP)",
        "n_params": sum(p.numel() for p in m_dr.parameters()),
        "rms_path_spread": rms_dr,
        "orth_err": orth_dr,
        "acc_by_N": c_dr,
    })
    del m_dr, tr_dr
    torch.cuda.empty_cache()
    return out


# ============================================================================
# EXP 68: Frozen Qwen2.5-7B-Instruct + Exact-SO(6) Side-Fiber on Plain-English
#         3D Spatial Navigation (up to N = 4,096 Sentences = ~32,000 Words!)
# ============================================================================

TRAIN_ENGLISH_SENTENCES: Dict[int, List[str]] = {
    # 0: PITCH_UP (+90 X)
    0: [
        "The drone pitches upward ninety degrees.",
        "Tilt the nose straight up by a quarter turn.",
        "Execute an upward pitch maneuver.",
    ],
    # 1: PITCH_DOWN (-90 X)
    1: [
        "The drone pitches downward ninety degrees.",
        "Tilt the nose straight down by a quarter turn.",
        "Execute a downward pitch maneuver.",
    ],
    # 2: ROLL_RIGHT (+90 Y)
    2: [
        "The craft rolls right by ninety degrees.",
        "Bank sharply to the right quarter turn.",
        "Execute a clockwise wing roll to the right.",
    ],
    # 3: ROLL_LEFT (-90 Y)
    3: [
        "The craft rolls left by ninety degrees.",
        "Bank sharply to the left quarter turn.",
        "Execute a counter-clockwise wing roll to the left.",
    ],
    # 4: YAW_CW (+90 Z)
    4: [
        "The vehicle yaws clockwise ninety degrees.",
        "Turn heading ninety degrees to the right.",
        "Spin clockwise around the vertical axis.",
    ],
    # 5: YAW_CCW (-90 Z)
    5: [
        "The vehicle yaws counter-clockwise ninety degrees.",
        "Turn heading ninety degrees to the left.",
        "Spin counter-clockwise around the vertical axis.",
    ],
    # 6: DISTRACTOR / NOOP sentences (30% of stream)
    6: [
        "Telemetry check reports nominal battery voltage.",
        "Weather radar shows clear skies ahead.",
        "Radio link signal strength remains steady.",
        "Cabin temperature is stable at twenty degrees.",
        "Ground control acknowledges the status ping.",
        "GPS satellites lock with high precision.",
    ],
}

# Held-out UNSEEN English paraphrases never seen during Side-Fiber training!
UNSEEN_PARAPHRASES: Dict[int, str] = {
    0: "Pull the nose upward ninety degrees.",
    1: "Push the nose downward ninety degrees.",
    2: "Roll the wings ninety degrees right.",
    3: "Roll the wings ninety degrees left.",
    4: "Rotate yaw ninety degrees clockwise.",
    5: "Rotate yaw ninety degrees counter-clockwise.",
    6: "External sensor logs normal air pressure.",
}


class QwenLayer0SO6SideFiber(nn.Module):
    """Tiny Exact-MatrixExp-SO(6) Side-Fiber grafted onto frozen Qwen2.5-7B Layer-0 embeddings."""

    def __init__(self, d_qwen: int = 3584, d_proj: int = 64, d_fiber: int = 6, n_classes: int = 24):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_qwen), nn.Linear(d_qwen, d_proj), nn.GELU())
        self.fiber = MatrixExpSOFiber(d_proj, d_fiber, use_act_gate=True)
        self.prototypes = nn.Parameter(torch.randn(n_classes, d_fiber))
        self.logit_scale = nn.Parameter(torch.tensor(12.0))

    def forward_with_geo(self, x_emb: torch.Tensor, y: torch.Tensor = None, hard_st: bool = True):
        z = self.proj(x_emb)
        h = self.fiber(z, hard_st=hard_st, eval_fp64=True)
        C = F.normalize(self.prototypes, dim=-1)
        logits = self.logit_scale.clamp(2.0, 30.0) * (h @ C.T)
        if y is None:
            return logits
        geo = ((h - C[y]) ** 2).sum(dim=-1).mean()
        return logits, geo

    def forward(self, x_emb: torch.Tensor, hard_st: bool = True) -> torch.Tensor:
        return self.forward_with_geo(x_emb, y=None, hard_st=hard_st)


class QwenLayer0ContractiveAdapter(nn.Module):
    """Same-budget Contractive GRU/Residual adapter grafted onto frozen Qwen2.5-7B Layer-0 embeddings."""

    def __init__(self, d_qwen: int = 3584, d_hid: int = 64, n_classes: int = 24):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_qwen), nn.Linear(d_qwen, d_hid), nn.GELU())
        self.gru = nn.GRU(d_hid, d_hid, batch_first=True)
        self.head = nn.Linear(d_hid, n_classes)

    def forward(self, x_emb: torch.Tensor) -> torch.Tensor:
        z = self.proj(x_emb)
        out, _ = self.gru(z)
        return self.head(out[:, -1, :])


def run_exp68(device: str) -> Dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print("EXP 68: Frozen Qwen2.5-7B-Instruct + Exact-SO(6) Side-Fiber on Plain-English 3D Navigation", flush=True)
    print("=" * 72, flush=True)
    model_id = "Qwen/Qwen2.5-7B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    qwen = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
    qwen.eval()
    emb_table = qwen.get_input_embeddings()
    d_qwen = emb_table.weight.shape[1]

    @torch.no_grad()
    def encode_sentence_l0(sentence: str) -> torch.Tensor:
        ids = tok(sentence, return_tensors="pt", add_special_tokens=False)["input_ids"].to(emb_table.weight.device)
        return emb_table(ids).float().mean(dim=1).squeeze(0).to(device)  # [3584]

    # Pre-encode all training English sentences and held-out unseen English paraphrases via frozen Qwen L0!
    train_bank: Dict[int, torch.Tensor] = {}
    for cls_id, sents in TRAIN_ENGLISH_SENTENCES.items():
        train_bank[cls_id] = torch.stack([encode_sentence_l0(s) for s in sents], dim=0)  # [M, 3584]
    unseen_bank = torch.stack([encode_sentence_l0(UNSEEN_PARAPHRASES[c]) for c in range(7)], dim=0)  # [7, 3584]

    # Also test Zero-Shot Qwen2.5-7B-Instruct directly on 20 short 6-step English 3D cube orientation puzzles!
    print("  Evaluating Zero-Shot Qwen2.5-7B-Instruct on 6-step plain-English 3D cube orientation...", flush=True)
    # Track canonical TOP face (1..6) of a standard die (1=top, 6=bottom, 2=front, 5=back, 3=right, 4=left)
    # Using exact 3D vector tracking of TOP=(0,0,1) under Rx, Ry, Rz:
    Rx = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    Ry = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    Rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    gens_3d = [Rx, Rx.T, Ry, Ry.T, Rz, Rz.T]
    face_map = {(0, 0, 1): "TOP", (0, 0, -1): "BOTTOM", (0, 1, 0): "BACK", (0, -1, 0): "FRONT", (1, 0, 0): "RIGHT", (-1, 0, 0): "LEFT"}

    rng_zs = np.random.default_rng(6800)
    zs_correct = 0
    zs_total = 20
    for q_i in range(zs_total):
        moves = rng_zs.integers(0, 6, size=6)
        v_top = np.array([0, 0, 1])
        lines = []
        for mv in moves:
            v_top = gens_3d[mv] @ v_top
            lines.append(TRAIN_ENGLISH_SENTENCES[int(mv)][0])
        gt_face = face_map[tuple(v_top.tolist())]
        prompt = (
            "A 3D cube starts with a red sticker on its TOP face (opposite BOTTOM; FRONT opposite BACK; RIGHT opposite LEFT).\n"
            "Apply these 90-degree 3D rotations in order:\n"
            + "\n".join(f"{k+1}. {ln}" for k, ln in enumerate(lines))
            + "\nWhich face (TOP, BOTTOM, FRONT, BACK, LEFT, RIGHT) now has the red sticker? Answer with one word:"
        )
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(text, return_tensors="pt").to(qwen.device)
        with torch.no_grad():
            gen = qwen.generate(**inp, max_new_tokens=6, do_sample=False)
        ans = tok.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip().upper()
        if gt_face in ans:
            zs_correct += 1
    zs_acc = round(zs_correct / zs_total, 4)
    print(f"  Zero-Shot Qwen2.5-7B-Instruct (6-step 6-face readout, chance=0.167): acc={zs_acc:.4f} ({zs_correct}/{zs_total})", flush=True)

    # Free Qwen from VRAM now that we have its exact frozen Layer-0 sentence embeddings!
    del qwen
    torch.cuda.empty_cache()

    def make_english_3d_batch(n_samples: int, seq_len: int, seed: int, use_unseen: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(seed)
        is_noise = rng.random((n_samples, seq_len)) < 0.30
        moves = rng.integers(0, 6, size=(n_samples, seq_len))
        cls_seq = np.where(is_noise, 6, moves)  # [B, T] in 0..6

        states = np.zeros(n_samples, dtype=np.int64)
        for t in range(seq_len):
            tk = cls_seq[:, t]
            active = tk < 6
            if np.any(active):
                states[active] = SO3_MUL_TABLE[states[active], tk[active]]

        if use_unseen:
            emb_seq = unseen_bank[torch.tensor(cls_seq, dtype=torch.long, device=device)]
        else:
            # Randomly pick one of the English phrasings for each class at every step!
            emb_seq = torch.empty((n_samples, seq_len, d_qwen), device=device, dtype=torch.float32)
            for c in range(7):
                mask = cls_seq == c
                if np.any(mask):
                    bank = train_bank[c]
                    picks = torch.tensor(rng.integers(0, bank.shape[0], size=int(mask.sum())), device=device)
                    emb_seq[torch.tensor(mask, device=device)] = bank[picks]
        return emb_seq, torch.tensor(states, dtype=torch.long, device=device)

    # Build short English training stories (N in {2, 4, 6, 8} sentences only!)
    tr_eng = [make_english_3d_batch(2000, L, seed=6810 + L, use_unseen=False) for L in [2, 4, 6, 8]]

    # 1) Baseline: Contractive GRU Adapter on frozen Qwen L0 embeddings
    print("\n--- [1/2] Training Contractive GRU Adapter on Frozen Qwen2.5-7B L0 ---", flush=True)
    torch.manual_seed(6801)
    gru_ad = QwenLayer0ContractiveAdapter(d_qwen=d_qwen, d_hid=64, n_classes=24).to(device)
    opt_a = torch.optim.AdamW(gru_ad.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=140)
    for _ in range(140):
        gru_ad.train()
        for xb, yb in tr_eng:
            perm = torch.randperm(len(xb), device=device)
            for i in range(0, len(xb), 256):
                idx = perm[i : i + 256]
                loss = F.cross_entropy(gru_ad(xb[idx]), yb[idx])
                opt_a.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(gru_ad.parameters(), 1.0)
                opt_a.step()
        sched_a.step()
    gru_ad.eval()
    gru_seen, gru_unseen = {}, {}
    for L in [8, 32, 64, 256]:
        xe, ye = make_english_3d_batch(300, L, seed=68500 + L, use_unseen=False)
        gru_seen[str(L)] = round(float((gru_ad(xe).argmax(-1) == ye).float().mean().item()), 4)
        xu, yu = make_english_3d_batch(300, L, seed=68600 + L, use_unseen=True)
        gru_unseen[str(L)] = round(float((gru_ad(xu).argmax(-1) == yu).float().mean().item()), 4)
    n_gru = sum(p.numel() for p in gru_ad.parameters())
    print(f"  Contractive GRU Adapter ({n_gru}p) Seen={gru_seen} | UnseenParaphrase={gru_unseen}", flush=True)
    del gru_ad
    torch.cuda.empty_cache()

    # 2) Exact-MatrixExp-SO(6) Side-Fiber on frozen Qwen L0 embeddings!
    print("\n--- [2/2] Training Exact-MatrixExp-SO(6) Side-Fiber on Frozen Qwen2.5-7B L0 ---", flush=True)
    torch.manual_seed(6802)
    sf = QwenLayer0SO6SideFiber(d_qwen=d_qwen, d_proj=64, d_fiber=6, n_classes=24).to(device)
    rms_eng = train_precision_polish(sf, tr_eng, ep_stage1=120, ep_polish=160, lr=2.5e-3, device=device)
    n_sf = sum(p.numel() for p in sf.parameters())

    sf_seen, sf_unseen = {}, {}
    for L in [8, 32, 64, 256, 1024, 4096]:
        n_ev = 300 if L <= 256 else (128 if L == 1024 else 64)
        bs = 64 if L <= 1024 else 16
        # Seen English phrasing
        corr_s, tot_s = 0, 0
        for ci in range(0, n_ev, bs):
            cur = min(bs, n_ev - ci)
            xe, ye = make_english_3d_batch(cur, L, seed=68700 + L + ci, use_unseen=False)
            with torch.no_grad():
                corr_s += int((sf(xe).argmax(-1) == ye).sum().item())
            tot_s += cur
            del xe, ye
        sf_seen[str(L)] = round(corr_s / tot_s, 4)

        # Held-out UNSEEN English paraphrases!
        corr_u, tot_u = 0, 0
        for ci in range(0, n_ev, bs):
            cur = min(bs, n_ev - ci)
            xu, yu = make_english_3d_batch(cur, L, seed=68800 + L + ci, use_unseen=True)
            with torch.no_grad():
                corr_u += int((sf(xu).argmax(-1) == yu).sum().item())
            tot_u += cur
            del xu, yu
        sf_unseen[str(L)] = round(corr_u / tot_u, 4)
        print(f"  Qwen7B+SO(6) N={L:4d} ({L/8:5.1f}x, ~{L*8:5d} words): Seen={sf_seen[str(L)]:.4f} | UnseenParaphrase={sf_unseen[str(L)]:.4f}", flush=True)
    print(f"  Qwen7B+SO(6) ({n_sf}p, {100*n_sf/7.6e9:.5f}% of 7B) RMS spread={rms_eng}", flush=True)
    return {
        "task": "Plain-English 3D Spatial Navigation (24 SO(3) orientations + 30% English distractor sentences)",
        "zero_shot_qwen7b_6step_6face": zs_acc,
        "contractive_gru_adapter": {"n_params": n_gru, "seen_acc_by_N": gru_seen, "unseen_paraphrase_acc_by_N": gru_unseen},
        "qwen7b_exact_so6_sidefiber": {
            "n_params": n_sf,
            "pct_of_7b": round(100.0 * n_sf / 7.6e9, 5),
            "rms_path_spread": rms_eng,
            "seen_acc_by_N": sf_seen,
            "unseen_paraphrase_acc_by_N": sf_unseen,
        },
    }


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = {
        "exp67_matrixexp_1024x": run_exp67(device),
        "exp68_qwen7b_english_3d": run_exp68(device),
    }
    res["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = OUT_DIR / "exp67_68_wave13.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== WAVE 13 (EXP 67-68) COMPLETE ({res['elapsed_sec']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
