#!/usr/bin/env python3
"""
Wave 13C (Cayley Monotone-Chart + Detached-Prototype Precision Polish):
  - Why MatrixExp stalled on Dual-Reg & Qwen7B-3D while crushing S_5 (100% @ N=8,192):
    MatrixExp has 2*pi periodic wrap-around gradients when initial ||A|| is large,
    whereas Cayley (I - 0.5A)^{-1}(I + 0.5A) is strictly monotone on (-pi, pi) with
    zero periodic wrap-around!
  - Exp. 67B: Proven Cayley SheafLMv4DualRegister + Stage-2 Detached-Prototype Polish
              (pushing Dual-Reg D4xD4 from 99.25%@256 toward 100%@4096-8192!).
  - Exp. 68C: Frozen Qwen2.5-7B-Instruct Layer-0 embeddings + Cayley SO(6) Side-Fiber
              (zero gate snap, zero wrap-around, L2 reg on semantic projection for
              unseen English paraphrase generalization, zero WD on SO(6) fiber!).
"""

import json
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "wave10_finale62"))
sys.path.insert(0, str(EXP_ROOT / "wave12_exact_horizon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_exp59_to_62 import make_dual_register_programs  # noqa: E402
from run_exp64_to_66 import (  # noqa: E402
    SO3_MUL_TABLE,
    ExactOrthogonalFiber,
    SheafLMv4DualRegister,
)
from run_exp67_68 import (  # noqa: E402
    TRAIN_ENGLISH_SENTENCES,
    UNSEEN_PARAPHRASES,
    eval_horizon,
)

OUT_DIR = Path(__file__).resolve().parent / "results"


class QwenLayer0CayleySO6(nn.Module):
    """Monotone-Chart Cayley SO(6) Side-Fiber on frozen Qwen2.5-7B Layer-0 embeddings."""

    def __init__(self, d_qwen: int = 3584, d_proj: int = 64, d_fiber: int = 6, n_classes: int = 24):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_qwen), nn.Linear(d_qwen, d_proj), nn.GELU())
        self.fiber = ExactOrthogonalFiber(d_proj, d_fiber, use_act_gate=False, use_refl_gate=False)
        nn.init.normal_(self.fiber.gen.weight, std=0.04)
        self.prototypes = nn.Parameter(torch.randn(n_classes, d_fiber))
        self.logit_scale = nn.Parameter(torch.tensor(12.0))

    def forward(self, x_emb: torch.Tensor, hard_st: bool = True) -> torch.Tensor:
        z = self.proj(x_emb)
        h = self.fiber(z, hard_st=hard_st, eval_fp64=True)
        C = F.normalize(self.prototypes, dim=-1)
        return self.logit_scale.clamp(2.0, 30.0) * (h @ C.T)


def train_cayley_polish(model: nn.Module, tr_buckets, ep_s1: int, ep_polish: int, lr: float, device: str, is_dual: bool) -> float:
    # Separate param groups: small WD on semantic projection if present, ZERO WD on fiber!
    proj_params, other_params = [], []
    for name, p in model.named_parameters():
        if name.startswith("proj."):
            proj_params.append(p)
        else:
            other_params.append(p)
    groups = [{"params": other_params, "weight_decay": 0.0}]
    if proj_params:
        groups.append({"params": proj_params, "weight_decay": 1e-3})

    opt1 = torch.optim.AdamW(groups, lr=lr)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=ep_s1, eta_min=lr * 0.2)
    for _ in range(ep_s1):
        model.train()
        for xb, yb in tr_buckets:
            perm = torch.randperm(len(xb), device=device)
            for i in range(0, len(xb), 256):
                idx = perm[i : i + 256]
                if is_dual:
                    logits, geo = model.forward_with_geo(xb[idx], yb[idx], hard_st=False)
                    loss = F.cross_entropy(logits, yb[idx]) + 1.0 * geo
                else:
                    logits = model(xb[idx], hard_st=False)
                    loss = F.cross_entropy(logits, yb[idx])
                opt1.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt1.step()
        sched1.step()

    model.eval()
    with torch.no_grad():
        xb0, yb0 = tr_buckets[-1]
        s1_acc = float((model(xb0[:400], hard_st=True).argmax(-1) == yb0[:400]).float().mean().item())
    print(f"    [Stage 1 done] train acc (hard_st=True) = {s1_acc:.4f}", flush=True)

    # Stage 2: Detached-Prototype Precision Polish (zero prototype collapse, squeezes angle drift!)
    opt2 = torch.optim.AdamW(groups, lr=lr * 0.35)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=ep_polish, eta_min=1e-6)
    last_geo = 0.0
    for _ in range(ep_polish):
        model.train()
        for xb, yb in tr_buckets:
            perm = torch.randperm(len(xb), device=device)
            for i in range(0, len(xb), 256):
                idx = perm[i : i + 256]
                if is_dual:
                    e = model.tok_emb(xb[idx])
                    h_last = model.tail_trf.forward_last(e)
                    hA = model.fiberA(e, hard_st=True, eval_fp64=False)
                    hB = model.fiberB(e, hard_st=True, eval_fp64=False)
                    CA = F.normalize(model.protoA, dim=-1)
                    CB = F.normalize(model.protoB, dim=-1)
                    sc = model.logit_scale.clamp(2.0, 30.0)
                    w = F.softmax(model.query_router(e[:, -1, :] + h_last), dim=-1)
                    logits = w[:, 0:1] * (sc * (hA @ CA.T)) + w[:, 1:2] * (sc * (hB @ CB.T))
                    geoA = ((hA - CA[yb[idx]].detach()) ** 2).sum(dim=-1)
                    geoB = ((hB - CB[yb[idx]].detach()) ** 2).sum(dim=-1)
                    geo = (w[:, 0].detach() * geoA + w[:, 1].detach() * geoB).mean()
                else:
                    z = model.proj(xb[idx])
                    h = model.fiber(z, hard_st=True, eval_fp64=False)
                    C = F.normalize(model.prototypes, dim=-1)
                    logits = model.logit_scale.clamp(2.0, 30.0) * (h @ C.T)
                    geo = ((h - C[yb[idx]].detach()) ** 2).sum(dim=-1).mean()
                loss = F.cross_entropy(logits, yb[idx]) + 10.0 * geo
                opt2.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt2.step()
                last_geo = float(geo.item())
        sched2.step()
    model.eval()
    return round(float(np.sqrt(max(0.0, last_geo))), 6)


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prev_path = OUT_DIR / "exp67_68_wave13.json"
    prev = json.loads(prev_path.read_text(encoding="utf-8"))

    # --- 1) Dual-Reg D4xD4 with Cayley SheafLMv4DualRegister + Detached-Prototype Polish ---
    print("\n=== EXP 67C: Cayley SheafLM-v4 Dual-Register + Detached-Prototype Polish to N=8,192 ===", flush=True)
    torch.manual_seed(6401)
    m_dr = SheafLMv4DualRegister(vocab_size=20, n_classes=8, d_emb=48, d_fiber=8).to(device)
    tr_dr = [make_dual_register_programs(2000, L, seed=6400 + L, device=device) for L in [4, 6, 8, 10]]
    rms_dr = train_cayley_polish(m_dr, tr_dr, ep_s1=140, ep_polish=220, lr=3.0e-3, device=device, is_dual=True)
    horizons = [8, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    c_dr = {}
    for L in horizons:
        n_ev = 400 if L <= 1024 else 160
        c_dr[str(L)] = eval_horizon(m_dr, make_dual_register_programs, L, n_ev, seed=67200 + L, device=device)
        print(f"  Cayley+Polish Dual-Reg    N={L:4d} ({L/8:6.1f}x): acc={c_dr[str(L)]:.4f}", flush=True)
    print(f"  Dual-Reg RMS spread={rms_dr}", flush=True)
    prev["exp67_matrixexp_1024x"]["models"][1] = {
        "name": "SheafLM-v4.5 Cayley+DetachedPolish (Dual-Reg D4xD4 + 20% NOOP)",
        "n_params": sum(p.numel() for p in m_dr.parameters()),
        "rms_path_spread": rms_dr,
        "acc_by_N": c_dr,
    }
    del m_dr, tr_dr
    torch.cuda.empty_cache()

    # --- 2) Frozen Qwen2.5-7B-Instruct L0 + Cayley SO(6) Side-Fiber ---
    print("\n=== EXP 68C: Frozen Qwen2.5-7B L0 + Cayley SO(6) Side-Fiber on Plain-English 3D Navigation ===", flush=True)
    model_id = "Qwen/Qwen2.5-7B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    qwen = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
    qwen.eval()
    emb_table = qwen.get_input_embeddings()
    d_qwen = emb_table.weight.shape[1]

    @torch.no_grad()
    def encode_sentence_l0(sentence: str) -> torch.Tensor:
        ids = tok(sentence, return_tensors="pt", add_special_tokens=False)["input_ids"].to(emb_table.weight.device)
        return emb_table(ids).float().mean(dim=1).squeeze(0).to(device)

    train_bank = {c: torch.stack([encode_sentence_l0(s) for s in sents], dim=0) for c, sents in TRAIN_ENGLISH_SENTENCES.items()}
    unseen_bank = torch.stack([encode_sentence_l0(UNSEEN_PARAPHRASES[c]) for c in range(7)], dim=0)
    del qwen
    torch.cuda.empty_cache()

    def make_english_3d_batch(n_samples: int, seq_len: int, seed: int, use_unseen: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(seed)
        is_noise = rng.random((n_samples, seq_len)) < 0.30
        moves = rng.integers(0, 6, size=(n_samples, seq_len))
        cls_seq = np.where(is_noise, 6, moves)
        states = np.zeros(n_samples, dtype=np.int64)
        for t in range(seq_len):
            tk = cls_seq[:, t]
            active = tk < 6
            if np.any(active):
                states[active] = SO3_MUL_TABLE[states[active], tk[active]]
        if use_unseen:
            emb_seq = unseen_bank[torch.tensor(cls_seq, dtype=torch.long, device=device)]
        else:
            emb_seq = torch.empty((n_samples, seq_len, d_qwen), device=device, dtype=torch.float32)
            for c in range(7):
                mask = cls_seq == c
                if np.any(mask):
                    bank = train_bank[c]
                    picks = torch.tensor(rng.integers(0, bank.shape[0], size=int(mask.sum())), device=device)
                    emb_seq[torch.tensor(mask, device=device)] = bank[picks]
        return emb_seq, torch.tensor(states, dtype=torch.long, device=device)

    tr_eng = [make_english_3d_batch(2000, L, seed=6810 + L, use_unseen=False) for L in [2, 4, 6, 8]]
    torch.manual_seed(6802)
    sf = QwenLayer0CayleySO6(d_qwen=d_qwen, d_proj=64, d_fiber=6, n_classes=24).to(device)
    rms_eng = train_cayley_polish(sf, tr_eng, ep_s1=120, ep_polish=180, lr=2.5e-3, device=device, is_dual=False)
    n_sf = sum(p.numel() for p in sf.parameters())

    sf_seen, sf_unseen = {}, {}
    for L in [8, 32, 64, 256, 1024, 4096]:
        n_ev = 300 if L <= 256 else (128 if L == 1024 else 64)
        bs = 64 if L <= 1024 else 16
        corr_s, tot_s = 0, 0
        for ci in range(0, n_ev, bs):
            cur = min(bs, n_ev - ci)
            xe, ye = make_english_3d_batch(cur, L, seed=68700 + L + ci, use_unseen=False)
            with torch.no_grad():
                corr_s += int((sf(xe).argmax(-1) == ye).sum().item())
            tot_s += cur
            del xe, ye
        sf_seen[str(L)] = round(corr_s / tot_s, 4)

        corr_u, tot_u = 0, 0
        for ci in range(0, n_ev, bs):
            cur = min(bs, n_ev - ci)
            xu, yu = make_english_3d_batch(cur, L, seed=68800 + L + ci, use_unseen=True)
            with torch.no_grad():
                corr_u += int((sf(xu).argmax(-1) == yu).sum().item())
            tot_u += cur
            del xu, yu
        sf_unseen[str(L)] = round(corr_u / tot_u, 4)
        print(f"  Qwen7B+CayleySO(6) N={L:4d} ({L/8:5.1f}x, ~{L*8:5d} words): Seen={sf_seen[str(L)]:.4f} | UnseenParaphrase={sf_unseen[str(L)]:.4f}", flush=True)
    print(f"  Qwen7B+CayleySO(6) ({n_sf}p, {100*n_sf/7.6e9:.5f}% of 7B) RMS spread={rms_eng}", flush=True)

    prev["exp68_qwen7b_english_3d"]["qwen7b_exact_so6_sidefiber"] = {
        "n_params": n_sf,
        "pct_of_7b": round(100.0 * n_sf / 7.6e9, 5),
        "rms_path_spread": rms_eng,
        "seen_acc_by_N": sf_seen,
        "unseen_paraphrase_acc_by_N": sf_unseen,
    }
    prev["elapsed_sec_fix"] = round(time.time() - t0, 1)
    prev_path.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    print(f"\n=== WAVE 13C COMPLETE ({prev['elapsed_sec_fix']}s) -> {prev_path} ===", flush=True)


if __name__ == "__main__":
    main()
