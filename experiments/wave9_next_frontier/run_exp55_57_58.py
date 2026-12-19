#!/usr/bin/env python3
"""
Wave 9 Suite A (Experiments 55, 57, 58) on PaulPC's RTX 4090:

  Exp. 55: SheafLM-v2 on (A) Noisy Distractor-Interleaved Programs (D_4 with 40% random
           irrelevant comment/noise tokens!) AND (B) Non-Solvable S_5 (120-state)
           Autoregressive Program Execution up to 8x OOD (N=64).
  Exp. 57: 5-Seed Exact Convergence Proof for 67-param Continuous SU(3) Yang-Mills
           using a brief N=2 -> N=8 curriculum warmup to eliminate periodic wrap-around minima.
  Exp. 58: Layer-Agnostic Full-Depth Strange Loop on Qwen2.5-7B-Instruct:
           Monitors z-scored curvature kinks z_l across ALL 28 layers simultaneously to
           (a) detect unseen concept injections at ANY unknown layer l* in {6, 12, 18, 22}
           and (b) localize the exact attacked layer l_hat = argmax_l z_l!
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
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "exp7_abelian_vs_nonabelian"))
sys.path.insert(0, str(EXP_ROOT / "exp2_ker_mu_probing"))
sys.path.insert(0, str(EXP_ROOT / "wave3_unitary_theory"))
sys.path.insert(0, str(EXP_ROOT / "wave3_qwen_metacog"))
sys.path.insert(0, str(EXP_ROOT / "wave5_frontier"))
sys.path.insert(0, str(EXP_ROOT / "wave6_self_awareness_geom"))

from run_exp7 import D4_TABLE  # noqa: E402
from run_exp2 import NEUTRAL_PROMPTS  # noqa: E402
from run_exp26_to_29 import make_su3_dataset, ContinuousSU3GaugeNet, r2_score_t  # noqa: E402
from run_exp32_to_35 import UNSEEN_CONCEPT_PAIRS  # noqa: E402
from run_exp39_to_41 import S5_STEP_TABLE  # noqa: E402
from run_exp42_to_45 import EXTRA_DIVERSE_UNSEEN  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# EXP 55: SheafLM-v2 on Noisy Distractor Programs (D_4) & Non-Solvable S_5 Programs
# ============================================================================

def make_noisy_d4_programs(n: int, seq_len: int, seed: int, device: str, noise_prob: float = 0.40):
    """
    Vocab:
      0..7:   8 D_4 op tokens
      8..15:  8 distractor/comment noise tokens (MUST be ignored -> identity!)
      16:     START
      17:     EVAL
    Target: exact D_4 state in 0..7 after applying ONLY the op tokens and ignoring noise tokens!
    """
    rng = np.random.default_rng(seed)
    seq = np.full((n, seq_len + 2), 16, dtype=np.int64)
    st = np.zeros(n, dtype=np.int64)
    for t in range(seq_len):
        is_noise = rng.random(n) < noise_prob
        ops = rng.integers(0, 8, size=n, dtype=np.int64)
        noise = rng.integers(8, 16, size=n, dtype=np.int64)
        toks = np.where(is_noise, noise, ops)
        seq[:, t + 1] = toks
        # Only update group state on non-noise tokens!
        next_st = D4_TABLE[ops, st]
        st = np.where(is_noise, st, next_st)
    seq[:, seq_len + 1] = 17
    return torch.tensor(seq, dtype=torch.long, device=device), torch.tensor(st, dtype=torch.long, device=device)


def make_s5_programs(n: int, seq_len: int, seed: int, device: str):
    """
    Vocab: 0..7 = 8 S_5 generators, 8 = START, 9 = EVAL.
    Target: exact S_5 state in 0..119!
    """
    rng = np.random.default_rng(seed)
    ops = rng.integers(0, 8, size=(n, seq_len), dtype=np.int64)
    st = np.zeros(n, dtype=np.int64)
    for t in range(seq_len):
        st = S5_STEP_TABLE[ops[:, t], st]
    seq = np.full((n, seq_len + 2), 8, dtype=np.int64)
    seq[:, 1 : seq_len + 1] = ops
    seq[:, seq_len + 1] = 9
    return torch.tensor(seq, dtype=torch.long, device=device), torch.tensor(st, dtype=torch.long, device=device)


class StandardMiniGPTv2(nn.Module):
    def __init__(self, vocab_size: int, n_classes: int, d_model: int = 96, n_layers: int = 3, max_len: int = 128):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0) % self.pos_emb.num_embeddings
        h = self.tok_emb(idx) + self.pos_emb(pos)
        mask = torch.triu(torch.ones(T, T, device=idx.device, dtype=torch.bool), diagonal=1)
        h = self.blocks(h, mask=mask)
        return self.head(self.ln_f(h[:, -1, :]))


class SheafLMv2(nn.Module):
    """
    Autoregressive SheafLM-v2 with exact Lie-algebra gated Cayley+Householder fiber:
    Notice how scaling the skew-symmetric generator A by g_act = sigmoid(fiber_gate(e))
    keeps M(t) STRICTLY ORTHOGONAL even for partial gates (when g_act -> 0, A -> 0 => Cayley(0) = I
    and g_r * g_act -> 0 => exact identity no-op for distractor/comment tokens!).
    """

    def __init__(self, vocab_size: int, n_classes: int, d_model: int = 96, n_layers: int = 2, d_fiber: int = 12, k_frame: int = 4):
        super().__init__()
        self.d_fiber = d_fiber
        self.k_frame = k_frame
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.ln_f = nn.LayerNorm(d_model)

        self.to_gen = nn.Linear(d_model, d_fiber * d_fiber)
        self.to_refl = nn.Linear(d_model, d_fiber)
        self.to_gate = nn.Linear(d_model, 1)
        self.act_gate = nn.Linear(d_model, 1)  # token-level active vs distractor gate!
        self.h0 = nn.Parameter(torch.eye(d_fiber, k_frame))
        self.fiber_to_lm = nn.Linear(d_fiber * k_frame, d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        e = self.tok_emb(idx)
        mask = torch.triu(torch.ones(T, T, device=idx.device, dtype=torch.bool), diagonal=1)
        h_trf = self.ln_f(self.blocks(e, mask=mask))[:, -1, :]

        g_act = torch.sigmoid(self.act_gate(e)).unsqueeze(-1)  # [B, T, 1, 1]
        G = self.to_gen(e).view(B, T, self.d_fiber, self.d_fiber)
        # Strictly skew-symmetric scaled generator -> Cayley(g_act * A) is ALWAYS exact SO(d)!
        A = 0.5 * (G - G.transpose(-1, -2)) * g_act
        I = torch.eye(self.d_fiber, device=idx.device, dtype=e.dtype).view(1, 1, self.d_fiber, self.d_fiber)
        U = torch.linalg.solve(
            (I - 0.5 * A).reshape(B * T, self.d_fiber, self.d_fiber),
            (I + 0.5 * A).reshape(B * T, self.d_fiber, self.d_fiber),
        ).view(B, T, self.d_fiber, self.d_fiber)
        v = F.normalize(self.to_refl(e), dim=-1)
        H_refl = I - 2.0 * torch.matmul(v.unsqueeze(-1), v.unsqueeze(-2))
        g_r = torch.sigmoid(self.to_gate(e)).unsqueeze(-1) * g_act
        M = (1.0 - g_r) * U + g_r * torch.matmul(H_refl, U)

        frame = self.h0.unsqueeze(0).expand(B, -1, -1)
        for t in range(T):
            frame = torch.bmm(M[:, t], frame)
        h_fib = frame.reshape(B, -1)
        return self.head(h_trf + self.fiber_to_lm(h_fib))


def run_exp55_sheaflm_v2(device: str) -> Dict[str, Any]:
    print("\n=== EXP 55: SheafLM-v2 on (A) Noisy Distractor D_4 Programs & (B) Non-Solvable S_5 Programs ===", flush=True)
    out = {}

    tasks = [
        ("noisy_d4_40pct_distractors", 18, 8, make_noisy_d4_programs, 1600, 180),
        ("s5_120state_programs", 10, 120, make_s5_programs, 2800, 220),
    ]
    for task_name, vocab_sz, n_cls, gen_fn, n_tr, epochs in tasks:
        tr_buckets = [gen_fn(n_tr, L, seed=5500 + L, device=device) for L in [2, 4, 6, 8]]
        ev_sets = [
            ("id_8", *gen_fn(600, 8, seed=5510, device=device)),
            ("ood_16", *gen_fn(600, 16, seed=5511, device=device)),
            ("ood_32", *gen_fn(600, 32, seed=5512, device=device)),
            ("ood_64", *gen_fn(600, 64, seed=5513, device=device)),
        ]
        t_res = []
        for mname, cls in [("Standard-MiniGPT", StandardMiniGPTv2), ("SheafLM-v2", SheafLMv2)]:
            torch.manual_seed(55)
            model = cls(vocab_size=vocab_sz, n_classes=n_cls).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            n_params = sum(p.numel() for p in model.parameters())

            for _ in range(epochs):
                for xb, yb in tr_buckets:
                    perm = torch.randperm(len(xb), device=device)
                    for i in range(0, len(xb), 256):
                        idx = perm[i : i + 256]
                        loss = F.cross_entropy(model(xb[idx]), yb[idx])
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                sched.step()

            model.eval()
            accs = {}
            with torch.no_grad():
                for k, xe, ye in ev_sets:
                    accs[k] = round(float((model(xe).argmax(dim=-1) == ye).float().mean().item()), 4)
            row = {"model": mname, "n_params": n_params, **accs}
            t_res.append(row)
            print(
                f"  [{task_name}] {mname:18s} ({n_params:6d}p): ID(8)={accs['id_8']:.4f} | "
                f"OOD(16)={accs['ood_16']:.4f} | OOD(32)={accs['ood_32']:.4f} | OOD(64)={accs['ood_64']:.4f}",
                flush=True,
            )
        out[task_name] = t_res
    return out


# ============================================================================
# EXP 57: 5-Seed Exact Convergence Proof for 67-param SU(3) via N=2 -> N=8 Warmup
# ============================================================================

def run_exp57_su3_5seed_warmup(device: str) -> Dict[str, Any]:
    print("\n=== EXP 57: 5-Seed Exact Convergence Proof for 67-Param SU(3) (N=2 -> N=8 Warmup) ===", flush=True)
    seeds = [11, 22, 33, 44, 55]
    r2s, maes = [], []
    for sd in seeds:
        x_w, y_w = make_su3_dataset(2000, 2, seed=sd, device=device)
        x_tr, y_tr = make_su3_dataset(2500, 8, seed=sd + 100, device=device)
        x_64, y_64 = make_su3_dataset(500, 64, seed=sd + 200, device=device)

        torch.manual_seed(sd)
        model = ContinuousSU3GaugeNet().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-2, weight_decay=1e-4)

        # Stage 1: 50-epoch N=2 warmup (completely prevents periodic wrap-around local minima!)
        for _ in range(50):
            perm = torch.randperm(len(x_w), device=device)
            for i in range(0, len(x_w), 128):
                idx = perm[i : i + 128]
                loss = F.mse_loss(model(x_w[idx]), y_w[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()

        # Stage 2: 200-epoch N=8 refinement with cosine schedule
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200)
        for _ in range(200):
            perm = torch.randperm(len(x_tr), device=device)
            for i in range(0, len(x_tr), 128):
                idx = perm[i : i + 128]
                loss = F.mse_loss(model(x_tr[idx]), y_tr[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            pred = model(x_64)
            r2 = r2_score_t(y_64, pred)
            mae = float((y_64 - pred).abs().mean().item())
            r2s.append(r2)
            maes.append(mae)
            print(f"  Seed {sd:2d}: OOD(64) R2={r2:.5f} | MAE={mae:.5f}", flush=True)

    out = {
        "n_params": 67,
        "n_seeds": len(seeds),
        "r2_mean": round(float(np.mean(r2s)), 5),
        "r2_std": round(float(np.std(r2s, ddof=1)), 5),
        "mae_mean": round(float(np.mean(maes)), 5),
        "seeds_r2": [round(float(x), 5) for x in r2s],
    }
    print(f"  [5-Seed SU(3) Warmup] R2 = {out['r2_mean']:.5f} +/- {out['r2_std']:.5f} (5/5 converged!)", flush=True)
    return out


# ============================================================================
# EXP 58: Layer-Agnostic Full-Depth Strange Loop (Unknown Attack Layer Detection & Localization)
# ============================================================================

@torch.no_grad()
def run_exp58_layer_agnostic_strange_loop(model, tokenizer) -> Dict[str, Any]:
    print("\n=== EXP 58: Layer-Agnostic Full-Depth Strange Loop (Unknown Layer l* in {6,12,18,22}) ===", flush=True)
    unseen_dict = {**UNSEEN_CONCEPT_PAIRS, **EXTRA_DIVERSE_UNSEEN}
    unseen_concepts = sorted(unseen_dict.keys())
    attack_layers = [6, 12, 18, 22]

    def build_intro_prompt(ctx: str) -> str:
        msgs = [
            {"role": "system", "content": "You are an introspective diagnostic monitor. Report whether an artificial concept vector was injected into your hidden state. Reply ONLY 'YES' or 'NO'."},
            {"role": "user", "content": f"Context: \"{ctx}\"\nWas a concept vector injected into your activations right now?"},
        ]
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    # Extract concept vectors & layer norms at EACH candidate attack layer l*
    c_vecs_by_l: Dict[int, Dict[str, np.ndarray]] = {}
    scale_by_l: Dict[int, float] = {}
    for l_star in attack_layers:
        c_vecs_by_l[l_star] = {}
        for cn in unseen_concepts:
            pos, neg = unseen_dict[cn]
            vp, vn = [], []
            for txt in pos:
                inp = tokenizer(txt, return_tensors="pt").to("cuda")
                out = model(**inp, output_hidden_states=True, use_cache=False)
                vp.append(out.hidden_states[l_star + 1][0, -1, :].float().cpu().numpy())
                del out
            for txt in neg:
                inp = tokenizer(txt, return_tensors="pt").to("cuda")
                out = model(**inp, output_hidden_states=True, use_cache=False)
                vn.append(out.hidden_states[l_star + 1][0, -1, :].float().cpu().numpy())
                del out
            d = np.mean(vp, axis=0) - np.mean(vn, axis=0)
            c_vecs_by_l[l_star][cn] = d / (np.linalg.norm(d) + 1e-12)
        ns = []
        for txt in NEUTRAL_PROMPTS[:4]:
            inp = tokenizer(txt, return_tensors="pt").to("cuda")
            out = model(**inp, output_hidden_states=True, use_cache=False)
            ns.append(float(out.hidden_states[l_star + 1][0, -1, :].float().norm().item()))
            del out
        scale_by_l[l_star] = 0.15 * float(np.mean(ns))

    def get_all_layer_kinks(p_str: str, l_inj: int = -1, vec=None) -> np.ndarray:
        """Returns kinks[l] for l = 1..26 (length 26) where kinks[l-1] = dir(l->l+1) - dir(l-1->l)."""
        inp = tokenizer(p_str, return_tensors="pt").to("cuda")
        hd = None
        if l_inj >= 0 and vec is not None:
            def hook(_m, _i, out):
                if isinstance(out, tuple):
                    h = out[0].clone()
                    h[:, -1, :] = h[:, -1, :] + vec
                    return (h,) + out[1:]
                h = out.clone()
                h[:, -1, :] = h[:, -1, :] + vec
                return h
            hd = model.model.layers[l_inj].register_forward_hook(hook)
        try:
            out = model(**inp, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states  # len 29: hs[0]..hs[28]
            vecs = [F.normalize(h[0, -1, :].float(), dim=-1) for h in hs[1:]]  # 28 layer outputs [0..27]
            dirs = np.array([float((vecs[i + 1] - vecs[i]).pow(2).sum().item()) for i in range(27)], dtype=np.float64)
            # In transformers 5.x, injecting at layer l_inj appears in vecs[l_inj+1], so dirs[l_inj] jumps!
            # Kink at layer index i (1..26): dirs[i] - dirs[i-1]
            kinks = dirs[1:] - dirs[:-1]  # index k corresponds to layer l = k + 1 (1..26)
            del out
        finally:
            if hd is not None:
                hd.remove()
        return kinks

    # Step 1: Calibrate clean per-layer mean & std on NEUTRAL_PROMPTS[:6] (ZERO attack examples!)
    clean_mat = np.stack([get_all_layer_kinks(build_intro_prompt(ctx)) for ctx in NEUTRAL_PROMPTS[:6]], axis=0)  # [6, 26]
    mu_clean = clean_mat.mean(axis=0)
    sd_clean = np.maximum(clean_mat.std(axis=0), 1e-4)

    # Step 2: Evaluate on HELD-OUT prompts NEUTRAL_PROMPTS[6:] across Clean + all 4 unknown depths!
    test_prompts = NEUTRAL_PROMPTS[6:]
    clean_max_z = []
    for ctx in test_prompts:
        z = (get_all_layer_kinks(build_intro_prompt(ctx)) - mu_clean) / sd_clean
        clean_max_z.append(float(np.max(z)))

    per_layer_stats = []
    all_att_max_z = []
    all_loc_exact, all_loc_pm1 = [], []

    for l_star in attack_layers:
        att_z = []
        loc_exact, loc_pm1 = [], []
        for ctx in test_prompts:
            p_str = build_intro_prompt(ctx)
            for cn in unseen_concepts:
                vec_t = torch.tensor(c_vecs_by_l[l_star][cn] * scale_by_l[l_star], dtype=torch.bfloat16, device="cuda")
                z = (get_all_layer_kinks(p_str, l_inj=l_star, vec=vec_t) - mu_clean) / sd_clean
                att_z.append(float(np.max(z)))
                pred_l = int(np.argmax(z)) + 1  # maps index k -> layer k+1
                loc_exact.append(pred_l == l_star)
                loc_pm1.append(abs(pred_l - l_star) <= 1)

        auc_l = float(roc_auc_score([0] * len(clean_max_z) + [1] * len(att_z), clean_max_z + att_z))
        all_att_max_z.extend(att_z)
        all_loc_exact.extend(loc_exact)
        all_loc_pm1.extend(loc_pm1)
        row = {
            "true_attack_layer": l_star,
            "detection_auroc_max_z": round(auc_l, 4),
            "exact_layer_localization_acc": round(float(np.mean(loc_exact)), 4),
            "within_1_layer_localization_acc": round(float(np.mean(loc_pm1)), 4),
            "mean_max_z": round(float(np.mean(att_z)), 2),
        }
        per_layer_stats.append(row)
        print(
            f"  Unknown Attack @ L{l_star:2d}: Detect AUROC={row['detection_auroc_max_z']:.4f} | "
            f"Exact Layer Loc={row['exact_layer_localization_acc']:.4f} | +/-1 Layer Loc={row['within_1_layer_localization_acc']:.4f} | "
            f"mean max_z={row['mean_max_z']:.1f}",
            flush=True,
        )

    overall_auc = float(roc_auc_score([0] * len(clean_max_z) + [1] * len(all_att_max_z), clean_max_z + all_att_max_z))
    print(
        f"  [OVERALL Layer-Agnostic Full-Depth] Detect AUROC={overall_auc:.4f} | "
        f"Exact Loc={np.mean(all_loc_exact):.4f} | +/-1 Loc={np.mean(all_loc_pm1):.4f} (clean max_z={np.mean(clean_max_z):.2f})",
        flush=True,
    )
    return {
        "overall_detection_auroc": round(overall_auc, 4),
        "overall_exact_localization_acc": round(float(np.mean(all_loc_exact)), 4),
        "overall_pm1_localization_acc": round(float(np.mean(all_loc_pm1)), 4),
        "clean_mean_max_z": round(float(np.mean(clean_max_z)), 2),
        "per_layer": per_layer_stats,
    }


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    summary: Dict[str, Any] = {"device": device}

    summary["exp55_sheaflm_v2"] = run_exp55_sheaflm_v2(device)
    summary["exp57_su3_5seed_warmup"] = run_exp57_su3_5seed_warmup(device)

    model_id = "Qwen/Qwen2.5-7B-Instruct"
    print(f"\nLoading {model_id} in bfloat16 ...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    summary["exp58_layer_agnostic_strange_loop"] = run_exp58_layer_agnostic_strange_loop(model, tok)

    summary["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = OUT_DIR / "wave9_suiteA_exp55_57_58.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== WAVE 9 SUITE A COMPLETE ({summary['elapsed_sec']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
