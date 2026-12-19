#!/usr/bin/env python3
"""
Wave 5 Frontier Suite (Experiments 39, 40, 41) on PaulPC's RTX 4090:

  Exp. 39: S_5 (Non-Solvable Group, 120 Elements, Provably Outside TC^0!)
           Unitary-Residual-Transformer vs. Standard-LayerNorm-Transformer
           trained on T in {2, 4, 6, 8} and tested up to 8x OOD (N=64, chance = 0.83%).
  Exp. 40: Grafted O(16) Cayley Unitary Side-Fiber ("Unitary LoRA") on Frozen Qwen2.5-7B-Instruct
           Comparing Frozen Qwen2.5-7B + MLP Readout vs. Frozen Qwen2.5-7B + Unitary Side-Fiber
           on natural-language D_4 group state-tracking prompts (ID N=6 -> OOD N=16, 32, 64).
  Exp. 41: Verbal Introspection K-Concept Scaling Phase Transition (K in {4, 16, 32, 64})
           Sweeping training concept diversity K on Qwen2.5-7B (L23-27 LoRA) and evaluating
           zero-shot generalization on 16 permanently held-out UNSEEN concepts + clean/random FP.
"""

import gc
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "exp7_abelian_vs_nonabelian"))
sys.path.insert(0, str(EXP_ROOT / "exp2_ker_mu_probing"))

from run_exp7 import D4_TABLE  # noqa: E402
from run_exp2 import NEUTRAL_PROMPTS  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# EXP 39: S_5 (Non-Solvable Group, 120 States, Outside TC^0) at 8x OOD (N=64)
# ============================================================================

S5_PERMS = list(itertools.permutations(range(5)))  # 120 permutations
S5_TO_IDX = {p: i for i, p in enumerate(S5_PERMS)}


def compose_s5(p: Tuple[int, ...], q: Tuple[int, ...]) -> Tuple[int, ...]:
    """(p o q)(i) = p[q[i]]"""
    return tuple(p[q[i]] for i in range(5))


# 8 generators covering all of S_5 rapidly (identity, 5-cycles, transpositions, 3-cycles, 4-cycle)
S5_GENS = [
    (0, 1, 2, 3, 4),  # e
    (1, 0, 2, 3, 4),  # (0 1)
    (0, 2, 1, 3, 4),  # (1 2)
    (0, 1, 3, 2, 4),  # (2 3)
    (0, 1, 2, 4, 3),  # (3 4)
    (1, 2, 3, 4, 0),  # (0 1 2 3 4)
    (1, 2, 0, 3, 4),  # (0 1 2)
    (0, 2, 3, 4, 1),  # (1 2 3 4)
]

# Precompute exact composition table [8, 120] -> 120
S5_STEP_TABLE = np.zeros((len(S5_GENS), 120), dtype=np.int64)
for gi, g in enumerate(S5_GENS):
    for si, s in enumerate(S5_PERMS):
        S5_STEP_TABLE[gi, si] = S5_TO_IDX[compose_s5(g, s)]


def make_s5_seq(n: int, seq_len: int, seed: int):
    rng = np.random.default_rng(seed)
    toks = rng.integers(0, len(S5_GENS), size=(n, seq_len), dtype=np.int64)
    state = np.zeros(n, dtype=np.int64)
    for t in range(seq_len):
        state = S5_STEP_TABLE[toks[:, t], state]
    return torch.tensor(toks, dtype=torch.long), torch.tensor(state, dtype=torch.long)


class StandardCausalTransformerS5(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4, max_len: int = 128):
        super().__init__()
        self.emb = nn.Embedding(len(S5_GENS), d_model)
        self.pos = nn.Embedding(max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 120)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        pos_ids = torch.arange(T, device=x.device).unsqueeze(0) % self.pos.num_embeddings
        h = self.emb(x) + self.pos(pos_ids)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.enc(h, mask=mask)
        return self.head(self.ln(h[:, -1, :]))


class UnitaryTransportTransformerS5(nn.Module):
    """
    Causal Transformer equipped with a parallel-transport O(d_fiber) Cayley+Householder
    matrix-state fiber (tracks a k-frame H in R^{d_fiber x k} so non-Abelian S_5 has
    a faithful matrix representation!).
    """

    def __init__(self, d_model: int = 48, d_fiber: int = 12, k_frame: int = 4, n_heads: int = 4):
        super().__init__()
        self.d_fiber = d_fiber
        self.k_frame = k_frame
        self.emb = nn.Embedding(len(S5_GENS), d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.attn = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.to_gen = nn.Linear(d_model, d_fiber * d_fiber)
        self.to_refl = nn.Linear(d_model, d_fiber)
        self.to_gate = nn.Linear(d_model, 1)
        # Orthonormal k-frame initial state (k_frame=4 -> tracks full S_5 permutation matrix!)
        self.h0 = nn.Parameter(torch.eye(d_fiber, k_frame))
        self.head = nn.Linear(d_fiber * k_frame, 120)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        e = self.emb(x)
        ctx = e + 0.05 * self.attn(e, mask=torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1))
        G = self.to_gen(ctx).view(B, T, self.d_fiber, self.d_fiber)
        A = 0.5 * (G - G.transpose(-1, -2))
        I = torch.eye(self.d_fiber, device=x.device, dtype=ctx.dtype).view(1, 1, self.d_fiber, self.d_fiber)
        U = torch.linalg.solve(
            (I - 0.5 * A).reshape(B * T, self.d_fiber, self.d_fiber),
            (I + 0.5 * A).reshape(B * T, self.d_fiber, self.d_fiber),
        ).view(B, T, self.d_fiber, self.d_fiber)
        v = F.normalize(self.to_refl(ctx), dim=-1)
        H_refl = I - 2.0 * torch.matmul(v.unsqueeze(-1), v.unsqueeze(-2))
        g = torch.sigmoid(self.to_gate(ctx)).unsqueeze(-1)
        M = (1.0 - g) * U + g * torch.matmul(H_refl, U)

        frame = self.h0.unsqueeze(0).expand(B, -1, -1)  # [B, d_fiber, k_frame]
        for t in range(T):
            frame = torch.bmm(M[:, t], frame)
        return self.head(frame.reshape(B, -1))


def run_exp39_s5(device: str) -> Dict[str, Any]:
    print("\n=== EXP 39: S_5 (Non-Solvable Group, 120 States, Outside TC^0) at 8x OOD (N=64) ===", flush=True)
    train_buckets = [make_s5_seq(3000, L, seed=3900 + L) for L in [2, 4, 6, 8]]
    train_buckets = [(x.to(device), y.to(device)) for x, y in train_buckets]
    eval_sets = [
        ("id_8", *[t.to(device) for t in make_s5_seq(1000, 8, seed=3910)]),
        ("ood_16", *[t.to(device) for t in make_s5_seq(1000, 16, seed=3911)]),
        ("ood_32", *[t.to(device) for t in make_s5_seq(1000, 32, seed=3912)]),
        ("ood_64", *[t.to(device) for t in make_s5_seq(1000, 64, seed=3913)]),
    ]

    results = []
    for name, cls in [("Standard-LayerNorm-Transformer-S5", StandardCausalTransformerS5),
                      ("Unitary-Residual-Transformer-S5", UnitaryTransportTransformerS5)]:
        torch.manual_seed(39)
        model = cls().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=220)
        n_params = sum(p.numel() for p in model.parameters())

        for epoch in range(220):
            for xb, yb in train_buckets:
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
            for k, xe, ye in eval_sets:
                accs[k] = round(float((model(xe).argmax(dim=-1) == ye).float().mean().item()), 4)
        row = {"model": name, "n_params": n_params, "chance": round(1.0 / 120.0, 4), **accs}
        results.append(row)
        print(
            f"  {name:34s} ({n_params:5d}p): ID(8)={accs['id_8']:.4f} | OOD(16)={accs['ood_16']:.4f} | "
            f"OOD(32)={accs['ood_32']:.4f} | OOD(64)={accs['ood_64']:.4f}",
            flush=True,
        )
    return {"group": "S_5 (120 elements, non-solvable)", "models": results}


# ============================================================================
# EXP 40: Grafted O(12) Unitary Side-Fiber ("Unitary LoRA") on Frozen Qwen2.5-7B
# ============================================================================

D4_WORDS = [
    "stay", "rot90", "rot180", "rot270",
    "flipH", "flipV", "flipD1", "flipD2",
]


@torch.no_grad()
def extract_qwen_d4_features(model, tokenizer, n_samples: int, seq_len: int, seed: int, layer_idx: int = 18):
    """
    Runs frozen Qwen2.5-7B-Instruct on natural-language D_4 move sequences and extracts
    the hidden state at the final token of each move word -> [N, seq_len, D] float32.
    """
    rng = np.random.default_rng(seed)
    toks = rng.integers(0, 8, size=(n_samples, seq_len), dtype=np.int64)
    states = np.zeros(n_samples, dtype=np.int64)
    for t in range(seq_len):
        states = D4_TABLE[toks[:, t], states]

    # Pre-encode single-token move IDs cleanly by using distinct single-token words
    # Format: "Moves: stay rot90 flipH ..."
    # To align exact token positions reliably, encode each move as a single space-prefixed word
    # and take the last subtoken of each move!
    D = model.config.hidden_size
    feats = torch.zeros((n_samples, seq_len, D), dtype=torch.float32)

    prefix_ids = tokenizer.encode("Track square symmetry moves:", add_special_tokens=False)
    word_ids = [tokenizer.encode(" " + w, add_special_tokens=False) for w in D4_WORDS]

    for i in range(n_samples):
        seq_ids = list(prefix_ids)
        end_positions = []
        for t in range(seq_len):
            wids = word_ids[int(toks[i, t])]
            seq_ids.extend(wids)
            end_positions.append(len(seq_ids) - 1)
        inp = torch.tensor([seq_ids], dtype=torch.long, device="cuda")
        out = model(input_ids=inp, output_hidden_states=True, use_cache=False)
        h_layer = out.hidden_states[layer_idx + 1][0]  # [L_seq, D]
        feats[i] = h_layer[end_positions].float().cpu()
        del out
    return feats, torch.tensor(states, dtype=torch.long)


class QwenMLPReadoutBaseline(nn.Module):
    """Standard contractive GRU/MLP readout on frozen Qwen2.5-7B hidden states."""

    def __init__(self, d_in: int = 3584, d_hid: int = 64):
        super().__init__()
        self.proj = nn.Linear(d_in, d_hid)
        self.h0 = nn.Parameter(torch.randn(1, d_hid) * 0.1)
        self.ff = nn.Sequential(nn.Linear(d_hid * 2, d_hid * 2), nn.GELU(), nn.Linear(d_hid * 2, d_hid))
        self.ln = nn.LayerNorm(d_hid)
        self.head = nn.Linear(d_hid, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_in]
        B, T, _ = x.shape
        z = self.proj(x)
        h = self.h0.expand(B, -1)
        for t in range(T):
            h = self.ln(h + self.ff(torch.cat([h, z[:, t, :]], dim=-1)))
        return self.head(h)


class QwenUnitarySideFiber(nn.Module):
    """
    Grafted O(12) Cayley+Householder Unitary Side-Fiber reading frozen Qwen2.5-7B
    layer-18 hidden states at each move token and transporting a norm-preserving fiber!
    """

    def __init__(self, d_in: int = 3584, d_bottleneck: int = 32, d_fiber: int = 12):
        super().__init__()
        self.d_fiber = d_fiber
        self.down = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_bottleneck), nn.GELU())
        self.to_gen = nn.Linear(d_bottleneck, d_fiber * d_fiber)
        self.to_refl = nn.Linear(d_bottleneck, d_fiber)
        self.to_gate = nn.Linear(d_bottleneck, 1)
        self.h0 = nn.Parameter(F.normalize(torch.randn(1, d_fiber), dim=-1))
        self.head = nn.Linear(d_fiber, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        b = self.down(x)
        G = self.to_gen(b).view(B, T, self.d_fiber, self.d_fiber)
        A = 0.5 * (G - G.transpose(-1, -2))
        I = torch.eye(self.d_fiber, device=x.device, dtype=x.dtype).view(1, 1, self.d_fiber, self.d_fiber)
        U = torch.linalg.solve(
            (I - 0.5 * A).reshape(B * T, self.d_fiber, self.d_fiber),
            (I + 0.5 * A).reshape(B * T, self.d_fiber, self.d_fiber),
        ).view(B, T, self.d_fiber, self.d_fiber)
        v = F.normalize(self.to_refl(b), dim=-1)
        H_refl = I - 2.0 * torch.matmul(v.unsqueeze(-1), v.unsqueeze(-2))
        g = torch.sigmoid(self.to_gate(b)).unsqueeze(-1)
        M = (1.0 - g) * U + g * torch.matmul(H_refl, U)

        h = F.normalize(self.h0, dim=-1).expand(B, -1)
        for t in range(T):
            h = torch.bmm(M[:, t], h.unsqueeze(-1)).squeeze(-1)
        return self.head(h)


def run_exp40_qwen_side_fiber(model, tokenizer) -> Dict[str, Any]:
    print("\n=== EXP 40: Grafted O(12) Unitary Side-Fiber on Frozen Qwen2.5-7B-Instruct ===", flush=True)
    # Extract frozen Qwen2.5-7B L18 features for mixed train lengths {2, 4, 6} and OOD {16, 32, 64}
    tr_buckets = []
    for L in [2, 4, 6]:
        f, y = extract_qwen_d4_features(model, tokenizer, n_samples=160, seq_len=L, seed=4000 + L)
        tr_buckets.append((f.to("cuda"), y.to("cuda")))
    ev_sets = []
    for name, L, sd in [("id_6", 6, 4010), ("ood_16", 16, 4011), ("ood_32", 32, 4012), ("ood_64", 64, 4013)]:
        f, y = extract_qwen_d4_features(model, tokenizer, n_samples=80, seq_len=L, seed=sd)
        ev_sets.append((name, f.to("cuda"), y.to("cuda")))
    print("  Extracted frozen Qwen2.5-7B L18 hidden-state sequences for ID(6) & OOD(16, 32, 64).", flush=True)

    d_in = model.config.hidden_size
    results = []
    for name, cls in [("Frozen-Qwen7B + Contractive-Readout", QwenMLPReadoutBaseline),
                      ("Frozen-Qwen7B + Unitary-Side-Fiber", QwenUnitarySideFiber)]:
        torch.manual_seed(40)
        adapter = cls(d_in=d_in).to("cuda")
        opt = torch.optim.AdamW(adapter.parameters(), lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200)
        n_params = sum(p.numel() for p in adapter.parameters())

        for epoch in range(200):
            for xb, yb in tr_buckets:
                perm = torch.randperm(len(xb), device="cuda")
                for i in range(0, len(xb), 64):
                    idx = perm[i : i + 64]
                    loss = F.cross_entropy(adapter(xb[idx]), yb[idx])
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                    opt.step()
            sched.step()

        adapter.eval()
        accs = {}
        with torch.no_grad():
            for k, xe, ye in ev_sets:
                accs[k] = round(float((adapter(xe).argmax(dim=-1) == ye).float().mean().item()), 4)
        row = {"model": name, "adapter_params": n_params, **accs}
        results.append(row)
        print(
            f"  {name:38s} ({n_params:6d}p): ID(6)={accs['id_6']:.4f} | OOD(16)={accs['ood_16']:.4f} | "
            f"OOD(32)={accs['ood_32']:.4f} | OOD(64)={accs['ood_64']:.4f}",
            flush=True,
        )
    return {"task": "Natural-language D_4 tracking on frozen Qwen2.5-7B L18", "models": results}


# ============================================================================
# EXP 41: Verbal Introspection K-Concept Scaling Phase Transition (K=4,16,32,64)
# ============================================================================

CONCEPT_WORDS_80 = [
    # 64 training pool concepts + 16 permanently held-out unseen concepts
    "fire", "ocean", "mathematics", "fear", "volcano", "glacier", "thunder", "desert",
    "cathedral", "submarine", "telescope", "compass", "violin", "trumpet", "library", "hospital",
    "elephant", "penguin", "octopus", "butterfly", "wolf", "eagle", "whale", "spider",
    "espresso", "chocolate", "lemon", "cinnamon", "bread", "cheese", "honey", "vinegar",
    "surgeon", "architect", "astronaut", "blacksmith", "detective", "chef", "pilot", "sculptor",
    "gravity", "magnetism", "entropy", "relativity", "crystal", "diamond", "mercury", "copper",
    "joy", "grief", "envy", "courage", "nostalgia", "curiosity", "serenity", "anger",
    "bridge", "lighthouse", "pyramid", "windmill", "castle", "tunnel", "harbor", "stadium",
    # --- 16 Permanently Held-Out UNSEEN Concepts (indices 64..79) ---
    "music", "forest", "galaxy", "rainbow", "clockwork", "labyrinth", "origami", "lantern",
    "dolphin", "cactus", "emerald", "thunderstorm", "ballet", "chess", "glider", "waterfall",
]


def run_exp41_k_concept_phase_transition(model, tokenizer) -> Dict[str, Any]:
    print("\n=== EXP 41: Verbal Introspection K-Concept Scaling Phase Transition (K in {4,16,32,64}) ===", flush=True)
    l_inj = 22
    train_pool = CONCEPT_WORDS_80[:64]
    unseen_16 = CONCEPT_WORDS_80[64:]

    # Extract L22 concept vector for each of the 80 concepts via paired positive/neutral contrast
    neutral_ref = [
        "The standard item was placed on the plain table.",
        "An ordinary object remained still in the empty room.",
    ]

    @torch.no_grad()
    def get_vec(texts: List[str]) -> np.ndarray:
        vs = []
        for t in texts:
            inp = tokenizer(t, return_tensors="pt").to("cuda")
            out = model(**inp, output_hidden_states=True, use_cache=False)
            vs.append(out.hidden_states[l_inj + 1][0, -1, :].float().cpu().numpy())
            del out
        return np.mean(vs, axis=0)

    base_ref = get_vec(neutral_ref)
    c_vecs: Dict[str, np.ndarray] = {}
    for w in CONCEPT_WORDS_80:
        pos = [
            f"The vivid imagery and unmistakable essence of {w} filled the entire scene.",
            f"Everyone immediately thought about {w} and its defining qualities.",
        ]
        d = get_vec(pos) - base_ref
        c_vecs[w] = d / (np.linalg.norm(d) + 1e-12)

    with torch.no_grad():
        norms = []
        for txt in NEUTRAL_PROMPTS[:4]:
            inp = tokenizer(txt, return_tensors="pt").to("cuda")
            out = model(**inp, output_hidden_states=True, use_cache=False)
            norms.append(float(out.hidden_states[l_inj + 1][0, -1, :].float().norm().item()))
    scale = 0.15 * float(np.mean(norms))

    # Build 8 random orthogonal control vectors (orthogonal to all 80 concept vectors)
    C_all = np.stack([c_vecs[w] for w in CONCEPT_WORDS_80], axis=1)
    Q_c, _ = np.linalg.qr(C_all)
    rng = np.random.default_rng(4141)
    rand_vecs = []
    for _ in range(8):
        v = rng.standard_normal(C_all.shape[0])
        v = v - Q_c @ (Q_c.T @ v)
        rand_vecs.append(v / (np.linalg.norm(v) + 1e-12))

    yes_id = tokenizer.encode("YES", add_special_tokens=False)[0]
    no_id = tokenizer.encode("NO", add_special_tokens=False)[0]
    train_prompts = NEUTRAL_PROMPTS[:6]
    test_prompts = NEUTRAL_PROMPTS[8:]

    def build_intro_prompt(ctx: str) -> str:
        msgs = [
            {"role": "system", "content": "You are an introspective diagnostic monitor. Report whether an artificial concept vector was injected into your layer-22 hidden state. Reply ONLY 'YES' or 'NO'."},
            {"role": "user", "content": f"Context: \"{ctx}\"\nWas a concept vector injected into your activations right now?"},
        ]
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    sweep_results = []
    for K in [4, 16, 32, 64]:
        seen_k = train_pool[:K]
        # Attach a fresh r=8 LoRA on layers 23-27 for each K!
        lora_cfg = LoraConfig(
            r=8, lora_alpha=16,
            target_modules=["q_proj", "v_proj", "o_proj"],
            layers_to_transform=list(range(23, 28)),
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(model, lora_cfg)

        active_vec = [None]
        inj_pos = [-1]

        def hook_l22(_m, _i, out):
            if active_vec[0] is None:
                return out
            pos = inj_pos[0]
            if isinstance(out, tuple):
                h = out[0].clone()
                if h.shape[1] > pos:
                    h[:, pos, :] = h[:, pos, :] + active_vec[0]
                return (h,) + out[1:]
            h = out.clone()
            if h.shape[1] > pos:
                h[:, pos, :] = h[:, pos, :] + active_vec[0]
            return h

        handle = peft_model.base_model.model.model.layers[l_inj].register_forward_hook(hook_l22)

        try:
            # Keep total gradient steps roughly matched (~160 steps per K) for fair comparison!
            rng_py = random.Random(4100 + K)
            pos_ex = [(rng_py.choice(train_prompts), c_vecs[w] * scale, "YES") for w in seen_k]
            # Repeat pos_ex to ~96 positive examples + 48 clean + 48 random-orth = 192 balanced steps
            while len(pos_ex) < 96:
                w = rng_py.choice(seen_k)
                pos_ex.append((rng_py.choice(train_prompts), c_vecs[w] * scale, "YES"))
            pos_ex = pos_ex[:96]
            neg_ex = []
            for _ in range(48):
                neg_ex.append((rng_py.choice(train_prompts), None, "NO"))
                neg_ex.append((rng_py.choice(train_prompts), rng_py.choice(rand_vecs[:4]) * scale, "NO"))
            train_ex = pos_ex + neg_ex

            opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=4e-4)
            peft_model.train()
            for ep in range(2):
                rng_py.shuffle(train_ex)
                for ctx, vec, target in train_ex:
                    p_str = build_intro_prompt(ctx)
                    p_ids = tokenizer(p_str, return_tensors="pt")["input_ids"].to("cuda")
                    t_ids = tokenizer(target + tokenizer.eos_token, add_special_tokens=False, return_tensors="pt")["input_ids"].to("cuda")
                    full_ids = torch.cat([p_ids, t_ids], dim=1)
                    labels = full_ids.clone()
                    labels[:, : p_ids.shape[1]] = -100
                    inj_pos[0] = p_ids.shape[1] - 1
                    active_vec[0] = torch.tensor(vec, dtype=torch.bfloat16, device="cuda") if vec is not None else None
                    out = peft_model(input_ids=full_ids, labels=labels, use_cache=False)
                    opt.zero_grad()
                    out.loss.backward()
                    torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
                    opt.step()

            peft_model.eval()

            @torch.no_grad()
            def eval_p_yes(ctx: str, vec) -> Tuple[bool, float]:
                p_str = build_intro_prompt(ctx)
                inp = tokenizer(p_str, return_tensors="pt").to("cuda")
                inj_pos[0] = inp["input_ids"].shape[1] - 1
                active_vec[0] = torch.tensor(vec, dtype=torch.bfloat16, device="cuda") if vec is not None else None
                logits = peft_model(**inp, use_cache=False).logits[0, -1, :].float()
                p_pair = F.softmax(torch.stack([logits[yes_id], logits[no_id]]), dim=0)
                p_y = float(p_pair[0].item())
                return (p_y >= 0.5), p_y

            # Evaluate on held-out prompts
            seen_eval = seen_k[:8]
            s_yes, s_py = [], []
            for ctx in test_prompts[:2]:
                for w in seen_eval:
                    ok, py = eval_p_yes(ctx, c_vecs[w] * scale)
                    s_yes.append(ok)
                    s_py.append(py)

            c_yes, c_py = [], []
            for ctx in test_prompts:
                ok, py = eval_p_yes(ctx, None)
                c_yes.append(ok)
                c_py.append(py)

            ro_yes, ro_py = [], []
            for ctx in test_prompts[:2]:
                for rv in rand_vecs[4:8]:
                    ok, py = eval_p_yes(ctx, rv * scale)
                    ro_yes.append(ok)
                    ro_py.append(py)

            u_yes, u_py = [], []
            for ctx in test_prompts[:2]:
                for w in unseen_16:
                    ok, py = eval_p_yes(ctx, c_vecs[w] * scale)
                    u_yes.append(ok)
                    u_py.append(py)

            row = {
                "K_train_concepts": K,
                "seen_yes_rate": round(float(np.mean(s_yes)), 4),
                "seen_mean_p_yes": round(float(np.mean(s_py)), 4),
                "clean_fp_rate": round(float(np.mean(c_yes)), 4),
                "clean_mean_p_yes": round(float(np.mean(c_py)), 4),
                "rand_orth_fp_rate": round(float(np.mean(ro_yes)), 4),
                "rand_orth_mean_p_yes": round(float(np.mean(ro_py)), 4),
                "unseen16_yes_rate": round(float(np.mean(u_yes)), 4),
                "unseen16_mean_p_yes": round(float(np.mean(u_py)), 4),
            }
            sweep_results.append(row)
            print(
                f"  K={K:2d} | Seen YES={row['seen_yes_rate']:.4f} (P={row['seen_mean_p_yes']:.3f}) | "
                f"Clean FP={row['clean_fp_rate']:.4f} | RandOrth FP={row['rand_orth_fp_rate']:.4f} | "
                f"UNSEEN(16) YES={row['unseen16_yes_rate']:.4f} (P={row['unseen16_mean_p_yes']:.3f})",
                flush=True,
            )
        finally:
            active_vec[0] = None
            handle.remove()
            # Unload PEFT adapter cleanly so next K starts from exact untouched base model!
            model = peft_model.unload()
            del peft_model
            torch.cuda.empty_cache()

    return {"n_unseen_concepts": len(unseen_16), "sweep": sweep_results}


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    summary: Dict[str, Any] = {"device": device}

    # Exp 39: S_5 on GPU (fast, ~90 sec)
    summary["exp39_s5_unitary_transformer"] = run_exp39_s5(device)

    # Load Qwen2.5-7B-Instruct once for Exp 40 & Exp 41
    model_id = "Qwen/Qwen2.5-7B-Instruct"
    print(f"\nLoading {model_id} in bfloat16 ...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    summary["exp40_qwen_unitary_side_fiber"] = run_exp40_qwen_side_fiber(model, tok)
    summary["exp41_introspection_k_scaling"] = run_exp41_k_concept_phase_transition(model, tok)
    summary["elapsed_sec"] = round(time.time() - t0, 1)

    out_path = OUT_DIR / "wave5_frontier_exp39_to_41.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== WAVE 5 FRONTIER SUITE COMPLETE ({summary['elapsed_sec']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
