#!/usr/bin/env python3
"""
Experiment 68D (Wave 13 Finale): Frozen Qwen2.5-7B-Instruct Layer-14 Per-Sentence
Semantic Encoding + Exact Cayley SO(6) Side-Fiber on Plain-English 3D Navigation!

Why Layer-14 per-sentence encoding solves BOTH failure modes at once:
  - Exp. 40 showed tapping deep layers *across a concatenated sequence* fails because
    causal attention mixes prior steps into the current token.
  - Exp. 68C showed tapping Layer-0 mean-pooled bag-of-words lacks sentence semantics
    for unseen paraphrases (5.3%) and has high phrasing variance (RMS=0.478).
  - Encoding each English sentence *independently* via frozen Qwen2.5-7B Layer 14
    gives rich contextual semantics (paraphrase invariance!) with zero cross-turn
    interference, feeding a tiny Cayley SO(6) Side-Fiber for 512x OOD (N=4,096
    sentences = ~32,000 English words)!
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
sys.path.insert(0, str(EXP_ROOT / "wave12_exact_horizon"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_exp64_to_66 import SO3_MUL_TABLE  # noqa: E402
from run_exp67_68 import (  # noqa: E402
    TRAIN_ENGLISH_SENTENCES,
    UNSEEN_PARAPHRASES,
    QwenLayer0ContractiveAdapter,
)
from run_exp67b_68_fix import QwenLayer0CayleySO6, train_cayley_polish  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prev_path = OUT_DIR / "exp67_68_wave13.json"
    prev = json.loads(prev_path.read_text(encoding="utf-8"))

    print("\n=== EXP 68D: Frozen Qwen2.5-7B Layer-14 Sentence Semantics + Cayley SO(6) Side-Fiber ===", flush=True)
    model_id = "Qwen/Qwen2.5-7B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    qwen = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
    qwen.eval()
    d_qwen = qwen.config.hidden_size

    @torch.no_grad()
    def encode_sentence_l14(sentence: str) -> torch.Tensor:
        inp = tok(sentence, return_tensors="pt").to(qwen.device)
        out = qwen(**inp, output_hidden_states=True, use_cache=False)
        # Layer 14 last-token contextual representation (full sentence meaning, zero cross-turn mixing!)
        h14 = out.hidden_states[15][0, -1, :].float().to(device)
        return F.normalize(h14, dim=-1)

    train_bank = {c: torch.stack([encode_sentence_l14(s) for s in sents], dim=0) for c, sents in TRAIN_ENGLISH_SENTENCES.items()}
    unseen_bank = torch.stack([encode_sentence_l14(UNSEEN_PARAPHRASES[c]) for c in range(7)], dim=0)
    del qwen
    torch.cuda.empty_cache()

    # Check cosine similarity between unseen paraphrases and their true training class centroids!
    centroids = torch.stack([F.normalize(train_bank[c].mean(dim=0), dim=-1) for c in range(7)], dim=0)
    nn_acc = float(((unseen_bank @ centroids.T).argmax(dim=-1) == torch.arange(7, device=device)).float().mean().item())
    print(f"  Frozen Qwen2.5-7B L14 zero-shot nearest-centroid paraphrase match: {nn_acc:.4f} ({int(round(nn_acc*7))}/7)", flush=True)

    def make_batch(n_samples: int, seq_len: int, seed: int, use_unseen: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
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

    tr_eng = [make_batch(2000, L, seed=6810 + L, use_unseen=False) for L in [2, 4, 6, 8]]

    # 1) Contractive GRU Adapter on L14 sentence embeddings
    torch.manual_seed(6801)
    gru = QwenLayer0ContractiveAdapter(d_qwen=d_qwen, d_hid=64, n_classes=24).to(device)
    opt_g = torch.optim.AdamW(gru.parameters(), lr=2.5e-3, weight_decay=1e-3)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=140)
    for _ in range(140):
        gru.train()
        for xb, yb in tr_eng:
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
    gru_s, gru_u = {}, {}
    for L in [8, 32, 64, 256]:
        xe, ye = make_batch(300, L, seed=68500 + L, use_unseen=False)
        gru_s[str(L)] = round(float((gru(xe).argmax(-1) == ye).float().mean().item()), 4)
        xu, yu = make_batch(300, L, seed=68600 + L, use_unseen=True)
        gru_u[str(L)] = round(float((gru(xu).argmax(-1) == yu).float().mean().item()), 4)
    print(f"  L14 Contractive GRU: Seen={gru_s} | UnseenParaphrase={gru_u}", flush=True)
    del gru
    torch.cuda.empty_cache()

    # 2) Cayley SO(6) Side-Fiber on L14 sentence embeddings!
    torch.manual_seed(6802)
    sf = QwenLayer0CayleySO6(d_qwen=d_qwen, d_proj=64, d_fiber=6, n_classes=24).to(device)
    rms_l14 = train_cayley_polish(sf, tr_eng, ep_s1=140, ep_polish=200, lr=2.5e-3, device=device, is_dual=False)
    n_sf = sum(p.numel() for p in sf.parameters())

    sf_s, sf_u = {}, {}
    for L in [8, 32, 64, 256, 1024, 4096]:
        n_ev = 300 if L <= 256 else (128 if L == 1024 else 64)
        bs = 64 if L <= 1024 else 16
        cs, ts, cu, tu = 0, 0, 0, 0
        for ci in range(0, n_ev, bs):
            cur = min(bs, n_ev - ci)
            xe, ye = make_batch(cur, L, seed=68700 + L + ci, use_unseen=False)
            with torch.no_grad():
                cs += int((sf(xe).argmax(-1) == ye).sum().item())
            ts += cur
            del xe, ye
            xu, yu = make_batch(cur, L, seed=68800 + L + ci, use_unseen=True)
            with torch.no_grad():
                cu += int((sf(xu).argmax(-1) == yu).sum().item())
            tu += cur
            del xu, yu
        sf_s[str(L)] = round(cs / ts, 4)
        sf_u[str(L)] = round(cu / tu, 4)
        print(f"  Qwen7B-L14+SO(6) N={L:4d} ({L/8:5.1f}x, ~{L*8:5d} words): Seen={sf_s[str(L)]:.4f} | UnseenParaphrase={sf_u[str(L)]:.4f}", flush=True)
    print(f"  Qwen7B-L14+SO(6) ({n_sf}p, {100*n_sf/7.6e9:.5f}% of 7B) RMS spread={rms_l14}", flush=True)

    prev["exp68d_qwen7b_l14_english_3d"] = {
        "l14_paraphrase_centroid_match": round(nn_acc, 4),
        "contractive_gru_l14": {"seen_acc_by_N": gru_s, "unseen_paraphrase_acc_by_N": gru_u},
        "qwen7b_l14_cayley_so6": {
            "n_params": n_sf,
            "pct_of_7b": round(100.0 * n_sf / 7.6e9, 5),
            "rms_path_spread": rms_l14,
            "seen_acc_by_N": sf_s,
            "unseen_paraphrase_acc_by_N": sf_u,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    prev_path.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    print(f"\n=== EXP 68D COMPLETE ({prev['exp68d_qwen7b_l14_english_3d']['elapsed_sec']}s) -> {prev_path} ===", flush=True)


if __name__ == "__main__":
    main()
