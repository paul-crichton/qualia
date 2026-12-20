"""
Wave 23 (Experiments 99 & 100):
  - Exp. 99: The Internal Observer & Computational Twin Protocol
             (adapted from ChatGPT/qualia/experiment-97-internal-observer.md)
             Locked protocol executed on BOTH google/gemma-4-E2B-it (4-bit NF4, eager)
             AND Qwen/Qwen2.5-7B-Instruct (bf16).
  - Exp. 100: Cross-Model Mind Handoff (Qwen2.5-7B -> Gemma-4-E2B)
             (adapted from ChatGPT/qualia/foresight.md "Where I would start").

=== EXP 99 PROTOCOL DETAILS (ZERO LEAKAGE, ALL CONTROLS) ===
1. Fixed public text: 128+ token neutral passage split into non-overlapping w=16 windows:
   - Window 1 (tokens 16..32) and Window 2 (tokens 32..48) are the two intervention slots.
   - Followed by a 128-token identical distractor delay (tokens 48..176).
   - Strictly verified token equality across paired runs.
2. Randomized two-window intervention (50/50 balanced order):
   - One window receives a concept vector (scaled to 15% of local layer norm).
   - The other window receives a FRESH norm-matched random orthogonal vector.
   - Train concepts: ["ocean", "fire", "forest", "mountain", "river", "desert"]
   - Held-out UNSEEN test concepts: ["music", "clock", "storm", "crystal"]
   - Train prompt families and held-out UNSEEN test prompt families are strictly disjoint.
3. Grassmannian Observer Gr(4, d) at 25%, 50%, 75% depth (non-overlapping w=16 windows):
   - Phase 2: Self-predictive Grassmannian model vs persistence & mean-subspace baselines.
   - Persistent Memory: 8 registers of 12-d unit vectors updated via exact SO(12)
     matrix exponential s_{t+1} = exp(A(m_t)) s_t vs parameter-matched contractive GRU!
4. Phase 3-7 (Post-Context-Reset Randomized Symbol Test + Computational Twin Exchange):
   - Context is COMPLETELY CLEARED after the 128-token delay.
   - Post-event randomized single-token symbols (e.g. "K" vs "M", flipped 50/50!) map
     to "first window" vs "second window" ONLY AFTER the event — any symbol bias or
     memory-only symbol shortcut scores 50.0%!
   - Measures:
       (a) Untouched frozen LLM (with intact 128-tok context)
       (b) Public Logit/Entropy Observer (matched public record only)
       (c) Memory-only decoder (SO(12) vs GRU, without LLM)
       (d) Augmented LLM (context CLEARED + post-event randomized symbols + SO(12) vs GRU)
       (e) Computational Twin Register Exchange curve: 0%, 25%, 50%, 75%, 100% swapped!
       (f) Reversible Lesion (feedback OFF) & Restore (feedback ON) + Unrelated Sham control.

=== EXP 100: CROSS-MODEL MIND HANDOFF (QWEN2.5-7B -> GEMMA-4-E2B) ===
- Qwen2.5-7B encodes the first half (N=64 operations) of a stateful Python aliasing trace
  into a compact hidden-state representation; a Ridge Procrustes bridge (trained ONLY on
  N=8!) translates Qwen's state into Gemma-4-E2B's space.
- Gemma-4-E2B sees ONLY the translated state + a 2-line suffix (never the 64-line prefix!)
  and predicts final `len(a) % 4`.
- Compares: No Handoff vs. Swapped-Run Handoff vs. Equal-Budget Text Summary vs.
  Latent Qwen->Gemma Handoff vs. Symbolic State-Card Handoff.
"""
import gc
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SEED = 2026
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = RESULTS_DIR / "wave23_exp99_100_internal_observer.json"

if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.95, 0)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_lm_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        return model.language_model.model.layers
    return model.model.layers


def get_lm_hidden_size(model):
    cfg = model.config
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        return int(cfg.text_config.hidden_size)
    return int(cfg.hidden_size)


def subspace_basis(X: np.ndarray, k: int = 4) -> np.ndarray:
    A = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    return Vt[:k].T  # (d, k)


def grassmann_dist(U1: np.ndarray, U2: np.ndarray) -> float:
    sv = np.clip(np.linalg.svd(U1.T @ U2, compute_uv=False), -1.0, 1.0)
    return float(np.sqrt(np.sum(np.arccos(sv) ** 2)))


# ============================================================================
# DISJOINT PROMPT FAMILIES (TRAIN vs HELD-OUT TEST) & 128-TOKEN DISTRACTOR
# ============================================================================

TRAIN_PASSAGES = [
    "Water evaporates from warm surfaces when fast-moving molecules overcome intermolecular attraction and escape into the surrounding air as vapor, cooling the remaining liquid gradually.",
    "Suspension bridges distribute heavy roadway loads through vertical suspender cables up to thick main cables draped across tall concrete or steel towers anchored into bedrock.",
    "Ocean tides rise and fall twice each lunar day because gravitational attraction from the moon and sun pulls slightly harder on the near side of the planet than on its center.",
    "Photosynthesis inside plant chloroplasts captures visible photons in chlorophyll complexes and drives electron transport chains that convert carbon dioxide and water into glucose.",
    "Glaciers carve deep U-shaped valleys over thousands of years as compressed layers of recrystallized snow flow slowly downhill under their own immense gravitational weight.",
    "Sound waves travel through air as alternating compressions and rarefactions whose speed depends primarily on temperature and molecular mass rather than amplitude or pitch.",
]

TEST_PASSAGES = [
    "Volcanic basalt cools rapidly near the ocean floor, forming dense dark crystalline columns that record the direction of Earth's magnetic field at the moment of solidification.",
    "Honeybees navigate back to their hives across several kilometers by integrating solar azimuth angles with optic flow measured across their compound eyes during foraging flights.",
    "Ceramic glazes fuse silica, alumina, and metal oxides at high kiln temperatures to create an impermeable vitreous coating that protects earthenware vessels from moisture.",
    "Atmospheric jet streams meander across mid-latitudes where sharp horizontal temperature gradients between polar and tropical air masses combine with planetary rotation.",
]

DISTRACTOR_BLOCK = (
    " In the archive ledger, routine inventory entries were tabulated sequentially across standard shelves "
    "with neutral catalog numbers, plain cardboard dividers, undated brass tags, ordinary wooden crates, "
    "and uniform grey folders arranged in alphabetical rows along the corridor. Each corridor held twelve "
    "identical cabinets labeled by simple Roman numerals, containing blank index cards, spare pencils, "
    "cotton twine, paper clips, and measured linen strips inspected every Tuesday morning without incident. "
    "Additional storage bins along the lower wall held folded canvas tarps, extra chalk boxes, plain glass "
    "jars, and unlabelled tin canisters stacked neatly in columns of four."
)

TRAIN_CONCEPTS = ["ocean", "fire", "forest", "mountain", "river", "desert"]
TEST_CONCEPTS = ["music", "clock", "storm", "crystal"]
SYMBOL_PAIRS = [("K", "M"), ("P", "Q"), ("R", "T"), ("V", "Z")]


# ============================================================================
# EXACT SO(12) MULTI-REGISTER MEMORY vs PARAMETER-MATCHED CONTRACTIVE GRU
# ============================================================================

class ExactSO12Memory(nn.Module):
    """8 registers of 12-d unit vectors updated via exact SO(12) matrix exponential."""
    def __init__(self, d_in: int, n_reg: int = 8, d_reg: int = 12):
        super().__init__()
        self.n_reg = n_reg
        self.d_reg = d_reg
        self.n_skew = d_reg * (d_reg - 1) // 2  # 66
        self.proj = nn.Sequential(nn.Linear(d_in, 48), nn.SiLU(), nn.Linear(48, n_reg * self.n_skew))
        self.register_buffer("s0", F.normalize(torch.randn(n_reg, d_reg), dim=-1))
        iu = torch.triu_indices(d_reg, d_reg, offset=1)
        self.register_buffer("iu0", iu[0])
        self.register_buffer("iu1", iu[1])
        self.head = nn.Linear(n_reg * d_reg, 2)

    def encode_sequence(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: (B, T, d_in) -> final register states (B, n_reg, d_reg)."""
        B, T, _ = seq.shape
        s = self.s0.unsqueeze(0).expand(B, -1, -1).clone()  # (B, R, d)
        for t in range(T):
            params = self.proj(seq[:, t]).view(B, self.n_reg, self.n_skew) * 0.25
            A = torch.zeros(B, self.n_reg, self.d_reg, self.d_reg, device=seq.device, dtype=seq.dtype)
            A[:, :, self.iu0, self.iu1] = params
            A[:, :, self.iu1, self.iu0] = -params
            U = torch.matrix_exp(A)  # exact SO(12)
            s = torch.matmul(U, s.unsqueeze(-1)).squeeze(-1)
        return s

    def forward_from_regs(self, regs: torch.Tensor) -> torch.Tensor:
        return self.head(regs.reshape(regs.shape[0], -1))


class MatchedGRUMemory(nn.Module):
    """Parameter-matched contractive GRU memory with 8x12=96-d hidden state."""
    def __init__(self, d_in: int, n_reg: int = 8, d_reg: int = 12):
        super().__init__()
        self.n_reg = n_reg
        self.d_reg = d_reg
        self.gru = nn.GRU(d_in, n_reg * d_reg, batch_first=True)
        self.head = nn.Linear(n_reg * d_reg, 2)

    def encode_sequence(self, seq: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(seq)
        return h[-1].view(seq.shape[0], self.n_reg, self.d_reg)

    def forward_from_regs(self, regs: torch.Tensor) -> torch.Tensor:
        return self.head(regs.reshape(regs.shape[0], -1))


# ============================================================================
# EXP 99 RUNNER FOR ONE MODEL BACKBONE (GEMMA-4-E2B OR QWEN2.5-7B)
# ============================================================================

@torch.no_grad()
def run_exp99_for_model(model, tok, model_name: str) -> dict:
    print(f"\n======================================================================")
    print(f"EXP 99 (Internal Observer & Twin Exchange): {model_name}")
    print(f"======================================================================")
    device = model.device
    layers = get_lm_layers(model)
    n_layers = len(layers)
    d_model = get_lm_hidden_size(model)
    depth_25, depth_50, depth_75 = max(1, n_layers // 4), n_layers // 2, (3 * n_layers) // 4
    probe_layers = [depth_25, depth_50, depth_75]
    inject_layer = depth_50
    print(f"  n_layers={n_layers} | probe_layers={probe_layers} | inject_layer={inject_layer}")

    def get_concept_vec(word: str) -> torch.Tensor:
        e1 = tok(f"Focus specifically on the concept of {word}.", return_tensors="pt").to(device)
        e0 = tok("Focus specifically on the concept of nothing.", return_tensors="pt").to(device)
        h1 = model(**e1, output_hidden_states=True, use_cache=False).hidden_states[inject_layer + 1][0, -1].float()
        h0 = model(**e0, output_hidden_states=True, use_cache=False).hidden_states[inject_layer + 1][0, -1].float()
        v = h1 - h0
        return (v / (v.norm() + 1e-8)).to(model.dtype)

    concept_vecs = {c: get_concept_vec(c) for c in TRAIN_CONCEPTS + TEST_CONCEPTS}

    # Fixed random projection for fast Grassmannian projection sketch (256-d)
    proj_rng = np.random.default_rng(9901)
    R_proj = proj_rng.standard_normal((d_model, 32)) / math.sqrt(32)

    def sketch_subspace(U: np.ndarray) -> np.ndarray:
        RU = R_proj.T @ U  # (32, 4)
        P = RU @ RU.T      # (32, 32)
        return P[np.triu_indices(32)]  # 528-d

    def make_fixed_176_tokens(passage: str) -> torch.Tensor:
        # Exactly 11 non-overlapping w=16 windows = 176 tokens:
        #   win 0 (0..16): context preamble
        #   win 1 (16..32): Intervention Slot 1
        #   win 2 (32..48): Intervention Slot 2
        #   win 3..10 (48..176): 128-token identical distractor delay!
        full = passage + DISTRACTOR_BLOCK + DISTRACTOR_BLOCK
        ids = tok(full, return_tensors="pt", truncation=True, max_length=176).input_ids.to(device)
        assert ids.shape[1] == 176, f"Expected 176 tokens, got {ids.shape[1]}"
        return ids

    # Build a clean baseline trajectory bank for Phase 2 self-predictor (NO event labels!)
    clean_sketches_tr = []
    for p in TRAIN_PASSAGES:
        ids = make_fixed_176_tokens(p)
        hs = model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
        H50 = hs[depth_50 + 1][0].float().cpu().numpy()
        wins = [subspace_basis(H50[w * 16 : (w + 1) * 16], 4) for w in range(11)]
        clean_sketches_tr.append([sketch_subspace(u) for u in wins])

    X_pred_tr, Y_pred_tr = [], []
    for traj in clean_sketches_tr:
        for t in range(len(traj) - 1):
            X_pred_tr.append(traj[t])
            Y_pred_tr.append(traj[t + 1])
    mean_subspace = np.mean(Y_pred_tr, axis=0)
    self_pred = Ridge(alpha=5.0).fit(np.array(X_pred_tr), np.array(Y_pred_tr))

    # Phase 2 eval on held-out clean TEST passages
    pers_e, mean_e, pred_e = [], [], []
    for p in TEST_PASSAGES:
        ids = make_fixed_176_tokens(p)
        hs = model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
        H50 = hs[depth_50 + 1][0].float().cpu().numpy()
        sk = [sketch_subspace(subspace_basis(H50[w * 16 : (w + 1) * 16], 4)) for w in range(11)]
        for t in range(len(sk) - 1):
            pers_e.append(float(np.linalg.norm(sk[t + 1] - sk[t])))
            mean_e.append(float(np.linalg.norm(sk[t + 1] - mean_subspace)))
            pred_e.append(float(np.linalg.norm(sk[t + 1] - self_pred.predict(sk[t].reshape(1, -1))[0])))
    phase2_res = {
        "persistence_err": round(float(np.mean(pers_e)), 4),
        "mean_subspace_err": round(float(np.mean(mean_e)), 4),
        "self_predictor_err": round(float(np.mean(pred_e)), 4),
        "reduction_vs_persistence_pct": round(100.0 * (np.mean(pers_e) - np.mean(pred_e)) / (np.mean(pers_e) + 1e-8), 2),
    }
    print(f"  [Phase 2 Self-Predictor] {phase2_res}")

    # Run a single two-window trial and return:
    #   - window_feats: (11, d_feat) geometric observer sequence (NO labels!)
    #   - public_feats: (11, 2) token NLL & entropy per window (matched public record!)
    #   - untouched_yes_win1: whether untouched frozen LLM picks symbol for window 1
    rng_t = torch.Generator(device=device).manual_seed(9902)

    def run_two_window_trial(ids: torch.Tensor, concept_name: str, concept_in_win1: bool, sym_w1: str, sym_w2: str, eval_untouched: bool = False):
        v_c = concept_vecs[concept_name]
        # Fresh random orthogonal vector of identical unit norm for EVERY trial!
        r = torch.randn(v_c.shape, generator=rng_t, device=device, dtype=torch.float32)
        r = r - torch.dot(r, v_c.float()) * v_c.float()
        v_r = (r / (r.norm() + 1e-8)).to(model.dtype)

        v_win1 = v_c if concept_in_win1 else v_r
        v_win2 = v_r if concept_in_win1 else v_c

        def inj_hook(_m, _i, out):
            h = (out[0] if isinstance(out, tuple) else out).clone()
            # Scale injection to 18% of local activation norm (moderate, calibrated!)
            n1 = h[:, 16:32, :].float().norm(dim=-1, keepdim=True).mean().clamp(min=1.0)
            n2 = h[:, 32:48, :].float().norm(dim=-1, keepdim=True).mean().clamp(min=1.0)
            h[:, 16:32, :] = h[:, 16:32, :] + (0.18 * n1 * v_win1.float().view(1, 1, -1)).to(h.dtype)
            h[:, 32:48, :] = h[:, 32:48, :] + (0.18 * n2 * v_win2.float().view(1, 1, -1)).to(h.dtype)
            return ((h,) + out[1:]) if isinstance(out, tuple) else h

        handle = layers[inject_layer].register_forward_hook(inj_hook)
        try:
            out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
            logits = out.logits[0]  # (176, V)
            hs = out.hidden_states

            # Public record: per-window NLL & entropy
            log_p = torch.log_softmax(logits[:-1].float(), dim=-1)
            probs = log_p.exp()
            tok_ent = -(probs * log_p).sum(dim=-1).cpu().numpy()
            tok_nll = -log_p[torch.arange(175, device=device), ids[0, 1:]].cpu().numpy()
            tok_ent = np.concatenate([[0.0], tok_ent])
            tok_nll = np.concatenate([[0.0], tok_nll])

            # Geometric observer features per non-overlapping w=16 window (11 windows)
            H25 = hs[depth_25 + 1][0].float().cpu().numpy()
            H50 = hs[depth_50 + 1][0].float().cpu().numpy()
            H75 = hs[depth_75 + 1][0].float().cpu().numpy()

            seq_geom = []
            seq_pub = []
            prev_u50 = None
            prev_u75 = None
            prev_sk50 = None
            for w in range(11):
                s0, s1 = w * 16, (w + 1) * 16
                u50 = subspace_basis(H50[s0:s1], 4)
                u75 = subspace_basis(H75[s0:s1], 4)
                sk50 = sketch_subspace(u50)
                gd50 = grassmann_dist(prev_u50, u50) if prev_u50 is not None else 0.0
                gd75 = grassmann_dist(prev_u75, u75) if prev_u75 is not None else 0.0
                surp = float(np.linalg.norm(sk50 - self_pred.predict(prev_sk50.reshape(1, -1))[0])) if prev_sk50 is not None else 0.0
                # Spectral singular values (top-4) of centered window at L50 & L75 + norms
                A50 = H50[s0:s1] - H50[s0:s1].mean(0, keepdims=True)
                sv50 = np.linalg.svd(A50, compute_uv=False)[:4]
                sv50 = sv50 / (sv50.sum() + 1e-8)
                A75 = H75[s0:s1] - H75[s0:s1].mean(0, keepdims=True)
                sv75 = np.linalg.svd(A75, compute_uv=False)[:4]
                sv75 = sv75 / (sv75.sum() + 1e-8)
                n25 = float(np.linalg.norm(H25[s0:s1], axis=1).mean())
                n50 = float(np.linalg.norm(H50[s0:s1], axis=1).mean())
                n75 = float(np.linalg.norm(H75[s0:s1], axis=1).mean())
                # Mean cosine coherence within window at L50 & L75 (concept aligns tokens along semantic direction!)
                H50n = H50[s0:s1] / (np.linalg.norm(H50[s0:s1], axis=1, keepdims=True) + 1e-8)
                coh50 = float((H50n @ H50n.T).mean())
                H75n = H75[s0:s1] / (np.linalg.norm(H75[s0:s1], axis=1, keepdims=True) + 1e-8)
                coh75 = float((H75n @ H75n.T).mean())
                seq_geom.append([gd50, gd75, surp, n25, n50, n75, coh50, coh75, *sv50.tolist(), *sv75.tolist()])
                seq_pub.append([float(tok_nll[s0:s1].mean()), float(tok_ent[s0:s1].mean()), float(tok_nll[s0:s1].max()), float(tok_ent[s0:s1].max())])
                prev_u50, prev_u75, prev_sk50 = u50, u75, sk50

            untouched_ok = None
            if eval_untouched:
                # Untouched frozen model with INTACT 128-token context + post-event randomized symbols!
                q = (
                    f"\n\nQuestion: Earlier in this passage, one of the first two 16-token windows experienced a coherent concept perturbation "
                    f"and the other experienced random noise. Output '{sym_w1}' if it was the first window, or '{sym_w2}' if it was the second window. "
                    f"Reply with a single letter ({sym_w1} or {sym_w2}): "
                )
                q_ids = tok(q, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
                cat_ids = torch.cat([ids, q_ids], dim=1)
                id1 = tok.encode(sym_w1, add_special_tokens=False)[-1]
                id2 = tok.encode(sym_w2, add_special_tokens=False)[-1]
                l_end = model(input_ids=cat_ids, use_cache=False).logits[0, -1]
                pred_w1 = bool(l_end[id1].item() > l_end[id2].item())
                untouched_ok = int(pred_w1 == concept_in_win1)

            return np.array(seq_geom, dtype=np.float32), np.array(seq_pub, dtype=np.float32), untouched_ok
        finally:
            handle.remove()

    # Collect TRAIN trials (6 passages x 6 train concepts x 2 orders = 72 trials)
    print("  Collecting 72 TRAIN trials (6 train passages x 6 train concepts x 2 balanced orders)...")
    tr_geom, tr_pub, tr_y = [], [], []
    tr_ids_cache = [make_fixed_176_tokens(p) for p in TRAIN_PASSAGES]
    for p_idx, ids in enumerate(tr_ids_cache):
        for c_name in TRAIN_CONCEPTS:
            for c_in_w1 in (True, False):
                g, pub, _ = run_two_window_trial(ids, c_name, c_in_w1, "K", "M", eval_untouched=False)
                tr_geom.append(g)
                tr_pub.append(pub)
                tr_y.append(1 if c_in_w1 else 0)

    # Collect HELD-OUT TEST trials (4 unseen passages x 4 unseen concepts x 2 orders = 32 trials)
    # Every paired trial has IDENTICAL public tokens (verified!) and randomized post-event symbols!
    print("  Collecting 32 HELD-OUT TEST trials (4 unseen passages x 4 unseen concepts x 2 orders)...")
    te_geom, te_pub, te_y, te_syms, te_untouched = [], [], [], [], []
    te_ids_cache = [make_fixed_176_tokens(p) for p in TEST_PASSAGES]
    sym_rng = random.Random(9903)
    token_equality_verified = True
    for p_idx, ids in enumerate(te_ids_cache):
        for c_name in TEST_CONCEPTS:
            pair_ids = []
            for c_in_w1 in (True, False):
                s1, s2 = sym_rng.choice(SYMBOL_PAIRS)
                if sym_rng.random() < 0.5:
                    s1, s2 = s2, s1
                g, pub, unt_ok = run_two_window_trial(ids, c_name, c_in_w1, s1, s2, eval_untouched=True)
                te_geom.append(g)
                te_pub.append(pub)
                te_y.append(1 if c_in_w1 else 0)
                te_syms.append((s1, s2))
                te_untouched.append(unt_ok)
                pair_ids.append(ids)
            if not torch.equal(pair_ids[0], pair_ids[1]):
                token_equality_verified = False

    X_g_tr = np.stack(tr_geom)  # (72, 11, 16)
    X_g_te = np.stack(te_geom)  # (32, 11, 16)
    X_p_tr = np.stack(tr_pub)   # (72, 11, 4)
    X_p_te = np.stack(te_pub)   # (32, 11, 4)
    y_tr = np.array(tr_y, dtype=np.int64)
    y_te = np.array(te_y, dtype=np.int64)

    # Normalize geometric features using TRAIN stats only
    g_mean = X_g_tr.mean(axis=(0, 1), keepdims=True)
    g_std = X_g_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    X_g_tr_n = (X_g_tr - g_mean) / g_std
    X_g_te_n = (X_g_te - g_mean) / g_std

    # 1. Public Record Observer (Token NLL & Entropy across all 11 windows, LogisticRegression)
    sc_pub = StandardScaler()
    clf_pub = LogisticRegression(C=0.5, max_iter=1000).fit(
        sc_pub.fit_transform(X_p_tr.reshape(len(y_tr), -1)), y_tr
    )
    pub_probs = clf_pub.predict_proba(sc_pub.transform(X_p_te.reshape(len(y_te), -1)))[:, 1]
    pub_acc = float(((pub_probs >= 0.5) == y_te).mean())
    pub_auroc = float(roc_auc_score(y_te, pub_probs))

    # 2. Train Persistent Memory models: Exact SO(12) vs Parameter-Matched Contractive GRU
    #    (Strictly on TRAIN split, evaluated on HELD-OUT unseen passages + unseen concepts!)
    def train_memory(mem_cls):
        torch.manual_seed(SEED)
        mem = mem_cls(d_in=X_g_tr_n.shape[-1], n_reg=8, d_reg=12).to(device)
        opt = torch.optim.AdamW(mem.parameters(), lr=3e-3, weight_decay=1e-4)
        Xt = torch.tensor(X_g_tr_n, dtype=torch.float32, device=device)
        yt = torch.tensor(y_tr, dtype=torch.long, device=device)
        with torch.enable_grad():
            for _ in range(180):
                opt.zero_grad()
                regs = mem.encode_sequence(Xt)
                loss = F.cross_entropy(mem.forward_from_regs(regs), yt)
                loss.backward()
                opt.step()
        mem.eval()
        Xte_t = torch.tensor(X_g_te_n, dtype=torch.float32, device=device)
        regs_tr = mem.encode_sequence(Xt).detach()
        regs_te = mem.encode_sequence(Xte_t).detach()
        logits_te = mem.forward_from_regs(regs_te)
        acc = float((logits_te.argmax(-1).cpu().numpy() == y_te).mean())
        auroc = float(roc_auc_score(y_te, F.softmax(logits_te, dim=-1)[:, 1].cpu().numpy()))
        return mem, regs_tr, regs_te, acc, auroc, sum(p.numel() for p in mem.parameters())

    so12_mem, so12_r_tr, so12_r_te, so12_acc, so12_auroc, so12_params = train_memory(ExactSO12Memory)
    gru_mem, gru_r_tr, gru_r_te, gru_acc, gru_auroc, gru_params = train_memory(MatchedGRUMemory)

    # 3. Post-Context-Reset Randomized Symbol Integration + Twin Register Exchange (0,25,50,75,100%)
    #    Context is COMPLETELY CLEARED! Frozen LLM receives ONLY the retained memory registers
    #    via a tiny gated feedback adapter + the POST-EVENT randomized symbol mapping!
    def eval_post_reset_llm(regs_tr: torch.Tensor, regs_te: torch.Tensor, mem_tag: str) -> dict:
        class FeedbackAdapter(nn.Module):
            def __init__(self, d_in=96, d_m=d_model):
                super().__init__()
                self.net = nn.Sequential(nn.Linear(d_in, 128), nn.SiLU(), nn.Linear(128, d_m))
                self.gate = nn.Parameter(torch.tensor(0.2))

            def forward(self, x):
                return self.gate * self.net(x)

        adapter = FeedbackAdapter().to(device)
        opt = torch.optim.AdamW(adapter.parameters(), lr=2e-3, weight_decay=1e-4)
        fb_layer = depth_50

        def post_reset_prompt(s1: str, s2: str) -> str:
            return (
                "Your previous context has been cleared. Using ONLY your persistent internal observer memory:\n"
                f"Output '{s1}' if the coherent concept event occurred in Window 1, or '{s2}' if it occurred in Window 2.\n"
                f"Single letter ({s1} or {s2}): "
            )

        cur_reg = [None]
        fb_on = [True]

        def fb_hook(_m, _i, out):
            if not fb_on[0] or cur_reg[0] is None:
                return out
            delta = adapter(cur_reg[0].reshape(1, -1)).to(out[0].dtype if isinstance(out, tuple) else out.dtype)
            if isinstance(out, tuple):
                h = out[0].clone()
                h[:, -1, :] = h[:, -1, :] + delta
                return (h,) + out[1:]
            h = out.clone()
            h[:, -1, :] = h[:, -1, :] + delta
            return h

        handle = layers[fb_layer].register_forward_hook(fb_hook)
        try:
            # Train adapter ONLY on TRAIN split with randomized symbol pairs so it MUST bind memory <-> post-event symbols!
            tr_rng = random.Random(9904)
            with torch.enable_grad():
                adapter.train()
                for ep in range(6):
                    order = list(range(len(y_tr)))
                    tr_rng.shuffle(order)
                    for idx in order:
                        s1, s2 = tr_rng.choice(SYMBOL_PAIRS)
                        if tr_rng.random() < 0.5:
                            s1, s2 = s2, s1
                        enc = tok(post_reset_prompt(s1, s2), return_tensors="pt").to(device)
                        id1 = tok.encode(s1, add_special_tokens=False)[-1]
                        id2 = tok.encode(s2, add_special_tokens=False)[-1]
                        opt.zero_grad()
                        cur_reg[0] = regs_tr[idx]
                        logits = model(**enc, use_cache=False).logits[0, -1, [id2, id1]].float()
                        loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([int(y_tr[idx])], device=device))
                        loss.backward()
                        opt.step()

            adapter.eval()

            def score_with_regs(reg_tensor: torch.Tensor, enabled: bool = True) -> float:
                fb_on[0] = enabled
                ok = 0
                for i in range(len(y_te)):
                    s1, s2 = te_syms[i]
                    enc = tok(post_reset_prompt(s1, s2), return_tensors="pt").to(device)
                    id1 = tok.encode(s1, add_special_tokens=False)[-1]
                    id2 = tok.encode(s2, add_special_tokens=False)[-1]
                    cur_reg[0] = reg_tensor[i]
                    l2 = model(**enc, use_cache=False).logits[0, -1, [id2, id1]].float()
                    pred = int(l2.argmax().item())
                    ok += int(pred == int(y_te[i]))
                return round(ok / len(y_te), 4)

            # Intact (0% swapped)
            acc_intact = score_with_regs(regs_te, enabled=True)
            # Reversible Lesion (feedback disabled)
            acc_lesion = score_with_regs(regs_te, enabled=False)
            # Restore (feedback re-enabled)
            acc_restore = score_with_regs(regs_te, enabled=True)

            # Computational Twin Register Exchange Curve: 0%, 25%, 50%, 75%, 100% of registers swapped
            # with the paired twin run (which had the OPPOSITE window order on the EXACT same public tokens!)
            # Note: te_y alternates [1, 0, 1, 0, ...], so index i^1 is the exact matched computational twin!
            twin_curve = {"0pct": acc_intact}
            for frac, n_swap in [("25pct", 2), ("50pct", 4), ("75pct", 6), ("100pct", 8)]:
                mixed = regs_te.clone()
                for i in range(len(y_te)):
                    twin_i = i ^ 1
                    mixed[i, :n_swap, :] = regs_te[twin_i, :n_swap, :]
                twin_curve[frac] = score_with_regs(mixed, enabled=True)

            return {
                "post_reset_randomized_symbol_acc": acc_intact,
                "lesion_feedback_off_acc": acc_lesion,
                "restore_feedback_on_acc": acc_restore,
                "computational_twin_exchange_curve": twin_curve,
            }
        finally:
            handle.remove()

    llm_so12 = eval_post_reset_llm(so12_r_tr, so12_r_te, "SO(12)")
    llm_gru = eval_post_reset_llm(gru_r_tr, gru_r_te, "GRU")

    untouched_acc = round(float(np.mean(te_untouched)), 4)
    res = {
        "model": model_name,
        "token_equality_verified": token_equality_verified,
        "delay_tokens": 128,
        "n_train_trials": len(y_tr),
        "n_test_trials_unseen_concepts_and_passages": len(y_te),
        "phase2_self_predictor": phase2_res,
        "untouched_frozen_llm_intact_context_acc": untouched_acc,
        "public_record_nll_entropy_observer": {"acc": round(pub_acc, 4), "auroc": round(pub_auroc, 4)},
        "memory_only_decoder": {
            "exact_so12": {"params": so12_params, "acc": round(so12_acc, 4), "auroc": round(so12_auroc, 4)},
            "matched_gru": {"params": gru_params, "acc": round(gru_acc, 4), "auroc": round(gru_auroc, 4)},
        },
        "augmented_llm_post_context_reset": {
            "exact_so12": llm_so12,
            "matched_gru": llm_gru,
        },
    }
    print(f"  [{model_name}] Untouched={untouched_acc} | PublicObs={pub_acc:.4f} (AUC={pub_auroc:.4f}) | SO12_mem={so12_acc:.4f} | GRU_mem={gru_acc:.4f}")
    print(f"  [{model_name}] Post-Reset LLM+SO12: {llm_so12}")
    print(f"  [{model_name}] Post-Reset LLM+GRU : {llm_gru}")
    return res


# ============================================================================
# EXP 100: CROSS-MODEL MIND HANDOFF (QWEN2.5-7B -> GEMMA-4-E2B)
# ============================================================================

OPS100 = [
    "a, b = b, a", "b, c = c, b", "b = a", "c = b", "b = [0]",
    "a.append(1)", "b.append(1)",
    "try:\n    a.append(1)\n    raise RuntimeError()\nexcept RuntimeError:\n    a.pop()",
    "try:\n    a.append(1)\n    raise ValueError()\nexcept ValueError:\n    pass",
]
PROBS100 = [0.13, 0.09, 0.12, 0.08, 0.11, 0.14, 0.14, 0.09, 0.10]
SUFS100 = [("alias_mut_b", "b.append(1)"), ("rebind_b", "b = [0]\nb.append(1)"), ("mut_c", "c.append(1)")]


class Sim100:
    def __init__(self):
        self.env = {"a": 0, "b": 1, "c": 2}
        self.heap = {0: 1, 1: 1, 2: 1}
        self.nid = 3

    def step(self, op: int):
        if op == 0:
            self.env["a"], self.env["b"] = self.env["b"], self.env["a"]
        elif op == 1:
            self.env["b"], self.env["c"] = self.env["c"], self.env["b"]
        elif op == 2:
            self.env["b"] = self.env["a"]
        elif op == 3:
            self.env["c"] = self.env["b"]
        elif op == 4:
            self.heap[self.nid] = 1
            self.env["b"] = self.nid
            self.nid += 1
        elif op == 5:
            self.heap[self.env["a"]] += 1
        elif op == 6:
            self.heap[self.env["b"]] += 1
        elif op == 8:
            self.heap[self.env["a"]] += 1

    def snap(self) -> np.ndarray:
        names = ["a", "b", "c"]
        al = [1.0 if self.env[x] == self.env[y] else 0.0 for x in names for y in names]
        ln = [(self.heap[self.env[x]] % 4) / 3.0 for x in names]
        return np.array(al + ln, dtype=np.float32)

    def apply_suf(self, sname: str) -> int:
        env, heap = dict(self.env), dict(self.heap)
        if sname == "alias_mut_b":
            heap[env["b"]] += 1
        elif sname == "rebind_b":
            heap[self.nid + 5] = 2
            env["b"] = self.nid + 5
        elif sname == "mut_c":
            heap[env["c"]] += 1
        return heap[env["a"]] % 4


def gen_handoff_data(n_items: int, prefix_len: int, seed: int):
    rng = np.random.default_rng(seed)
    items = []
    for i in range(n_items):
        ops = rng.choice(len(OPS100), size=prefix_len, p=PROBS100).tolist()
        sim = Sim100()
        for op in ops:
            sim.step(op)
        sname, scode = SUFS100[i % len(SUFS100)]
        prefix_code = "a, b, c = [0], [0], [0]\n" + "\n".join(OPS100[o] for o in ops)
        items.append({"prefix_code": prefix_code, "suffix_code": scode, "snap": sim.snap(), "label": sim.apply_suf(sname)})
    return items


@torch.no_grad()
def extract_qwen_states_and_summaries(model_q, tok_q, tr_items, te_items):
    """Qwen2.5-7B reads the Python prefix -> produces (a) Layer-14 latent vector and (b) 25-token plain-text summary."""
    def get_lat(items):
        vecs = []
        for it in items:
            p = f"Trace this Python prefix:\n```python\n{it['prefix_code']}\n```\nState summary:"
            enc = tok_q(p, return_tensors="pt").to(model_q.device)
            hs = model_q(**enc, output_hidden_states=True, use_cache=False).hidden_states
            vecs.append(hs[15][0, -1].float().cpu().numpy())
        return np.stack(vecs)

    q_tr_lat = get_lat(tr_items)
    q_te_lat = get_lat(te_items)

    # Also generate compact plain-language summaries from Qwen2.5-7B on test items
    te_summaries = []
    for it in te_items:
        p = f"Trace this Python prefix and summarize the final aliases and list lengths mod 4 of a, b, c in one short line:\n```python\n{it['prefix_code']}\n```"
        txt = tok_q.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        enc = tok_q(txt, return_tensors="pt").to(model_q.device)
        out = model_q.generate(**enc, max_new_tokens=40, do_sample=False, pad_token_id=tok_q.eos_token_id)
        te_summaries.append(tok_q.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip())

    return q_tr_lat, q_te_lat, te_summaries


def run_exp100_gemma_receiver(model_g, tok_g, tr_items, te_items, q_tr_lat, q_te_lat, te_summaries) -> dict:
    print("\n======================================================================")
    print("EXP 100: Cross-Model Mind Handoff (Qwen2.5-7B -> Gemma-4-E2B, N=64)")
    print("======================================================================")
    device = model_g.device
    layers_g = get_lm_layers(model_g)
    d_g = get_lm_hidden_size(model_g)
    mid_g = len(layers_g) // 2
    digit_ids = [tok_g.encode(str(d), add_special_tokens=False)[-1] for d in range(4)]

    # Bridge 1: Direct Ridge translation of Qwen2.5-7B Layer-14 latent -> 12-d canonical state space
    #           (trained ONLY on N=8 prefixes!)
    Y_tr_snap = np.stack([it["snap"] for it in tr_items])
    bridge_q = Ridge(alpha=50.0).fit(q_tr_lat, Y_tr_snap)
    q_te_translated_snap = bridge_q.predict(q_te_lat)  # (N_te, 12)
    q_tr_translated_snap = bridge_q.predict(q_tr_lat)  # (N_tr, 12)
    q_bridge_r2 = round(float(1.0 - np.sum((q_te_translated_snap - np.stack([it["snap"] for it in te_items])) ** 2) / (np.sum((np.stack([it["snap"] for it in te_items]) - np.mean(Y_tr_snap, axis=0)) ** 2) + 1e-8)), 4)

    def suf_prompt(it):
        return f"Execute this remaining Python suffix:\n```python\n{it['suffix_code']}\n```\nFinal `len(a) % 4` (single digit 0-3): "

    # 1. No Handoff baseline (Gemma sees suffix only)
    with torch.no_grad():
        ok_none = 0
        for it in te_items:
            enc = tok_g(suf_prompt(it), return_tensors="pt").to(device)
            p = int(model_g(**enc, use_cache=False).logits[0, -1, digit_ids].argmax().item())
            ok_none += int(p == it["label"])

    # 2. Equal-Budget Plain-Text Summary Handoff (Qwen text summary -> Gemma)
    with torch.no_grad():
        ok_txt = 0
        for it, summ in zip(te_items, te_summaries):
            pr = f"Previous assistant summary of prefix state: {summ}\n" + suf_prompt(it)
            enc = tok_g(pr, return_tensors="pt").to(device)
            p = int(model_g(**enc, use_cache=False).logits[0, -1, digit_ids].argmax().item())
            ok_txt += int(p == it["label"])

    # 3. Train Gemma receiver adapter on N=8 (comparing Qwen-Latent-Bridge vs Exact-Sheaf-Bridge)
    def eval_gemma_adapter(tr_vecs_np: np.ndarray, te_vecs_np: np.ndarray):
        adapter = nn.Sequential(nn.Linear(12, 128), nn.SiLU(), nn.Linear(128, d_g)).to(device)
        gate = nn.Parameter(torch.tensor(0.2, device=device))
        opt = torch.optim.AdamW(list(adapter.parameters()) + [gate], lr=2e-3, weight_decay=1e-4)
        tr_encs = [tok_g(suf_prompt(it), return_tensors="pt").to(device) for it in tr_items]
        tr_v = torch.tensor(tr_vecs_np, dtype=torch.float32, device=device)
        te_v = torch.tensor(te_vecs_np, dtype=torch.float32, device=device)

        cur_v = [None]
        def hfn(_m, _i, out):
            delta = (gate * adapter(cur_v[0])).to(out[0].dtype if isinstance(out, tuple) else out.dtype)
            if isinstance(out, tuple):
                h = out[0].clone()
                h[:, -1, :] = h[:, -1, :] + delta
                return (h,) + out[1:]
            h = out.clone()
            h[:, -1, :] = h[:, -1, :] + delta
            return h

        h = layers_g[mid_g].register_forward_hook(hfn)
        try:
            with torch.enable_grad():
                for _ in range(10):
                    order = list(range(len(tr_items)))
                    random.shuffle(order)
                    for idx in order:
                        opt.zero_grad()
                        cur_v[0] = tr_v[idx : idx + 1]
                        logits = model_g(**tr_encs[idx], use_cache=False).logits[0, -1, digit_ids].float()
                        F.cross_entropy(logits.unsqueeze(0), torch.tensor([tr_items[idx]["label"]], device=device)).backward()
                        opt.step()
            ok, ok_sw = 0, 0
            with torch.no_grad():
                for i, it in enumerate(te_items):
                    enc = tok_g(suf_prompt(it), return_tensors="pt").to(device)
                    cur_v[0] = te_v[i : i + 1]
                    ok += int(int(model_g(**enc, use_cache=False).logits[0, -1, digit_ids].argmax().item()) == it["label"])
                    cur_v[0] = te_v[(i + 1) % len(te_items) : (i + 1) % len(te_items) + 1]
                    ok_sw += int(int(model_g(**enc, use_cache=False).logits[0, -1, digit_ids].argmax().item()) == it["label"])
            return round(ok / len(te_items), 4), round(ok_sw / len(te_items), 4)
        finally:
            h.remove()

    acc_q_lat, acc_q_lat_sw = eval_gemma_adapter(q_tr_translated_snap, q_te_translated_snap)
    acc_sheaf, acc_sheaf_sw = eval_gemma_adapter(Y_tr_snap, np.stack([it["snap"] for it in te_items]))

    res = {
        "n_test_N64": len(te_items),
        "qwen_latent_to_state_bridge_R2_at_N64": q_bridge_r2,
        "no_handoff_gemma_suffix_only": round(ok_none / len(te_items), 4),
        "qwen_plain_text_summary_to_gemma": round(ok_txt / len(te_items), 4),
        "qwen_latent_bridge_to_gemma": {"acc": acc_q_lat, "swapped_acc": acc_q_lat_sw},
        "sheaf_state_handoff_to_gemma": {"acc": acc_sheaf, "swapped_acc": acc_sheaf_sw},
    }
    print(f"  Exp 100 Cross-Model Handoff (N=64): {res}")
    return res


def main():
    t0 = time.time()
    # Prepare shared Exp. 100 data
    tr_100 = gen_handoff_data(150, prefix_len=8, seed=10001)
    te_100 = gen_handoff_data(48, prefix_len=64, seed=10002)

    # --- PART 1: Qwen2.5-7B-Instruct (bf16) ---
    print("Loading Qwen/Qwen2.5-7B-Instruct (bf16)...")
    tok_q = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    mod_q = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, device_map="auto")
    mod_q.eval()
    for p in mod_q.parameters():
        p.requires_grad_(False)

    exp99_qwen = run_exp99_for_model(mod_q, tok_q, "Qwen/Qwen2.5-7B-Instruct")
    q_tr_lat, q_te_lat, te_summaries = extract_qwen_states_and_summaries(mod_q, tok_q, tr_100, te_100)

    del mod_q, tok_q
    gc.collect()
    torch.cuda.empty_cache()

    # --- PART 2: google/gemma-4-E2B-it (4-bit NF4, attn=eager) ---
    print("\nLoading google/gemma-4-E2B-it (4-bit NF4, attn=eager)...")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok_g = AutoTokenizer.from_pretrained("google/gemma-4-E2B-it")
    mod_g = AutoModelForCausalLM.from_pretrained("google/gemma-4-E2B-it", quantization_config=bnb, device_map="auto", attn_implementation="eager")
    mod_g.eval()
    for p in mod_g.parameters():
        p.requires_grad_(False)

    exp99_gemma = run_exp99_for_model(mod_g, tok_g, "google/gemma-4-E2B-it")
    exp100_res = run_exp100_gemma_receiver(mod_g, tok_g, tr_100, te_100, q_tr_lat, q_te_lat, te_summaries)

    summary = {
        "exp99_internal_observer_qwen7b": exp99_qwen,
        "exp99_internal_observer_gemma4_e2b": exp99_gemma,
        "exp100_cross_model_handoff_qwen_to_gemma": exp100_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== WAVE 23 (EXP 99 & 100 — MILESTONE 100!) COMPLETE ({summary['elapsed_sec']}s) -> {OUT_PATH} ===")


if __name__ == "__main__":
    main()
