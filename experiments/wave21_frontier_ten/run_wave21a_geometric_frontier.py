"""
Wave 21A (Experiments 87-91): Geometric & Compositional Frontier Suite.

  - Exp. 87: Cracking 720-state S_6 at 1,024x OOD (N=8,192) via MatrixExp-SO(16)
             + Cosine LR + Stage-2 Geometric Precision Polish.
  - Exp. 88: Non-Compact Hyperbolic Group SL(2,R) — MatrixExp-sl(2,R) vs Contractive GRU
             mapping exact Lyapunov amplification horizons (N=8..512).
  - Exp. 89: Multi-Agent SO(3) Sheaf Consensus & Byzantine Lie Localization via
             Wilson Loop Holonomy Curvature (zero-training gauge fault detection).
  - Exp. 90: Exp. 78B++ Zero-Shot Generalization to Completely UNSEEN Python Suffixes
             on frozen Gemma-4-E2B + Layer-17 Hybrid Prefix Snapshot.
  - Exp. 91: Second-Order Theory of Mind ("What does Alice believe Bob believes?")
             with End-to-End LLM-Extracted 2nd-Order BeliefSheaf on Gemma-4-E2B.
"""
import gc
import itertools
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
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SEED = 2026
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = RESULTS_DIR / "wave21a_geometric_frontier.json"

if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.95, 0)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# EXP 87: CRACKING 720-STATE S_6 AT N=8,192 VIA MATRIXEXP-SO(16) + POLISH
# ============================================================================

def build_s6_group():
    perms = list(itertools.permutations(range(6)))
    p2i = {p: i for i, p in enumerate(perms)}
    # Generators: 2-cycle (0,1) and 6-cycle (0,1,2,3,4,5) + inverse 6-cycle + (1,2)
    gens = [
        (1, 0, 2, 3, 4, 5),
        (1, 2, 3, 4, 5, 0),
        (5, 0, 1, 2, 3, 4),
        (0, 2, 1, 3, 4, 5),
    ]
    def compose(p, q):
        return tuple(p[q[i]] for i in range(6))
    trans = np.zeros((720, len(gens)), dtype=np.int64)
    for idx, p in enumerate(perms):
        for g_idx, g in enumerate(gens):
            trans[idx, g_idx] = p2i[compose(p, g)]
    return trans, len(gens)


class MatrixExpSO(nn.Module):
    def __init__(self, n_tokens: int, n_states: int, d: int):
        super().__init__()
        self.d = d
        self.n_states = n_states
        # Skew-symmetric generators A_t - A_t^T
        self.raw_A = nn.Parameter(torch.randn(n_tokens, d, d) * 0.2)
        self.h0 = nn.Parameter(F.normalize(torch.randn(d), dim=0))
        self.protos = nn.Parameter(F.normalize(torch.randn(n_states, d), dim=-1))
        self.log_temp = nn.Parameter(torch.tensor(math.log(20.0)))

    def mats(self):
        skew = 0.5 * (self.raw_A - self.raw_A.transpose(-1, -2))
        return torch.matrix_exp(skew)  # (T, d, d) in SO(d)

    def rollout_states(self, toks: torch.Tensor) -> torch.Tensor:
        M = self.mats()  # (T, d, d)
        B, L = toks.shape
        h = F.normalize(self.h0, dim=0).unsqueeze(0).expand(B, -1)
        for t in range(L):
            Mt = M[toks[:, t]]  # (B, d, d)
            h = torch.bmm(Mt, h.unsqueeze(-1)).squeeze(-1)
        return h

    def forward_logits(self, toks: torch.Tensor):
        h = self.rollout_states(toks)
        P = F.normalize(self.protos, dim=-1)
        temp = self.log_temp.exp().clamp(1.0, 100.0)
        return temp * (h @ P.T), h, P

    @torch.no_grad()
    def eval_parallel_horizon(self, trans: np.ndarray, horizon: int, n_seqs: int = 200, seed: int = 8700):
        rng = np.random.default_rng(seed + horizon)
        n_tok = trans.shape[1]
        toks = rng.integers(0, n_tok, size=(n_seqs, horizon))
        # Ground-truth state rollout on CPU
        states = np.zeros(n_seqs, dtype=np.int64)
        for t in range(horizon):
            states = trans[states, toks[:, t]]

        # Exact associative binary-tree reduction in fp64 on GPU
        M = self.mats().double()  # (T, d, d)
        h0 = F.normalize(self.h0.double(), dim=0)
        P = F.normalize(self.protos.double(), dim=-1)

        # Process in chunks of 50 sequences to keep memory tiny
        preds = []
        for s0 in range(0, n_seqs, 50):
            chunk = torch.tensor(toks[s0 : s0 + 50], dtype=torch.long, device=M.device)
            # Gather (B, L, d, d) -> binary tree reduce
            cur = M[chunk]  # (B, L, d, d)
            while cur.shape[1] > 1:
                if cur.shape[1] % 2 == 1:
                    eye = torch.eye(self.d, dtype=torch.float64, device=M.device).view(1, 1, self.d, self.d).expand(cur.shape[0], 1, -1, -1)
                    cur = torch.cat([cur, eye], dim=1)
                # Right-to-left: M_{t+1} @ M_t
                even = cur[:, 0::2]
                odd = cur[:, 1::2]
                cur = torch.matmul(odd, even)
            M_tot = cur[:, 0]  # (B, d, d)
            h_end = torch.matmul(M_tot, h0.view(1, self.d, 1)).squeeze(-1)
            preds.append((h_end @ P.T).argmax(dim=-1).cpu().numpy())
        preds = np.concatenate(preds)
        return float((preds == states).mean())


def run_exp87() -> dict:
    print("\n======================================================================")
    print("EXP 87: Cracking 720-State S_6 at 1,024x OOD (N=8,192)")
    print("======================================================================")
    t0 = time.time()
    trans, n_tok = build_s6_group()
    rng = np.random.default_rng(8701)

    def sample_batch(B: int, L: int):
        toks = rng.integers(0, n_tok, size=(B, L))
        st = np.zeros(B, dtype=np.int64)
        for t in range(L):
            st = trans[st, toks[:, t]]
        return torch.tensor(toks, dtype=torch.long, device=DEVICE), torch.tensor(st, dtype=torch.long, device=DEVICE)

    model = MatrixExpSO(n_tokens=n_tok, n_states=720, d=16).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=8e-3)

    # Stage 1: Cross-entropy + mild geometric tightness on lengths 4..12 (320 epochs, 4096/ep)
    for ep in range(320):
        L = 6 + (ep % 7)  # lengths 6..12 to thoroughly cover all 720 elements of S_6
        toks, y = sample_batch(2048, L)
        opt.zero_grad()
        logits, h, P = model.forward_logits(toks)
        ce = F.cross_entropy(logits, y)
        tight = F.mse_loss(h, P[y])
        loss = ce + 2.0 * tight
        loss.backward()
        opt.step()
        if (ep + 1) % 80 == 0:
            acc = (logits.argmax(-1) == y).float().mean().item()
            rms = float(torch.sqrt(((h - P[y]) ** 2).sum(dim=-1).mean()).item())
            print(f"  [S1 ep {ep+1}/320] L={L} ce={ce.item():.4f} acc={acc:.4f} rms={rms:.5f}")

    # Stage 2: Geometric Precision Polish (160 epochs, cosine decay, pure path tightening + CE)
    opt2 = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=160, eta_min=1e-5)
    for ep in range(160):
        L = 8 + (ep % 5)
        toks, y = sample_batch(2048, L)
        opt2.zero_grad()
        logits, h, P = model.forward_logits(toks)
        loss = 0.2 * F.cross_entropy(logits, y) + 10.0 * F.mse_loss(h, P[y])
        loss.backward()
        opt2.step()
        sched2.step()
        if (ep + 1) % 80 == 0:
            rms = float(torch.sqrt(((h - P[y]) ** 2).sum(dim=-1).mean()).item())
            print(f"  [S2 ep {ep+1}/160] rms={rms:.6f}")

    model.eval()
    with torch.no_grad():
        toks_v, y_v = sample_batch(2000, 10)
        _, h_v, P_v = model.forward_logits(toks_v)
        held_rms = float(torch.sqrt(((h_v - P_v[y_v]) ** 2).sum(dim=-1).mean()).item())
        M = model.mats()
        orth_err = float(torch.norm(torch.matmul(M.transpose(-1, -2), M) - torch.eye(16, device=DEVICE), dim=(-2, -1)).max().item())

    horizons = {}
    for H in (8, 64, 512, 2048, 8192):
        acc = model.eval_parallel_horizon(trans, H, n_seqs=200)
        horizons[str(H)] = round(acc, 4)
        print(f"  S_6 (720 states) N={H}: acc={acc:.4f}")

    return {
        "n_params": n_params,
        "held_rms": round(held_rms, 6),
        "max_orth_err": round(orth_err, 7),
        "horizons": horizons,
        "elapsed_sec": round(time.time() - t0, 1),
    }


# ============================================================================
# EXP 88: NON-COMPACT HYPERBOLIC GROUP SL(2,R) & LYAPUNOV HORIZON
# ============================================================================

def run_exp88() -> dict:
    print("\n======================================================================")
    print("EXP 88: Non-Compact Hyperbolic Group SL(2,R) — MatrixExp vs GRU")
    print("======================================================================")
    t0 = time.time()
    # 4 balanced SL(2,R) generators: small boost + inverse boost + small shear + small rotation
    gen_true = torch.tensor([
        [[0.08, 0.0], [0.0, -0.08]],    # boost +
        [[-0.08, 0.0], [0.0, 0.08]],    # boost -
        [[0.0, 0.10], [-0.10, 0.0]],    # rotation (elliptic)
        [[0.0, 0.08], [0.08, 0.0]],     # hyperbolic shear
    ], dtype=torch.float64)
    M_true = torch.matrix_exp(gen_true)  # exact det=1 in SL(2,R)

    rng = np.random.default_rng(8801)
    def gen_sl2_data(B: int, L: int):
        toks = rng.integers(0, 4, size=(B, L))
        M_cur = torch.eye(2, dtype=torch.float64).unsqueeze(0).expand(B, -1, -1).clone()
        for t in range(L):
            M_cur = torch.bmm(M_true[toks[:, t]], M_cur)
        # Predict final matrix M_cur flattened (4-d) or action on e1 (2-d)
        y = M_cur[:, :, 0].float()  # action on [1,0]^T -> R^2
        return torch.tensor(toks, dtype=torch.long, device=DEVICE), y.to(DEVICE)

    class MatrixExpSL2(nn.Module):
        def __init__(self):
            super().__init__()
            # Traceless 2x2 basis: [[a, b], [c, -a]] -> 3 params per generator (12 params total!)
            self.params = nn.Parameter(torch.randn(4, 3) * 0.05)

        def mats(self):
            a, b, c = self.params[:, 0], self.params[:, 1], self.params[:, 2]
            A = torch.stack([torch.stack([a, b], dim=-1), torch.stack([c, -a], dim=-1)], dim=-2)
            return torch.matrix_exp(A)

        def forward(self, toks):
            M = self.mats()
            B, L = toks.shape
            v = torch.tensor([1.0, 0.0], device=toks.device).view(1, 2, 1).expand(B, -1, -1)
            for t in range(L):
                v = torch.bmm(M[toks[:, t]], v)
            return v.squeeze(-1)

    class BaselineGRU(nn.Module):
        def __init__(self, hdim=48):
            super().__init__()
            self.emb = nn.Embedding(4, 16)
            self.gru = nn.GRU(16, hdim, batch_first=True)
            self.head = nn.Linear(hdim, 2)

        def forward(self, toks):
            _, h = self.gru(self.emb(toks))
            return self.head(h[-1])

    sl2_m = MatrixExpSL2().to(DEVICE)
    gru_m = BaselineGRU().to(DEVICE)
    opt_s = torch.optim.Adam(sl2_m.parameters(), lr=2e-2)
    opt_g = torch.optim.Adam(gru_m.parameters(), lr=5e-3)

    X_tr, y_tr = gen_sl2_data(4000, 8)
    for ep in range(300):
        opt_s.zero_grad()
        F.mse_loss(sl2_m(X_tr), y_tr).backward()
        opt_s.step()
        opt_g.zero_grad()
        F.mse_loss(gru_m(X_tr), y_tr).backward()
        opt_g.step()

    sl2_m.eval()
    gru_m.eval()
    results = {}
    with torch.no_grad():
        M_learned = sl2_m.mats().double().cpu()
        det_err = float((torch.linalg.det(M_learned) - 1.0).abs().max().item())
        for H in (8, 32, 64, 128, 256):
            X_te, y_te = gen_sl2_data(400, H)
            p_s = sl2_m(X_te)
            p_g = gru_m(X_te)
            y_norm = float(y_te.norm(dim=-1).mean().item())
            rel_s = float((p_s - y_te).norm(dim=-1).mean().item() / (y_norm + 1e-8))
            rel_g = float((p_g - y_te).norm(dim=-1).mean().item() / (y_norm + 1e-8))
            r2_s = float(1.0 - ((p_s - y_te) ** 2).sum().item() / (((y_te - y_te.mean(0)) ** 2).sum().item() + 1e-8))
            r2_g = float(1.0 - ((p_g - y_te) ** 2).sum().item() / (((y_te - y_te.mean(0)) ** 2).sum().item() + 1e-8))
            results[str(H)] = {
                "mean_target_norm": round(y_norm, 3),
                "sl2_rel_err": round(rel_s, 6),
                "sl2_r2": round(r2_s, 6),
                "gru_rel_err": round(rel_g, 4),
                "gru_r2": round(r2_g, 4),
            }
            print(f"  SL(2,R) N={H:3d} (|y|={y_norm:6.2f}) | MatrixExp-sl2(12p): rel={rel_s:.6f}, R2={r2_s:.6f} | GRU(9.6Kp): rel={rel_g:.4f}, R2={r2_g:.4f}")

    return {
        "sl2_params": sum(p.numel() for p in sl2_m.parameters()),
        "gru_params": sum(p.numel() for p in gru_m.parameters()),
        "max_det_err": round(det_err, 8),
        "horizons": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }


# ============================================================================
# EXP 89: MULTI-AGENT SO(3) SHEAF CONSENSUS & BYZANTINE LIE LOCALIZATION
# ============================================================================

def rand_so3(rng: np.random.Generator) -> np.ndarray:
    A = rng.standard_normal((3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


def axis_angle_so3(rng: np.random.Generator, angle_rad: float) -> np.ndarray:
    axis = rng.standard_normal(3)
    axis /= np.linalg.norm(axis) + 1e-12
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def run_exp89() -> dict:
    print("\n======================================================================")
    print("EXP 89: Multi-Agent SO(3) Sheaf Consensus & Byzantine Lie Localization")
    print("======================================================================")
    rng = np.random.default_rng(8901)
    n_nodes = 10
    # Complete graph K_10 minus random edges -> dense 3-regular+ mesh (30 edges, beta_1=21)
    all_edges = [(u, v) for u in range(n_nodes) for v in range(u + 1, n_nodes)]
    # Keep a fixed 30-edge connected graph
    edges = all_edges[:30]
    # Build all triangles (3-cycles) in the graph
    edge_set = set(edges)
    triangles = []
    for u in range(n_nodes):
        for v in range(u + 1, n_nodes):
            for w in range(v + 1, n_nodes):
                if (u, v) in edge_set and (v, w) in edge_set and (u, w) in edge_set:
                    triangles.append((u, v, w))

    out = {}
    for n_byz in (1, 2, 3):
        y_true_all, scores_all = [], []
        top_k_hits = 0
        n_trials = 50
        for _ in range(n_trials):
            # True agent orientations g_u in SO(3)
            g_true = [rand_so3(rng) for _ in range(n_nodes)]
            # True flat transport U_{u->v} = g_v g_u^T + tiny sensor noise (0.02 rad)
            U = {}
            byz_edges = set(rng.choice(len(edges), size=n_byz, replace=False).tolist())
            for e_idx, (u, v) in enumerate(edges):
                noise = axis_angle_so3(rng, 0.02)
                mat = noise @ g_true[v] @ g_true[u].T
                if e_idx in byz_edges:
                    # Byzantine agent injects a large rotation lie (0.8..2.5 rad)
                    mat = axis_angle_so3(rng, float(rng.uniform(0.8, 2.5))) @ mat
                U[(u, v)] = mat
                U[(v, u)] = mat.T

            # Score each edge by median Wilson loop curvature C_gamma = Re Tr(I - H_gamma) over incident triangles
            e_scores = []
            for e_idx, (u, v) in enumerate(edges):
                curvs = []
                for (a, b, c) in triangles:
                    if u in (a, b, c) and v in (a, b, c):
                        H = U[(c, a)] @ U[(b, c)] @ U[(a, b)]
                        curvs.append(float(3.0 - np.trace(H)))
                # Median is robust even when another edge in one triangle is also Byzantine!
                e_scores.append(float(np.median(curvs)) if curvs else 0.0)
                y_true_all.append(1 if e_idx in byz_edges else 0)
                scores_all.append(e_scores[-1])

            top_pred = set(np.argsort(-np.array(e_scores))[:n_byz].tolist())
            if top_pred == byz_edges:
                top_k_hits += 1

        auroc = round(float(roc_auc_score(y_true_all, scores_all)), 5)
        exact_rec = round(top_k_hits / n_trials, 4)
        out[f"byzantine_edges_{n_byz}"] = {"edge_auroc": auroc, "exact_set_localization": exact_rec}
        print(f"  Byzantine edges={n_byz} (50 trials, {len(triangles)} 3-cycles): AUROC={auroc:.5f} | Exact-Set Localization={exact_rec:.4f}")

    return {"n_nodes": n_nodes, "n_edges": len(edges), "n_triangles": len(triangles), "results": out}


# ============================================================================
# EXP 90 & 91: GEMMA-4-E2B UNSEEN-SUFFIX ZERO-SHOT & 2ND-ORDER THEORY OF MIND
# ============================================================================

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


PREFIX_OPS = [
    "a, b = b, a",
    "b, c = c, b",
    "b = a",
    "c = b",
    "b = [0]",
    "a.append(1)",
    "b.append(1)",
    "try:\n    a.append(1)\n    raise RuntimeError()\nexcept RuntimeError:\n    a.pop()",
    "try:\n    a.append(1)\n    raise ValueError()\nexcept ValueError:\n    pass",
]
PREFIX_PROBS = [0.13, 0.09, 0.12, 0.08, 0.11, 0.14, 0.14, 0.09, 0.10]

TRAIN_SUFFIXES = [
    ("alias_mutate_b", "b.append(1)"),
    ("rebind_then_mutate_b", "b = [0]\nb.append(1)"),
    ("mutate_c_alias", "c.append(1)"),
]
UNSEEN_SUFFIXES = [
    ("swap_ab_then_mutate_b", "a, b = b, a\nb.append(1)"),
    ("swap_ac_then_mutate_c", "a, c = c, a\nc.append(1)"),
]


class HeapSim90:
    def __init__(self):
        self.env = {"a": 0, "b": 1, "c": 2}
        self.heap = {0: 1, 1: 1, 2: 1}
        self.next_id = 3

    def step(self, op_id: int):
        if op_id == 0:
            self.env["a"], self.env["b"] = self.env["b"], self.env["a"]
        elif op_id == 1:
            self.env["b"], self.env["c"] = self.env["c"], self.env["b"]
        elif op_id == 2:
            self.env["b"] = self.env["a"]
        elif op_id == 3:
            self.env["c"] = self.env["b"]
        elif op_id == 4:
            nid = self.next_id
            self.next_id += 1
            self.heap[nid] = 1
            self.env["b"] = nid
        elif op_id == 5:
            self.heap[self.env["a"]] += 1
        elif op_id == 6:
            self.heap[self.env["b"]] += 1
        elif op_id == 7:
            pass
        elif op_id == 8:
            self.heap[self.env["a"]] += 1
        live = set(self.env.values())
        for oid in list(self.heap.keys()):
            if oid not in live:
                del self.heap[oid]

    def snapshot_vec(self) -> np.ndarray:
        names = ["a", "b", "c"]
        alias = [1.0 if self.env[x] == self.env[y] else 0.0 for x in names for y in names]
        lens = [(self.heap[self.env[x]] % 4) / 3.0 for x in names]
        return np.array(alias + lens, dtype=np.float32)

    def apply_suffix(self, name: str) -> int:
        env, heap = dict(self.env), dict(self.heap)
        if name == "alias_mutate_b":
            heap[env["b"]] += 1
        elif name == "rebind_then_mutate_b":
            heap[self.next_id + 1] = 2
            env["b"] = self.next_id + 1
        elif name == "mutate_c_alias":
            heap[env["c"]] += 1
        elif name == "swap_ab_then_mutate_b":
            env["a"], env["b"] = env["b"], env["a"]
            heap[env["b"]] += 1
        elif name == "swap_ac_then_mutate_c":
            env["a"], env["c"] = env["c"], env["a"]
            heap[env["c"]] += 1
        return heap[env["a"]] % 4


def gen_batch90(n_items: int, prefix_len: int, suffix_list: list, seed: int):
    rng = np.random.default_rng(seed)
    items = []
    for i in range(n_items):
        ops = rng.choice(len(PREFIX_OPS), size=prefix_len, p=PREFIX_PROBS).tolist()
        sim = HeapSim90()
        for op in ops:
            sim.step(op)
        sname, scode = suffix_list[i % len(suffix_list)]
        items.append({"snapshot": sim.snapshot_vec(), "suffix_code": scode, "label": sim.apply_suffix(sname)})
    return items


class GatedAdapter90(nn.Module):
    def __init__(self, d_in: int, d_model: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 128), nn.SiLU(), nn.Linear(128, d_model))
        self.gate = nn.Parameter(torch.tensor(0.2))

    def forward(self, x):
        return self.gate * self.net(x)


def run_exp90(model, tokenizer) -> dict:
    print("\n======================================================================")
    print("EXP 90: Zero-Shot Transfer to Completely UNSEEN Python Suffixes")
    print("======================================================================")
    device = model.device
    d_model = get_lm_hidden_size(model)
    layers = get_lm_layers(model)
    inject_layer = len(layers) // 2
    digit_ids = [tokenizer.encode(str(d), add_special_tokens=False)[-1] for d in range(4)]

    train_items = gen_batch90(240, 8, TRAIN_SUFFIXES, seed=90001)
    seen_test = gen_batch90(60, 256, TRAIN_SUFFIXES, seed=90101)
    unseen_test = gen_batch90(60, 256, UNSEEN_SUFFIXES, seed=90201)

    def mk_prompt(it):
        return (
            "Given the live Python state snapshot injected into memory, execute this final suffix:\n"
            f"```python\n{it['suffix_code']}\n```\n"
            "What is `len(a) % 4`? Output a single digit (0, 1, 2, or 3): "
        )

    adapter = GatedAdapter90(12, d_model).to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=2e-3, weight_decay=1e-4)
    tr_encs = [tokenizer(mk_prompt(it), return_tensors="pt").to(device) for it in train_items]
    tr_vecs = torch.tensor(np.stack([it["snapshot"] for it in train_items]), dtype=torch.float32, device=device)

    cur_vec = [None]
    def hook_fn(_m, _i, out):
        delta = adapter(cur_vec[0]).to(out[0].dtype if isinstance(out, tuple) else out.dtype)
        if isinstance(out, tuple):
            h = out[0].clone()
            h[:, -1, :] = h[:, -1, :] + delta
            return (h,) + out[1:]
        h = out.clone()
        h[:, -1, :] = h[:, -1, :] + delta
        return h

    handle = layers[inject_layer].register_forward_hook(hook_fn)
    try:
        adapter.train()
        for ep in range(10):
            order = list(range(len(train_items)))
            random.shuffle(order)
            for idx in order:
                opt.zero_grad()
                cur_vec[0] = tr_vecs[idx : idx + 1]
                logits = model(**tr_encs[idx], use_cache=False).logits[0, -1, digit_ids].float()
                loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([train_items[idx]["label"]], device=device))
                loss.backward()
                opt.step()

        adapter.eval()
        res = {}
        with torch.no_grad():
            for name, batch in [("seen_suffixes_N256", seen_test), ("UNSEEN_suffixes_N256", unseen_test)]:
                vecs = torch.tensor(np.stack([it["snapshot"] for it in batch]), dtype=torch.float32, device=device)
                ok, ok_sw = 0, 0
                for i, it in enumerate(batch):
                    enc = tokenizer(mk_prompt(it), return_tensors="pt").to(device)
                    cur_vec[0] = vecs[i : i + 1]
                    ok += int(int(model(**enc, use_cache=False).logits[0, -1, digit_ids].argmax().item()) == it["label"])
                    j = (i + 1) % len(batch)
                    cur_vec[0] = vecs[j : j + 1]
                    ok_sw += int(int(model(**enc, use_cache=False).logits[0, -1, digit_ids].argmax().item()) == it["label"])
                res[name] = {"acc": round(ok / len(batch), 4), "swapped_acc": round(ok_sw / len(batch), 4)}
                print(f"  Exp 90 [{name}]: acc={res[name]['acc']:.4f} | swapped={res[name]['swapped_acc']:.4f}")
        return res
    finally:
        handle.remove()


# ============================================================================
# EXP 91: SECOND-ORDER THEORY OF MIND ("Alice believes Bob believes...")
# ============================================================================

CHARS91 = ["Alice", "Bob", "Clara"]
LOCS91 = ["study", "garden", "vault", "kitchen"]

def replay_2nd_order(events: list[dict]):
    """
    2nd-order BeliefSheaf:
      b1[c]    = what c believes
      b2[a][b] = what a believes b believes
    Rules:
      - public_move(actor, loc): everyone sees it & knows everyone saw it -> all b1 and b2 update to loc.
      - secret_move(actor, loc): only actor sees it -> b1[actor]=loc, b2[actor][actor]=loc; others unchanged,
        and actor knows others didn't see it (b2[actor][other] unchanged!).
      - witness_secret(actor, witness, loc): actor thinks move is secret, BUT witness secretly watches actor!
        So b1[actor]=loc, b1[witness]=loc, b2[witness][actor]=loc, while b2[actor][witness] stays OLD!
    """
    world = "study"
    b1 = {c: "study" for c in CHARS91}
    b2 = {a: {b: "study" for b in CHARS91} for a in CHARS91}
    for ev in sorted(events, key=lambda e: e["day"]):
        op, a, loc = ev["op"], ev["actor"], ev["loc"]
        if loc not in LOCS91 or a not in CHARS91:
            continue
        if op == "public_move":
            world = loc
            for x in CHARS91:
                b1[x] = loc
                for y in CHARS91:
                    b2[x][y] = loc
        elif op == "secret_move":
            world = loc
            b1[a] = loc
            b2[a][a] = loc
        elif op == "peek_move":
            w = ev.get("witness", "")
            world = loc
            b1[a] = loc
            b2[a][a] = loc
            if w in CHARS91 and w != a:
                b1[w] = loc
                b2[w][w] = loc
                b2[w][a] = loc
                # Crucially: a does NOT know w peeked, so b2[a][w] stays unchanged!
    return world, b1, b2


@torch.no_grad()
def gen_text91(model, tokenizer, prompt: str, max_new_tokens: int = 24) -> str:
    txt = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    enc = tokenizer(txt, return_tensors="pt").to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def run_exp91(model, tokenizer) -> dict:
    print("\n======================================================================")
    print("EXP 91: Second-Order Theory of Mind (Alice believes Bob believes...)")
    print("======================================================================")
    rng = random.Random(9101)
    n_stories = 16
    raw_ok, e2e_ok, ora_ok, ext_accs = [], [], [], []

    for s_idx in range(n_stories):
        events = []
        lines = []
        for d in range(1, 13):
            op = rng.choices(["public_move", "secret_move", "peek_move"], weights=[0.25, 0.35, 0.40])[0]
            a = rng.choice(CHARS91)
            loc = rng.choice(LOCS91)
            w = rng.choice([c for c in CHARS91 if c != a]) if op == "peek_move" else ""
            ev = {"day": d, "op": op, "actor": a, "witness": w, "loc": loc}
            events.append(ev)
            if op == "public_move":
                lines.append(f"Day {d}: In front of everyone, {a} moved the key to the {loc}.")
            elif op == "secret_move":
                lines.append(f"Day {d}: Completely alone, {a} secretly moved the key to the {loc}.")
            else:
                lines.append(f"Day {d}: {a} thought they were alone and moved the key to the {loc}, unaware that {w} secretly peeked and watched.")

        world, b1, b2 = replay_2nd_order(events)
        # Pick a pair (x, y) where b2[x][y] != b1[y] (true 2nd-order false belief!) if available
        cands = [(x, y) for x in CHARS91 for y in CHARS91 if x != y and b2[x][y] != b1[y]]
        qx, qy = rng.choice(cands) if cands else ("Alice", "Bob")
        gold_2nd = b2[qx][qy]

        def pick_loc(txt):
            low = txt.lower()
            found = [(low.rfind(l), l) for l in LOCS91 if l in low]
            return max(found)[1] if found else ""

        # 1. Raw Gemma-4-E2B alone
        raw_p = (
            "Initial state: key is in study and everyone knows this.\n"
            + "\n".join(lines)
            + f"\nQuestion: Where does {qx} believe that {qy} thinks the key is? Answer with one word from {LOCS91}."
        )
        raw_ok.append(int(pick_loc(gen_text91(model, tokenizer, raw_p, 16)) == gold_2nd))

        # 2. End-to-end LLM event extraction -> 2nd-order BeliefSheaf
        ext_events = []
        for st in range(0, len(lines), 6):
            chunk = lines[st : st + 6]
            ep = (
                "Parse each line as: DAY | OP | ACTOR | WITNESS_OR_NONE | LOC\n"
                "OP is one of: public_move, secret_move, peek_move.\n"
                "Example: Day 2: Alice thought they were alone and moved the key to the vault, unaware that Bob secretly peeked and watched. -> 2 | peek_move | Alice | Bob | vault\n"
                "Parse ONLY these lines:\n" + "\n".join(chunk)
            )
            raw_ext = gen_text91(model, tokenizer, ep, 160)
            for ln in raw_ext.splitlines():
                parts = [p.strip() for p in ln.split("|")]
                if len(parts) >= 5:
                    md = re.search(r"\d+", parts[0])
                    if not md:
                        continue
                    op = "peek_move" if "peek" in parts[1].lower() else ("public_move" if "public" in parts[1].lower() else "secret_move")
                    a = next((c for c in CHARS91 if c.lower() in parts[2].lower()), "")
                    w = next((c for c in CHARS91 if c.lower() in parts[3].lower()), "") if op == "peek_move" else ""
                    loc = next((l for l in LOCS91 if l.lower() in parts[4].lower()), "")
                    ext_events.append({"day": int(md.group(0)), "op": op, "actor": a, "witness": w, "loc": loc})

        gold_by_d = {e["day"]: e for e in events}
        pred_by_d = {e["day"]: e for e in ext_events}
        hits = sum(
            1 for d, g in gold_by_d.items()
            if d in pred_by_d and pred_by_d[d]["op"] == g["op"] and pred_by_d[d]["actor"] == g["actor"]
            and pred_by_d[d]["witness"] == g["witness"] and pred_by_d[d]["loc"] == g["loc"]
        )
        ext_accs.append(hits / len(events))

        _, _, b2_pred = replay_2nd_order(ext_events)
        e2e_p = (
            f"Second-Order Belief Table:\n"
            + "\n".join(f"- {x} believes {y} thinks the key is in {b2_pred[x][y]}" for x in CHARS91 for y in CHARS91 if x != y)
            + f"\nQuestion: Where does {qx} believe that {qy} thinks the key is? One word from {LOCS91}:"
        )
        e2e_ok.append(int(pick_loc(gen_text91(model, tokenizer, e2e_p, 12)) == gold_2nd))

        ora_p = (
            f"Second-Order Belief Table:\n"
            + "\n".join(f"- {x} believes {y} thinks the key is in {b2[x][y]}" for x in CHARS91 for y in CHARS91 if x != y)
            + f"\nQuestion: Where does {qx} believe that {qy} thinks the key is? One word from {LOCS91}:"
        )
        ora_ok.append(int(pick_loc(gen_text91(model, tokenizer, ora_p, 12)) == gold_2nd))

    res = {
        "n_stories": n_stories,
        "raw_gemma_2nd_order_acc": round(float(np.mean(raw_ok)), 4),
        "e2e_llm_event_extraction_acc": round(float(np.mean(ext_accs)), 4),
        "e2e_llm_plus_2nd_order_sheaf_acc": round(float(np.mean(e2e_ok)), 4),
        "oracle_2nd_order_sheaf_acc": round(float(np.mean(ora_ok)), 4),
    }
    print(f"  Exp 91 2nd-Order ToM: {res}")
    return res


def main():
    t0 = time.time()
    res87 = run_exp87()
    res88 = run_exp88()
    res89 = run_exp89()

    gc.collect()
    torch.cuda.empty_cache()

    print("\nLoading google/gemma-4-E2B-it (4-bit NF4, attn=eager) for Exp. 90 & 91...")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained("google/gemma-4-E2B-it")
    model = AutoModelForCausalLM.from_pretrained("google/gemma-4-E2B-it", quantization_config=bnb, device_map="auto", attn_implementation="eager")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    res90 = run_exp90(model, tok)
    res91 = run_exp91(model, tok)

    summary = {
        "exp87_s6_720states_horizon": res87,
        "exp88_sl2r_noncompact_hyperbolic": res88,
        "exp89_so3_byzantine_holonomy_localization": res89,
        "exp90_unseen_suffix_zero_shot_transfer": res90,
        "exp91_second_order_theory_of_mind": res91,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== WAVE 21A (EXP 87-91) COMPLETE ({summary['elapsed_sec']}s) -> {OUT_PATH} ===")


if __name__ == "__main__":
    main()
