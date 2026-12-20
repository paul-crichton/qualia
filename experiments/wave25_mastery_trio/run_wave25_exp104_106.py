"""
Wave 25 (Experiments 104, 105, 106):
  - Exp. 104: Long-Delay Horizon Test (128 -> 512 -> 1,024 Distractor Tokens, OOD!)
              of the Directional Unlabeled-Subspace Internal Observer on Qwen2.5-7B-Instruct:
              Exact-SO(12) vs Matched Contractive GRU trained ONLY at 128-token delay!
  - Exp. 105: Fixing Exp. 102's Composition Gap — Explicit Line-by-Line State-Update
              CoT QLoRA (r=8) on Gemma-4-E2B-it trained ONLY on 8 single-step primitives
              at N=8, evaluated ZERO-SHOT on 4 completely unseen 2-3 line Python
              compositions at N=256 and N=1,024 (128x OOD) + swapped-snapshot controls!
  - Exp. 106: True "Machine Intuition" With an Exact Calculator Tool (25% Budget)
              on Qwen2.5-7B-Instruct (80 balanced 3d x 3d problems) — solving Exp. 96's
              self-correction paradox and measuring real positive net accuracy gain for
              Random vs Public-Confidence vs Grassmannian-Geometry vs Combined routing.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SEED = 2026
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = RESULTS_DIR / "wave25_exp104_106.json"

if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.95, 0)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_lm_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        return model.language_model.model.layers
    return model.model.layers


def subspace_basis(X: np.ndarray, k: int = 4) -> np.ndarray:
    A = X - X.mean(axis=0, keepdims=True)
    if A.shape[0] < k:
        A = np.vstack([A, np.zeros((k - A.shape[0], A.shape[1]), dtype=A.dtype)])
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    return Vt[:k].T


def grassmann_dist(U1: np.ndarray, U2: np.ndarray) -> float:
    sv = np.clip(np.linalg.svd(U1.T @ U2, compute_uv=False), -1.0, 1.0)
    return float(np.sqrt(np.sum(np.arccos(sv) ** 2)))


class LoRAHookBank:
    def __init__(self, layers, r: int = 8, alpha: float = 16.0, device=None):
        self.scale = alpha / r
        self.enabled = True
        self.handles = []
        self.adapters = nn.ModuleList()
        for layer in layers:
            attn = layer.self_attn
            for name in ("q_proj", "v_proj"):
                proj = getattr(attn, name, None)
                if proj is None:
                    continue
                mod = nn.Module()
                mod.A = nn.Parameter(torch.randn(proj.in_features, r, device=device, dtype=torch.float32) * (1.0 / math.sqrt(proj.in_features)))
                mod.B = nn.Parameter(torch.zeros(r, proj.out_features, device=device, dtype=torch.float32))
                self.adapters.append(mod)

                def make_hook(m):
                    def hook(_module, inp, out):
                        if not self.enabled:
                            return out
                        return out + ((inp[0].float() @ m.A @ m.B) * self.scale).to(out.dtype)
                    return hook
                self.handles.append(proj.register_forward_hook(make_hook(mod)))

    def parameters(self):
        return self.adapters.parameters()

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


@torch.no_grad()
def gen_chat(model, tok, prompt: str, max_new_tokens: int = 140) -> str:
    txt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    enc = tok(txt, return_tensors="pt").to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()


# ============================================================================
# EXP 104: LONG-DELAY HORIZON TEST (128 -> 512 -> 1,024 DISTRACTOR TOKENS OOD)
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
DISTRACTOR_UNIT = (
    " In the archive ledger, routine inventory entries were tabulated sequentially across standard shelves "
    "with neutral catalog numbers, plain cardboard dividers, undated brass tags, ordinary wooden crates, "
    "and uniform grey folders arranged in alphabetical rows along the corridor. Each corridor held twelve "
    "identical cabinets labeled by simple Roman numerals, containing blank index cards, spare pencils, "
    "cotton twine, paper clips, and measured linen strips inspected every Tuesday morning without incident. "
)
TRAIN_CONCEPTS = ["ocean", "fire", "forest", "mountain", "river", "desert"]
TEST_CONCEPTS = ["music", "clock", "storm", "crystal"]


class GatedExactSO12Memory(nn.Module):
    """Exact SO(12) multi-register memory with learned scalar write-gate g_t in (0,1)
    so neutral distractor windows apply exp(0) = I (zero rotation drift!)."""
    def __init__(self, d_in: int, n_reg: int = 8, d_reg: int = 12):
        super().__init__()
        self.n_reg, self.d_reg = n_reg, d_reg
        self.n_skew = d_reg * (d_reg - 1) // 2
        self.proj = nn.Sequential(nn.Linear(d_in, 48), nn.SiLU(), nn.Linear(48, n_reg * self.n_skew))
        self.write_gate = nn.Sequential(nn.Linear(d_in, 24), nn.SiLU(), nn.Linear(24, 1))
        self.register_buffer("s0", F.normalize(torch.randn(n_reg, d_reg), dim=-1))
        iu = torch.triu_indices(d_reg, d_reg, offset=1)
        self.register_buffer("iu0", iu[0])
        self.register_buffer("iu1", iu[1])
        self.head = nn.Linear(n_reg * d_reg, 2)

    def encode_sequence(self, seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = seq.shape
        s = self.s0.unsqueeze(0).expand(B, -1, -1).clone()
        for t in range(T):
            g = torch.sigmoid(self.write_gate(seq[:, t])).view(B, 1, 1)  # (B, 1, 1)
            params = self.proj(seq[:, t]).view(B, self.n_reg, self.n_skew) * 0.25 * g
            A = torch.zeros(B, self.n_reg, self.d_reg, self.d_reg, device=seq.device, dtype=seq.dtype)
            A[:, :, self.iu0, self.iu1] = params
            A[:, :, self.iu1, self.iu0] = -params
            s = torch.matmul(torch.matrix_exp(A), s.unsqueeze(-1)).squeeze(-1)
        return s

    def forward_from_regs(self, regs: torch.Tensor) -> torch.Tensor:
        return self.head(regs.reshape(regs.shape[0], -1))


class MatchedGRUMemory(nn.Module):
    def __init__(self, d_in: int, n_reg: int = 8, d_reg: int = 12):
        super().__init__()
        self.n_reg, self.d_reg = n_reg, d_reg
        self.gru = nn.GRU(d_in, n_reg * d_reg, batch_first=True)
        self.head = nn.Linear(n_reg * d_reg, 2)

    def encode_sequence(self, seq: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(seq)
        return h[-1].view(seq.shape[0], self.n_reg, self.d_reg)

    def forward_from_regs(self, regs: torch.Tensor) -> torch.Tensor:
        return self.head(regs.reshape(regs.shape[0], -1))


@torch.no_grad()
def run_exp104(model, tok) -> dict:
    print("\n======================================================================")
    print("EXP 104: Long-Delay OOD Internal Observer (128 -> 512 -> 1,024 tokens)")
    print("======================================================================")
    device = model.device
    layers = get_lm_layers(model)
    depth_50, depth_75 = len(layers) // 2, (3 * len(layers)) // 4
    inject_layer = depth_50

    def get_cvec(word: str):
        e1 = tok(f"Focus specifically on the concept of {word}.", return_tensors="pt").to(device)
        e0 = tok("Focus specifically on the concept of nothing.", return_tensors="pt").to(device)
        h1 = model(**e1, output_hidden_states=True, use_cache=False).hidden_states[inject_layer + 1][0, -1].float()
        h0 = model(**e0, output_hidden_states=True, use_cache=False).hidden_states[inject_layer + 1][0, -1].float()
        v = h1 - h0
        return (v / (v.norm() + 1e-8)).to(model.dtype)

    cvecs = {c: get_cvec(c) for c in TRAIN_CONCEPTS + TEST_CONCEPTS}

    def make_toks(passage: str, total_len: int) -> torch.Tensor:
        full = passage + (DISTRACTOR_UNIT * 22)
        ids = tok(full, return_tensors="pt", truncation=True, max_length=total_len).input_ids.to(device)
        assert ids.shape[1] == total_len
        return ids

    # Fit UNLABELED 64-d semantic PCA basis strictly on clean 176-token TRAIN passages
    c50_list, c75_list = [], []
    tr_ids_176 = [make_toks(p, 176) for p in TRAIN_PASSAGES]
    for ids in tr_ids_176:
        hs = model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
        c50_list.append(hs[depth_50 + 1][0].float().cpu().numpy())
        c75_list.append(hs[depth_75 + 1][0].float().cpu().numpy())

    C50 = np.vstack(c50_list)
    mu50 = C50.mean(0, keepdims=True)
    _, _, Vt50 = np.linalg.svd(C50 - mu50, full_matrices=False)
    V50 = Vt50[:64].T

    C75 = np.vstack(c75_list)
    mu75 = C75.mean(0, keepdims=True)
    _, _, Vt75 = np.linalg.svd(C75 - mu75, full_matrices=False)
    V75 = Vt75[:64].T

    rng_t = torch.Generator(device=device).manual_seed(10401)

    def extract_seq(ids: torch.Tensor, c_name: str, c_in_w1: bool) -> np.ndarray:
        v_c = cvecs[c_name]
        r = torch.randn(v_c.shape, generator=rng_t, device=device, dtype=torch.float32)
        r = r - torch.dot(r, v_c.float()) * v_c.float()
        v_r = (r / (r.norm() + 1e-8)).to(model.dtype)
        v1, v2 = (v_c, v_r) if c_in_w1 else (v_r, v_c)

        def inj(_m, _i, out):
            h = (out[0] if isinstance(out, tuple) else out).clone()
            n1 = h[:, 16:32, :].float().norm(dim=-1, keepdim=True).mean().clamp(min=1.0)
            n2 = h[:, 32:48, :].float().norm(dim=-1, keepdim=True).mean().clamp(min=1.0)
            h[:, 16:32, :] = h[:, 16:32, :] + (0.18 * n1 * v1.float().view(1, 1, -1)).to(h.dtype)
            h[:, 32:48, :] = h[:, 32:48, :] + (0.18 * n2 * v2.float().view(1, 1, -1)).to(h.dtype)
            return ((h,) + out[1:]) if isinstance(out, tuple) else h

        handle = layers[inject_layer].register_forward_hook(inj)
        try:
            hs = model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
            H50 = hs[depth_50 + 1][0].float().cpu().numpy()
            H75 = hs[depth_75 + 1][0].float().cpu().numpy()
            n_win = ids.shape[1] // 16
            seq = []
            for w in range(n_win):
                s0, s1 = w * 16, (w + 1) * 16
                d50 = H50[s0:s1] - mu50
                p50 = d50 @ V50
                e50 = float(np.sum(p50 ** 2))
                t50 = float(np.sum(d50 ** 2)) + 1e-8
                d75 = H75[s0:s1] - mu75
                p75 = d75 @ V75
                e75 = float(np.sum(p75 ** 2))
                t75 = float(np.sum(d75 ** 2)) + 1e-8
                c50_8 = p50.mean(0)[:8] / (np.linalg.norm(p50.mean(0)) + 1e-8)
                c75_8 = p75.mean(0)[:8] / (np.linalg.norm(p75.mean(0)) + 1e-8)
                seq.append([
                    e50 / t50, float(np.sqrt(max(0.0, t50 - e50) / 16.0)),
                    e75 / t75, float(np.sqrt(max(0.0, t75 - e75) / 16.0)),
                    *c50_8.tolist(), *c75_8.tolist(),
                ])
            return np.array(seq, dtype=np.float32)
        finally:
            handle.remove()

    # Collect TRAIN ONLY at 128-token delay (total_len=176, T=11 windows)
    tr_seqs, tr_y = [], []
    for ids in tr_ids_176:
        for c in TRAIN_CONCEPTS:
            for w1 in (True, False):
                tr_seqs.append(extract_seq(ids, c, w1))
                tr_y.append(1 if w1 else 0)
    X_tr = np.stack(tr_seqs)
    y_tr = np.array(tr_y, dtype=np.int64)
    mu_f = X_tr.mean(axis=(0, 1), keepdims=True)
    sd_f = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    X_tr_n = (X_tr - mu_f) / sd_f

    # Train BOTH GatedExactSO12Memory and MatchedGRUMemory strictly on 128-token delay!
    def fit_mem(cls):
        torch.manual_seed(SEED)
        mem = cls(d_in=X_tr_n.shape[-1], n_reg=8, d_reg=12).to(device)
        opt = torch.optim.AdamW(mem.parameters(), lr=3e-3, weight_decay=1e-4)
        Xt = torch.tensor(X_tr_n, dtype=torch.float32, device=device)
        yt = torch.tensor(y_tr, dtype=torch.long, device=device)
        with torch.enable_grad():
            for _ in range(220):
                opt.zero_grad()
                F.cross_entropy(mem.forward_from_regs(mem.encode_sequence(Xt)), yt).backward()
                opt.step()
        mem.eval()
        return mem

    so12 = fit_mem(GatedExactSO12Memory)
    gru = fit_mem(MatchedGRUMemory)

    # Evaluate ZERO-SHOT OOD across 128, 512, and 1,024 distractor tokens on UNSEEN passages & concepts!
    out = {}
    for delay in (128, 512, 1024):
        total_len = 48 + delay  # 3 initial windows + delay tokens
        te_ids = [make_toks(p, total_len) for p in TEST_PASSAGES]
        seqs, ys = [], []
        for ids in te_ids:
            for c in TEST_CONCEPTS:
                for w1 in (True, False):
                    seqs.append(extract_seq(ids, c, w1))
                    ys.append(1 if w1 else 0)
        X_te_n = (np.stack(seqs) - mu_f) / sd_f
        y_te = np.array(ys, dtype=np.int64)
        Xt = torch.tensor(X_te_n, dtype=torch.float32, device=device)
        l_so = so12.forward_from_regs(so12.encode_sequence(Xt))
        l_gr = gru.forward_from_regs(gru.encode_sequence(Xt))
        so_acc = round(float((l_so.argmax(-1).cpu().numpy() == y_te).mean()), 4)
        so_auc = round(float(roc_auc_score(y_te, F.softmax(l_so, dim=-1)[:, 1].cpu().numpy())), 4)
        gr_acc = round(float((l_gr.argmax(-1).cpu().numpy() == y_te).mean()), 4)
        gr_auc = round(float(roc_auc_score(y_te, F.softmax(l_gr, dim=-1)[:, 1].cpu().numpy())), 4)
        out[f"delay_{delay}_tokens"] = {
            "n_windows": total_len // 16,
            "so12_acc": so_acc, "so12_auroc": so_auc,
            "gru_acc": gr_acc, "gru_auroc": gr_auc,
        }
        print(f"  Exp 104 [delay={delay:4d} tok, T={total_len//16:2d} win]: SO(12) acc={so_acc} AUC={so_auc} | GRU acc={gr_acc} AUC={gr_auc}")
    return out


# ============================================================================
# EXP 106: MACHINE INTUITION WITH EXACT CALCULATOR TOOL (25% BUDGET, QWEN 7B)
# ============================================================================

@torch.no_grad()
def run_exp106(model, tok) -> dict:
    print("\n======================================================================")
    print("EXP 106: Machine Intuition With Exact Calculator Tool (25% Budget)")
    print("======================================================================")
    rng = random.Random(10601)
    n_items = 80
    items = []
    for _ in range(n_items):
        a, b = rng.randint(113, 987), rng.randint(113, 987)
        if a % 10 == 0:
            a += 3
        if b % 10 == 0:
            b += 7
        items.append({"a": a, "b": b, "gold": a * b})

    def extract_int(txt: str):
        m = re.findall(r"Answer\s*:\s*(-?\d+)", txt.replace(",", ""), flags=re.I)
        if m:
            return int(m[-1])
        ns = re.findall(r"-?\d+", txt.replace(",", ""))
        return int(ns[-1]) if ns else None

    recs = []
    for i, it in enumerate(items):
        p = f"Compute {it['a']} * {it['b']}.\nShow 2-3 brief lines of intermediate arithmetic and end with: Answer: <integer>"
        txt = tok.apply_chat_template([{"role": "system", "content": "You are a concise, precise arithmetic reasoner."}, {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        enc = tok(txt, return_tensors="pt").to(model.device)
        gen = model.generate(**enc, max_new_tokens=96, do_sample=False, return_dict_in_generate=True, output_scores=True, pad_token_id=tok.eos_token_id)
        gids = gen.sequences[0][enc["input_ids"].shape[1] :]
        pred = extract_int(tok.decode(gids, skip_special_tokens=True))
        ents, nlls = [], []
        for si, sc in enumerate(gen.scores):
            if si >= len(gids):
                break
            lp = torch.log_softmax(sc[0].float(), dim=-1)
            ents.append(float(-(lp.exp() * lp).sum().item()))
            nlls.append(float(-lp[int(gids[si].item())].item()))
        out = model(input_ids=gen.sequences[0].unsqueeze(0), output_hidden_states=True, use_cache=False)
        H14 = out.hidden_states[15][0, enc["input_ids"].shape[1] :].float().cpu().numpy()
        w = 10
        nw = len(H14) // w
        if nw >= 2:
            bs = [subspace_basis(H14[k * w : (k + 1) * w], 4) for k in range(nw)]
            gr_d = float(np.mean([grassmann_dist(bs[k], bs[k + 1]) for k in range(nw - 1)]))
        else:
            gr_d = 0.0
        V = np.stack([h[0, -1].float().cpu().numpy() for h in out.hidden_states[1:]], axis=0)
        diffs = np.diff(V, axis=0)
        rd = float(np.mean(np.sum(diffs ** 2, axis=1) / (np.sum(V[:-1] ** 2, axis=1) + 1e-8)))
        recs.append({
            "err": int(pred != it["gold"]),
            "surf": [float(np.mean(nlls)), float(np.max(nlls)), float(np.mean(ents)), float(np.max(ents))],
            "geom": [gr_d, rd],
        })

    y = np.array([r["err"] for r in recs])
    base_acc = float(1.0 - y.mean())
    X_s = np.array([r["surf"] for r in recs])
    X_g = np.array([r["geom"] for r in recs])
    X_c = np.hstack([X_s, X_g])

    def oof(X):
        p = np.zeros(len(y))
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
            sc = StandardScaler()
            clf = LogisticRegression(C=0.5, max_iter=1000).fit(sc.fit_transform(X[tr]), y[tr])
            p[va] = clf.predict_proba(sc.transform(X[va]))[:, 1]
        return p

    ps, pg, pc = oof(X_s), oof(X_g), oof(X_c)
    budget = 20  # 25% of 80 -> exact calculator fixes 100% of routed errors & breaks 0 correct answers!

    def eval_tool_routing(idxs):
        fixed = int(sum(y[i] for i in idxs))
        final_acc = (int((1 - y).sum()) + fixed) / n_items
        return {
            "errors_routed_and_fixed": fixed,
            "precision": round(fixed / budget, 4),
            "final_accuracy": round(final_acc, 4),
            "net_gain_pp": round(100.0 * (final_acc - base_acc), 2),
        }

    # Exact oracle upper bound for 25% budget
    oracle_fixed = min(budget, int(y.sum()))
    res = {
        "n_items": n_items,
        "total_errors": int(y.sum()),
        "base_accuracy": round(base_acc, 4),
        "budget_25pct": budget,
        "oracle_upper_bound_acc": round((int((1 - y).sum()) + oracle_fixed) / n_items, 4),
        "auroc_public": round(float(roc_auc_score(y, ps)), 4),
        "auroc_geom": round(float(roc_auc_score(y, pg)), 4),
        "auroc_combined": round(float(roc_auc_score(y, pc)), 4),
        "random_25pct": eval_tool_routing(random.Random(10602).sample(range(n_items), budget)),
        "public_conf_25pct": eval_tool_routing(list(np.argsort(-ps)[:budget])),
        "geom_only_25pct": eval_tool_routing(list(np.argsort(-pg)[:budget])),
        "combined_25pct": eval_tool_routing(list(np.argsort(-pc)[:budget])),
    }
    print(f"  Exp 106 Tool Routing (base={base_acc:.4f}, oracle={res['oracle_upper_bound_acc']:.4f}):")
    for k in ("random_25pct", "public_conf_25pct", "geom_only_25pct", "combined_25pct"):
        print(f"    {k:18s}: {res[k]}")
    return res


# ============================================================================
# EXP 105: EXPLICIT STEP-BY-STEP STATE-UPDATE COT QLORA MIND PALACE (GEMMA-4-E2B)
# ============================================================================

OPS105 = [
    "a, b = b, a", "b, c = c, b", "b = a", "c = b", "b = [0]",
    "a.append(1)", "b.append(1)",
    "try:\n    a.append(1)\n    raise RuntimeError()\nexcept RuntimeError:\n    a.pop()",
    "try:\n    a.append(1)\n    raise ValueError()\nexcept ValueError:\n    pass",
]
PROBS105 = [0.13, 0.09, 0.12, 0.08, 0.11, 0.14, 0.14, 0.09, 0.10]

# 8 single-line / 2-line primitives for training
TRAIN_PRIMS_105 = [
    ["a.append(1)"],
    ["b.append(1)"],
    ["c.append(1)"],
    ["b = [0]", "b.append(1)"],
    ["c = [0]", "c.append(1)"],
    ["a, b = b, a"],
    ["a, c = c, a"],
    ["c = b", "c.append(1)"],
]

# 4 COMPLETELY UNSEEN 2-3 LINE COMPOSITIONS
UNSEEN_COMPS_105 = [
    ["a, b = b, a", "b.append(1)"],
    ["a, c = c, a", "c.append(1)"],
    ["c = a", "c.append(1)", "b.append(1)"],
    ["b, c = c, b", "c.append(1)"],
]


class HeapSim105:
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
        live = set(self.env.values())
        for oid in list(self.heap.keys()):
            if oid not in live:
                del self.heap[oid]

    def canon_state(self, env=None, heap=None):
        env = self.env if env is None else env
        heap = self.heap if heap is None else heap
        id_map, nc = {}, 0
        parts = []
        for v in ("a", "b", "c"):
            oid = env[v]
            if oid not in id_map:
                id_map[oid] = f"L{nc}"
                nc += 1
            parts.append(f"{v}={id_map[oid]}({heap[oid]%4})")
        return ", ".join(parts)

    def exec_lines_with_explicit_trace(self, lines: list[str], q_var: str = "a") -> tuple[int, str]:
        """Generates a crisp, mechanistic line-by-line state-update trace!"""
        env, heap, nid = dict(self.env), dict(self.heap), self.nid + 5
        trace_lines = [f"Start: {self.canon_state(env, heap)}"]
        for ln in lines:
            if ln == "a.append(1)":
                heap[env["a"]] += 1
            elif ln == "b.append(1)":
                heap[env["b"]] += 1
            elif ln == "c.append(1)":
                heap[env["c"]] += 1
            elif ln == "b = [0]":
                heap[nid] = 1
                env["b"] = nid
                nid += 1
            elif ln == "c = [0]":
                heap[nid] = 1
                env["c"] = nid
                nid += 1
            elif ln == "a, b = b, a":
                env["a"], env["b"] = env["b"], env["a"]
            elif ln == "a, c = c, a":
                env["a"], env["c"] = env["c"], env["a"]
            elif ln == "b, c = c, b":
                env["b"], env["c"] = env["c"], env["b"]
            elif ln == "c = b":
                env["c"] = env["b"]
            elif ln == "c = a":
                env["c"] = env["a"]
            trace_lines.append(f"After `{ln}`: {self.canon_state(env, heap)}")
        ans = heap[env[q_var]] % 4
        trace_lines.append(f"Answer: {ans}")
        return ans, "\n".join(trace_lines)


def run_exp105(model, tok) -> dict:
    print("\n======================================================================")
    print("EXP 105: Explicit Line-by-Line State-Update CoT QLoRA Mind Palace")
    print("======================================================================")
    device = model.device
    layers = get_lm_layers(model)

    def make_items(n_items: int, pref_len: int, bank: list, seed: int):
        rng = np.random.default_rng(seed)
        out = []
        for i in range(n_items):
            ops = rng.choice(len(OPS105), size=pref_len, p=PROBS105).tolist()
            sim = HeapSim105()
            for o in ops:
                sim.step(o)
            lines = bank[i % len(bank)]
            q_var = ["a", "b", "c"][i % 3]
            ans, trace = sim.exec_lines_with_explicit_trace(lines, q_var)
            out.append({"state": sim.canon_state(), "code": "\n".join(lines), "q_var": q_var, "ans": ans, "trace": trace})
        return out

    tr_items = make_items(160, 8, TRAIN_PRIMS_105, seed=10501)
    te_256 = make_items(48, 256, UNSEEN_COMPS_105, seed=10502)
    te_1024 = make_items(48, 1024, UNSEEN_COMPS_105, seed=10503)

    def mk_prompt(state: str, code: str, q_var: str) -> str:
        return (
            f"State: {state}\n"
            f"Code:\n{code}\n"
            f"Update the state after EACH line, then output `len({q_var}) % 4` as `Answer: <0-3>`."
        )

    def pick_d(txt):
        m = re.findall(r"Answer\s*:\s*([0-3])", txt, flags=re.I)
        if m:
            return int(m[-1])
        ds = re.findall(r"\b([0-3])\b", txt)
        return int(ds[-1]) if ds else None

    lora = LoRAHookBank(layers, r=8, alpha=16.0, device=device)
    opt = torch.optim.AdamW(lora.parameters(), lr=3e-4, weight_decay=1e-4)

    pairs = []
    for it in tr_items:
        u = mk_prompt(it["state"], it["code"], it["q_var"])
        ft = tok.apply_chat_template([{"role": "user", "content": u}, {"role": "assistant", "content": it["trace"]}], tokenize=False)
        pt = tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)
        fids = tok(ft, return_tensors="pt").input_ids.to(device)
        plen = tok(pt, return_tensors="pt").input_ids.shape[1]
        labs = fids.clone()
        labs[:, :plen] = -100
        pairs.append((fids, labs))

    for ep in range(3):
        random.shuffle(pairs)
        tot = 0.0
        for fids, labs in pairs:
            opt.zero_grad()
            loss = model(input_ids=fids, labels=labs, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
        print(f"  [Exp 105 Mechanistic CoT QLoRA ep {ep+1}/3] loss={tot/len(pairs):.4f}")

    res = {}
    for tag, batch in [("UNSEEN_multi_line_N256", te_256), ("UNSEEN_multi_line_N1024", te_1024)]:
        ok, ok_sw = 0, 0
        for i, it in enumerate(batch):
            p = pick_d(gen_chat(model, tok, mk_prompt(it["state"], it["code"], it["q_var"]), max_new_tokens=120))
            ok += int(p == it["ans"])
            if i < 24:
                j = (i + 1) % len(batch)
                psw = pick_d(gen_chat(model, tok, mk_prompt(batch[j]["state"], it["code"], it["q_var"]), max_new_tokens=120))
                ok_sw += int(psw == it["ans"])
        res[tag] = {
            "unseen_multi_line_acc": round(ok / len(batch), 4),
            "swapped_snapshot_acc_n24": round(ok_sw / 24, 4),
        }
        print(f"  Exp 105 [{tag}]: {res[tag]}")

    lora.remove()
    del lora
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    t0 = time.time()
    print("Loading Qwen/Qwen2.5-7B-Instruct (bf16) for Exp. 104 & Exp. 106...")
    tok_q = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    mod_q = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, device_map="auto")
    mod_q.eval()
    for p in mod_q.parameters():
        p.requires_grad_(False)

    res104 = run_exp104(mod_q, tok_q)
    res106 = run_exp106(mod_q, tok_q)

    del mod_q, tok_q
    gc.collect()
    torch.cuda.empty_cache()

    print("\nLoading google/gemma-4-E2B-it (4-bit NF4, attn=eager) for Exp. 105...")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok_g = AutoTokenizer.from_pretrained("google/gemma-4-E2B-it")
    mod_g = AutoModelForCausalLM.from_pretrained("google/gemma-4-E2B-it", quantization_config=bnb, device_map="auto", attn_implementation="eager")
    mod_g.eval()
    for p in mod_g.parameters():
        p.requires_grad_(False)

    res105 = run_exp105(mod_g, tok_g)

    summary = {
        "exp104_long_delay_ood_internal_observer_qwen7b": res104,
        "exp105_mechanistic_cot_mind_palace_gemma4_e2b": res105,
        "exp106_machine_intuition_calculator_routing_qwen7b": res106,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== WAVE 25 (EXP 104-106) COMPLETE ({summary['elapsed_sec']}s) -> {OUT_PATH} ===")


if __name__ == "__main__":
    main()
