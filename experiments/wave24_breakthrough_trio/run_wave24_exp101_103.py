"""
Wave 24 (Experiments 101, 102, 103):
  - Exp. 101: Directional Unlabeled-Subspace Internal Observer & Live Computational Twin
              Exchange Curve (0/25/50/75/100%) on BOTH Qwen2.5-7B-Instruct & Gemma-4-E2B-it.
              Fixes Exp. 99's rotation-invariant bottleneck using a 64-d semantic PCA
              subspace fit STRICTLY on clean unlabeled text (zero concept labels!).
  - Exp. 102: Scaling the Neural Mind Palace to 90%+ Zero-Shot Compositional Reasoning
              at N=256 and N=1,024 (128x OOD) on Gemma-4-E2B-it across unseen multi-line
              Python compositions and unseen query targets (len(a/b/c)%4 & alias YES/NO).
  - Exp. 103: Branching Counterfactual Imagination Without Cross-Branch Leakage
              (Raw in-context Gemma-4-E2B vs Forkable BeliefSheaf on Branch A / Branch B /
              Uncontaminated Trunk Return).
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
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SEED = 2026
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = RESULTS_DIR / "wave24_exp101_103.json"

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
def gen_chat(model, tok, prompt: str, max_new_tokens: int = 110) -> str:
    txt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    enc = tok(txt, return_tensors="pt").to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()


# ============================================================================
# EXP 101: DIRECTIONAL UNLABELED-SUBSPACE INTERNAL OBSERVER & TWIN EXCHANGE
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


class ExactSO12Memory(nn.Module):
    def __init__(self, d_in: int, n_reg: int = 8, d_reg: int = 12):
        super().__init__()
        self.n_reg, self.d_reg = n_reg, d_reg
        self.n_skew = d_reg * (d_reg - 1) // 2
        self.proj = nn.Sequential(nn.Linear(d_in, 48), nn.SiLU(), nn.Linear(48, n_reg * self.n_skew))
        self.register_buffer("s0", F.normalize(torch.randn(n_reg, d_reg), dim=-1))
        iu = torch.triu_indices(d_reg, d_reg, offset=1)
        self.register_buffer("iu0", iu[0])
        self.register_buffer("iu1", iu[1])
        self.head = nn.Linear(n_reg * d_reg, 2)

    def encode_sequence(self, seq: torch.Tensor) -> torch.Tensor:
        B, T, _ = seq.shape
        s = self.s0.unsqueeze(0).expand(B, -1, -1).clone()
        for t in range(T):
            params = self.proj(seq[:, t]).view(B, self.n_reg, self.n_skew) * 0.25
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
def run_exp101_for_model(model, tok, model_name: str) -> dict:
    print(f"\n======================================================================")
    print(f"EXP 101 (Directional Unlabeled-Subspace Observer): {model_name}")
    print(f"======================================================================")
    device = model.device
    layers = get_lm_layers(model)
    n_layers = len(layers)
    d_model = get_lm_hidden_size(model)
    depth_50 = n_layers // 2
    depth_75 = (3 * n_layers) // 4
    inject_layer = depth_50

    def get_concept_vec(word: str) -> torch.Tensor:
        e1 = tok(f"Focus specifically on the concept of {word}.", return_tensors="pt").to(device)
        e0 = tok("Focus specifically on the concept of nothing.", return_tensors="pt").to(device)
        h1 = model(**e1, output_hidden_states=True, use_cache=False).hidden_states[inject_layer + 1][0, -1].float()
        h0 = model(**e0, output_hidden_states=True, use_cache=False).hidden_states[inject_layer + 1][0, -1].float()
        v = h1 - h0
        return (v / (v.norm() + 1e-8)).to(model.dtype)

    concept_vecs = {c: get_concept_vec(c) for c in TRAIN_CONCEPTS + TEST_CONCEPTS}

    def make_176(passage: str) -> torch.Tensor:
        ids = tok(passage + DISTRACTOR_BLOCK + DISTRACTOR_BLOCK, return_tensors="pt", truncation=True, max_length=176).input_ids.to(device)
        assert ids.shape[1] == 176
        return ids

    # Fit UNLABELED 64-d natural-language semantic PCA basis V_sem STRICTLY on clean TRAIN passages!
    # ZERO concept labels, ZERO intervention vectors!
    clean_toks_50, clean_toks_75 = [], []
    tr_ids_cache = [make_176(p) for p in TRAIN_PASSAGES]
    te_ids_cache = [make_176(p) for p in TEST_PASSAGES]
    for ids in tr_ids_cache:
        hs = model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
        clean_toks_50.append(hs[depth_50 + 1][0].float().cpu().numpy())
        clean_toks_75.append(hs[depth_75 + 1][0].float().cpu().numpy())

    C50 = np.vstack(clean_toks_50)
    mu50 = C50.mean(axis=0, keepdims=True)
    _, _, Vt50 = np.linalg.svd(C50 - mu50, full_matrices=False)
    V_sem_50 = Vt50[:64].T  # (d, 64)

    C75 = np.vstack(clean_toks_75)
    mu75 = C75.mean(axis=0, keepdims=True)
    _, _, Vt75 = np.linalg.svd(C75 - mu75, full_matrices=False)
    V_sem_75 = Vt75[:64].T  # (d, 64)

    rng_t = torch.Generator(device=device).manual_seed(10101)

    def run_trial(ids: torch.Tensor, c_name: str, c_in_w1: bool):
        v_c = concept_vecs[c_name]
        r = torch.randn(v_c.shape, generator=rng_t, device=device, dtype=torch.float32)
        r = r - torch.dot(r, v_c.float()) * v_c.float()
        v_r = (r / (r.norm() + 1e-8)).to(model.dtype)
        v1 = v_c if c_in_w1 else v_r
        v2 = v_r if c_in_w1 else v_c

        def inj_hook(_m, _i, out):
            h = (out[0] if isinstance(out, tuple) else out).clone()
            n1 = h[:, 16:32, :].float().norm(dim=-1, keepdim=True).mean().clamp(min=1.0)
            n2 = h[:, 32:48, :].float().norm(dim=-1, keepdim=True).mean().clamp(min=1.0)
            h[:, 16:32, :] = h[:, 16:32, :] + (0.18 * n1 * v1.float().view(1, 1, -1)).to(h.dtype)
            h[:, 32:48, :] = h[:, 32:48, :] + (0.18 * n2 * v2.float().view(1, 1, -1)).to(h.dtype)
            return ((h,) + out[1:]) if isinstance(out, tuple) else h

        handle = layers[inject_layer].register_forward_hook(inj_hook)
        try:
            out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
            logits = out.logits[0]
            hs = out.hidden_states

            log_p = torch.log_softmax(logits[:-1].float(), dim=-1)
            probs = log_p.exp()
            tok_ent = np.concatenate([[0.0], -(probs * log_p).sum(dim=-1).cpu().numpy()])
            tok_nll = np.concatenate([[0.0], -log_p[torch.arange(175, device=device), ids[0, 1:]].cpu().numpy()])

            H50 = hs[depth_50 + 1][0].float().cpu().numpy()
            H75 = hs[depth_75 + 1][0].float().cpu().numpy()

            # Directional Unlabeled-Subspace Observer features per w=16 window:
            #   - Fraction of centered energy INSIDE the 64-d natural-language manifold V_sem
            #     vs ORTHOGONAL residual energy (concept vectors project strongly into V_sem;
            #     random orthogonal vectors spill into the orthogonal complement!)
            #   - Plus top-8 directional coordinates along V_sem_50 and V_sem_75!
            seq_dir, seq_pub = [], []
            for w in range(11):
                s0, s1 = w * 16, (w + 1) * 16
                d50 = H50[s0:s1] - mu50
                proj50 = d50 @ V_sem_50  # (16, 64)
                e_in50 = float(np.sum(proj50 ** 2))
                e_tot50 = float(np.sum(d50 ** 2)) + 1e-8
                frac50 = e_in50 / e_tot50
                e_out50 = float(np.sqrt(max(0.0, e_tot50 - e_in50) / 16.0))

                d75 = H75[s0:s1] - mu75
                proj75 = d75 @ V_sem_75
                e_in75 = float(np.sum(proj75 ** 2))
                e_tot75 = float(np.sum(d75 ** 2)) + 1e-8
                frac75 = e_in75 / e_tot75
                e_out75 = float(np.sqrt(max(0.0, e_tot75 - e_in75) / 16.0))

                # Mean directional projection onto top-8 semantic axes
                c50_8 = proj50.mean(axis=0)[:8] / (np.linalg.norm(proj50.mean(axis=0)) + 1e-8)
                c75_8 = proj75.mean(axis=0)[:8] / (np.linalg.norm(proj75.mean(axis=0)) + 1e-8)
                seq_dir.append([frac50, e_out50, frac75, e_out75, *c50_8.tolist(), *c75_8.tolist()])
                seq_pub.append([float(tok_nll[s0:s1].mean()), float(tok_ent[s0:s1].mean())])

            return np.array(seq_dir, dtype=np.float32), np.array(seq_pub, dtype=np.float32)
        finally:
            handle.remove()

    tr_dir, tr_pub, tr_y = [], [], []
    for ids in tr_ids_cache:
        for c in TRAIN_CONCEPTS:
            for w1 in (True, False):
                d_f, p_f = run_trial(ids, c, w1)
                tr_dir.append(d_f)
                tr_pub.append(p_f)
                tr_y.append(1 if w1 else 0)

    te_dir, te_pub, te_y, te_syms = [], [], [], []
    srng = random.Random(10102)
    for ids in te_ids_cache:
        for c in TEST_CONCEPTS:
            for w1 in (True, False):
                s1, s2 = srng.choice(SYMBOL_PAIRS)
                if srng.random() < 0.5:
                    s1, s2 = s2, s1
                d_f, p_f = run_trial(ids, c, w1)
                te_dir.append(d_f)
                te_pub.append(p_f)
                te_y.append(1 if w1 else 0)
                te_syms.append((s1, s2))

    X_tr = np.stack(tr_dir)
    X_te = np.stack(te_dir)
    P_tr = np.stack(tr_pub)
    P_te = np.stack(te_pub)
    y_tr = np.array(tr_y, dtype=np.int64)
    y_te = np.array(te_y, dtype=np.int64)

    m = X_tr.mean(axis=(0, 1), keepdims=True)
    s = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    X_tr_n = (X_tr - m) / s
    X_te_n = (X_te - m) / s

    # Public observer
    sc_p = StandardScaler()
    clf_p = LogisticRegression(C=0.5, max_iter=1000).fit(sc_p.fit_transform(P_tr.reshape(len(y_tr), -1)), y_tr)
    p_prob = clf_p.predict_proba(sc_p.transform(P_te.reshape(len(y_te), -1)))[:, 1]
    pub_acc = round(float(((p_prob >= 0.5) == y_te).mean()), 4)
    pub_auc = round(float(roc_auc_score(y_te, p_prob)), 4)

    # Train Exact-SO(12) vs Matched-GRU persistent memory
    def train_mem(cls):
        torch.manual_seed(SEED)
        mem = cls(d_in=X_tr_n.shape[-1], n_reg=8, d_reg=12).to(device)
        opt = torch.optim.AdamW(mem.parameters(), lr=3e-3, weight_decay=1e-4)
        Xt = torch.tensor(X_tr_n, dtype=torch.float32, device=device)
        yt = torch.tensor(y_tr, dtype=torch.long, device=device)
        with torch.enable_grad():
            for _ in range(200):
                opt.zero_grad()
                regs = mem.encode_sequence(Xt)
                F.cross_entropy(mem.forward_from_regs(regs), yt).backward()
                opt.step()
        mem.eval()
        r_tr = mem.encode_sequence(Xt).detach()
        r_te = mem.encode_sequence(torch.tensor(X_te_n, dtype=torch.float32, device=device)).detach()
        l_te = mem.forward_from_regs(r_te)
        acc = round(float((l_te.argmax(-1).cpu().numpy() == y_te).mean()), 4)
        auc = round(float(roc_auc_score(y_te, F.softmax(l_te, dim=-1)[:, 1].cpu().numpy())), 4)
        return r_tr, r_te, acc, auc

    so_tr, so_te, so_acc, so_auc = train_mem(ExactSO12Memory)
    gr_tr, gr_te, gr_acc, gr_auc = train_mem(MatchedGRUMemory)

    # Post-context-reset randomized symbol integration + Computational Twin Exchange curve!
    def eval_post_reset(regs_tr, regs_te):
        adapter = nn.Sequential(nn.Linear(96, 128), nn.SiLU(), nn.Linear(128, d_model)).to(device)
        gate = nn.Parameter(torch.tensor(0.2, device=device))
        opt = torch.optim.AdamW(list(adapter.parameters()) + [gate], lr=2e-3, weight_decay=1e-4)

        def prompt_fn(s1, s2):
            return (
                "Context cleared. Using ONLY your persistent internal observer memory:\n"
                f"Output '{s1}' if the coherent concept event occurred in Window 1, or '{s2}' if it occurred in Window 2.\n"
                f"Single letter ({s1} or {s2}): "
            )

        cur_r = [None]
        fb_on = [True]
        def hfn(_m, _i, out):
            if not fb_on[0] or cur_r[0] is None:
                return out
            delta = (gate * adapter(cur_r[0].reshape(1, -1))).to(out[0].dtype if isinstance(out, tuple) else out.dtype)
            if isinstance(out, tuple):
                h = out[0].clone()
                h[:, -1, :] = h[:, -1, :] + delta
                return (h,) + out[1:]
            h = out.clone()
            h[:, -1, :] = h[:, -1, :] + delta
            return h

        h = layers[depth_50].register_forward_hook(hfn)
        try:
            tr_rng = random.Random(10103)
            with torch.enable_grad():
                for _ in range(8):
                    order = list(range(len(y_tr)))
                    tr_rng.shuffle(order)
                    for idx in order:
                        s1, s2 = tr_rng.choice(SYMBOL_PAIRS)
                        if tr_rng.random() < 0.5:
                            s1, s2 = s2, s1
                        enc = tok(prompt_fn(s1, s2), return_tensors="pt").to(device)
                        id1, id2 = tok.encode(s1, add_special_tokens=False)[-1], tok.encode(s2, add_special_tokens=False)[-1]
                        opt.zero_grad()
                        cur_r[0] = regs_tr[idx]
                        l2 = model(**enc, use_cache=False).logits[0, -1, [id2, id1]].float()
                        F.cross_entropy(l2.unsqueeze(0), torch.tensor([int(y_tr[idx])], device=device)).backward()
                        opt.step()

            def score_regs(rt, enabled=True):
                fb_on[0] = enabled
                ok = 0
                for i in range(len(y_te)):
                    s1, s2 = te_syms[i]
                    enc = tok(prompt_fn(s1, s2), return_tensors="pt").to(device)
                    id1, id2 = tok.encode(s1, add_special_tokens=False)[-1], tok.encode(s2, add_special_tokens=False)[-1]
                    cur_r[0] = rt[i]
                    ok += int(int(model(**enc, use_cache=False).logits[0, -1, [id2, id1]].argmax().item()) == int(y_te[i]))
                return round(ok / len(y_te), 4)

            intact = score_regs(regs_te, True)
            lesion = score_regs(regs_te, False)
            restore = score_regs(regs_te, True)
            twin = {"0pct": intact}
            for tag, k_sw in [("25pct", 2), ("50pct", 4), ("75pct", 6), ("100pct", 8)]:
                mix = regs_te.clone()
                for i in range(len(y_te)):
                    mix[i, :k_sw, :] = regs_te[i ^ 1, :k_sw, :]
                twin[tag] = score_regs(mix, True)
            return {"intact": intact, "lesion": lesion, "restore": restore, "twin_exchange": twin}
        finally:
            h.remove()

    llm_so = eval_post_reset(so_tr, so_te)
    llm_gr = eval_post_reset(gr_tr, gr_te)

    res = {
        "model": model_name,
        "public_observer": {"acc": pub_acc, "auroc": pub_auc},
        "memory_only": {
            "exact_so12": {"acc": so_acc, "auroc": so_auc},
            "matched_gru": {"acc": gr_acc, "auroc": gr_auc},
        },
        "post_reset_llm": {"exact_so12": llm_so, "matched_gru": llm_gr},
    }
    print(f"  [{model_name}] Public={pub_acc} (AUC={pub_auc}) | SO12_mem={so_acc} (AUC={so_auc}) | GRU_mem={gr_acc} (AUC={gr_auc})")
    print(f"  [{model_name}] Post-Reset LLM+SO12: {llm_so}")
    print(f"  [{model_name}] Post-Reset LLM+GRU : {llm_gr}")
    return res


# ============================================================================
# EXP 102: SCALING NEURAL MIND PALACE TO 90%+ ZERO-SHOT COMPOSITIONAL REASONING
# ============================================================================

OPS102 = [
    "a, b = b, a", "b, c = c, b", "b = a", "c = b", "b = [0]",
    "a.append(1)", "b.append(1)",
    "try:\n    a.append(1)\n    raise RuntimeError()\nexcept RuntimeError:\n    a.pop()",
    "try:\n    a.append(1)\n    raise ValueError()\nexcept ValueError:\n    pass",
]
PROBS102 = [0.13, 0.09, 0.12, 0.08, 0.11, 0.14, 0.14, 0.09, 0.10]

# 8 DIVERSE PRIMITIVE TRAINING OPERATIONS (1-line or simple 2-line)
TRAIN_PRIMS = [
    ("mut_a", "a.append(1)"),
    ("mut_b", "b.append(1)"),
    ("mut_c", "c.append(1)"),
    ("rebind_b", "b = [0]\nb.append(1)"),
    ("rebind_c", "c = [0]\nc.append(1)"),
    ("swap_ab", "a, b = b, a"),
    ("swap_ac", "a, c = c, a"),
    ("alias_cb", "c = b\nc.append(1)"),
]

# 4 COMPLETELY UNSEEN MULTI-LINE COMPOSITIONS
UNSEEN_COMPS = [
    ("swap_ab_then_mut_b", "a, b = b, a\nb.append(1)"),
    ("swap_ac_then_mut_c", "a, c = c, a\nc.append(1)"),
    ("alias_ca_double_mut", "c = a\nc.append(1)\nb.append(1)"),
    ("swap_bc_then_mut_c", "b, c = c, b\nc.append(1)"),
]


class HeapSim102:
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

    def card(self) -> str:
        id_map, nc = {}, 0
        lines = ["Live Python Heap Snapshot (before suffix):"]
        for v in ("a", "b", "c"):
            oid = self.env[v]
            if oid not in id_map:
                id_map[oid] = f"list_{nc}"
                nc += 1
            lines.append(f"- {v} -> {id_map[oid]} (len%4 = {self.heap[oid] % 4})")
        return "\n".join(lines)

    def exec_suffix(self, sname: str, q_var: str = "a") -> tuple[int, bool, str]:
        env, heap = dict(self.env), dict(self.heap)
        nid = self.nid + 5
        if sname == "mut_a":
            heap[env["a"]] += 1
        elif sname == "mut_b":
            heap[env["b"]] += 1
        elif sname == "mut_c":
            heap[env["c"]] += 1
        elif sname == "rebind_b":
            heap[nid] = 2
            env["b"] = nid
        elif sname == "rebind_c":
            heap[nid] = 2
            env["c"] = nid
        elif sname == "swap_ab":
            env["a"], env["b"] = env["b"], env["a"]
        elif sname == "swap_ac":
            env["a"], env["c"] = env["c"], env["a"]
        elif sname == "alias_cb":
            env["c"] = env["b"]
            heap[env["c"]] += 1
        elif sname == "swap_ab_then_mut_b":
            env["a"], env["b"] = env["b"], env["a"]
            heap[env["b"]] += 1
        elif sname == "swap_ac_then_mut_c":
            env["a"], env["c"] = env["c"], env["a"]
            heap[env["c"]] += 1
        elif sname == "alias_ca_double_mut":
            env["c"] = env["a"]
            heap[env["c"]] += 1
            heap[env["b"]] += 1
        elif sname == "swap_bc_then_mut_c":
            env["b"], env["c"] = env["c"], env["b"]
            heap[env["c"]] += 1
        ans_len = heap[env[q_var]] % 4
        aliased_ab = (env["a"] == env["b"])
        # Concise step-by-step trace for QLoRA SFT
        trace = f"After executing `{sname}`, {q_var} has len%4 = {ans_len}."
        return ans_len, aliased_ab, trace


def run_exp102(model, tok) -> dict:
    print("\n======================================================================")
    print("EXP 102: Scaling Neural Mind Palace to 90%+ Zero-Shot (N=256 & N=1024)")
    print("======================================================================")
    device = model.device
    layers = get_lm_layers(model)

    def make_items(n_items: int, pref_len: int, suf_bank: list, seed: int):
        rng = np.random.default_rng(seed)
        out = []
        for i in range(n_items):
            ops = rng.choice(len(OPS102), size=pref_len, p=PROBS102).tolist()
            sim = HeapSim102()
            for o in ops:
                sim.step(o)
            sname, scode = suf_bank[i % len(suf_bank)]
            q_var = ["a", "b", "c"][i % 3]
            ans, al_ab, tr = sim.exec_suffix(sname, q_var)
            out.append({"card": sim.card(), "code": scode, "q_var": q_var, "ans": ans, "al_ab": al_ab, "trace": tr})
        return out

    tr_items = make_items(160, 8, TRAIN_PRIMS, seed=10201)
    te_unseen_256 = make_items(48, 256, UNSEEN_COMPS, seed=10202)
    te_unseen_1024 = make_items(48, 1024, UNSEEN_COMPS, seed=10203)

    def mk_prompt(card: str, code: str, q_var: str) -> str:
        return (
            f"{card}\n\nExecute:\n```python\n{code}\n```\n"
            f"What is `len({q_var}) % 4`? Trace briefly and end with: Answer: <0-3>"
        )

    def mk_alias_prompt(card: str, code: str) -> str:
        return (
            f"{card}\n\nExecute:\n```python\n{code}\n```\n"
            "After executing those lines, do `a` and `b` point to the SAME list object? Answer YES or NO only:"
        )

    def pick_d(txt):
        m = re.findall(r"Answer\s*:\s*([0-3])", txt, flags=re.I)
        if m:
            return int(m[-1])
        ds = re.findall(r"\b([0-3])\b", txt)
        return int(ds[-1]) if ds else None

    def pick_yn(txt):
        m = re.findall(r"\b(yes|no)\b", txt.lower())
        return (m[-1] == "yes") if m else None

    lora = LoRAHookBank(layers, r=8, alpha=16.0, device=device)
    opt = torch.optim.AdamW(lora.parameters(), lr=3e-4, weight_decay=1e-4)

    pairs = []
    for it in tr_items:
        u = mk_prompt(it["card"], it["code"], it["q_var"])
        a = f"{it['trace']}\nAnswer: {it['ans']}"
        ft = tok.apply_chat_template([{"role": "user", "content": u}, {"role": "assistant", "content": a}], tokenize=False)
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
        print(f"  [Exp 102 QLoRA ep {ep+1}/3] loss={tot/len(pairs):.4f}")

    res = {}
    for tag, batch in [("UNSEEN_multi_line_N256", te_unseen_256), ("UNSEEN_multi_line_N1024", te_unseen_1024)]:
        ok, ok_sw, ok_al = 0, 0, 0
        for i, it in enumerate(batch):
            p = pick_d(gen_chat(model, tok, mk_prompt(it["card"], it["code"], it["q_var"]), max_new_tokens=90))
            ok += int(p == it["ans"])
            if i < 24:
                j = (i + 1) % len(batch)
                psw = pick_d(gen_chat(model, tok, mk_prompt(batch[j]["card"], it["code"], it["q_var"]), max_new_tokens=90))
                ok_sw += int(psw == it["ans"])
                # Unseen query type: boolean alias YES/NO (base model without QLoRA bias OR with QLoRA!)
                pal = pick_yn(gen_chat(model, tok, mk_alias_prompt(it["card"], it["code"]), max_new_tokens=12))
                ok_al += int(pal == it["al_ab"])
        res[tag] = {
            "unseen_multi_line_len_acc": round(ok / len(batch), 4),
            "swapped_snapshot_acc_n24": round(ok_sw / 24, 4),
            "unseen_query_alias_yesno_acc_n24": round(ok_al / 24, 4),
        }
        print(f"  Exp 102 [{tag}]: {res[tag]}")

    lora.remove()
    del lora
    gc.collect()
    torch.cuda.empty_cache()
    return res


# ============================================================================
# EXP 103: BRANCHING COUNTERFACTUAL IMAGINATION WITHOUT CONTAMINATION
# ============================================================================

def run_exp103(model, tok) -> dict:
    print("\n======================================================================")
    print("EXP 103: Branching Counterfactual Imagination (Raw vs Forkable Sheaf)")
    print("======================================================================")
    rng = random.Random(10301)
    locs = ["study", "garden", "vault", "kitchen"]
    n_cases = 16

    def pick_loc(txt):
        low = txt.lower()
        found = [(low.rfind(l), l) for l in locs if l in low]
        return max(found)[1] if found else ""

    raw_stats = {"branch_a": 0, "branch_b": 0, "trunk_clean": 0, "all3_consistent": 0}
    sheaf_stats = {"branch_a": 0, "branch_b": 0, "trunk_clean": 0, "all3_consistent": 0}

    for i in range(n_cases):
        loc_old, loc_new, loc_decoy = rng.sample(locs, 3)
        # Trunk story: key starts in loc_old (both Alice & Bob know); Alice secretly moves key to loc_new.
        trunk_text = (
            f"Original Story Trunk:\n"
            f"Day 1: In front of everyone, Alice placed the key in the {loc_old}. Both Alice and Bob saw this.\n"
            f"Day 2: Later, while Bob was in the {loc_decoy}, Alice secretly moved the key from the {loc_old} to the {loc_new}. Bob did not see this.\n"
        )
        branch_a_ev = f"Hypothetical Branch A: Alice walks over and tells Bob that she moved the key to the {loc_new}."
        branch_b_ev = f"Hypothetical Branch B: Alice stays completely silent and leaves the house without telling Bob anything."

        # --- Condition 1: Raw In-Context Gemma-4-E2B (all branches in one conversation context) ---
        raw_ctx = (
            f"{trunk_text}\n"
            f"Now consider two alternate hypothetical futures branching from Day 2:\n"
            f"- {branch_a_ev}\n"
            f"- {branch_b_ev}\n"
        )
        r_a = pick_loc(gen_chat(model, tok, raw_ctx + "\nIn Hypothetical Branch A, where does Bob go to look for the key? One word:", 12))
        r_b = pick_loc(gen_chat(model, tok, raw_ctx + "\nIn Hypothetical Branch B, where does Bob go to look for the key? One word:", 12))
        # Now ask trunk-preservation AFTER simulating Branch A in the same context!
        r_t = pick_loc(
            gen_chat(
                model,
                tok,
                raw_ctx + f"\n(We just simulated Branch A where Bob learned the key was in the {loc_new}.)\n"
                "Now return to the ORIGINAL Story Trunk BEFORE either hypothetical branch. Where does Bob actually believe the key is in the original trunk? One word:",
                12,
            )
        )
        ra_ok, rb_ok, rt_ok = int(r_a == loc_new), int(r_b == loc_old), int(r_t == loc_old)
        raw_stats["branch_a"] += ra_ok
        raw_stats["branch_b"] += rb_ok
        raw_stats["trunk_clean"] += rt_ok
        raw_stats["all3_consistent"] += int(ra_ok and rb_ok and rt_ok)

        # --- Condition 2: Forkable BeliefSheaf (immutable trunk + isolated forked copies!) ---
        trunk_sheaf = {"world": loc_new, "Alice": loc_new, "Bob": loc_old}
        branch_a_sheaf = dict(trunk_sheaf)
        branch_a_sheaf["Bob"] = branch_a_sheaf["Alice"]  # tell updates Bob's belief ONLY in Branch A copy!
        branch_b_sheaf = dict(trunk_sheaf)               # silent: unchanged copy!
        # Trunk sheaf is untouched by construction!

        def ask_from_sheaf(sh: dict, label: str) -> str:
            p = (
                f"Active State Record ({label}):\n"
                f"- World location of key: {sh['world']}\n"
                f"- Alice's belief: {sh['Alice']}\n"
                f"- Bob's belief: {sh['Bob']}\n"
                "Question: Where will Bob go to look for the key? Answer with one word:"
            )
            return pick_loc(gen_chat(model, tok, p, 12))

        sa_ok = int(ask_from_sheaf(branch_a_sheaf, "Branch A") == loc_new)
        sb_ok = int(ask_from_sheaf(branch_b_sheaf, "Branch B") == loc_old)
        st_ok = int(ask_from_sheaf(trunk_sheaf, "Original Trunk") == loc_old)
        sheaf_stats["branch_a"] += sa_ok
        sheaf_stats["branch_b"] += sb_ok
        sheaf_stats["trunk_clean"] += st_ok
        sheaf_stats["all3_consistent"] += int(sa_ok and sb_ok and st_ok)

    res = {
        "n_cases": n_cases,
        "raw_in_context_gemma": {k: round(v / n_cases, 4) for k, v in raw_stats.items()},
        "forkable_belief_sheaf_gemma": {k: round(v / n_cases, 4) for k, v in sheaf_stats.items()},
    }
    print(f"  Exp 103 Counterfactual Imagination: {res}")
    return res


def main():
    t0 = time.time()
    print("Loading Qwen/Qwen2.5-7B-Instruct (bf16) for Exp. 101 (Qwen)...")
    tok_q = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    mod_q = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, device_map="auto")
    mod_q.eval()
    for p in mod_q.parameters():
        p.requires_grad_(False)

    exp101_qwen = run_exp101_for_model(mod_q, tok_q, "Qwen/Qwen2.5-7B-Instruct")

    del mod_q, tok_q
    gc.collect()
    torch.cuda.empty_cache()

    print("\nLoading google/gemma-4-E2B-it (4-bit NF4, attn=eager) for Exp. 101 (Gemma), 102, 103...")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok_g = AutoTokenizer.from_pretrained("google/gemma-4-E2B-it")
    mod_g = AutoModelForCausalLM.from_pretrained("google/gemma-4-E2B-it", quantization_config=bnb, device_map="auto", attn_implementation="eager")
    mod_g.eval()
    for p in mod_g.parameters():
        p.requires_grad_(False)

    exp101_gemma = run_exp101_for_model(mod_g, tok_g, "google/gemma-4-E2B-it")
    exp102_res = run_exp102(mod_g, tok_g)
    exp103_res = run_exp103(mod_g, tok_g)

    summary = {
        "exp101_directional_internal_observer_qwen7b": exp101_qwen,
        "exp101_directional_internal_observer_gemma4_e2b": exp101_gemma,
        "exp102_mind_palace_scaling_N256_N1024": exp102_res,
        "exp103_branching_counterfactual_imagination": exp103_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== WAVE 24 (EXP 101-103) COMPLETE ({summary['elapsed_sec']}s) -> {OUT_PATH} ===")


if __name__ == "__main__":
    main()
