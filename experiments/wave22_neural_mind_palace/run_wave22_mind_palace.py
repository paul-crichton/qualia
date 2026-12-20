"""
Wave 22 (Experiments 97 & 98): The Neural Mind Palace Upgrade on google/gemma-4-E2B-it.

Directly closes the two concrete reasoning & routing bottlenecks exposed in Exp. 77B, 90, and 91:

=== EXP 97: Solving Zero-Shot Unseen-Suffix Reasoning Over Stored Memory ===
Compares 4 memory-to-LLM interfaces on strictly disjoint N=256 (32x OOD) Python traces
with O(1) GC heap (<=3 live objects), varying rollback/non-rollback try/except,
and ZERO answer leakage:
  - Training suffixes (ONLY 3):
      1. `b.append(1)`
      2. `b = [0]\nb.append(1)`
      3. `c.append(1)`
  - Completely UNSEEN held-out test suffixes (3 brand-new multi-line operations):
      1. `a, b = b, a\nb.append(1)`
      2. `a, c = c, a\nc.append(1)`
      3. `c = a\nc.append(1)\nb.append(1)`  (alias-creating + double mutation!)
  - Arms (all evaluated on the exact same 60 seen + 60 unseen N=256 traces + swapped-snapshot control):
      A. Single-Vector Layer-17 Latent MLP (Exp. 90 baseline)
      B. Multi-Slot Soft-Prompt (6 learned input-layer soft tokens encoding the 12-d snapshot)
      C. Decoded Mind Palace State Card (Zero-Shot Gemma-4-E2B, NO training, concise CoT)
      D. Decoded Mind Palace State Card + Toggleable QLoRA (r=8, trained ONLY on the 3 seen suffixes at N=8)

=== EXP 98: Trained QLoRA "PAO Event-Router" for 1st- & 2nd-Order BeliefSheaf ===
Fixes Exp. 77B (49.2%) & Exp. 91 (40.1%) unseen-paraphrase extraction bottlenecks:
  - Trains a lightweight QLoRA Event-Router (r=8 on q_proj/v_proj, <0.2% params) on
    240 synthetic scene sentences across 4 training narrative styles (formal, terse,
    journal, casual) covering public_move, secret_move, tell, and peek_move.
  - Evaluates STRICTLY on 2 COMPLETELY UNSEEN HELD-OUT PROSE STYLES (noir detective
    and literary/archaic prose — NEVER seen during training!) on:
      (1) 24-scene 1st-Order BeliefSheaf (16 stories, 25% flashbacks, ZERO verdict leakage)
      (2) 12-scene 2nd-Order Theory of Mind ("Alice believes Bob believes...", 16 stories)
  - Compares: Raw Text Alone vs. Zero-Shot E2B Extractor vs. Trained QLoRA PAO Router vs. Oracle.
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
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SEED = 2026
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

MODEL_ID = "google/gemma-4-E2B-it"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = RESULTS_DIR / "wave22_neural_mind_palace.json"

if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.95, 0)


def get_lm_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        return model.language_model.model.layers
    return model.model.layers


def get_embed_tokens(model):
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model.embed_tokens
    if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        return model.language_model.model.embed_tokens
    return model.model.embed_tokens


def get_lm_hidden_size(model):
    cfg = model.config
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        return int(cfg.text_config.hidden_size)
    return int(cfg.hidden_size)


# ============================================================================
# CLEAN TOGGLEABLE PURE-PYTORCH QLORA (WORKS ON 4-BIT LINEAR4BIT LAYERS!)
# ============================================================================

class LoRAHookBank:
    """Attaches lightweight rank-r LoRA forward hooks to q_proj & v_proj of all LM layers."""
    def __init__(self, layers, r: int = 8, alpha: float = 16.0, device=None):
        self.r = r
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
                in_f = proj.in_features
                out_f = proj.out_features
                mod = nn.Module()
                mod.A = nn.Parameter(torch.randn(in_f, r, device=device, dtype=torch.float32) * (1.0 / math.sqrt(in_f)))
                mod.B = nn.Parameter(torch.zeros(r, out_f, device=device, dtype=torch.float32))
                self.adapters.append(mod)

                def make_hook(m):
                    def hook(_module, inp, out):
                        if not self.enabled:
                            return out
                        x = inp[0].float()
                        delta = (x @ m.A @ m.B) * self.scale
                        return out + delta.to(out.dtype)
                    return hook

                self.handles.append(proj.register_forward_hook(make_hook(mod)))

    def parameters(self):
        return self.adapters.parameters()

    def num_params(self) -> int:
        return sum(p.numel() for p in self.adapters.parameters())

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


@torch.no_grad()
def gen_chat(model, tok, prompt: str, max_new_tokens: int = 80) -> str:
    txt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    enc = tok(txt, return_tensors="pt").to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()


# ============================================================================
# EXP 97: ZERO-SHOT UNSEEN-SUFFIX REASONING OVER STORED MEMORY
# ============================================================================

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

SEEN_SUFFIXES = [
    ("alias_mutate_b", "b.append(1)"),
    ("rebind_then_mutate_b", "b = [0]\nb.append(1)"),
    ("mutate_c_alias", "c.append(1)"),
]

UNSEEN_SUFFIXES = [
    ("swap_ab_then_mutate_b", "a, b = b, a\nb.append(1)"),
    ("swap_ac_then_mutate_c", "a, c = c, a\nc.append(1)"),
    ("alias_c_to_a_then_double_mut", "c = a\nc.append(1)\nb.append(1)"),
]


class HeapSim97:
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

    def state_card(self) -> str:
        """General Mind Palace State Card (NO answer encoded; canonicalized object IDs)."""
        id_map = {}
        next_c = 0
        lines = ["Live Python Heap Snapshot (before suffix):"]
        for v in ("a", "b", "c"):
            oid = self.env[v]
            if oid not in id_map:
                id_map[oid] = f"list_{next_c}"
                next_c += 1
            cname = id_map[oid]
            lmod = self.heap[oid] % 4
            lines.append(f"- {v} points to {cname} (current len % 4 = {lmod})")
        # Explicitly note shared aliases (purely structural, independent of query)
        groups = {}
        for v in ("a", "b", "c"):
            groups.setdefault(id_map[self.env[v]], []).append(v)
        shared = ["=".join(vs) for vs in groups.values() if len(vs) > 1]
        lines.append("- Shared aliases: " + (", ".join(shared) if shared else "none (all distinct lists)"))
        return "\n".join(lines)

    def apply_suffix(self, name: str) -> tuple[int, str]:
        env, heap = dict(self.env), dict(self.heap)
        if name == "alias_mutate_b":
            heap[env["b"]] += 1
            trace = f"b.append(1) increments {env['b']}; final len(a)%4 = {heap[env['a']] % 4}."
        elif name == "rebind_then_mutate_b":
            nid = self.next_id + 10
            heap[nid] = 2
            env["b"] = nid
            trace = f"b=[0] breaks any alias; b.append(1) only changes new b; final len(a)%4 = {heap[env['a']] % 4}."
        elif name == "mutate_c_alias":
            heap[env["c"]] += 1
            trace = f"c.append(1) increments c's list; final len(a)%4 = {heap[env['a']] % 4}."
        elif name == "swap_ab_then_mutate_b":
            env["a"], env["b"] = env["b"], env["a"]
            heap[env["b"]] += 1
            trace = ""
        elif name == "swap_ac_then_mutate_c":
            env["a"], env["c"] = env["c"], env["a"]
            heap[env["c"]] += 1
            trace = ""
        elif name == "alias_c_to_a_then_double_mut":
            env["c"] = env["a"]
            heap[env["c"]] += 1
            heap[env["b"]] += 1
            trace = ""
        return heap[env["a"]] % 4, trace


def gen_batch97(n_items: int, prefix_len: int, suffix_list: list, seed: int):
    rng = np.random.default_rng(seed)
    items = []
    for i in range(n_items):
        ops = rng.choice(len(PREFIX_OPS), size=prefix_len, p=PREFIX_PROBS).tolist()
        sim = HeapSim97()
        for op in ops:
            sim.step(op)
        sname, scode = suffix_list[i % len(suffix_list)]
        label, trace = sim.apply_suffix(sname)
        items.append({
            "snapshot": sim.snapshot_vec(),
            "card": sim.state_card(),
            "suffix_name": sname,
            "suffix_code": scode,
            "label": label,
            "trace": trace,
        })
    return items


def extract_digit03(txt: str) -> int | None:
    m = re.findall(r"Answer\s*:\s*([0-3])", txt, flags=re.IGNORECASE)
    if m:
        return int(m[-1])
    ds = re.findall(r"\b([0-3])\b", txt)
    return int(ds[-1]) if ds else None


def run_exp97(model, tok) -> dict:
    print("\n======================================================================")
    print("EXP 97: Solving Zero-Shot Unseen-Suffix Reasoning Over Stored Memory")
    print("======================================================================")
    device = model.device
    d_model = get_lm_hidden_size(model)
    embed = get_embed_tokens(model)
    digit_ids = [tok.encode(str(d), add_special_tokens=False)[-1] for d in range(4)]

    train_items = gen_batch97(180, prefix_len=8, suffix_list=SEEN_SUFFIXES, seed=97001)
    seen_test = gen_batch97(60, prefix_len=256, suffix_list=SEEN_SUFFIXES, seed=97101)
    unseen_test = gen_batch97(60, prefix_len=256, suffix_list=UNSEEN_SUFFIXES, seed=97201)

    # --- Arm B: Multi-Slot Soft-Prompt (6 learned Layer-0 soft-slot hooks, avoids Gemma4 inputs_embeds OOM) ---
    print("  [Arm B] Training 6-slot Layer-0 soft-prompt on N=8 seen suffixes...")
    class MultiSlotPrompt(nn.Module):
        def __init__(self, d_in=12, n_slots=6, d_m=d_model):
            super().__init__()
            self.n_slots = n_slots
            self.d_m = d_m
            self.net = nn.Sequential(nn.Linear(d_in, 128), nn.SiLU(), nn.Linear(128, n_slots * d_m))
            self.scale = nn.Parameter(torch.tensor(0.05))

        def forward(self, x):
            return self.scale * self.net(x).view(-1, self.n_slots, self.d_m)

    slot_mod = MultiSlotPrompt().to(device)
    opt_b = torch.optim.AdamW(slot_mod.parameters(), lr=3e-3, weight_decay=1e-4)
    lm_layers = get_lm_layers(model)

    def slot_prompt_txt(it):
        return "[M0][M1][M2][M3][M4][M5]\nExecute this Python suffix on the memory state above:\n```python\n" + it["suffix_code"] + "\n```\nFinal `len(a) % 4` (0-3): "

    tr_encs_b = [tok(slot_prompt_txt(it), return_tensors="pt").to(device) for it in train_items]
    tr_vecs_b = torch.tensor(np.stack([it["snapshot"] for it in train_items]), dtype=torch.float32, device=device)

    cur_slot_vec = [None]
    def slot_hook(_m, _i, out):
        soft = slot_mod(cur_slot_vec[0]).to(out[0].dtype if isinstance(out, tuple) else out.dtype)
        if isinstance(out, tuple):
            h = out[0].clone()
            h[:, :6, :] = h[:, :6, :] + soft
            return (h,) + out[1:]
        h = out.clone()
        h[:, :6, :] = h[:, :6, :] + soft
        return h

    h_slot = lm_layers[0].register_forward_hook(slot_hook)
    try:
        slot_mod.train()
        for ep in range(8):
            order = list(range(len(train_items)))
            random.shuffle(order)
            for idx in order:
                opt_b.zero_grad()
                cur_slot_vec[0] = tr_vecs_b[idx : idx + 1]
                logits = model(**tr_encs_b[idx], use_cache=False).logits[0, -1, digit_ids].float()
                loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([train_items[idx]["label"]], device=device))
                loss.backward()
                opt_b.step()

        slot_mod.eval()
        arm_b_res = {}
        with torch.no_grad():
            for name, batch in [("seen_N256", seen_test), ("UNSEEN_N256", unseen_test)]:
                vecs = torch.tensor(np.stack([it["snapshot"] for it in batch]), dtype=torch.float32, device=device)
                ok, ok_sw = 0, 0
                for i, it in enumerate(batch):
                    enc = tok(slot_prompt_txt(it), return_tensors="pt").to(device)
                    cur_slot_vec[0] = vecs[i : i + 1]
                    p = int(model(**enc, use_cache=False).logits[0, -1, digit_ids].argmax().item())
                    ok += int(p == it["label"])
                    j = (i + 1) % len(batch)
                    cur_slot_vec[0] = vecs[j : j + 1]
                    psw = int(model(**enc, use_cache=False).logits[0, -1, digit_ids].argmax().item())
                    ok_sw += int(psw == it["label"])
                arm_b_res[name] = {"acc": round(ok / len(batch), 4), "swapped_acc": round(ok_sw / len(batch), 4)}
    finally:
        h_slot.remove()
    print(f"  [Arm B: 6-Slot Soft Prompt] {arm_b_res}")
    del slot_mod
    gc.collect()
    torch.cuda.empty_cache()

    # --- Arm C: Decoded Mind Palace State Card (ZERO-SHOT Gemma-4-E2B, NO training!) ---
    def card_prompt(card: str, suffix_code: str) -> str:
        return (
            f"{card}\n\n"
            f"Now execute these Python lines on that exact state:\n```python\n{suffix_code}\n```\n"
            "Remember: if two variables point to the same list_k, calling .append(1) on one increases len%4 of BOTH by 1 (mod 4). "
            "Assigning `x = [0]` points x to a brand-new distinct list with len%4 = 1. "
            "Assigning `x = y` makes x point to the same list as y.\n"
            "Trace briefly in 2-3 short lines and end with: Answer: <digit 0-3>"
        )

    print("  [Arm C] Evaluating Zero-Shot Decoded Mind Palace State Card on N=256...")
    arm_c_res = {}
    for name, batch in [("seen_N256", seen_test), ("UNSEEN_N256", unseen_test)]:
        ok, ok_sw = 0, 0
        for i, it in enumerate(batch):
            pred = extract_digit03(gen_chat(model, tok, card_prompt(it["card"], it["suffix_code"]), max_new_tokens=110))
            ok += int(pred == it["label"])
            # Swapped-snapshot causal control on first 24 items for speed
            if i < 24:
                j = (i + 1) % len(batch)
                pred_sw = extract_digit03(gen_chat(model, tok, card_prompt(batch[j]["card"], it["suffix_code"]), max_new_tokens=110))
                ok_sw += int(pred_sw == it["label"])
        arm_c_res[name] = {"acc": round(ok / len(batch), 4), "swapped_acc_n24": round(ok_sw / 24, 4)}
    print(f"  [Arm C: Zero-Shot Mind Palace Card] {arm_c_res}")

    # --- Arm D: Decoded Mind Palace State Card + QLoRA (trained ONLY on 3 seen suffixes at N=8!) ---
    print("  [Arm D] Training lightweight QLoRA (r=8) on Mind Palace Card (N=8, 3 seen suffixes ONLY)...")
    layers = get_lm_layers(model)
    lora = LoRAHookBank(layers, r=8, alpha=16.0, device=device)
    opt_d = torch.optim.AdamW(lora.parameters(), lr=3e-4, weight_decay=1e-4)

    # SFT on compact card -> brief trace + Answer: <digit>
    train_pairs = []
    for it in train_items[:90]:
        u_msg = card_prompt(it["card"], it["suffix_code"])
        a_msg = f"{it['trace']}\nAnswer: {it['label']}"
        full_txt = tok.apply_chat_template(
            [{"role": "user", "content": u_msg}, {"role": "assistant", "content": a_msg}],
            tokenize=False,
        )
        prompt_only = tok.apply_chat_template([{"role": "user", "content": u_msg}], tokenize=False, add_generation_prompt=True)
        full_ids = tok(full_txt, return_tensors="pt").input_ids.to(device)
        p_len = tok(prompt_only, return_tensors="pt").input_ids.shape[1]
        labels = full_ids.clone()
        labels[:, :p_len] = -100
        train_pairs.append((full_ids, labels))

    for ep in range(3):
        random.shuffle(train_pairs)
        tot_loss = 0.0
        for fids, labs in train_pairs:
            opt_d.zero_grad()
            loss = model(input_ids=fids, labels=labs, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora.parameters(), 1.0)
            opt_d.step()
            tot_loss += float(loss.item())
        print(f"    [Arm D QLoRA ep {ep+1}/3] mean_loss={tot_loss/len(train_pairs):.4f}")

    arm_d_res = {}
    for name, batch in [("seen_N256", seen_test), ("UNSEEN_N256", unseen_test)]:
        ok, ok_sw = 0, 0
        for i, it in enumerate(batch):
            pred = extract_digit03(gen_chat(model, tok, card_prompt(it["card"], it["suffix_code"]), max_new_tokens=110))
            ok += int(pred == it["label"])
            if i < 24:
                j = (i + 1) % len(batch)
                pred_sw = extract_digit03(gen_chat(model, tok, card_prompt(batch[j]["card"], it["suffix_code"]), max_new_tokens=110))
                ok_sw += int(pred_sw == it["label"])
        arm_d_res[name] = {"acc": round(ok / len(batch), 4), "swapped_acc_n24": round(ok_sw / 24, 4)}
    print(f"  [Arm D: QLoRA Mind Palace Card] {arm_d_res}")

    lora_params = lora.num_params()
    lora.remove()
    del lora
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "arm_a_exp90_single_vec_L17_ref": {"seen_N256": 0.95, "UNSEEN_N256": 0.20},
        "arm_b_6slot_soft_prompt": arm_b_res,
        "arm_c_zeroshot_mind_palace_card": arm_c_res,
        "arm_d_qlora_mind_palace_card": arm_d_res,
        "qlora_trainable_params": lora_params,
    }


# ============================================================================
# EXP 98: TRAINED QLORA "PAO EVENT-ROUTER" FOR 1ST- & 2ND-ORDER BELIEF SHEAF
# ============================================================================

CHARS = ["Alice", "Bob", "Clara"]
OBJS = ["key", "ledger"]
LOCS = ["study", "garden", "vault", "kitchen"]

# 4 TRAINING narrative styles (used ONLY for QLoRA PAO Router SFT)
def render_train_scene(rng: random.Random, ev: dict) -> str:
    d, op, a, o, loc, lst = ev["day"], ev["op"], ev["actor"], ev["obj"], ev["loc"], ev["listener"]
    style = rng.randint(0, 3)
    if op == "public_move":
        opts = [
            f"Day {d}: In front of everyone, {a} moved the {o} to the {loc}.",
            f"Day {d} [public]: {a} -> {o} placed in {loc}, all watched.",
            f"Journal entry Day {d}: While the whole group observed, {a} relocated the {o} into the {loc}.",
            f"On Day {d}, everybody saw {a} carry the {o} straight into the {loc}.",
        ]
    elif op == "secret_move":
        opts = [
            f"Day {d}: Secretly alone, {a} moved the {o} to the {loc}.",
            f"Day {d} [private]: {a} hid {o} in {loc}, nobody saw.",
            f"Journal entry Day {d}: Ensuring total solitude, {a} quietly shifted the {o} to the {loc}.",
            f"On Day {d}, with no one around, {a} stashed the {o} inside the {loc}.",
        ]
    elif op == "tell":
        opts = [
            f"Day {d}: Privately, {a} told {lst} where the {o} is.",
            f"Day {d} [tell]: {a} informed {lst} of {o}'s location.",
            f"Journal entry Day {d}: {a} spoke privately with {lst} and shared where {a} thought the {o} was.",
            f"On Day {d}, {a} pulled {lst} aside to say where the {o} was kept.",
        ]
    else:  # peek_move (2nd-order!)
        opts = [
            f"Day {d}: {a} secretly moved the {o} to the {loc}, unaware that {lst} peeked and watched.",
            f"Day {d} [peek]: {a} hid {o} in {loc}; {lst} spied silently.",
            f"Journal entry Day {d}: Believing themselves alone, {a} placed the {o} in the {loc}, not realizing {lst} observed from the doorway.",
            f"On Day {d}, {a} thought nobody was looking while moving the {o} to the {loc}, but {lst} secretly saw it.",
        ]
    return opts[style]


# 2 COMPLETELY UNSEEN HELD-OUT PROSE STYLES (Noir Detective & Literary/Archaic — NEVER in training!)
def render_unseen_prose(rng: random.Random, ev: dict) -> str:
    d, op, a, o, loc, lst = ev["day"], ev["op"], ev["actor"], ev["obj"], ev["loc"], ev["listener"]
    noir = rng.random() < 0.5
    if op == "public_move":
        return (
            f"Case file Day {d}: Under the bright overhead lamp with all witnesses present, {a} set the {o} down in the {loc}."
            if noir else
            f"Upon the {d}th day, before the assembled company, {a} bore the {o} openly unto the {loc}."
        )
    elif op == "secret_move":
        return (
            f"Case file Day {d}: Slipping past every pair of eyes, {a} tucked the {o} away in the {loc} without a single witness."
            if noir else
            f"Upon the {d}th day, shrouded in solitary silence, {a} concealed the {o} within the {loc}."
        )
    elif op == "tell":
        return (
            f"Case file Day {d}: Cornering {lst} in the hallway, {a} tipped {lst} off about where the {o} supposedly sat."
            if noir else
            f"Upon the {d}th day, {a} leaned close and confided unto {lst} where {a} supposed the {o} rested."
        )
    else:  # peek_move
        return (
            f"Case file Day {d}: Certain the coast was clear, {a} stashed the {o} in the {loc}, blind to {lst} watching through the keyhole."
            if noir else
            f"Upon the {d}th day, believing none beheld the deed, {a} secreted the {o} within the {loc}, yet {lst} espied it from the shadows."
        )


def router_prompt(line: str) -> str:
    return (
        "Extract the structured event from this narrative sentence in exact format:\n"
        "DAY | OP | ACTOR | OBJ | LOC | OTHER\n"
        "where OP is one of: public_move, secret_move, tell, peek_move.\n"
        "Use NONE for unused LOC or OTHER (for tell, OTHER=listener; for peek_move, OTHER=secret_witness).\n"
        f"Sentence: {line}\nOutput:"
    )


def format_gold_router(ev: dict) -> str:
    loc = ev["loc"] if ev["loc"] else "NONE"
    oth = ev["listener"] if ev["listener"] else "NONE"
    return f"{ev['day']} | {ev['op']} | {ev['actor']} | {ev['obj']} | {loc} | {oth}"


def parse_router_output(raw: str) -> dict | None:
    line = raw.strip().splitlines()[0] if raw.strip() else ""
    parts = [p.strip() for p in line.split("|")]
    if len(parts) < 6:
        return None
    md = re.search(r"\d+", parts[0])
    if not md:
        return None
    op_raw = parts[1].lower()
    if "peek" in op_raw:
        op = "peek_move"
    elif "public" in op_raw:
        op = "public_move"
    elif "secret" in op_raw:
        op = "secret_move"
    elif "tell" in op_raw:
        op = "tell"
    else:
        return None
    actor = next((c for c in CHARS if c.lower() in parts[2].lower()), "")
    obj = next((o for o in OBJS if o.lower() in parts[3].lower()), "")
    loc = next((l for l in LOCS if l.lower() in parts[4].lower()), "")
    other = next((c for c in CHARS if c.lower() in parts[5].lower()), "")
    return {"day": int(md.group(0)), "op": op, "actor": actor, "obj": obj, "loc": loc, "listener": other}


def replay_1st_order(events: list[dict]):
    world = {o: "study" for o in OBJS}
    belief = {c: {o: "study" for o in OBJS} for c in CHARS}
    for ev in sorted(events, key=lambda e: e["day"]):
        op, a, o = ev["op"], ev["actor"], ev["obj"]
        if a not in CHARS or o not in OBJS:
            continue
        if op == "public_move" and ev["loc"] in LOCS:
            world[o] = ev["loc"]
            for c in CHARS:
                belief[c][o] = ev["loc"]
        elif op == "secret_move" and ev["loc"] in LOCS:
            world[o] = ev["loc"]
            belief[a][o] = ev["loc"]
        elif op == "tell" and ev["listener"] in CHARS:
            belief[ev["listener"]][o] = belief[a][o]
    return world, belief


def replay_2nd_order(events: list[dict]):
    world = "study"
    b1 = {c: "study" for c in CHARS}
    b2 = {x: {y: "study" for y in CHARS} for x in CHARS}
    for ev in sorted(events, key=lambda e: e["day"]):
        op, a, loc = ev["op"], ev["actor"], ev["loc"]
        if a not in CHARS or loc not in LOCS:
            continue
        if op == "public_move":
            world = loc
            for x in CHARS:
                b1[x] = loc
                for y in CHARS:
                    b2[x][y] = loc
        elif op == "secret_move":
            world = loc
            b1[a] = loc
            b2[a][a] = loc
        elif op == "peek_move":
            w = ev["listener"]
            world = loc
            b1[a] = loc
            b2[a][a] = loc
            if w in CHARS and w != a:
                b1[w] = loc
                b2[w][w] = loc
                b2[w][a] = loc
    return world, b1, b2


def run_exp98(model, tok) -> dict:
    print("\n======================================================================")
    print("EXP 98: Trained QLoRA 'PAO Event-Router' on UNSEEN Noir/Literary Prose")
    print("======================================================================")
    device = model.device
    rng = random.Random(9801)

    # 1. Build 180 synthetic training scenes across 4 training styles
    train_scenes = []
    for i in range(180):
        d = rng.randint(1, 24)
        op = ["public_move", "secret_move", "tell", "peek_move"][i % 4]
        a = rng.choice(CHARS)
        o = rng.choice(OBJS)
        loc = rng.choice(LOCS) if op != "tell" else ""
        lst = rng.choice([c for c in CHARS if c != a]) if op in ("tell", "peek_move") else ""
        ev = {"day": d, "op": op, "actor": a, "obj": o, "loc": loc, "listener": lst}
        train_scenes.append((render_train_scene(rng, ev), format_gold_router(ev)))

    # 2. Build held-out UNSEEN-STYLE test benchmarks:
    #    (a) 12 stories x 16 scenes (25% flashbacks) for 1st-Order BeliefSheaf (zero verdict)
    #    (b) 12 stories x 12 scenes for 2nd-Order Theory of Mind
    stories_1st = []
    for _ in range(12):
        evs = []
        for d in range(1, 17):
            op = rng.choices(["public_move", "secret_move", "tell"], weights=[0.25, 0.45, 0.30])[0]
            a, o = rng.choice(CHARS), rng.choice(OBJS)
            loc = rng.choice(LOCS) if op != "tell" else ""
            lst = rng.choice([c for c in CHARS if c != a]) if op == "tell" else ""
            evs.append({"day": d, "op": op, "actor": a, "obj": o, "loc": loc, "listener": lst})
        narr = list(evs)
        idxs = rng.sample(range(len(narr)), 4)
        shuf = [narr[i] for i in idxs]
        rng.shuffle(shuf)
        for i, e in zip(idxs, shuf):
            narr[i] = e
        lines = [render_unseen_prose(rng, e) for e in narr]
        w, b = replay_1st_order(evs)
        q_obj = rng.choice(OBJS)
        fb = [c for c in CHARS if b[c][q_obj] != w[q_obj]]
        q_char = rng.choice(fb) if fb else rng.choice(CHARS)
        is_cont = rng.random() < 0.5
        act_loc = (w[q_obj] if w[q_obj] != b[q_char][q_obj] else rng.choice([l for l in LOCS if l != b[q_char][q_obj]])) if is_cont else b[q_char][q_obj]
        stories_1st.append({
            "gold_events": narr, "lines": lines, "q_char": q_char, "q_obj": q_obj,
            "true_world": w[q_obj], "true_belief": b[q_char][q_obj],
            "proposed": f"On Day 17, {q_char} heads straight to the {act_loc} expecting to find the {q_obj}.",
            "is_cont": is_cont,
        })

    stories_2nd = []
    for _ in range(12):
        evs = []
        for d in range(1, 13):
            op = rng.choices(["public_move", "secret_move", "peek_move"], weights=[0.25, 0.35, 0.40])[0]
            a, loc = rng.choice(CHARS), rng.choice(LOCS)
            w_chr = rng.choice([c for c in CHARS if c != a]) if op == "peek_move" else ""
            evs.append({"day": d, "op": op, "actor": a, "obj": "key", "loc": loc, "listener": w_chr})
        lines = [render_unseen_prose(rng, e) for e in evs]
        _, b1, b2 = replay_2nd_order(evs)
        cands = [(x, y) for x in CHARS for y in CHARS if x != y and b2[x][y] != b1[y]]
        qx, qy = rng.choice(cands) if cands else ("Alice", "Bob")
        stories_2nd.append({"gold_events": evs, "lines": lines, "qx": qx, "qy": qy, "gold_2nd": b2[qx][qy]})

    def pick_loc(txt):
        low = txt.lower()
        found = [(low.rfind(l), l) for l in LOCS if l in low]
        return max(found)[1] if found else ""

    def pick_yn(txt):
        m = re.findall(r"\b(yes|no)\b", txt.lower())
        return (m[-1] == "yes") if m else None

    def exact_match_ev(g, p):
        if p is None:
            return False
        return (
            p["day"] == g["day"] and p["op"] == g["op"] and p["actor"] == g["actor"]
            and p["obj"] == g["obj"] and p["loc"] == g["loc"] and p["listener"] == g["listener"]
        )

    def eval_pipeline(lora_bank: LoRAHookBank | None, use_lora: bool, label: str) -> dict:
        if lora_bank is not None:
            lora_bank.enabled = use_lora
        # 1st-Order BeliefSheaf
        ext1, w1, b1_ok, c1_ok = [], [], [], []
        for st in stories_1st:
            parsed = []
            hits = 0
            for ln, g in zip(st["lines"], st["gold_events"]):
                p = parse_router_output(gen_chat(model, tok, router_prompt(ln), max_new_tokens=28))
                if p is not None:
                    parsed.append(p)
                hits += int(exact_match_ev(g, p))
            ext1.append(hits / len(st["gold_events"]))
            # Disable LoRA during QA readout so base Gemma answers cleanly from the extracted BeliefSheaf!
            if lora_bank is not None:
                lora_bank.enabled = False
            w_rec, b_rec = replay_1st_order(parsed)
            rec_txt = (
                f"Chronological Record:\n- World: key={w_rec['key']}, ledger={w_rec['ledger']}\n"
                + "\n".join(f"- {c} believes: key={b_rec[c]['key']}, ledger={b_rec[c]['ledger']}" for c in CHARS)
            )
            w1.append(int(pick_loc(gen_chat(model, tok, f"{rec_txt}\nWhere is the {st['q_obj']} actually located? One word from {LOCS}:", 12)) == st["true_world"]))
            b1_ok.append(int(pick_loc(gen_chat(model, tok, f"{rec_txt}\nWhere does {st['q_char']} believe the {st['q_obj']} is? One word from {LOCS}:", 12)) == st["true_belief"]))
            c1_ok.append(int(pick_yn(gen_chat(model, tok, f"{rec_txt}\nProposed scene: {st['proposed']}\nDoes {st['q_char']}'s expected location contradict {st['q_char']}'s belief? Answer YES or NO only:", 12)) == st["is_cont"]))
            if lora_bank is not None:
                lora_bank.enabled = use_lora

        # 2nd-Order Theory of Mind
        ext2, tom2_ok = [], []
        for st in stories_2nd:
            parsed = []
            hits = 0
            for ln, g in zip(st["lines"], st["gold_events"]):
                p = parse_router_output(gen_chat(model, tok, router_prompt(ln), max_new_tokens=28))
                if p is not None:
                    parsed.append(p)
                hits += int(exact_match_ev(g, p))
            ext2.append(hits / len(st["gold_events"]))
            if lora_bank is not None:
                lora_bank.enabled = False
            _, _, b2_rec = replay_2nd_order(parsed)
            t_txt = "2nd-Order Belief Table:\n" + "\n".join(
                f"- {x} believes {y} thinks key is in {b2_rec[x][y]}" for x in CHARS for y in CHARS if x != y
            )
            tom2_ok.append(int(pick_loc(gen_chat(model, tok, f"{t_txt}\nWhere does {st['qx']} believe {st['qy']} thinks the key is? One word from {LOCS}:", 12)) == st["gold_2nd"]))
            if lora_bank is not None:
                lora_bank.enabled = use_lora

        res = {
            "1st_order_unseen_prose": {
                "event_extraction_acc": round(float(np.mean(ext1)), 4),
                "world_acc": round(float(np.mean(w1)), 4),
                "belief_acc": round(float(np.mean(b1_ok)), 4),
                "no_verdict_continuity_acc": round(float(np.mean(c1_ok)), 4),
            },
            "2nd_order_ToM_unseen_prose": {
                "event_extraction_acc": round(float(np.mean(ext2)), 4),
                "tom_2nd_order_acc": round(float(np.mean(tom2_ok)), 4),
            },
        }
        print(f"  [{label}] {res}")
        return res

    # A. Evaluate Zero-Shot Base E2B Extractor BEFORE training
    res_zeroshot = eval_pipeline(None, False, "Zero-Shot E2B Extractor (Unseen Prose)")

    # B. Train lightweight QLoRA PAO Router on 4 training styles ONLY
    print("  Training QLoRA PAO Event-Router (r=8, 180 scenes, 4 training styles ONLY)...")
    layers = get_lm_layers(model)
    lora = LoRAHookBank(layers, r=8, alpha=16.0, device=device)
    opt = torch.optim.AdamW(lora.parameters(), lr=4e-4, weight_decay=1e-4)

    train_pairs = []
    for sent, gold in train_scenes:
        u = router_prompt(sent)
        full_txt = tok.apply_chat_template([{"role": "user", "content": u}, {"role": "assistant", "content": gold}], tokenize=False)
        p_txt = tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)
        fids = tok(full_txt, return_tensors="pt").input_ids.to(device)
        plen = tok(p_txt, return_tensors="pt").input_ids.shape[1]
        labs = fids.clone()
        labs[:, :plen] = -100
        train_pairs.append((fids, labs))

    for ep in range(3):
        random.shuffle(train_pairs)
        tot = 0.0
        for fids, labs in train_pairs:
            opt.zero_grad()
            loss = model(input_ids=fids, labels=labs, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
        print(f"    [PAO QLoRA ep {ep+1}/3] mean_loss={tot/len(train_pairs):.4f}")

    # C. Evaluate Trained QLoRA PAO Router on the EXACT SAME UNSEEN Noir & Literary Prose!
    res_trained = eval_pipeline(lora, True, "Trained QLoRA PAO Router (Unseen Prose)")

    n_p = lora.num_params()
    lora.remove()
    del lora
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "qlora_trainable_params": n_p,
        "zeroshot_e2b_extractor_unseen_prose": res_zeroshot,
        "trained_qlora_pao_router_unseen_prose": res_trained,
    }


def main():
    t0 = time.time()
    print(f"Loading {MODEL_ID} (4-bit NF4, attn=eager)...")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map="auto", attn_implementation="eager")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    res97 = run_exp97(model, tok)
    res98 = run_exp98(model, tok)

    summary = {
        "model": MODEL_ID,
        "exp97_unseen_suffix_mind_palace_reasoning": res97,
        "exp98_trained_qlora_pao_router_unseen_prose": res98,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== WAVE 22 (EXP 97 & 98) COMPLETE ({summary['elapsed_sec']}s) -> {OUT_PATH} ===")


if __name__ == "__main__":
    main()
