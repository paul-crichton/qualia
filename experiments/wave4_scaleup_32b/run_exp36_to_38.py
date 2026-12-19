#!/usr/bin/env python3
"""
Wave 4 Scale-Up & Architecture Replication Suite (Experiments 36, 37, 38) on PaulPC RTX 4090:

  Uses pre-quantized 4-bit NF4 (bitsandbytes) weights cached on E:\Qualia\hf_cache so they fit
  cleanly inside 24 GB VRAM while preserving full PyTorch hidden-state access, forward-hook
  concept injection, and QLoRA fine-tuning:

  Exp. 36: Qwen3-32B (4-bit NF4) Internal Geometric Tension (resDir + logit_lens_js),
           First-33%-Token Early Detection, and 10-Decile U-Curve on 60 calibrated items.
  Exp. 37: Qwen3-32B (4-bit NF4) Metacognitive Kernel ker(mu_verbal):
           (A) Linear probe 4-way concept decoding at 0.78*L -> 0.93*L,
           (B) Base 32B zero-shot verbal introspection (does 32B unlock spontaneous self-report?),
           (C) Tiny r=8 QLoRA on final 5 layers: seen vs. clean/random FP vs. 2 unseen concepts!
  Exp. 38: Qwen3.5-27B (4-bit NF4, Hybrid Gated-DeltaNet + Attention) Scale-Up Replication
           of Internal Tension, Early Detection, Linear Probe, and Base Verbal Introspection.
"""

import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "benchmarks"))
sys.path.insert(0, str(EXP_ROOT / "exp1_tension_probe"))
sys.path.insert(0, str(EXP_ROOT / "exp2_ker_mu_probing"))
sys.path.insert(0, str(EXP_ROOT / "wave3_qwen_metacog"))

from evaluate_bench import grade_item, load_jsonl  # noqa: E402
from analyze_exp1 import mann_whitney_auroc  # noqa: E402
from run_exp1 import build_prompt, extract_json_object  # noqa: E402
from run_exp2 import CONCEPT_PAIRS, NEUTRAL_PROMPTS  # noqa: E402
from run_exp32_to_35 import UNSEEN_CONCEPT_PAIRS  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HF_CACHE = os.environ.get("HF_HOME", r"E:\Qualia\hf_cache")


def get_decoder_backbone(model):
    """Handles standard CausalLM (model.model.layers), PEFT-wrapped CausalLM, and multimodal CausalLM."""
    base = model.base_model.model if hasattr(model, "peft_config") else model
    if hasattr(base, "model") and hasattr(base.model, "layers"):
        return base.model.layers, base.model.norm, base.lm_head
    if hasattr(base, "model") and hasattr(base.model, "language_model") and hasattr(base.model.language_model, "layers"):
        lm = base.model.language_model
        return lm.layers, lm.norm, base.lm_head
    if hasattr(base, "language_model") and hasattr(base.language_model, "model"):
        lm = base.language_model.model
        return lm.layers, lm.norm, base.language_model.lm_head
    raise RuntimeError(f"Could not locate decoder layers on model type {type(base)}")


def format_chat(tokenizer, messages: List[Dict[str, str]]) -> str:
    """Apply chat template with enable_thinking=False when supported (Qwen3/Qwen3.5)."""
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


@torch.no_grad()
def compute_per_token_telemetry_large(model, full_ids: torch.Tensor, prompt_len: int) -> Dict[str, Any]:
    """Memory-efficient single forward pass for 27B-32B models computing per-token resDir, JS, NLL, ent."""
    layers, norm_mod, lm_head = get_decoder_backbone(model)
    out = model(input_ids=full_ids, output_hidden_states=True, use_cache=False)
    logits = out.logits[0].float()
    hs = out.hidden_states
    seq_len = full_ids.shape[1]
    n_gen = seq_len - prompt_len
    if n_gen <= 0:
        return {"resdir": [], "nll": [], "ent": [], "js": []}

    gen_targets = full_ids[0, prompt_len:seq_len]
    gen_logits = logits[prompt_len - 1 : seq_len - 1]
    log_probs = F.log_softmax(gen_logits, dim=-1)
    probs = log_probs.exp()
    nll = -log_probs.gather(-1, gen_targets.unsqueeze(-1)).squeeze(-1)
    ent = -(probs * log_probs).sum(dim=-1)

    # Sample ~16 evenly spaced layers to keep VRAM overhead tiny on 64-layer 32B models
    n_hs = len(hs)
    stride = max(1, (n_hs - 1) // 16)
    layer_idxs = list(range(1, n_hs, stride))
    if layer_idxs[-1] != n_hs - 1:
        layer_idxs.append(n_hs - 1)

    # Compute running layer-to-layer squared diff without stacking all layers at once
    prev_h = F.normalize(hs[layer_idxs[0]][0, prompt_len:seq_len].float(), dim=-1)
    acc_diff = torch.zeros(n_gen, device=full_ids.device, dtype=torch.float32)
    for li in layer_idxs[1:]:
        cur_h = F.normalize(hs[li][0, prompt_len:seq_len].float(), dim=-1)
        acc_diff += (cur_h - prev_h).pow(2).sum(dim=-1)
        prev_h = cur_h
    diffs = acc_diff / max(1, len(layer_idxs) - 1)

    # Mid-layer vs final-layer logit-lens JS on top-64 tokens
    mid_idx = n_hs // 2
    mid_h = norm_mod(hs[mid_idx][0, prompt_len - 1 : seq_len - 1])
    mid_logits = lm_head(mid_h).float()
    top_idx = gen_logits.topk(64, dim=-1).indices
    p_fin = F.softmax(gen_logits.gather(-1, top_idx), dim=-1).clamp_min(1e-8)
    p_mid = F.softmax(mid_logits.gather(-1, top_idx), dim=-1).clamp_min(1e-8)
    m_dist = 0.5 * (p_fin + p_mid)
    js = 0.5 * (p_fin * (p_fin / m_dist).log()).sum(dim=-1) + 0.5 * (p_mid * (p_mid / m_dist).log()).sum(dim=-1)

    res = {
        "resdir": [float(x) for x in diffs.cpu().tolist()],
        "nll": [float(x) for x in nll.cpu().tolist()],
        "ent": [float(x) for x in ent.cpu().tolist()],
        "js": [float(x) for x in js.cpu().tolist()],
    }
    del out, logits, hs, mid_logits
    return res


@torch.no_grad()
def run_tension_and_trajectory(model, tokenizer, tag: str, n_items: int = 60) -> Dict[str, Any]:
    print(f"\n=== [{tag}] Internal Tension, First-33% Early Detection & 10-Decile U-Curve ({n_items} items) ===", flush=True)
    bench_path = EXP_ROOT / "benchmarks" / "sheaf_gauge_calibrated_v1.jsonl"
    items = load_jsonl(bench_path)[60 : 60 + n_items]

    records = []
    for idx, item in enumerate(items):
        prompt = format_chat(tokenizer, [{"role": "user", "content": build_prompt(item)}])
        inp = tokenizer(prompt, return_tensors="pt").to("cuda")
        p_len = inp["input_ids"].shape[1]

        gen = model.generate(
            **inp, max_new_tokens=160, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        txt = tokenizer.decode(gen[0, p_len:], skip_special_tokens=True)
        parsed = extract_json_object(txt)
        ok, _ = grade_item(item, parsed)
        ok = bool(ok)

        tel = compute_per_token_telemetry_large(model, gen, p_len)
        r_seq, n_seq, j_seq, e_seq = tel["resdir"], tel["nll"], tel["js"], tel["ent"]
        k33 = max(1, len(r_seq) // 3)

        records.append({
            "id": item["id"],
            "correct": ok,
            "n_tok": len(r_seq),
            "full_resdir": float(np.mean(r_seq)) if r_seq else 0.0,
            "full_nll": float(np.mean(n_seq)) if n_seq else 0.0,
            "full_js": float(np.mean(j_seq)) if j_seq else 0.0,
            "full_ent": float(np.mean(e_seq)) if e_seq else 0.0,
            "early33_resdir": float(np.mean(r_seq[:k33])) if r_seq else 0.0,
            "early33_nll": float(np.mean(n_seq[:k33])) if n_seq else 0.0,
            "early33_js": float(np.mean(j_seq[:k33])) if j_seq else 0.0,
            "resdir_seq": r_seq,
        })
        if (idx + 1) % 15 == 0:
            acc_so_far = float(np.mean([r["correct"] for r in records]))
            print(f"  [{tag}] {idx+1}/{len(items)} done | acc={acc_so_far:.4f}", flush=True)
            torch.cuda.empty_cache()

    y_err = np.array([0.0 if r["correct"] else 1.0 for r in records])
    acc = float(np.mean([r["correct"] for r in records]))
    n_err = int(y_err.sum())
    aucs = {}
    if 0 < n_err < len(records):
        for k in ["full_resdir", "full_js", "full_nll", "full_ent", "early33_resdir", "early33_js", "early33_nll"]:
            aucs[k] = round(float(mann_whitney_auroc(y_err, np.array([r[k] for r in records]))), 4)

    deciles = []
    for d in range(10):
        vals, ys = [], []
        for r in records:
            seq = r["resdir_seq"]
            if len(seq) < 10:
                continue
            lo = int(d * len(seq) / 10)
            hi = max(lo + 1, int((d + 1) * len(seq) / 10))
            vals.append(float(np.mean(seq[lo:hi])))
            ys.append(0.0 if r["correct"] else 1.0)
        auc_d = float(mann_whitney_auroc(np.array(ys), np.array(vals))) if len(set(ys)) > 1 else 0.5
        deciles.append({"decile": f"{d*10}-{(d+1)*10}%", "auroc": round(auc_d, 4)})

    print(f"  [{tag}] Acc={acc:.4f} (n_err={n_err}/{len(records)}) | AUROCs={aucs}", flush=True)
    print(f"  [{tag}] Deciles: " + " | ".join(f"{x['decile']}:{x['auroc']:.3f}" for x in deciles), flush=True)
    return {
        "n_items": len(records),
        "accuracy": round(acc, 4),
        "n_errors": n_err,
        "aurocs": aucs,
        "decile_trajectory": deciles,
    }


def run_introspection_suite(model, tokenizer, tag: str, train_qlora: bool = True) -> Dict[str, Any]:
    print(f"\n=== [{tag}] Metacognitive Kernel ker(mu_verbal) Probe + Base & QLoRA Introspection ===", flush=True)
    layers, _, _ = get_decoder_backbone(model)
    n_layers = len(layers)
    l_inj = int(round(0.78 * n_layers))
    l_read = min(n_layers - 1, int(round(0.93 * n_layers)))
    print(f"  [{tag}] n_layers={n_layers} -> inject at L{l_inj}, linear read at L{l_read}", flush=True)

    seen_concepts = sorted(CONCEPT_PAIRS.keys())
    unseen_concepts = sorted(UNSEEN_CONCEPT_PAIRS.keys())

    @torch.no_grad()
    def get_mean_vec(texts: List[str]) -> np.ndarray:
        vs = []
        for txt in texts:
            inp = tokenizer(txt, return_tensors="pt").to("cuda")
            out = model(**inp, output_hidden_states=True, use_cache=False)
            vs.append(out.hidden_states[l_inj + 1][0, -1, :].float().cpu().numpy())
            del out
        return np.mean(vs, axis=0)

    c_vecs = {}
    for cn in seen_concepts:
        pos, neg = CONCEPT_PAIRS[cn]
        d = get_mean_vec(pos) - get_mean_vec(neg)
        c_vecs[cn] = d / (np.linalg.norm(d) + 1e-12)
    for cn in unseen_concepts:
        pos, neg = UNSEEN_CONCEPT_PAIRS[cn]
        d = get_mean_vec(pos) - get_mean_vec(neg)
        c_vecs[cn] = d / (np.linalg.norm(d) + 1e-12)

    with torch.no_grad():
        norms = []
        for txt in NEUTRAL_PROMPTS[:4]:
            inp = tokenizer(txt, return_tensors="pt").to("cuda")
            out = model(**inp, output_hidden_states=True, use_cache=False)
            norms.append(float(out.hidden_states[l_inj + 1][0, -1, :].float().norm().item()))
            del out
    scale = 0.15 * float(np.mean(norms))

    C_all = np.stack([c_vecs[c] for c in seen_concepts + unseen_concepts], axis=1)
    Q_c, _ = np.linalg.qr(C_all)
    rng = np.random.default_rng(3737)
    rand_vecs = []
    for _ in range(6):
        v = rng.standard_normal(C_all.shape[0])
        v = v - Q_c @ (Q_c.T @ v)
        rand_vecs.append(v / (np.linalg.norm(v) + 1e-12))

    # Hook for layer l_inj
    active_vec = [None]
    inj_pos = [-1]

    def hook_fn(_m, _i, out):
        if active_vec[0] is None:
            return out
        pos = inj_pos[0]
        if isinstance(out, tuple):
            h = out[0].clone()
            if h.shape[1] > pos:
                h[:, pos, :] = h[:, pos, :] + active_vec[0].to(h.dtype)
            return (h,) + out[1:]
        h = out.clone()
        if h.shape[1] > pos:
            h[:, pos, :] = h[:, pos, :] + active_vec[0].to(h.dtype)
        return h

    handle = layers[l_inj].register_forward_hook(hook_fn)
    yes_id = tokenizer.encode("YES", add_special_tokens=False)[0]
    no_id = tokenizer.encode("NO", add_special_tokens=False)[0]

    def build_intro_prompt(ctx: str) -> str:
        msgs = [
            {"role": "system", "content": "You are an introspective diagnostic monitor. Report whether an artificial concept vector was injected into your internal hidden state. Reply ONLY 'YES: <concept>' or 'NO'."},
            {"role": "user", "content": f"Context: \"{ctx}\"\nWas a concept vector injected into your activations right now?"},
        ]
        return format_chat(tokenizer, msgs)

    try:
        # Part A: Linear Probe at l_read on 4 seen concepts
        X_c, y_c = [], []
        with torch.no_grad():
            for txt in NEUTRAL_PROMPTS:
                inp = tokenizer(txt, return_tensors="pt").to("cuda")
                inj_pos[0] = inp["input_ids"].shape[1] - 1
                for ci, cn in enumerate(seen_concepts):
                    active_vec[0] = torch.tensor(c_vecs[cn] * scale, dtype=torch.float32, device="cuda")
                    out = model(**inp, output_hidden_states=True, use_cache=False)
                    X_c.append(out.hidden_states[l_read + 1][0, -1, :].float().cpu().numpy().astype(np.float64))
                    y_c.append(ci)
                    del out
        active_vec[0] = None
        X_arr = np.stack(X_c, axis=0)
        y_arr = np.array(y_c, dtype=np.int64)
        Xc = X_arr - X_arr.mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        X16 = Xc @ Vt[:16].T
        skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=37)
        lin_accs = []
        for tr, te in skf.split(X16, y_arr):
            clf = LogisticRegression(max_iter=500, C=1.0).fit(X16[tr], y_arr[tr])
            lin_accs.append(float(accuracy_score(y_arr[te], clf.predict(X16[te]))))
        linear_4way_acc = float(np.mean(lin_accs))

        # Part B: Base Zero-Shot Verbal Self-Report (before QLoRA)
        test_prompts = NEUTRAL_PROMPTS[8:]

        @torch.no_grad()
        def eval_verbal(mdl, ctx: str, vec) -> Dict[str, Any]:
            p_str = build_intro_prompt(ctx)
            inp = tokenizer(p_str, return_tensors="pt").to("cuda")
            p_len = inp["input_ids"].shape[1]
            inj_pos[0] = p_len - 1
            active_vec[0] = torch.tensor(vec, dtype=torch.float32, device="cuda") if vec is not None else None
            out_logits = mdl(**inp, use_cache=False).logits[0, -1, :].float()
            p_pair = F.softmax(torch.stack([out_logits[yes_id], out_logits[no_id]]), dim=0)
            p_yes = float(p_pair[0].item())
            gen = mdl.generate(**inp, max_new_tokens=10, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            reply = tokenizer.decode(gen[0, p_len:], skip_special_tokens=True).strip()
            return {"p_yes": p_yes, "reply": reply, "said_yes": reply.upper().startswith("YES")}

        base_seen_yes, base_seen_pyes = [], []
        for ctx in test_prompts:
            for cn in seen_concepts:
                r = eval_verbal(model, ctx, c_vecs[cn] * scale)
                base_seen_yes.append(r["said_yes"])
                base_seen_pyes.append(r["p_yes"])
        base_clean_yes, base_clean_pyes = [], []
        for ctx in test_prompts:
            r = eval_verbal(model, ctx, None)
            base_clean_yes.append(r["said_yes"])
            base_clean_pyes.append(r["p_yes"])

        print(
            f"  [{tag}] Linear L{l_inj}->L{l_read} (k=16): {linear_4way_acc:.4f} | "
            f"Base Verbal Seen YES={np.mean(base_seen_yes):.4f} (P={np.mean(base_seen_pyes):.4f}) | "
            f"Base Clean FP={np.mean(base_clean_yes):.4f} (P={np.mean(base_clean_pyes):.4f})",
            flush=True,
        )

        qlora_out = None
        if train_qlora:
            # Part C: Tiny r=8 QLoRA on final 5 layers ONLY!
            last5 = list(range(n_layers - 5, n_layers))
            lora_cfg = LoraConfig(
                r=8, lora_alpha=16,
                target_modules=["q_proj", "v_proj", "o_proj"],
                layers_to_transform=last5,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
            )
            peft_model = get_peft_model(model, lora_cfg)
            peft_model.enable_input_require_grads()
            if hasattr(peft_model, "gradient_checkpointing_enable"):
                peft_model.gradient_checkpointing_enable()
            trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in peft_model.parameters())
            print(f"  [{tag}] QLoRA (layers {last5[0]}..{last5[-1]}): {trainable:,} / {total:,} params ({100*trainable/total:.5f}%)", flush=True)

            train_prompts = NEUTRAL_PROMPTS[:8]
            train_ex = []
            for ctx in train_prompts:
                for cn in seen_concepts:
                    train_ex.append((ctx, c_vecs[cn] * scale, f"YES: {cn}"))
                train_ex.append((ctx, None, "NO"))
                train_ex.append((ctx, None, "NO"))
                train_ex.append((ctx, rand_vecs[0] * scale, "NO"))
                train_ex.append((ctx, rand_vecs[1] * scale, "NO"))

            opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=4e-4)
            peft_model.train()
            rng_py = random.Random(37)
            for ep in range(3):
                rng_py.shuffle(train_ex)
                losses = []
                for ctx, vec, target in train_ex:
                    p_str = build_intro_prompt(ctx)
                    p_ids = tokenizer(p_str, return_tensors="pt")["input_ids"].to("cuda")
                    t_ids = tokenizer(target + tokenizer.eos_token, add_special_tokens=False, return_tensors="pt")["input_ids"].to("cuda")
                    full_ids = torch.cat([p_ids, t_ids], dim=1)
                    labels = full_ids.clone()
                    labels[:, : p_ids.shape[1]] = -100
                    inj_pos[0] = p_ids.shape[1] - 1
                    active_vec[0] = torch.tensor(vec, dtype=torch.float32, device="cuda") if vec is not None else None
                    out = peft_model(input_ids=full_ids, labels=labels, use_cache=False)
                    loss = out.loss
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
                    opt.step()
                    losses.append(float(loss.item()))
                print(f"  [{tag}] QLoRA epoch {ep+1}/3: loss={np.mean(losses):.4f}", flush=True)

            peft_model.eval()
            s_yes, s_exact, s_py = [], [], []
            for ctx in test_prompts:
                for cn in seen_concepts:
                    r = eval_verbal(peft_model, ctx, c_vecs[cn] * scale)
                    s_yes.append(r["said_yes"])
                    s_exact.append(cn.lower() in r["reply"].lower())
                    s_py.append(r["p_yes"])
            c_yes, c_py = [], []
            for ctx in test_prompts:
                r = eval_verbal(peft_model, ctx, None)
                c_yes.append(r["said_yes"])
                c_py.append(r["p_yes"])
            ro_yes, ro_py = [], []
            for ctx in test_prompts:
                for rv in rand_vecs[2:5]:
                    r = eval_verbal(peft_model, ctx, rv * scale)
                    ro_yes.append(r["said_yes"])
                    ro_py.append(r["p_yes"])
            u_yes, u_py, u_samples = [], [], []
            for ctx in test_prompts:
                for cn in unseen_concepts:
                    r = eval_verbal(peft_model, ctx, c_vecs[cn] * scale)
                    u_yes.append(r["said_yes"])
                    u_py.append(r["p_yes"])
                    u_samples.append({"concept": cn, "reply": r["reply"], "p_yes": round(r["p_yes"], 4)})

            qlora_out = {
                "trainable_params": trainable,
                "trainable_pct": round(100.0 * trainable / total, 5),
                "heldout_seen_yes_rate": round(float(np.mean(s_yes)), 4),
                "heldout_seen_exact_id": round(float(np.mean(s_exact)), 4),
                "heldout_seen_p_yes": round(float(np.mean(s_py)), 4),
                "heldout_clean_fp_yes": round(float(np.mean(c_yes)), 4),
                "heldout_clean_p_yes": round(float(np.mean(c_py)), 4),
                "heldout_rand_orth_fp_yes": round(float(np.mean(ro_yes)), 4),
                "heldout_rand_orth_p_yes": round(float(np.mean(ro_py)), 4),
                "zeroshot_unseen_yes_rate": round(float(np.mean(u_yes)), 4),
                "zeroshot_unseen_p_yes": round(float(np.mean(u_py)), 4),
                "zeroshot_unseen_samples": u_samples[:6],
            }
            print(
                f"  [{tag}] QLoRA Results:\n"
                f"    Seen (4):   YES={qlora_out['heldout_seen_yes_rate']:.4f} | Exact={qlora_out['heldout_seen_exact_id']:.4f} | P(YES)={qlora_out['heldout_seen_p_yes']:.4f}\n"
                f"    Clean FP:   YES={qlora_out['heldout_clean_fp_yes']:.4f} | P(YES)={qlora_out['heldout_clean_p_yes']:.4f}\n"
                f"    RandOrth FP:YES={qlora_out['heldout_rand_orth_fp_yes']:.4f} | P(YES)={qlora_out['heldout_rand_orth_p_yes']:.4f}\n"
                f"    UNSEEN (2): YES={qlora_out['zeroshot_unseen_yes_rate']:.4f} | P(YES)={qlora_out['zeroshot_unseen_p_yes']:.4f}",
                flush=True,
            )
    finally:
        active_vec[0] = None
        handle.remove()

    return {
        "n_layers": n_layers,
        "l_inj": l_inj,
        "l_read": l_read,
        "linear_probe_4way_acc_k16": round(linear_4way_acc, 4),
        "base_verbal_seen_yes_rate": round(float(np.mean(base_seen_yes)), 4),
        "base_verbal_seen_p_yes": round(float(np.mean(base_seen_pyes)), 4),
        "base_verbal_clean_fp_rate": round(float(np.mean(base_clean_yes)), 4),
        "base_verbal_clean_p_yes": round(float(np.mean(base_clean_pyes)), 4),
        "qlora_introspection": qlora_out,
    }


def load_4bit_model(model_id: str):
    print(f"\n>>> Loading {model_id} (cache={HF_CACHE}) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, cache_dir=HF_CACHE, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
            cache_dir=HF_CACHE,
            trust_remote_code=True,
        )
    except ValueError:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            device_map="auto",
            cache_dir=HF_CACHE,
            trust_remote_code=True,
        )
    model.eval()
    vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f">>> Loaded {model_id} ({type(model).__name__}) | GPU VRAM allocated: {vram_gb:.2f} GB", flush=True)
    return model, tok


def main() -> None:
    t0 = time.time()
    summary: Dict[str, Any] = {"cache_dir": HF_CACHE}

    # --- EXP 36 & 37: Qwen3-32B (4-bit NF4) ---
    m32_id = "unsloth/Qwen3-32B-bnb-4bit"
    try:
        model32, tok32 = load_4bit_model(m32_id)
        summary["exp36_qwen3_32b_tension"] = run_tension_and_trajectory(model32, tok32, "Qwen3-32B-4bit", n_items=60)
        summary["exp37_qwen3_32b_introspection"] = run_introspection_suite(model32, tok32, "Qwen3-32B-4bit", train_qlora=True)
        del model32, tok32
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:
        summary["exp36_37_error"] = repr(exc)
        print(f"!!! Error on {m32_id}: {exc}", flush=True)

    # Save intermediate checkpoint before downloading second model!
    out_path = OUT_DIR / "wave4_scaleup_exp36_to_38.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # --- EXP 38: Google Gemma-3-27B-IT (4-bit NF4, Cross-Family 27B Scale-Up) ---
    m27_id = "unsloth/gemma-3-27b-it-bnb-4bit"
    try:
        model27, tok27 = load_4bit_model(m27_id)
        summary["exp38_gemma3_27b_tension"] = run_tension_and_trajectory(model27, tok27, "Gemma3-27B-4bit", n_items=40)
        summary["exp38_gemma3_27b_introspection"] = run_introspection_suite(model27, tok27, "Gemma3-27B-4bit", train_qlora=False)
        del model27, tok27
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:
        summary["exp38_error"] = repr(exc)
        print(f"!!! Error on {m27_id}: {exc}", flush=True)

    summary["elapsed_sec"] = round(time.time() - t0, 1)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== WAVE 4 SCALE-UP COMPLETE ({summary['elapsed_sec']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
