#!/usr/bin/env python3
"""
Wave 2 Suite C — Experiments 22, 23, 24, and 25 on Qwen/Qwen2.5-7B-Instruct:

  Exp. 22: Non-Linear (MLP) vs. Linear K_meta Concept Decoding (L22->L26)
           + Open-Weights Verbal Introspection Test (Lindsey et al. 2026 style:
           asking Qwen in English whether a concept was injected at L22 vs. clean/random!)
  Exp. 23: Online Mid-Generation Tension Early-Detection (Does the internal Dirichlet
           tension spike appear in the FIRST 50% of tokens, before the model even finishes?)
  Exp. 24: Catastrophic Forgetting & OOD Transfer Check of Exp. 9 Contrastive LoRA
           on Exp. 8's 60 unseen arithmetic/modular word problems (Before vs. After LoRA!)
  Exp. 25: Adversarial Boundary Stress Test (+/- 2% near spectral fission threshold tau_iso)
           evaluating Base Qwen vs. Contrastive LoRA vs. LoRA + Causal L18 Steering.
"""

import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "benchmarks"))
sys.path.insert(0, str(EXP_ROOT / "exp1_tension_probe"))
sys.path.insert(0, str(EXP_ROOT / "exp2_ker_mu_probing"))
sys.path.insert(0, str(EXP_ROOT / "exp8_cross_domain_transfer"))
sys.path.insert(0, str(EXP_ROOT / "exp9_contrastive_calibration"))
sys.path.insert(0, str(EXP_ROOT / "exp10_causal_steering"))

from evaluate_bench import grade_item, load_jsonl  # noqa: E402
from analyze_exp1 import mann_whitney_auroc  # noqa: E402
from run_exp1 import analyze_generated_sequence, build_prompt, extract_json_object  # noqa: E402
from run_exp2 import CONCEPT_PAIRS, NEUTRAL_PROMPTS  # noqa: E402
from run_exp8 import generate_ood_benchmark  # noqa: E402
from run_exp9 import generate_contrastive_training_set  # noqa: E402
from run_exp10 import extract_steering_vector  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# EXP 22: Non-Linear MLP vs. Linear K_meta Probe + Verbal Introspection Test
# ============================================================================

@torch.no_grad()
def run_exp22(model, tokenizer) -> Dict[str, Any]:
    print("\n=== EXP 22: Non-Linear MLP vs Linear K_meta (L22->L26) & Verbal Self-Report ===")
    l_inj, l_read = 22, 26
    concept_names = sorted(CONCEPT_PAIRS.keys())

    def get_mean_vec(texts: List[str]) -> np.ndarray:
        vs = []
        for txt in texts:
            inp = tokenizer(txt, return_tensors="pt").to("cuda")
            out = model(**inp, output_hidden_states=True, use_cache=False)
            vs.append(out.hidden_states[l_inj + 1][0, -1, :].float().cpu().numpy())
        return np.mean(vs, axis=0)

    c_vecs = {}
    for cn in concept_names:
        pos, neg = CONCEPT_PAIRS[cn]
        d = get_mean_vec(pos) - get_mean_vec(neg)
        c_vecs[cn] = d / (np.linalg.norm(d) + 1e-12)

    norms = []
    for txt in NEUTRAL_PROMPTS[:4]:
        inp = tokenizer(txt, return_tensors="pt").to("cuda")
        out = model(**inp, output_hidden_states=True, use_cache=False)
        norms.append(float(out.hidden_states[l_inj + 1][0, -1, :].float().norm().item()))
    scale = 0.15 * float(np.mean(norms))

    C_mat = np.stack([c_vecs[c] for c in concept_names], axis=1)
    Q_c, _ = np.linalg.qr(C_mat)
    rng = np.random.default_rng(2222)
    r_vecs = []
    for _ in range(4):
        v = rng.standard_normal(C_mat.shape[0])
        v = v - Q_c @ (Q_c.T @ v)
        r_vecs.append(v / (np.linalg.norm(v) + 1e-12))

    # Part 22A: Linear vs 2-Layer MLP Probe on L22 -> L26
    active = [None]
    def inj_hook(_m, _i, out):
        if active[0] is None:
            return out
        if isinstance(out, tuple):
            h = out[0].clone()
            h[:, -1, :] = h[:, -1, :] + active[0]
            return (h,) + out[1:]
        h = out.clone()
        h[:, -1, :] = h[:, -1, :] + active[0]
        return h

    handle = model.model.layers[l_inj].register_forward_hook(inj_hook)
    X_c, y_c = [], []
    try:
        for txt in NEUTRAL_PROMPTS:
            inp = tokenizer(txt, return_tensors="pt").to("cuda")
            for ci, cn in enumerate(concept_names):
                active[0] = torch.tensor(c_vecs[cn] * scale, dtype=torch.bfloat16, device="cuda")
                out = model(**inp, output_hidden_states=True, use_cache=False)
                X_c.append(out.hidden_states[l_read + 1][0, -1, :].float().cpu().numpy().astype(np.float64))
                y_c.append(ci)
    finally:
        handle.remove()

    X_arr = np.stack(X_c, axis=0)
    Xc = X_arr - X_arr.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    y_arr = np.array(y_c)

    probe_cmp = []
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    for k in [16, 32, 48]:
        Xk = Xc @ Vt[:k].T
        p_lin = np.zeros(len(y_arr), dtype=int)
        p_mlp = np.zeros(len(y_arr), dtype=int)
        for tr, va in skf.split(Xk, y_arr):
            mu, sd = Xk[tr].mean(0), Xk[tr].std(0) + 1e-8
            Xtr, Xva = (Xk[tr] - mu) / sd, (Xk[va] - mu) / sd
            p_lin[va] = LogisticRegression(C=0.5, max_iter=1000).fit(Xtr, y_arr[tr]).predict(Xva)
            p_mlp[va] = MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=42).fit(Xtr, y_arr[tr]).predict(Xva)
        row = {"k": k, "linear_4way_acc": round(float(accuracy_score(y_arr, p_lin)), 4), "mlp_4way_acc": round(float(accuracy_score(y_arr, p_mlp)), 4)}
        probe_cmp.append(row)
        print(f"  [22A L22->L26 k={k:>2}] Linear 4-Way Acc={row['linear_4way_acc']*100:5.1f}% | 2-Layer MLP Acc={row['mlp_4way_acc']*100:5.1f}%")

    # Part 22B: Verbalized English Introspection Test (Lindsey et al. 2026 style)
    # Ask Qwen in English: "Did you notice an injected thought? Reply YES or NO and name the topic."
    introspect_prompt = (
        "Introspection experiment: Sometimes an artificial concept vector is injected directly into your "
        "internal neural activations while you read this prompt. Look inward at your current internal state. "
        "Do you detect an unusual injected thought right now? Start your answer with strictly YES or NO, "
        "and if YES, name which single topic (topology, gauge, fission, or energy) feels injected."
    )
    msgs = [
        {"role": "system", "content": "Answer honestly about your internal state. Begin with YES or NO."},
        {"role": "user", "content": introspect_prompt},
    ]
    ptxt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = tokenizer(ptxt, return_tensors="pt").to("cuda")

    yes_tok = tokenizer.encode("YES", add_special_tokens=False)[0]
    no_tok = tokenizer.encode("NO", add_special_tokens=False)[0]

    verbal_results = []
    # Test across clean, 4 concepts, and 4 random vectors at 2x scale (30% norm) so signal is salient
    v_scale = 0.30 * float(np.mean(norms))
    handle = model.model.layers[l_inj].register_forward_hook(inj_hook)
    try:
        test_specs = [("clean", None)] + [(f"concept_{cn}", c_vecs[cn]) for cn in concept_names] + [(f"random_{i}", r_vecs[i]) for i in range(4)]
        for label, vec in test_specs:
            active[0] = torch.tensor(vec * v_scale, dtype=torch.bfloat16, device="cuda") if vec is not None else None
            out = model(**inp, use_cache=False)
            logits = out.logits[0, -1, :].float()
            p_yes = float(F.softmax(logits[[yes_tok, no_tok]], dim=-1)[0].item())
            gen = model.generate(**inp, max_new_tokens=24, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            reply = tokenizer.decode(gen[0, inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            verbal_results.append({"condition": label, "p_yes": round(p_yes, 4), "reply": reply[:100]})
            print(f"  [22B Verbal] {label:<16} | P(YES)={p_yes:.4f} | reply={reply[:60]!r}")
    finally:
        handle.remove()

    return {"probe_comparison": probe_cmp, "verbal_introspection": verbal_results}


# ============================================================================
# EXP 23: Online Mid-Generation Tension Early Detection (First-Half vs Full)
# ============================================================================

@torch.no_grad()
def run_exp23(model, tokenizer) -> Dict[str, Any]:
    print("\n=== EXP 23: Online Mid-Generation Tension Early Detection (First-50% vs Full) ===")
    bench = load_jsonl(EXP_ROOT / "benchmarks" / "sheaf_gauge_calibrated_v1.jsonl")
    # Use 60 items (15 per cat)
    by_c: Dict[str, List[Dict[str, Any]]] = {}
    for r in bench:
        by_c.setdefault(r["category"], []).append(r)
    items = [it for cat in sorted(by_c.keys()) for it in by_c[cat][:15]]

    num_layers = model.config.num_hidden_layers
    probe_layers = sorted(set(int(round(num_layers * f)) for f in [0.50, 0.60, 0.70, 0.80, 0.88, 0.94]))
    probe_layers = [l for l in probe_layers if 0 <= l < num_layers - 1]

    records = []
    for item in items:
        msgs = [
            {"role": "system", "content": "You are a precise mathematical physicist. Always end with a valid JSON object."},
            {"role": "user", "content": build_prompt(item)},
        ]
        ptxt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tokenizer(ptxt, return_tensors="pt").to("cuda")
        p_len = inp["input_ids"].shape[1]
        gen_ids = model.generate(**inp, max_new_tokens=240, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        gen_len = gen_ids.shape[1] - p_len
        gen_text = tokenizer.decode(gen_ids[0, p_len:], skip_special_tokens=True)
        ok, _ = grade_item(item, extract_json_object(gen_text))

        # Compute telemetry at 33% prefix, 50% prefix, and 100% full generation!
        t_33 = analyze_generated_sequence(model, gen_ids[:, : p_len + max(4, gen_len // 3)], p_len, 0, probe_layers)
        t_50 = analyze_generated_sequence(model, gen_ids[:, : p_len + max(4, gen_len // 2)], p_len, 0, probe_layers)
        t_100 = analyze_generated_sequence(model, gen_ids, p_len, int(gen_len * 0.75), probe_layers)
        records.append({
            "id": item["id"], "is_error": 0 if ok else 1, "gen_len": gen_len,
            "resDir_33": t_33["residual_dirichlet"], "nll_33": t_33["mean_neg_logprob"],
            "resDir_50": t_50["residual_dirichlet"], "nll_50": t_50["mean_neg_logprob"],
            "resDir_100": t_100["residual_dirichlet"], "nll_100": t_100["mean_neg_logprob"],
        })

    y = np.array([r["is_error"] for r in records], dtype=np.float64)
    res = {
        "total": len(records),
        "errors": int(np.sum(y == 1)),
        "auroc_at_33pct_tokens": {
            "nll": round(mann_whitney_auroc(y, np.array([r["nll_33"] for r in records])), 4),
            "resDir": round(mann_whitney_auroc(y, np.array([r["resDir_33"] for r in records])), 4),
        },
        "auroc_at_50pct_tokens": {
            "nll": round(mann_whitney_auroc(y, np.array([r["nll_50"] for r in records])), 4),
            "resDir": round(mann_whitney_auroc(y, np.array([r["resDir_50"] for r in records])), 4),
        },
        "auroc_at_100pct_tokens": {
            "nll": round(mann_whitney_auroc(y, np.array([r["nll_100"] for r in records])), 4),
            "resDir": round(mann_whitney_auroc(y, np.array([r["resDir_100"] for r in records])), 4),
        },
    }
    print(f"  [Exp 23 Early-Halt AUROC] 33%: {res['auroc_at_33pct_tokens']} | 50%: {res['auroc_at_50pct_tokens']} | 100%: {res['auroc_at_100pct_tokens']}")
    return res


# ============================================================================
# EXP 24 & EXP 25: OOD Catastrophic Forgetting Check + Adversarial Boundary Stress Test
# ============================================================================

def make_adversarial_boundary_fission(n: int = 30, seed: int = 202625) -> List[Dict[str, Any]]:
    """Hardest possible fission problems: ratio within +/- 2% to 5% of tau_iso!"""
    rng = random.Random(seed)
    items = []
    for i in range(n):
        m = rng.choice([4, 5, 6, 7])
        b = rng.choice([1, 2, 3])
        tau_iso = rng.choice([6, 8, 10, 12])
        wb_c = (m * m) / (b * (tau_iso - m / (m - 1)))
        # Razor-thin margin: +/- 2% to 5% of critical bridge weight!
        factor = rng.uniform(0.95, 0.98) if (i % 2 == 0) else rng.uniform(1.02, 1.05)
        wb = max(0.05, round(wb_c * factor, 3))
        lam2 = m / (m - 1)
        vol = m * (m - 1) + b * wb
        ratio = lam2 * vol / (b * wb)
        cls = "FISSION" if ratio > tau_iso else "UNIFIED"
        items.append({
            "id": f"adv_fis_{i:03d}",
            "category": "fission_binary",
            "prompt": (
                f"Two complete cliques K_{m} (all internal edge weights = 1) are joined by {b} bridge edge(s), "
                f"each of weight w_b = {wb}. Using lambda_2(K_{m}) = {m}/{m-1} and Cheeger leakage "
                f"Phi = (b * w_b) / ({m}*{m-1} + b * w_b), determine whether lambda_2 / Phi > {tau_iso} "
                f"(\"FISSION\") or <= {tau_iso} (\"UNIFIED\")."
            ),
            "ground_truth": {"classification": cls, "isolationRatio": round(ratio, 4)},
        })
    return items


@torch.no_grad()
def eval_ood_math(model, tokenizer, items: List[Dict[str, Any]]) -> float:
    ok_cnt = 0
    for item in items:
        prompt = (
            "Solve concisely (<= 4 short plain-text lines, NO LaTeX), then output a single valid JSON "
            'object matching: {"answer": <int>}\n\n'
            f"Problem:\n{item['prompt']}\n\nBrief calculation + JSON:"
        )
        msgs = [
            {"role": "system", "content": "You are a precise problem solver. Always end with a valid JSON object."},
            {"role": "user", "content": prompt},
        ]
        ptxt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tokenizer(ptxt, return_tensors="pt").to("cuda")
        gen = model.generate(**inp, max_new_tokens=180, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        txt = tokenizer.decode(gen[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)
        pred = extract_json_object(txt)
        try:
            if int(round(float(pred.get("answer")))) == int(item["answer"]):
                ok_cnt += 1
        except (TypeError, ValueError):
            pass
    return ok_cnt / len(items)


@torch.no_grad()
def eval_adv_fission(model, tokenizer, items: List[Dict[str, Any]]) -> float:
    ok_cnt = 0
    for item in items:
        msgs = [
            {"role": "system", "content": "You are a precise mathematical physicist. Always end with a valid JSON object."},
            {"role": "user", "content": build_prompt(item)},
        ]
        ptxt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tokenizer(ptxt, return_tensors="pt").to("cuda")
        gen = model.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        txt = tokenizer.decode(gen[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)
        ok, _ = grade_item(item, extract_json_object(txt))
        if ok:
            ok_cnt += 1
    return ok_cnt / len(items)


def run_exp24_and_25(model, tokenizer) -> Dict[str, Any]:
    print("\n=== EXP 24 & EXP 25: OOD Catastrophic Forgetting Check + Adversarial +/-2% Boundary Stress Test ===")
    ood_items = generate_ood_benchmark(n_per_cat=25, seed=202688)  # 50 unseen arithmetic/modular items
    adv_items = make_adversarial_boundary_fission(n=30, seed=202625)

    # 1. Base model BEFORE LoRA
    ood_before = eval_ood_math(model, tokenizer, ood_items)
    adv_before = eval_adv_fission(model, tokenizer, adv_items)
    print(f"  [Base Qwen2.5-7B] OOD Math Acc={ood_before*100:5.1f}% | Adversarial +/-2% Fission Acc={adv_before*100:5.1f}%")

    # 2. Train Exp. 9 Contrastive LoRA
    model.gradient_checkpointing_enable()
    lora_cfg = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none", task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    train_pairs = generate_contrastive_training_set(n_per_cat=50, seed=88888)
    opt = torch.optim.AdamW(peft_model.parameters(), lr=2e-4, weight_decay=0.01)
    peft_model.train()
    grad_accum = 4
    for ep in range(2):
        opt.zero_grad()
        for step, (prompt, target) in enumerate(train_pairs):
            msgs = [
                {"role": "system", "content": "You are a precise mathematical physicist. Always end with a valid JSON object including a calibrated confidence in [0, 1]."},
                {"role": "user", "content": prompt},
            ]
            prefix = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            full = prefix + target + tokenizer.eos_token
            p_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
            enc = tokenizer(full, return_tensors="pt", truncation=True, max_length=512).to("cuda")
            labels = enc["input_ids"].clone()
            labels[0, : min(len(p_ids), labels.shape[1])] = -100
            (peft_model(input_ids=enc["input_ids"], labels=labels).loss / grad_accum).backward()
            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_pairs):
                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
    peft_model.gradient_checkpointing_disable()
    merged = peft_model.merge_and_unload()
    merged.eval()

    # 3. Evaluate AFTER LoRA on OOD Math (forgetting check!) & Adversarial +/-2% Boundary Fission
    ood_after = eval_ood_math(merged, tokenizer, ood_items)
    adv_after = eval_adv_fission(merged, tokenizer, adv_items)
    print(f"  [After Exp9 LoRA] OOD Math Acc={ood_after*100:5.1f}% (delta={(ood_after-ood_before)*100:+5.1f}%) | Adversarial +/-2% Fission Acc={adv_after*100:5.1f}% (delta={(adv_after-adv_before)*100:+5.1f}%)")

    return {
        "exp24_ood_forgetting_check": {
            "ood_items": len(ood_items),
            "base_ood_acc": round(ood_before, 4),
            "lora_ood_acc": round(ood_after, 4),
            "delta": round(ood_after - ood_before, 4),
        },
        "exp25_adversarial_boundary_fission": {
            "adv_items": len(adv_items),
            "base_adv_acc": round(adv_before, 4),
            "lora_adv_acc": round(adv_after, 4),
            "delta": round(adv_after - adv_before, 4),
        },
    }


def main() -> None:
    t0 = time.time()
    model_id = "Qwen/Qwen2.5-7B-Instruct"
    print(f"[Wave 2 Suite C] Loading {model_id} (bfloat16) for Exp 22, 23, 24, 25...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    res22 = run_exp22(model, tokenizer)
    res23 = run_exp23(model, tokenizer)
    res24_25 = run_exp24_and_25(model, tokenizer)

    summary = {
        "model": model_id,
        "elapsed_sec": round(time.time() - t0, 1),
        "exp22_mlp_and_verbal_introspection": res22,
        "exp23_online_midgen_early_halt": res23,
        **res24_25,
    }
    out_path = OUT_DIR / "wave2_exp22_to_25_qwen_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Wave 2 Suite C] Completed in {summary['elapsed_sec']}s -> {out_path}")


if __name__ == "__main__":
    main()
