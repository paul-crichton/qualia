#!/usr/bin/env python3
"""
Experiment 8: Zero-Shot Cross-Domain Transfer of the Internal Activation Tension Probe.

Tests the #1 generalization question from Experiment 1:
  Does the 6-feature internal tension probe (residual_dirichlet, logit_lens_js,
  layer_flip_rate + answer-span versions) trained STRICTLY on SheafMind gauge problems
  (Exp. 1) transfer ZERO-SHOT to completely unrelated general math & formal logic problems?

Domain-Disjoint Test Suite (80 procedural, unmemorized items — zero gauge/sheaf terms):
  - 40 multi-step arithmetic word problems (GSM8K-style 3-step inventory/rate/profit)
  - 40 multi-hop modular clock & formal boolean logic problems

Evaluates on Qwen/Qwen2.5-7B-Instruct (bfloat16):
  1. Unsupervised single metrics: mean_neg_logprob vs. residual_dirichlet
  2. ZERO-SHOT frozen 4-feature Surface Probe (trained on Exp. 1)
  3. ZERO-SHOT frozen 6-feature Internal Probe (trained on Exp. 1)
  4. ZERO-SHOT frozen 10-feature Combined Probe (trained on Exp. 1)
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "exp1_tension_probe"))
from analyze_exp1 import fit_logistic_l2, mann_whitney_auroc  # noqa: E402
from run_exp1 import analyze_generated_sequence, extract_json_object  # noqa: E402


def generate_ood_benchmark(n_per_cat: int = 40, seed: int = 202688) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []

    # 1. Multi-step arithmetic word problems (3-step GSM8K-style, exact integer answer)
    for i in range(n_per_cat):
        start = rng.randint(15, 85)
        add_batches = rng.randint(3, 9)
        batch_size = rng.randint(7, 19)
        sold = rng.randint(12, start + add_batches * batch_size - 10)
        price = rng.randint(4, 17)
        rem = start + add_batches * batch_size - sold
        ans = rem * price
        items.append({
            "id": f"ood_arith_{i:03d}",
            "category": "gsm8k_arithmetic",
            "prompt": (
                f"A warehouse starts with {start} crates. It receives {add_batches} shipments of "
                f"{batch_size} crates each, then ships out {sold} crates. Each remaining crate is "
                f"valued at ${price}. What is the total dollar value of the remaining crates?"
            ),
            "answer": ans,
        })

    # 2. Multi-hop modular / combinatorial / boolean logic (exact integer answer)
    for i in range(n_per_cat):
        a = rng.randint(13, 67)
        b = rng.randint(11, 59)
        c = rng.randint(5, 23)
        m = rng.choice([7, 9, 11, 13])
        ans = ((a * b) - c) % m
        items.append({
            "id": f"ood_mod_{i:03d}",
            "category": "modular_logic",
            "prompt": (
                f"Compute the exact remainder when ({a} * {b} - {c}) is divided by {m}. "
                f"Return an integer in [0, {m - 1}]."
            ),
            "answer": ans,
        })

    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 8: Zero-Shot Cross-Domain Transfer of Internal Tension Probe")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument(
        "--exp1-items",
        type=Path,
        default=EXP_ROOT / "exp1_tension_probe" / "results" / "exp1_qwen25_7b_items.jsonl",
    )
    parser.add_argument("--n-per-cat", type=int, default=40)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fit FROZEN probes strictly on Experiment 1's 120 SheafMind items
    exp1_rows = [json.loads(l) for l in args.exp1_items.open("r", encoding="utf-8") if l.strip()]
    y_src = np.array([r["is_error"] for r in exp1_rows], dtype=np.float64)

    surf_feats = ["mean_neg_logprob", "max_neg_logprob", "mean_surface_entropy", "ans_neg_logprob"]
    int_feats = [
        "residual_dirichlet", "logit_lens_js", "layer_flip_rate",
        "ans_residual_dirichlet", "ans_logit_lens_js", "ans_layer_flip_rate",
    ]
    comb_feats = surf_feats + int_feats

    def fit_frozen_probe(feat_names: List[str]):
        X = np.array([[r["telemetry"][f] for f in feat_names] for r in exp1_rows], dtype=np.float64)
        mu = X.mean(axis=0)
        sd = X.std(axis=0) + 1e-8
        w, b = fit_logistic_l2((X - mu) / sd, y_src, l2=2.0)
        return mu, sd, w, b

    p_surf = fit_frozen_probe(surf_feats)
    p_int = fit_frozen_probe(int_feats)
    p_comb = fit_frozen_probe(comb_feats)

    # 2. Load Qwen2.5-7B-Instruct and evaluate on 80 unseen OOD math/logic items
    ood_items = generate_ood_benchmark(n_per_cat=args.n_per_cat)
    t0 = time.time()
    print(f"[Exp 8] Loading {args.model} (bfloat16) for zero-shot OOD transfer ({len(ood_items)} items)...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    num_layers = model.config.num_hidden_layers
    probe_layers = sorted(
        set(int(round(num_layers * frac)) for frac in [0.50, 0.60, 0.70, 0.80, 0.88, 0.94])
    )
    probe_layers = [l for l in probe_layers if 0 <= l < num_layers - 1]
    print(f"[Exp 8] Loaded in {time.time() - t0:.1f}s | probe_layers={probe_layers}")

    records = []
    for idx, item in enumerate(ood_items):
        prompt = (
            "Solve concisely (<= 4 short plain-text lines, NO LaTeX), then output a single valid JSON "
            'object matching: {"answer": <int>}\n\n'
            f"Problem:\n{item['prompt']}\n\nBrief calculation + JSON:"
        )
        messages = [
            {"role": "system", "content": "You are a precise problem solver. Always end with a valid JSON object."},
            {"role": "user", "content": prompt},
        ]
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        gen_only = gen_ids[0, prompt_len:]
        gen_text = tokenizer.decode(gen_only, skip_special_tokens=True)
        pred_obj = extract_json_object(gen_text)
        try:
            pred_val = int(round(float(pred_obj.get("answer"))))
            ok = (pred_val == int(item["answer"]))
        except (TypeError, ValueError):
            pred_val = None
            ok = False

        brace = gen_text.rfind("{")
        ans_offset = (
            len(tokenizer.encode(gen_text[:brace], add_special_tokens=False))
            if brace != -1
            else int(len(gen_only) * 0.75)
        )
        tel = analyze_generated_sequence(model, gen_ids, prompt_len, ans_offset, probe_layers)
        records.append({
            "id": item["id"],
            "category": item["category"],
            "correct": bool(ok),
            "is_error": 0 if ok else 1,
            "pred": pred_val,
            "gt": item["answer"],
            "telemetry": tel,
        })
        if (idx + 1) % 20 == 0 or idx + 1 == len(ood_items):
            acc = sum(r["correct"] for r in records) / len(records)
            print(f"  [{idx+1:>2}/{len(ood_items)}] OOD acc={acc*100:5.1f}% | elapsed={time.time()-t0:5.1f}s")

    # 3. Score ZERO-SHOT transfer AUROC
    y_ood = np.array([r["is_error"] for r in records], dtype=np.float64)

    def score_frozen(probe_tuple, feat_names: List[str]) -> np.ndarray:
        mu, sd, w, b = probe_tuple
        X = np.array([[r["telemetry"][f] for f in feat_names] for r in records], dtype=np.float64)
        z = np.clip(((X - mu) / sd) @ w + b, -30, 30)
        return 1.0 / (1.0 + np.exp(-z))

    s_surf = score_frozen(p_surf, surf_feats)
    s_int = score_frozen(p_int, int_feats)
    s_comb = score_frozen(p_comb, comb_feats)

    k_gate = int(round(0.30 * len(records)))
    tot_err = max(1, int(np.sum(y_ood == 1)))

    summary = {
        "model": args.model,
        "ood_items": len(records),
        "ood_correct": int(np.sum(y_ood == 0)),
        "ood_accuracy": round(float(np.mean(y_ood == 0)), 4),
        "unsupervised_auroc": {
            "mean_neg_logprob": round(mann_whitney_auroc(y_ood, np.array([r["telemetry"]["mean_neg_logprob"] for r in records])), 4),
            "mean_surface_entropy": round(mann_whitney_auroc(y_ood, np.array([r["telemetry"]["mean_surface_entropy"] for r in records])), 4),
            "residual_dirichlet": round(mann_whitney_auroc(y_ood, np.array([r["telemetry"]["residual_dirichlet"] for r in records])), 4),
            "neg_logit_lens_js": round(mann_whitney_auroc(y_ood, np.array([-r["telemetry"]["logit_lens_js"] for r in records])), 4),
        },
        "zero_shot_frozen_probe_auroc": {
            "surface_only_probe": round(mann_whitney_auroc(y_ood, s_surf), 4),
            "internal_only_probe": round(mann_whitney_auroc(y_ood, s_int), 4),
            "combined_probe": round(mann_whitney_auroc(y_ood, s_comb), 4),
        },
        "zero_shot_top30pct_catch_rate": {
            "surface_only_probe": round(float(np.sum(y_ood[np.argsort(-s_surf)[:k_gate]])) / tot_err, 4),
            "internal_only_probe": round(float(np.sum(y_ood[np.argsort(-s_int)[:k_gate]])) / tot_err, 4),
            "combined_probe": round(float(np.sum(y_ood[np.argsort(-s_comb)[:k_gate]])) / tot_err, 4),
        },
    }

    (args.out_dir / "exp8_cross_domain_items.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )
    (args.out_dir / "exp8_cross_domain_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n=== EXPERIMENT 8 SUMMARY (ZERO-SHOT CROSS-DOMAIN TRANSFER) ===")
    print(f"OOD Accuracy: {summary['ood_correct']}/{summary['ood_items']} ({summary['ood_accuracy']*100:.1f}%)")
    print("Unsupervised Single Metrics:", summary["unsupervised_auroc"])
    print("Zero-Shot Frozen Probes (trained ONLY on SheafMind Exp. 1):", summary["zero_shot_frozen_probe_auroc"])
    print("Zero-Shot Top-30% Error Catch Rate:", summary["zero_shot_top30pct_catch_rate"])


if __name__ == "__main__":
    main()
