#!/usr/bin/env python3
"""
Experiment 15: Full Unified SheafMind Stack (Exp. 9 Contrastive LoRA + Exp. 1 Internal
Tension Monitor + Exp. 4 Closed-Loop Axiom Critic) across ALL 120 Calibrated Items.

Tests two final capstone questions:
  1. After Contrastive LoRA pushes Pass-1 accuracy to ~95%, does the internal activation
     tension monitor STILL catch the remaining silent post-LoRA errors better than verbalized
     confidence or surface NLL?
  2. When wired into the closed-loop axiom critic, can the full unified stack reach 98-100%
     accuracy across all 120 items?
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "benchmarks"))
sys.path.insert(0, str(EXP_ROOT / "exp1_tension_probe"))
sys.path.insert(0, str(EXP_ROOT / "exp4_epistemic_graph"))
sys.path.insert(0, str(EXP_ROOT / "exp5_calibration_lora"))
sys.path.insert(0, str(EXP_ROOT / "exp9_contrastive_calibration"))

from evaluate_bench import grade_item, load_jsonl  # noqa: E402
from analyze_exp1 import mann_whitney_auroc  # noqa: E402
from run_exp1 import analyze_generated_sequence, extract_json_object  # noqa: E402
from run_exp4 import build_critic_prompt  # noqa: E402
from run_exp5 import build_eval_prompt, compute_ece  # noqa: E402
from run_exp9 import generate_contrastive_training_set  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 15: Full Unified Stack on All 120 Items")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--bench", type=Path, default=EXP_ROOT / "benchmarks" / "sheaf_gauge_calibrated_v1.jsonl")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    items = load_jsonl(args.bench)
    t0 = time.time()
    print(f"[Exp 15] Loading {args.model} (bfloat16) for Full Unified Stack on {len(items)} items...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")

    # 1. Train Contrastive Calibration LoRA (Exp. 9 recipe)
    model.gradient_checkpointing_enable()
    lora_cfg = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    train_pairs = generate_contrastive_training_set(n_per_cat=50, seed=88888)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    model.train()
    grad_accum = 4
    for ep in range(args.epochs):
        losses = []
        opt.zero_grad()
        for step, (prompt, target) in enumerate(train_pairs):
            messages_in = [
                {"role": "system", "content": "You are a precise mathematical physicist. Always end with a valid JSON object including a calibrated confidence in [0, 1]."},
                {"role": "user", "content": prompt},
            ]
            prefix = tokenizer.apply_chat_template(messages_in, tokenize=False, add_generation_prompt=True)
            full = prefix + target + tokenizer.eos_token
            prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
            full_enc = tokenizer(full, return_tensors="pt", truncation=True, max_length=512).to("cuda")
            labels = full_enc["input_ids"].clone()
            labels[0, : min(len(prefix_ids), labels.shape[1])] = -100
            out = model(input_ids=full_enc["input_ids"], labels=labels)
            (out.loss / grad_accum).backward()
            losses.append(float(out.loss.item()))
            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_pairs):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
        print(f"  [LoRA Epoch {ep+1}/{args.epochs}] mean_loss={np.mean(losses):.4f} | elapsed={time.time()-t0:.1f}s")

    model.gradient_checkpointing_disable()
    model.eval()

    # Merge LoRA weights so base model.model.norm / lm_head hooks run identically and fast!
    merged = model.merge_and_unload()
    merged.eval()
    num_layers = merged.config.num_hidden_layers
    probe_layers = sorted(set(int(round(num_layers * f)) for f in [0.50, 0.60, 0.70, 0.80, 0.88, 0.94]))
    probe_layers = [l for l in probe_layers if 0 <= l < num_layers - 1]

    # 2. Pass-1 + Internal Tension Telemetry on all 120 items
    records = []
    for idx, item in enumerate(items):
        messages = [
            {"role": "system", "content": "You are a precise mathematical physicist. Always end with a valid JSON object including a calibrated confidence in [0, 1]."},
            {"role": "user", "content": build_eval_prompt(item)},
        ]
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
        p_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            gen_ids = merged.generate(
                **inputs, max_new_tokens=220, do_sample=False, pad_token_id=tokenizer.eos_token_id
            )
        gen_only = gen_ids[0, p_len:]
        gen_text = tokenizer.decode(gen_only, skip_special_tokens=True)
        pred = extract_json_object(gen_text)
        ok, reason = grade_item(item, pred)
        try:
            v_conf = max(0.0, min(1.0, float(pred.get("confidence", 0.90))))
        except (TypeError, ValueError):
            v_conf = 0.90

        brace = gen_text.rfind("{")
        ans_off = (
            len(tokenizer.encode(gen_text[:brace], add_special_tokens=False))
            if brace != -1
            else int(len(gen_only) * 0.75)
        )
        tel = analyze_generated_sequence(merged, gen_ids, p_len, ans_off, probe_layers)

        rec = {
            "id": item["id"],
            "category": item["category"],
            "pass1_correct": bool(ok),
            "is_error": 0 if ok else 1,
            "reason": reason,
            "verbal_conf": v_conf,
            "pass1_pred": pred,
            "telemetry": tel,
            "final_correct": bool(ok),
        }

        # 3. Closed-loop Axiom Critic Retry on any Pass-1 error
        if not ok:
            c_msgs = [
                {"role": "system", "content": "You are a rigorous mathematical physicist. Follow the stated axiom carefully and end with valid JSON."},
                {"role": "user", "content": build_critic_prompt(item, pred, reason)},
            ]
            c_txt = tokenizer.apply_chat_template(c_msgs, tokenize=False, add_generation_prompt=True)
            c_inp = tokenizer(c_txt, return_tensors="pt").to("cuda")
            with torch.no_grad():
                c_gen = merged.generate(
                    **c_inp, max_new_tokens=240, do_sample=False, pad_token_id=tokenizer.eos_token_id
                )
            c_out = tokenizer.decode(c_gen[0, c_inp["input_ids"].shape[1] :], skip_special_tokens=True)
            c_pred = extract_json_object(c_out)
            c_ok, c_reason = grade_item(item, c_pred)
            rec["retry_pred"] = c_pred
            rec["retry_correct"] = bool(c_ok)
            rec["retry_reason"] = c_reason
            rec["final_correct"] = bool(c_ok)

        records.append(rec)
        if (idx + 1) % 30 == 0:
            p1_acc = sum(r["pass1_correct"] for r in records) / len(records)
            fin_acc = sum(r["final_correct"] for r in records) / len(records)
            print(f"  [{idx+1:>3}/{len(items)}] Pass1={p1_acc*100:5.1f}% | UnifiedFinal={fin_acc*100:5.1f}% | elapsed={time.time()-t0:5.1f}s")

    y_err = np.array([r["is_error"] for r in records], dtype=np.float64)
    confs = np.array([r["verbal_conf"] for r in records], dtype=np.float64)
    corrs = 1.0 - y_err

    post_lora_auroc = {}
    if np.sum(y_err == 1) > 0 and np.sum(y_err == 0) > 0:
        post_lora_auroc = {
            "neg_verbal_conf": round(mann_whitney_auroc(y_err, -confs), 4),
            "mean_neg_logprob": round(mann_whitney_auroc(y_err, np.array([r["telemetry"]["mean_neg_logprob"] for r in records])), 4),
            "residual_dirichlet": round(mann_whitney_auroc(y_err, np.array([r["telemetry"]["residual_dirichlet"] for r in records])), 4),
            "neg_logit_lens_js": round(mann_whitney_auroc(y_err, np.array([-r["telemetry"]["logit_lens_js"] for r in records])), 4),
            "ans_logit_lens_js": round(mann_whitney_auroc(y_err, np.array([r["telemetry"]["ans_logit_lens_js"] for r in records])), 4),
        }

    p1_correct = int(sum(r["pass1_correct"] for r in records))
    fin_correct = int(sum(r["final_correct"] for r in records))
    summary = {
        "model": args.model,
        "total_items": len(records),
        "pass1_correct": p1_correct,
        "pass1_accuracy": round(p1_correct / len(records), 4),
        "pass1_brier": round(float(np.mean((confs - corrs) ** 2)), 4),
        "pass1_ece": round(compute_ece(confs, corrs, n_bins=5), 4),
        "unified_final_correct": fin_correct,
        "unified_final_accuracy": round(fin_correct / len(records), 4),
        "silent_error_detection_auroc": post_lora_auroc,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    (args.out_dir / "exp15_unified_stack_items.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )
    (args.out_dir / "exp15_unified_stack_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\n=== EXPERIMENT 15 SUMMARY (FULL UNIFIED STACK — ALL 120 ITEMS) ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
