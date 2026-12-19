#!/usr/bin/env python3
"""
Experiment 14: Multi-Layer Causal Steering Sweep & Distributed Cortical Steering.

Extends Experiment 10 (where Layer-18 steering at alpha=+4.0 lifted gauge_phase_single
from 23.3% -> 33.3% with zero weight updates):
  1. Sweeps single-layer steering at alpha=+4.0 across 5 depths: L10, L14, L18, L22, L25.
  2. Tests distributed multi-layer steering (injecting alpha=+2.0 simultaneously across
     layers [14, 18, 22] and [12, 16, 20, 24], mimicking distributed cortical feedback).
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "benchmarks"))
sys.path.insert(0, str(EXP_ROOT / "exp1_tension_probe"))
sys.path.insert(0, str(EXP_ROOT / "exp10_causal_steering"))

from evaluate_bench import grade_item, load_jsonl  # noqa: E402
from run_exp1 import analyze_generated_sequence, build_prompt, extract_json_object  # noqa: E402
from run_exp10 import extract_steering_vector  # noqa: E402


@torch.no_grad()
def eval_multi_layer_steering(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    items: List[Dict[str, Any]],
    layer_vecs: Dict[int, np.ndarray],
    alpha_per_layer: float,
    probe_layers: List[int],
    label: str,
) -> Dict[str, Any]:
    handles = []
    for l_idx, vec in layer_vecs.items():
        if abs(alpha_per_layer) <= 1e-9:
            continue
        steer_t = torch.tensor(vec * alpha_per_layer, dtype=torch.bfloat16, device="cuda")

        def make_hook(st):
            def hook_fn(_m, _i, out):
                if isinstance(out, tuple):
                    return (out[0] + st,) + out[1:]
                return out + st
            return hook_fn

        handles.append(model.model.layers[l_idx].register_forward_hook(make_hook(steer_t)))

    correct = 0
    parsed = 0
    ans_res_dirs = []
    try:
        for item in items:
            messages = [
                {"role": "system", "content": "You are a precise mathematical physicist. Always end with a valid JSON object."},
                {"role": "user", "content": build_prompt(item)},
            ]
            prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
            p_len = inputs["input_ids"].shape[1]
            gen_ids = model.generate(
                **inputs, max_new_tokens=200, do_sample=False, pad_token_id=tokenizer.eos_token_id
            )
            gen_only = gen_ids[0, p_len:]
            gen_text = tokenizer.decode(gen_only, skip_special_tokens=True)
            pred = extract_json_object(gen_text)
            if pred:
                parsed += 1
            ok, _ = grade_item(item, pred)
            if ok:
                correct += 1
            brace = gen_text.rfind("{")
            ans_off = (
                len(tokenizer.encode(gen_text[:brace], add_special_tokens=False))
                if brace != -1
                else int(len(gen_only) * 0.75)
            )
            tel = analyze_generated_sequence(model, gen_ids, p_len, ans_off, probe_layers)
            ans_res_dirs.append(tel["ans_residual_dirichlet"])
    finally:
        for h in handles:
            h.remove()

    acc = correct / len(items)
    res = {
        "label": label,
        "layers": sorted(layer_vecs.keys()),
        "alpha_per_layer": alpha_per_layer,
        "correct": correct,
        "total": len(items),
        "accuracy": round(acc, 4),
        "parsed_json": parsed,
        "mean_ans_res_dir": round(float(np.mean(ans_res_dirs)), 5),
    }
    print(
        f"  [{label:<22}] layers={str(res['layers']):<16} alpha={alpha_per_layer:+4.1f} | "
        f"Acc={acc*100:5.1f}% ({correct:>2}/{len(items)}) | ansResDir={res['mean_ans_res_dir']:.4f}"
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 14: Multi-Layer & Distributed Causal Steering")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--bench", type=Path, default=EXP_ROOT / "benchmarks" / "sheaf_gauge_calibrated_v1.jsonl")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    items = [r for r in load_jsonl(args.bench) if r["category"] == "gauge_phase_single"]
    t0 = time.time()
    print(f"[Exp 14] Loading {args.model} (bfloat16) for multi-layer steering sweep...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    num_layers = model.config.num_hidden_layers
    probe_layers = sorted(set(int(round(num_layers * f)) for f in [0.50, 0.60, 0.70, 0.80, 0.88, 0.94]))
    probe_layers = [l for l in probe_layers if 0 <= l < num_layers - 1]

    candidate_layers = [10, 12, 14, 16, 18, 20, 22, 24, 25]
    vecs = {l: extract_steering_vector(model, tokenizer, l) for l in candidate_layers}

    configs = [
        ("baseline", {}, 0.0),
        ("single_L10_a4", {10: vecs[10]}, 4.0),
        ("single_L14_a4", {14: vecs[14]}, 4.0),
        ("single_L18_a4", {18: vecs[18]}, 4.0),
        ("single_L22_a4", {22: vecs[22]}, 4.0),
        ("single_L25_a4", {25: vecs[25]}, 4.0),
        ("dist_14_18_22_a2", {14: vecs[14], 18: vecs[18], 22: vecs[22]}, 2.0),
        ("dist_12_16_20_24_a1.5", {12: vecs[12], 16: vecs[16], 20: vecs[20], 24: vecs[24]}, 1.5),
    ]

    results = []
    for label, lmap, alpha in configs:
        results.append(eval_multi_layer_steering(model, tokenizer, items, lmap, alpha, probe_layers, label))

    summary = {
        "model": args.model,
        "elapsed_sec": round(time.time() - t0, 1),
        "conditions": results,
    }
    out_path = args.out_dir / "exp14_multilayer_steering_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Exp 14] Completed in {summary['elapsed_sec']}s -> {out_path}")


if __name__ == "__main__":
    main()
