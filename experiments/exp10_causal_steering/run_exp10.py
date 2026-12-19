#!/usr/bin/env python3
"""
Experiment 10: Causal Activation Steering to Break Premature Representation Collapse.

In Experiment 1, Qwen/Qwen2.5-7B-Instruct scored only 23.3% (7/30) on gauge_phase_single,
exhibiting premature representation collapse (low answer-span residual Dirichlet energy)
caused by a systematic sign flip (phi_u - phi_v instead of phi_v - phi_u).

Here we test a ZERO-WEIGHT-UPDATE causal intervention at Layer 18:
  1. Extract a unit-norm contrastive steering vector v_steer = mean(h_pos) - mean(h_neg)
     encoding the exact gauge-covariance sign rule theta' = theta + phi_v - phi_u.
  2. Construct a norm-matched random orthogonal control vector v_rand.
  3. Sweep steering scales alpha in [0.0, 4.0, 8.0, 12.0, -8.0] + random control (+8.0)
     across all 30 gauge_phase_single items with IDENTICAL prompts.
  4. Measure both Accuracy and answer-span residual Dirichlet energy (ans_residual_dirichlet)
     to test whether L18 steering causally breaks collapse and improves accuracy.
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

from evaluate_bench import grade_item, load_jsonl  # noqa: E402
from run_exp1 import analyze_generated_sequence, build_prompt, extract_json_object  # noqa: E402

POS_CONTRAST = [
    "For U'_{u->v} = g_v * U_{u->v} * g_u^dagger, the phase transforms as theta' = theta + phi_v - phi_u (add target phi_v, subtract source phi_u).",
    "To compute the gauge-transformed edge phase on (u -> v), always ADD phi_v and SUBTRACT phi_u: k_new = k + k_v - k_u.",
    "Because g_u^dagger = exp(-i*phi_u) has a minus sign and g_v = exp(+i*phi_v) has a plus sign, theta' = theta + phi_v - phi_u.",
    "Target node v contributes +phi_v and source node u contributes -phi_u under local U(1) gauge covariance.",
    "Remember the exact sign rule: U'_{u->v} = g_v U g_u^dagger implies phase_new = phase_old + phi_v - phi_u, wrapped mod 8 into (-4, 4].",
    "In discrete gauge theory, transporting from u to v transforms by left-multiplying g_v (+phi_v) and right-multiplying g_u^dagger (-phi_u).",
]

NEG_CONTRAST = [
    "For U'_{u->v} = g_v * U_{u->v} * g_u^dagger, the phase transforms as theta' = theta + phi_u - phi_v (add source phi_u, subtract target phi_v).",
    "To compute the gauge-transformed edge phase on (u -> v), always ADD phi_u and SUBTRACT phi_v: k_new = k + k_u - k_v.",
    "Because g_v^dagger has a minus sign and g_u has a plus sign, theta' = theta + phi_u - phi_v.",
    "Source node u contributes +phi_u and target node v contributes -phi_v under local U(1) gauge covariance.",
    "Remember the sign rule: phase_new = phase_old + phi_u - phi_v, wrapped mod 8 into (-4, 4].",
    "In discrete gauge theory, transporting from u to v adds phi_u and subtracts phi_v.",
]


@torch.no_grad()
def extract_steering_vector(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    layer_idx: int,
) -> np.ndarray:
    def mean_vec(texts: List[str]) -> np.ndarray:
        vs = []
        for txt in texts:
            inp = tokenizer(txt, return_tensors="pt").to("cuda")
            out = model(**inp, output_hidden_states=True, use_cache=False)
            # Average over last 8 tokens to capture the full rule representation
            h = out.hidden_states[layer_idx + 1][0, -8:, :].float().mean(dim=0).cpu().numpy()
            vs.append(h)
        return np.mean(vs, axis=0)

    diff = mean_vec(POS_CONTRAST) - mean_vec(NEG_CONTRAST)
    return diff / (np.linalg.norm(diff) + 1e-12)


@torch.no_grad()
def eval_condition(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    items: List[Dict[str, Any]],
    layer_idx: int,
    steer_vec: np.ndarray,
    alpha: float,
    probe_layers: List[int],
    label: str,
) -> Dict[str, Any]:
    steer_t = (
        torch.tensor(steer_vec * alpha, dtype=torch.bfloat16, device="cuda")
        if abs(alpha) > 1e-9
        else None
    )

    def hook_fn(_mod, _inp, out):
        if steer_t is None:
            return out
        if isinstance(out, tuple):
            h = out[0] + steer_t
            return (h,) + out[1:]
        return out + steer_t

    handle = model.model.layers[layer_idx].register_forward_hook(hook_fn)
    correct = 0
    parsed = 0
    ans_res_dirs: List[float] = []
    res_dirs: List[float] = []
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
                **inputs,
                max_new_tokens=200,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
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
            res_dirs.append(tel["residual_dirichlet"])
            ans_res_dirs.append(tel["ans_residual_dirichlet"])
    finally:
        handle.remove()

    acc = correct / len(items)
    res = {
        "label": label,
        "alpha": alpha,
        "correct": correct,
        "total": len(items),
        "accuracy": round(acc, 4),
        "parsed_json": parsed,
        "mean_res_dir": round(float(np.mean(res_dirs)), 5),
        "mean_ans_res_dir": round(float(np.mean(ans_res_dirs)), 5),
    }
    print(
        f"  [{label:<20}] alpha={alpha:+5.1f} | Acc={acc*100:5.1f}% ({correct:>2}/{len(items)}) | "
        f"parsed={parsed:>2}/{len(items)} | resDir={res['mean_res_dir']:.4f} | ansResDir={res['mean_ans_res_dir']:.4f}"
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 10: Causal L18 Activation Steering")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--bench", type=Path, default=EXP_ROOT / "benchmarks" / "sheaf_gauge_calibrated_v1.jsonl")
    parser.add_argument("--layer", type=int, default=18)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    items = [r for r in load_jsonl(args.bench) if r["category"] == "gauge_phase_single"]
    t0 = time.time()
    print(f"[Exp 10] Loading {args.model} (bfloat16) for L{args.layer} causal steering on {len(items)} gauge_phase_single items...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    num_layers = model.config.num_hidden_layers
    probe_layers = sorted(set(int(round(num_layers * f)) for f in [0.50, 0.60, 0.70, 0.80, 0.88, 0.94]))
    probe_layers = [l for l in probe_layers if 0 <= l < num_layers - 1]

    v_steer = extract_steering_vector(model, tokenizer, args.layer)
    # Norm-matched random orthogonal control
    rng = np.random.default_rng(1010)
    v_rand = rng.standard_normal(v_steer.shape)
    v_rand = v_rand - np.dot(v_rand, v_steer) * v_steer
    v_rand = v_rand / (np.linalg.norm(v_rand) + 1e-12)

    conditions = [
        ("baseline_clean", v_steer, 0.0),
        ("steer_pos_4", v_steer, 4.0),
        ("steer_pos_8", v_steer, 8.0),
        ("steer_pos_12", v_steer, 12.0),
        ("steer_neg_8", v_steer, -8.0),
        ("random_ortho_8", v_rand, 8.0),
    ]

    results = []
    for label, vec, alpha in conditions:
        results.append(eval_condition(model, tokenizer, items, args.layer, vec, alpha, probe_layers, label))

    summary = {
        "model": args.model,
        "steer_layer": args.layer,
        "elapsed_sec": round(time.time() - t0, 1),
        "conditions": results,
    }
    out_path = args.out_dir / "exp10_causal_steering_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Exp 10] Completed in {summary['elapsed_sec']}s -> {out_path}")


if __name__ == "__main__":
    main()
