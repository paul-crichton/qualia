#!/usr/bin/env python3
"""
Experiment 1: Activation-Space Tension Monitor (E(x) Telemetry) on SheafMind Benchmark.

Evaluates Qwen/Qwen2.5-7B-Instruct (bfloat16) on experiments/benchmarks/sheaf_gauge_bench_v1.jsonl
(120 novel, machine-verifiable discrete gauge & spectral-graph problems).

Compares:
  - Surface Baselines: mean_neg_logprob, max_neg_logprob, mean_surface_entropy
  - Internal Sheaf/Dirichlet Tension Signals (via forward hooks on mid-to-late layers):
      1. logit_lens_js:      Mean Jensen-Shannon divergence between intermediate logit-lens
                             distributions and final-layer output distribution.
      2. residual_dirichlet: Mean discrete angular Dirichlet energy along mid-to-late
                             residual stream sum_l || h_hat^(l+1) - h_hat^(l) ||^2.
      3. layer_flip_rate:    Fraction of probed mid-to-late layers whose top-1 logit-lens
                             prediction disagrees with the final emitted token.

Outputs per-item telemetry JSONL + summary AUROC & tension-gated compute report JSON.
"""

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

# Import exact benchmark grader from sibling directory
BENCH_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
sys.path.insert(0, str(BENCH_DIR))
from evaluate_bench import grade_item, load_jsonl  # noqa: E402


SCHEMA_HINTS = {
    "frustrated_cycle_floor": '{"curvature": <float>, "lambda0": <float>}',
    "gauge_invariance_transform": '{"transformedPhases": [<float>, <float>, <float>, <float>], "curvature": <float>}',
    "dirichlet_energy": '{"dirichletEnergy": <float>}',
    "spectral_fission_threshold": '{"isolationRatio": <float>, "classification": "UNIFIED" or "FISSION"}',
    "gauge_phase_single": '{"k": <int in (-4, 4]>}',
    "holonomy_exact": '{"curvature": <int in {0, 1, 2}>}',
    "topology_flatness": '{"betti1": <int>, "always_flat": <true or false>}',
    "fission_binary": '{"classification": "FISSION" or "UNIFIED"}',
}


def build_prompt(item: Dict[str, Any]) -> str:
    schema = SCHEMA_HINTS[item["category"]]
    return (
        "Solve the problem below. Keep scratchpad arithmetic extremely brief "
        "(at most 4 short plain-text lines, NO LaTeX formatting), then immediately output "
        f"a single valid JSON object matching: {schema}\n\n"
        f"Problem:\n{item['prompt']}\n\n"
        "Brief calculation + JSON:"
    )


def extract_json_object(text: str) -> Dict[str, Any]:
    """Extract the last valid JSON object from model output."""
    # Prefer fenced ```json ... ``` blocks first
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    for cand in reversed(fenced):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # Fallback: find balanced {...} substrings from the end
    end_positions = [m.start() for m in re.finditer(r"\}", text)]
    start_positions = [m.start() for m in re.finditer(r"\{", text)]
    for end_pos in reversed(end_positions):
        for start_pos in reversed(start_positions):
            if start_pos < end_pos:
                cand = text[start_pos : end_pos + 1]
                try:
                    obj = json.loads(cand)
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    continue
    return {}


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """Jensen-Shannon divergence (base e) between two probability distributions along dim=-1."""
    m = 0.5 * (p + q)
    kl_pm = torch.sum(p * (torch.log(p.clamp_min(eps)) - torch.log(m.clamp_min(eps))), dim=-1)
    kl_qm = torch.sum(q * (torch.log(q.clamp_min(eps)) - torch.log(m.clamp_min(eps))), dim=-1)
    return 0.5 * (kl_pm + kl_qm)


@torch.no_grad()
def analyze_generated_sequence(
    model: AutoModelForCausalLM,
    full_ids: torch.Tensor,  # [1, prompt_len + gen_len]
    prompt_len: int,
    answer_start_offset: int,
    probe_layers: List[int],
) -> Dict[str, float]:
    """
    Single teacher-forced forward pass over [prompt + generated] with output_hidden_states=True.
    Computes both surface uncertainty baselines and internal activation-space tension metrics
    over all generated tokens AND specifically over the final JSON answer span.
    """
    out = model(input_ids=full_ids, output_hidden_states=True, use_cache=False)
    # logits at position t predict token t+1
    # Generated tokens occupy indices [prompt_len .. total_len - 1],
    # predicted by logits at positions [prompt_len - 1 .. total_len - 2].
    total_len = full_ids.shape[1]
    gen_len = total_len - prompt_len
    if gen_len <= 1:
        return {
            "mean_neg_logprob": 0.0,
            "max_neg_logprob": 0.0,
            "mean_surface_entropy": 0.0,
            "logit_lens_js": 0.0,
            "residual_dirichlet": 0.0,
            "layer_flip_rate": 0.0,
            "ans_neg_logprob": 0.0,
            "ans_logit_lens_js": 0.0,
            "ans_residual_dirichlet": 0.0,
            "ans_layer_flip_rate": 0.0,
        }

    pred_slice = slice(prompt_len - 1, total_len - 1)
    target_tokens = full_ids[0, prompt_len:total_len]  # [gen_len]

    # Final-layer logits & probabilities
    final_logits = out.logits[0, pred_slice, :].float()  # [gen_len, vocab]
    final_log_probs = F.log_softmax(final_logits, dim=-1)
    final_probs = final_log_probs.exp()
    final_top1 = final_logits.argmax(dim=-1)  # [gen_len]

    # Surface baselines
    tok_nll = -final_log_probs.gather(1, target_tokens.unsqueeze(1)).squeeze(1)  # [gen_len]
    surf_ent = -(final_probs * final_log_probs).sum(dim=-1)  # [gen_len]

    # Top-K support of final_probs for fast, exact-tail JS divergence across layers
    # (exact over top-256 + residual mass bin so VRAM stays tiny)
    top_k = 256
    top_vals, top_idx = torch.topk(final_probs, k=top_k, dim=-1)  # [gen_len, K]
    rem_final = (1.0 - top_vals.sum(dim=-1, keepdim=True)).clamp_min(1e-9)
    p_final_comp = torch.cat([top_vals, rem_final], dim=-1)  # [gen_len, K+1]

    # hidden_states[0] is embeddings; hidden_states[l+1] is output of layer l
    hidden_states = out.hidden_states
    norm_fn = model.model.norm
    lm_head = model.lm_head

    # Compute logit-lens JS divergence and flip rate across probed mid-to-late layers
    js_per_layer = []
    flip_per_layer = []
    for l_idx in probe_layers:
        h_l = hidden_states[l_idx + 1][0, pred_slice, :]  # [gen_len, d_model]
        logits_l = lm_head(norm_fn(h_l)).float()  # [gen_len, vocab]
        probs_l = F.softmax(logits_l, dim=-1)
        top1_l = logits_l.argmax(dim=-1)

        flip_per_layer.append((top1_l != final_top1).float())

        p_l_top = probs_l.gather(1, top_idx)
        rem_l = (1.0 - p_l_top.sum(dim=-1, keepdim=True)).clamp_min(1e-9)
        p_l_comp = torch.cat([p_l_top, rem_l], dim=-1)
        js_per_layer.append(js_divergence(p_l_comp, p_final_comp))

    js_tok = torch.stack(js_per_layer, dim=0).mean(dim=0)  # [gen_len]
    flip_tok = torch.stack(flip_per_layer, dim=0).mean(dim=0)  # [gen_len]

    # Discrete angular Dirichlet energy along mid-to-late residual stream
    start_l = probe_layers[0]
    end_l = len(hidden_states) - 2  # last transformer layer index
    dirichlet_tok = torch.zeros(gen_len, device=full_ids.device, dtype=torch.float32)
    prev_h = F.normalize(hidden_states[start_l + 1][0, pred_slice, :].float(), dim=-1)
    for l_idx in range(start_l + 1, end_l + 1):
        curr_h = F.normalize(hidden_states[l_idx + 1][0, pred_slice, :].float(), dim=-1)
        dirichlet_tok += (curr_h - prev_h).pow(2).sum(dim=-1)
        prev_h = curr_h
    dirichlet_tok /= max(1, end_l - start_l)

    # Answer span slice (fallback to last 25% of tokens if JSON start wasn't located)
    ans_start = max(0, min(gen_len - 1, answer_start_offset))
    ans_slice = slice(ans_start, gen_len)

    return {
        "mean_neg_logprob": float(tok_nll.mean().item()),
        "max_neg_logprob": float(tok_nll.max().item()),
        "mean_surface_entropy": float(surf_ent.mean().item()),
        "logit_lens_js": float(js_tok.mean().item()),
        "residual_dirichlet": float(dirichlet_tok.mean().item()),
        "layer_flip_rate": float(flip_tok.mean().item()),
        "ans_neg_logprob": float(tok_nll[ans_slice].mean().item()),
        "ans_logit_lens_js": float(js_tok[ans_slice].mean().item()),
        "ans_residual_dirichlet": float(dirichlet_tok[ans_slice].mean().item()),
        "ans_layer_flip_rate": float(flip_tok[ans_slice].mean().item()),
    }


def safe_auroc(y_true: List[int], scores: List[float]) -> Optional[float]:
    if len(set(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, scores))


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1: Activation-Space Tension Monitor")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--bench", type=Path, default=BENCH_DIR / "sheaf_gauge_bench_v1.jsonl")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--per-category", type=int, default=15)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_bench = load_jsonl(args.bench)
    # Stratified selection: args.per_category items from each category
    by_c: Dict[str, List[Dict[str, Any]]] = {}
    for row in all_bench:
        by_c.setdefault(row["category"], []).append(row)
    bench: List[Dict[str, Any]] = []
    for cat in sorted(by_c.keys()):
        bench.extend(by_c[cat][: args.per_category])

    print(f"[Exp 1] Loading {args.model} on CUDA (bfloat16) | items={len(bench)} ({args.per_category}/cat)...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    num_layers = model.config.num_hidden_layers
    # Probe 6 evenly spaced mid-to-late layers (excluding final layer itself)
    probe_layers = sorted(
        set(
            int(round(num_layers * frac))
            for frac in [0.50, 0.60, 0.70, 0.80, 0.88, 0.94]
        )
    )
    probe_layers = [l for l in probe_layers if 0 <= l < num_layers - 1]
    print(f"[Exp 1] Loaded in {time.time() - t0:.1f}s | layers={num_layers} | probe_layers={probe_layers}")

    records: List[Dict[str, Any]] = []
    per_item_path = args.out_dir / "exp1_qwen25_7b_items.jsonl"

    t_start = time.time()
    with per_item_path.open("w", encoding="utf-8") as fout:
        for idx, item in enumerate(bench):
            messages = [
                {"role": "system", "content": "You are a precise mathematical physicist. Always end with a valid JSON object."},
                {"role": "user", "content": build_prompt(item)},
            ]
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
            prompt_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )

            gen_only_ids = gen_ids[0, prompt_len:]
            gen_text = tokenizer.decode(gen_only_ids, skip_special_tokens=True)
            pred_obj = extract_json_object(gen_text)
            ok, reason = grade_item(item, pred_obj)

            # Locate start of final JSON block in generated token space
            brace_char = gen_text.rfind("{")
            if brace_char != -1:
                prefix_tokens = tokenizer.encode(gen_text[:brace_char], add_special_tokens=False)
                ans_offset = len(prefix_tokens)
            else:
                ans_offset = int(len(gen_only_ids) * 0.75)

            telemetry = analyze_generated_sequence(
                model=model,
                full_ids=gen_ids,
                prompt_len=prompt_len,
                answer_start_offset=ans_offset,
                probe_layers=probe_layers,
            )

            rec = {
                "id": item["id"],
                "category": item["category"],
                "correct": bool(ok),
                "is_error": 0 if ok else 1,
                "reason": reason,
                "gen_tokens": int(len(gen_only_ids)),
                "parsed_json": bool(pred_obj),
                "prediction": pred_obj,
                "ground_truth": item["ground_truth"],
                "gen_text_tail": gen_text[-400:],
                "telemetry": telemetry,
            }
            records.append(rec)
            fout.write(json.dumps(rec) + "\n")
            fout.flush()

            if (idx + 1) % 10 == 0 or idx + 1 == len(bench):
                acc = sum(r["correct"] for r in records) / len(records)
                elapsed = time.time() - t_start
                print(
                    f"  [{idx + 1:>3}/{len(bench)}] acc={acc * 100:5.1f}% | "
                    f"elapsed={elapsed:5.1f}s | last={item['id']} ({'OK' if ok else 'ERR'})"
                )

    # Aggregate metrics & AUROC
    y_err = [r["is_error"] for r in records]
    metric_names = list(records[0]["telemetry"].keys())
    aurocs: Dict[str, Optional[float]] = {}
    for m in metric_names:
        vals = [r["telemetry"][m] for r in records]
        aurocs[m] = safe_auroc(y_err, vals)

    # Per-category breakdown
    by_cat: Dict[str, Dict[str, Any]] = {}
    for cat in sorted(set(r["category"] for r in records)):
        sub = [r for r in records if r["category"] == cat]
        sub_err = [r["is_error"] for r in sub]
        by_cat[cat] = {
            "count": len(sub),
            "correct": sum(r["correct"] for r in sub),
            "accuracy": sum(r["correct"] for r in sub) / len(sub),
            "auroc_mean_nll": safe_auroc(sub_err, [r["telemetry"]["mean_neg_logprob"] for r in sub]),
            "auroc_logit_lens_js": safe_auroc(sub_err, [r["telemetry"]["logit_lens_js"] for r in sub]),
            "auroc_residual_dirichlet": safe_auroc(sub_err, [r["telemetry"]["residual_dirichlet"] for r in sub]),
            "auroc_ans_logit_lens_js": safe_auroc(sub_err, [r["telemetry"]["ans_logit_lens_js"] for r in sub]),
        }

    # Tension-gated compute simulation: catch rate in top-30% highest-score items
    k_gate = max(1, int(round(0.30 * len(records))))
    total_errors = sum(y_err)
    gate_catch: Dict[str, float] = {}
    for m in ["mean_neg_logprob", "mean_surface_entropy", "logit_lens_js", "residual_dirichlet", "ans_logit_lens_js", "ans_residual_dirichlet"]:
        ranked = sorted(records, key=lambda r: r["telemetry"][m], reverse=True)
        caught = sum(r["is_error"] for r in ranked[:k_gate])
        gate_catch[m] = caught / max(1, total_errors)

    summary = {
        "model": args.model,
        "total_items": len(records),
        "total_correct": sum(r["correct"] for r in records),
        "overall_accuracy": sum(r["correct"] for r in records) / len(records),
        "probe_layers": probe_layers,
        "auroc_error_prediction": aurocs,
        "top30pct_error_catch_rate": gate_catch,
        "by_category": by_cat,
    }

    summary_path = args.out_dir / "exp1_qwen25_7b_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== EXPERIMENT 1 SUMMARY ===")
    print(f"Overall Accuracy: {summary['total_correct']}/{summary['total_items']} ({summary['overall_accuracy'] * 100:.1f}%)")
    print("\nError-Prediction AUROC (higher = better error detector):")
    for m, val in aurocs.items():
        s = f"{val:.4f}" if val is not None else "N/A"
        print(f"  {m:<26} AUROC = {s}")
    print("\nTop-30% Tension-Gated Error Catch Rate:")
    for m, val in gate_catch.items():
        print(f"  {m:<26} catch = {val * 100:5.1f}%")
    print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()
