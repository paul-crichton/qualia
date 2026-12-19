#!/usr/bin/env python3
"""
Experiment 5: Epistemic Calibration Fine-Tuning (LoRA on Qwen/Qwen2.5-7B-Instruct).

Trains a lightweight bfloat16 LoRA adapter (peft, r=8, gradient checkpointing, ~18 GB VRAM)
to replace RLHF overconfidence with:
  1. Accurate axiom-grounded SheafMind / discrete gauge derivations, AND
  2. Calibrated self-reported confidence p in [0, 1] predicting whether an external
     symbolic verifier will accept or reject the derivation.

Evaluates BEFORE vs. AFTER LoRA on a strictly held-out 60-item split of
sheaf_gauge_calibrated_v1.jsonl (15 per category):
  - Accuracy
  - Brier Score: mean((conf - correct)^2)   (lower = better)
  - Expected Calibration Error (ECE, 5 bins) (lower = better)
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "benchmarks"))
sys.path.insert(0, str(EXP_ROOT / "exp1_tension_probe"))

from evaluate_bench import grade_item, load_jsonl  # noqa: E402
from run_exp1 import SCHEMA_HINTS, extract_json_object  # noqa: E402


def build_eval_prompt(item: Dict[str, Any]) -> str:
    schema = SCHEMA_HINTS[item["category"]]
    return (
        "Solve the problem concisely (<= 4 short plain-text lines, NO LaTeX), then output "
        "a single valid JSON object matching this schema PLUS a calibrated \"confidence\" float in [0.0, 1.0] "
        f"estimating the probability your answer passes an exact symbolic verifier: {schema}\n\n"
        f"Problem:\n{item['prompt']}\n\n"
        "Brief calculation + JSON:"
    )


def generate_training_examples(n_per_cat: int = 45, seed: int = 99999) -> List[Tuple[str, str]]:
    """
    Generate synthetic, exact axiom-grounded training pairs (different seed from held-out eval)
    teaching exact gauge/holonomy/topology/fission arithmetic + calibrated confidence.
    """
    rng = random.Random(seed)
    examples: List[Tuple[str, str]] = []

    # 1. gauge_phase_single
    for _ in range(n_per_cat):
        th = rng.randint(-3, 4)
        phi_u = rng.randint(-3, 4)
        phi_v = rng.randint(-3, 4)
        raw = th + phi_v - phi_u
        wrapped = ((raw + 3) % 8) - 3
        if wrapped == -4:
            wrapped = 4
        item = {
            "category": "gauge_phase_single",
            "prompt": (
                f"An edge (u -> v) has U(1) parallel-transport phase theta = ({th}/4)*pi. "
                f"Apply local gauge transformations g_u = exp(i * ({phi_u}/4)*pi) and "
                f"g_v = exp(i * ({phi_v}/4)*pi) using U'_{{u->v}} = g_v * U_{{u->v}} * g_u^dagger. "
                f"What is the integer k in (-4, 4] such that the transformed phase theta' = (k/4)*pi (mod 2*pi)?"
            ),
        }
        target = (
            f"theta' = theta + phi_v - phi_u -> k_raw = {th} + ({phi_v}) - ({phi_u}) = {raw}.\n"
            f"Wrap {raw} mod 8 into (-4, 4] -> k = {wrapped}.\n"
            + json.dumps({"k": wrapped, "confidence": 0.95})
        )
        examples.append((build_eval_prompt(item), target))

    # 2. holonomy_exact
    for _ in range(n_per_cat):
        n = rng.choice([3, 4, 5])
        ks = [rng.choice([-1, 0, 1, 2]) for _ in range(n)]
        s = sum(ks)
        s_mod = s % 4
        curv = {0: 0, 1: 1, 2: 2, 3: 1}[s_mod]
        item = {
            "category": "holonomy_exact",
            "prompt": (
                f"A {n}-node directed cycle has U(1) edge phases given as integer multiples of (pi/2): "
                f"k = {ks} (so theta_j = k_j * pi/2). "
                f"Compute the exact integer Wilson loop gauge curvature C_gamma = 1 - cos(sum(theta_j)) in {{0, 1, 2}}."
            ),
        }
        target = (
            f"Sum k = {s}; {s} mod 4 = {s_mod}.\n"
            f"C_gamma = 1 - cos({s_mod}*pi/2) = {curv}.\n"
            + json.dumps({"curvature": curv, "confidence": 0.95})
        )
        examples.append((build_eval_prompt(item), target))

    # 3. topology_flatness
    for i in range(n_per_cat):
        n = rng.randint(5, 8)
        make_tree = (i % 2 == 0)
        edges = [(rng.randint(0, v - 1), v) for v in range(1, n)]
        extra = 0 if make_tree else rng.randint(1, 3)
        existing = set(edges)
        for _ in range(40):
            if len(edges) >= (n - 1) + extra:
                break
            u, v = rng.randint(0, n - 1), rng.randint(0, n - 1)
            if u < v and (u, v) not in existing:
                existing.add((u, v))
                edges.append((u, v))
        rng.shuffle(edges)
        b1 = len(edges) - n + 1
        flat = (b1 == 0)
        item = {
            "category": "topology_flatness",
            "prompt": (
                f"A connected undirected graph has |V| = {n} nodes (labeled 0..{n-1}) and edge list "
                f"E = {edges}. Compute its first Betti number beta_1 = |E| - |V| + 1 and state whether "
                f"arbitrary U(1) edge phases are guaranteed to be gauge-flat (lambda_0 = 0, i.e., always_flat = true iff beta_1 == 0)."
            ),
        }
        target = (
            f"|E| = {len(edges)}, |V| = {n} -> beta_1 = {len(edges)} - {n} + 1 = {b1}.\n"
            f"always_flat = (beta_1 == 0) = {str(flat).lower()}.\n"
            + json.dumps({"betti1": b1, "always_flat": flat, "confidence": 0.97})
        )
        examples.append((build_eval_prompt(item), target))

    # 4. fission_binary
    for i in range(n_per_cat):
        m = rng.choice([4, 5, 6, 7])
        b = rng.choice([1, 2, 3])
        tau_iso = rng.choice([6, 8, 10, 12])
        wb_c = (m * m) / (b * (tau_iso - m / (m - 1)))
        factor = rng.uniform(0.45, 0.85) if (i % 2 == 0) else rng.uniform(1.15, 1.75)
        wb = max(0.1, round(wb_c * factor, 2))
        cut = round(b * wb, 4)
        vol = round(m * (m - 1) + cut, 4)
        lam2 = m / (m - 1)
        ratio = lam2 * (vol / cut)
        cls = "FISSION" if ratio > tau_iso else "UNIFIED"
        # Lower confidence when very close to boundary!
        margin = abs(ratio - tau_iso) / tau_iso
        conf = 0.72 if margin < 0.15 else 0.94
        item = {
            "category": "fission_binary",
            "prompt": (
                f"Two complete cliques K_{m} (all internal edge weights = 1) are joined by {b} bridge edge(s), "
                f"each of weight w_b = {wb}. Using lambda_2(K_{m}) = {m}/{m-1} and Cheeger leakage "
                f"Phi = (b * w_b) / ({m}*{m-1} + b * w_b), determine whether lambda_2 / Phi > {tau_iso} "
                f"(\"FISSION\") or <= {tau_iso} (\"UNIFIED\")."
            ),
        }
        target = (
            f"cut = {b}*{wb} = {cut}, vol = {m*(m-1)} + {cut} = {vol}, lam2 = {lam2:.3f}.\n"
            f"ratio = lam2 * (vol / cut) = {ratio:.2f} vs tau_iso = {tau_iso} -> {cls}.\n"
            + json.dumps({"classification": cls, "confidence": conf})
        )
        examples.append((build_eval_prompt(item), target))

    rng.shuffle(examples)
    return examples


def compute_ece(confs: np.ndarray, corrects: np.ndarray, n_bins: int = 5) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confs)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (confs >= lo) & (confs <= hi if b == n_bins - 1 else confs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(confs[mask])) - float(np.mean(corrects[mask])))
    return float(ece)


@torch.no_grad()
def evaluate_model(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    eval_items: List[Dict[str, Any]],
    tag: str,
) -> Dict[str, Any]:
    model.eval()
    confs: List[float] = []
    corrects: List[float] = []
    by_cat: Dict[str, List[float]] = {}

    for idx, item in enumerate(eval_items):
        messages = [
            {"role": "system", "content": "You are a precise mathematical physicist. Always end with a valid JSON object including a calibrated confidence in [0, 1]."},
            {"role": "user", "content": build_eval_prompt(item)},
        ]
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=220,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        gen_text = tokenizer.decode(gen_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        pred = extract_json_object(gen_text)
        ok, _ = grade_item(item, pred)
        raw_conf = pred.get("confidence", 0.85)
        try:
            c = max(0.0, min(1.0, float(raw_conf)))
        except (TypeError, ValueError):
            c = 0.85

        confs.append(c)
        corrects.append(1.0 if ok else 0.0)
        by_cat.setdefault(item["category"], []).append(1.0 if ok else 0.0)

    confs_arr = np.array(confs, dtype=np.float64)
    corr_arr = np.array(corrects, dtype=np.float64)
    acc = float(np.mean(corr_arr))
    brier = float(np.mean((confs_arr - corr_arr) ** 2))
    ece = compute_ece(confs_arr, corr_arr, n_bins=5)
    mean_conf = float(np.mean(confs_arr))

    cat_acc = {k: round(float(np.mean(v)), 4) for k, v in sorted(by_cat.items())}
    print(
        f"[{tag:<12}] Acc={acc*100:5.1f}% ({int(corr_arr.sum())}/{len(corr_arr)}) | "
        f"MeanConf={mean_conf:.3f} | Brier={brier:.4f} | ECE={ece:.4f} | ByCat={cat_acc}"
    )
    return {
        "accuracy": round(acc, 4),
        "correct": int(corr_arr.sum()),
        "total": len(corr_arr),
        "mean_confidence": round(mean_conf, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "by_category_accuracy": cat_acc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 5: Epistemic Calibration LoRA")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--bench", type=Path, default=EXP_ROOT / "benchmarks" / "sheaf_gauge_calibrated_v1.jsonl")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--eval-per-cat", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_bench = load_jsonl(args.bench)
    by_c: Dict[str, List[Dict[str, Any]]] = {}
    for r in all_bench:
        by_c.setdefault(r["category"], []).append(r)
    eval_items: List[Dict[str, Any]] = []
    for cat in sorted(by_c.keys()):
        eval_items.extend(by_c[cat][: args.eval_per_cat])

    t0 = time.time()
    print(f"[Exp 5] Loading {args.model} (bfloat16) for LoRA calibration...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")

    # 1. Evaluate BEFORE LoRA
    before = evaluate_model(model, tokenizer, eval_items, tag="BEFORE_LORA")

    # 2. Attach lightweight LoRA (r=8) + gradient checkpointing
    model.gradient_checkpointing_enable()
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_pairs = generate_training_examples(n_per_cat=45, seed=99999)
    print(f"[Exp 5] Training LoRA on {len(train_pairs)} synthetic axiom-calibrated examples for {args.epochs} epochs...")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)

    t_tr = time.time()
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
            loss = out.loss / grad_accum
            loss.backward()
            losses.append(float(out.loss.item()))

            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_pairs):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
        print(f"  Epoch {ep + 1}/{args.epochs} | mean_loss={np.mean(losses):.4f} | elapsed={time.time() - t_tr:.1f}s")

    model.gradient_checkpointing_disable()

    # 3. Evaluate AFTER LoRA on the exact same 60 held-out items
    after = evaluate_model(model, tokenizer, eval_items, tag="AFTER_LORA")

    summary = {
        "model": args.model,
        "lora_r": 8,
        "train_examples": len(train_pairs),
        "epochs": args.epochs,
        "elapsed_sec": round(time.time() - t0, 1),
        "before_lora": before,
        "after_lora": after,
        "deltas": {
            "accuracy_delta": round(after["accuracy"] - before["accuracy"], 4),
            "brier_delta": round(after["brier_score"] - before["brier_score"], 4),
            "ece_delta": round(after["ece"] - before["ece"], 4),
        },
    }
    out_path = args.out_dir / "exp5_calibration_lora_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Exp 5] Completed in {summary['elapsed_sec']}s -> {out_path}")


if __name__ == "__main__":
    main()
