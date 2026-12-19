#!/usr/bin/env python3
"""
Wave 2 Suite B — Experiments 20 and 21 (Huginn-3.5B Few-Shot Tension & K-Depth Scaling):

  Exp. 20: Few-Shot Completion Tension Monitor on tomg-group-umd/huginn-0125 (K=16)
           (Fixes Exp. 11 by using 3-shot completion format appropriate for a base model!)
  Exp. 21: Recurrent-Depth Scaling Sweep K in {1, 4, 8, 16, 32} on Huginn-3.5B
           Measuring how accuracy, surface entropy, and step-to-step Dirichlet tension co-evolve.
"""

import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "exp1_tension_probe"))
from analyze_exp1 import mann_whitney_auroc  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


FEW_SHOT_PREFIX = (
    "Compute the exact remainder.\n\n"
    "Q: What is (12 + 9) mod 5?\nA: 1\n\n"
    "Q: What is (17 + 14) mod 7?\nA: 3\n\n"
    "Q: What is (23 + 19) mod 8?\nA: 2\n\n"
)


def make_completion_items(n: int = 50, seed: int = 202620) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    items = []
    for i in range(n):
        a = rng.randint(11, 59)
        b = rng.randint(11, 59)
        m = rng.choice([5, 6, 7, 8, 9])
        ans = (a + b) % m
        items.append({
            "id": f"hug_mod_{i:03d}",
            "prompt": FEW_SHOT_PREFIX + f"Q: What is ({a} + {b}) mod {m}?\nA:",
            "answer": ans,
        })
    return items


@torch.no_grad()
def eval_huginn_at_k(
    model,
    tokenizer,
    items: List[Dict[str, Any]],
    num_steps: int,
) -> Dict[str, Any]:
    core_mod = model.transformer.core_block
    target_hook = core_mod[-1] if isinstance(core_mod, torch.nn.ModuleList) else core_mod
    captured: List[torch.Tensor] = []

    def hook_fn(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h[0, -1, :].detach().float())

    handle = target_hook.register_forward_hook(hook_fn)
    records = []
    # Single-digit token IDs for clean probability & answer readout
    digit_tokens = [tokenizer.encode(f" {d}", add_special_tokens=False)[-1] for d in range(10)]

    try:
        for item in items:
            captured.clear()
            inp = tokenizer(item["prompt"], return_tensors="pt").to("cuda")
            out = model(**inp, num_steps=num_steps, use_cache=False)
            logits = out.logits[0, -1, :].float()
            probs = F.softmax(logits, dim=-1)
            surf_ent = float(-(probs * torch.log(probs.clamp_min(1e-9))).sum().item())

            # Restrict argmax over valid single-digit tokens " 0".." 9" (clean forced-choice completion!)
            d_logits = logits[digit_tokens]
            d_probs = F.softmax(d_logits, dim=-1)
            pred_digit = int(d_logits.argmax().item())
            pred_nll = float(-torch.log(d_probs[pred_digit].clamp_min(1e-9)).item())
            ok = (pred_digit == int(item["answer"]))

            if len(captured) >= 2:
                H = torch.stack(captured, dim=0)  # [K, D]
                Hn = F.normalize(H, dim=-1)
                rec_dir = float((Hn[1:] - Hn[:-1]).pow(2).sum(dim=-1).mean().item())
                step_rel = (H[1:] - H[:-1]).norm(dim=-1) / (H[:-1].norm(dim=-1) + 1e-9)
                late_drift = float(step_rel[-max(1, len(step_rel) // 4) :].mean().item())
            else:
                rec_dir = 0.0
                late_drift = 0.0

            records.append({
                "id": item["id"],
                "correct": ok,
                "is_error": 0 if ok else 1,
                "pred": pred_digit,
                "gt": item["answer"],
                "pred_nll": pred_nll,
                "surf_ent": surf_ent,
                "rec_dir": rec_dir,
                "late_drift": late_drift,
            })
    finally:
        handle.remove()

    y = np.array([r["is_error"] for r in records], dtype=np.float64)
    acc = float(np.mean(y == 0))
    auc = {}
    if len(set(y.tolist())) > 1:
        auc = {
            "pred_nll": round(mann_whitney_auroc(y, np.array([r["pred_nll"] for r in records])), 4),
            "surf_ent": round(mann_whitney_auroc(y, np.array([r["surf_ent"] for r in records])), 4),
            "rec_dir": round(mann_whitney_auroc(y, np.array([r["rec_dir"] for r in records])), 4),
            "neg_rec_dir": round(mann_whitney_auroc(y, np.array([-r["rec_dir"] for r in records])), 4),
            "late_drift": round(mann_whitney_auroc(y, np.array([r["late_drift"] for r in records])), 4),
        }
    return {
        "K": num_steps,
        "accuracy": round(acc, 4),
        "correct": int(np.sum(y == 0)),
        "total": len(records),
        "mean_surf_ent": round(float(np.mean([r["surf_ent"] for r in records])), 4),
        "mean_rec_dir": round(float(np.mean([r["rec_dir"] for r in records])), 5),
        "mean_late_drift": round(float(np.mean([r["late_drift"] for r in records])), 5),
        "error_auroc": auc,
    }


def main() -> None:
    os.environ["HF_HOME"] = r"E:\Qualia\hf_cache"
    from transformers.modeling_utils import PreTrainedModel
    if not getattr(PreTrainedModel, "_sheafmind_tied_patched", False):
        _orig = PreTrainedModel.get_expanded_tied_weights_keys
        def _compat(self, all_submodels=False):
            tk = getattr(self, "_tied_weights_keys", None)
            if isinstance(tk, list):
                self._tied_weights_keys = {k: "transformer.wte.weight" for k in tk}
            return _orig(self, all_submodels=all_submodels)
        PreTrainedModel.get_expanded_tied_weights_keys = _compat
        PreTrainedModel._sheafmind_tied_patched = True

    t0 = time.time()
    model_id = "tomg-group-umd/huginn-0125"
    print(f"[Wave 2 Suite B] Loading {model_id} (bfloat16) for Exp 20 & Exp 21...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    model.eval()

    items = make_completion_items(n=60)
    k_sweep = []
    for K in [1, 4, 8, 16, 32]:
        res = eval_huginn_at_k(model, tokenizer, items, num_steps=K)
        k_sweep.append(res)
        print(
            f"  [Huginn K={K:>2}] Acc={res['accuracy']*100:5.1f}% ({res['correct']:>2}/{res['total']}) | "
            f"ent={res['mean_surf_ent']:.3f} | recDir={res['mean_rec_dir']:.4f} | "
            f"lateDrift={res['mean_late_drift']:.4f} | AUROC={res['error_auroc']}"
        )

    summary = {
        "model": model_id,
        "elapsed_sec": round(time.time() - t0, 1),
        "exp20_and_21_k_sweep": k_sweep,
    }
    out_path = OUT_DIR / "wave2_exp20_to_21_huginn_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Wave 2 Suite B] Completed in {summary['elapsed_sec']}s -> {out_path}")


if __name__ == "__main__":
    main()
