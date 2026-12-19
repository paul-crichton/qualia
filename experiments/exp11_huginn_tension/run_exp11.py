#!/usr/bin/env python3
"""
Experiment 11: Multi-Model Generalization — Recurrent-Depth Tension Monitor on Huginn-3.5B.

Tests whether step-to-step recurrent Dirichlet energy and orbit settling inside a
recurrent-depth architecture (tomg-group-umd/huginn-0125, K=16) predict mathematical
errors better than surface token logprobs on 60 items of sheaf_gauge_calibrated_v1.jsonl.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "benchmarks"))
sys.path.insert(0, str(EXP_ROOT / "exp1_tension_probe"))
from evaluate_bench import grade_item, load_jsonl  # noqa: E402
from analyze_exp1 import mann_whitney_auroc  # noqa: E402
from run_exp1 import SCHEMA_HINTS, extract_json_object  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 11: Huginn-3.5B Recurrent Tension Monitor")
    parser.add_argument("--hf-home", type=str, default=r"E:\Qualia\hf_cache")
    parser.add_argument("--num-steps", type=int, default=16)
    parser.add_argument("--per-cat", type=int, default=15)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = args.hf_home
    from transformers.modeling_utils import PreTrainedModel
    if not getattr(PreTrainedModel, "_sheafmind_tied_patched", False):
        _orig_tied = PreTrainedModel.get_expanded_tied_weights_keys
        def _compat_tied(self, all_submodels=False):
            tk = getattr(self, "_tied_weights_keys", None)
            if isinstance(tk, list):
                self._tied_weights_keys = {k: "transformer.wte.weight" for k in tk}
            return _orig_tied(self, all_submodels=all_submodels)
        PreTrainedModel.get_expanded_tied_weights_keys = _compat_tied
        PreTrainedModel._sheafmind_tied_patched = True

    bench = load_jsonl(EXP_ROOT / "benchmarks" / "sheaf_gauge_calibrated_v1.jsonl")
    by_c: Dict[str, List[Dict[str, Any]]] = {}
    for r in bench:
        by_c.setdefault(r["category"], []).append(r)
    items = [it for cat in sorted(by_c.keys()) for it in by_c[cat][: args.per_cat]]

    t0 = time.time()
    model_id = "tomg-group-umd/huginn-0125"
    print(f"[Exp 11] Loading {model_id} (bfloat16, K={args.num_steps}) on {len(items)} items...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    model.eval()

    core_mod = model.transformer.core_block
    target_hook = core_mod[-1] if isinstance(core_mod, torch.nn.ModuleList) else core_mod
    step_states: List[torch.Tensor] = []

    def hook_fn(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        step_states.append(h[0, -1, :].detach().float())

    handle = target_hook.register_forward_hook(hook_fn)
    records = []
    try:
        for idx, item in enumerate(items):
            schema = SCHEMA_HINTS[item["category"]]
            prompt = (
                f"Problem: {item['prompt']}\n"
                f"Output ONLY a valid JSON object matching {schema}:\n"
            )
            inp = tokenizer(prompt, return_tensors="pt").to("cuda")
            p_len = inp["input_ids"].shape[1]

            # 1. Measure internal recurrent-depth Dirichlet tension on the prompt decision token
            step_states.clear()
            with torch.no_grad():
                out = model(**inp, num_steps=args.num_steps, use_cache=False)
            logits_first = out.logits[0, -1, :].float()
            probs_first = F.softmax(logits_first, dim=-1)
            first_ent = float(-(probs_first * torch.log(probs_first.clamp_min(1e-9))).sum().item())

            H = torch.stack(step_states, dim=0)  # [K, D]
            H_norm = F.normalize(H, dim=-1)
            rec_dirichlet = float((H_norm[1:] - H_norm[:-1]).pow(2).sum(dim=-1).mean().item())
            step_norms = (H[1:] - H[:-1]).norm(dim=-1) / (H[:-1].norm(dim=-1) + 1e-9)
            late_drift = float(step_norms[-4:].mean().item())

            # 2. Clean manual greedy decode (use_cache=False) for transformers 5.x compat with Huginn
            handle.remove()
            cur_ids = inp["input_ids"]
            nll_list = []
            with torch.no_grad():
                for _ in range(36):
                    step_out = model(input_ids=cur_ids, num_steps=args.num_steps, use_cache=False)
                    next_logits = step_out.logits[0, -1, :].float()
                    lp = F.log_softmax(next_logits, dim=-1)
                    next_tok = int(next_logits.argmax().item())
                    nll_list.append(float(-lp[next_tok].item()))
                    cur_ids = torch.cat(
                        [cur_ids, torch.tensor([[next_tok]], device="cuda", dtype=cur_ids.dtype)],
                        dim=1,
                    )
                    if next_tok == tokenizer.eos_token_id:
                        break
                    decoded_so_far = tokenizer.decode(cur_ids[0, p_len:], skip_special_tokens=True)
                    if "}" in decoded_so_far:
                        break
            handle = target_hook.register_forward_hook(hook_fn)

            gen_text = tokenizer.decode(cur_ids[0, p_len:], skip_special_tokens=True)
            pred = extract_json_object(gen_text)
            ok, reason = grade_item(item, pred)
            mean_nll = float(np.mean(nll_list)) if nll_list else first_ent

            records.append({
                "id": item["id"],
                "category": item["category"],
                "correct": bool(ok),
                "is_error": 0 if ok else 1,
                "parsed": bool(pred),
                "mean_nll": round(mean_nll, 5),
                "first_entropy": round(first_ent, 5),
                "rec_dirichlet": round(rec_dirichlet, 5),
                "late_drift": round(late_drift, 5),
            })
            if (idx + 1) % 15 == 0:
                acc = sum(r["correct"] for r in records) / len(records)
                print(f"  [Huginn {idx+1:>2}/{len(items)}] acc={acc*100:5.1f}% | elapsed={time.time()-t0:5.1f}s")
    finally:
        handle.remove()

    y = np.array([r["is_error"] for r in records], dtype=np.float64)
    summary = {
        "model": model_id,
        "num_steps": args.num_steps,
        "total": len(records),
        "correct": int(np.sum(y == 0)),
        "accuracy": round(float(np.mean(y == 0)), 4),
        "parsed_json": sum(r["parsed"] for r in records),
        "auroc_error_prediction": {
            "mean_nll": round(mann_whitney_auroc(y, np.array([r["mean_nll"] for r in records])), 4),
            "first_entropy": round(mann_whitney_auroc(y, np.array([r["first_entropy"] for r in records])), 4),
            "rec_dirichlet": round(mann_whitney_auroc(y, np.array([r["rec_dirichlet"] for r in records])), 4),
            "late_drift": round(mann_whitney_auroc(y, np.array([r["late_drift"] for r in records])), 4),
            "neg_rec_dirichlet": round(mann_whitney_auroc(y, np.array([-r["rec_dirichlet"] for r in records])), 4),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.out_dir / "exp11_huginn_tension_items.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )
    (args.out_dir / "exp11_huginn_tension_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\n=== EXPERIMENT 11 SUMMARY (HUGINN-3.5B RECURRENT TENSION) ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
