#!/usr/bin/env python3
"""
Isolated single-model runner for the matched 4-bit NF4 SheafMemoryPilot comparison.
Uses the exact `cases()` generator from `pilot.py` without modifying `pilot.py`.
Supports:
  - Qwen/Qwen2.5-7B-Instruct (4-bit NF4 via BitsAndBytesConfig)
  - unsloth/gemma-3-27b-it-bnb-4bit (pre-quantized 4-bit, AutoModelForImageTextToText)
  - unsloth/Qwen3-32B-bnb-4bit (pre-quantized 4-bit, enable_thinking=False)
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from pilot import cases


def load_model_and_tok(model_id: str, model_dir: Path, force_4bit: bool):
    t0 = time.perf_counter()
    snap = str(model_dir)
    revision = model_dir.name
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    is_gemma3 = "gemma-3" in model_id.lower()
    cls = AutoModelForImageTextToText if is_gemma3 else AutoModelForCausalLM

    kwargs = {"local_files_only": True, "device_map": {"": "cuda:0"}}
    if force_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["dtype"] = "auto"

    model = cls.from_pretrained(snap, **kwargs).eval()
    load_sec = round(time.perf_counter() - t0, 2)
    return tok, model, revision, load_sec, is_gemma3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--force-4bit", action="store_true")
    parser.add_argument("--no-think", action="store_true")
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 1024, 8192])
    parser.add_argument("--out-jsonl", type=Path, required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    # Enforce strict 24 GB VRAM boundary (prevent Windows WDDM silent host-RAM spill, per README no-CPU-offload rule!)
    torch.cuda.set_per_process_memory_fraction(0.95, 0)

    rows = []
    try:
        tok, model, rev, load_sec, is_gemma3 = load_model_and_tok(args.model_id, args.model_dir, args.force_4bit)
    except Exception as exc:
        err_row = {
            "model": args.model_id,
            "status": "load_error",
            "error": f"{type(exc).__name__}: {exc}",
        }
        args.out_jsonl.write_text(json.dumps(err_row) + "\n", encoding="utf-8")
        print(json.dumps(err_row), flush=True)
        return

    encode = lambda s: tok.encode(s, add_special_tokens=False)
    # Resolve max_position_embeddings across text-only & multimodal configs (Gemma-3 nests it in text_config)
    text_cfg = getattr(model.config, "text_config", model.config)
    max_pos = getattr(text_cfg, "max_position_embeddings", 32768)

    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for n in args.lengths:
            for trial in range(args.trials):
                for row, prompt, truth in cases(680000 + trial, n, trial, encode):
                    tmpl_kwargs = {"tokenize": False, "add_generation_prompt": True}
                    if args.no_think:
                        tmpl_kwargs["enable_thinking"] = False
                    text = tok.apply_chat_template([dict(role="user", content=prompt)], **tmpl_kwargs)
                    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
                    size = int(ids.shape[1])
                    row.update(
                        tokens=size,
                        model=args.model_id,
                        revision=rev,
                        quant="4bit-nf4",
                        no_think=bool(args.no_think),
                        load_seconds=load_sec,
                    )
                    cap = min(32768 if row["mode"] == "long" else 8192, max_pos)
                    if size + 12 > cap:
                        row.update(status="over_budget")
                    else:
                        try:
                            torch.cuda.synchronize()
                            torch.cuda.reset_peak_memory_stats()
                            t = time.perf_counter()
                            with torch.inference_mode():
                                out = model.generate(
                                    ids.cuda(),
                                    attention_mask=torch.ones_like(ids, device="cuda"),
                                    max_new_tokens=12,
                                    do_sample=False,
                                    use_cache=True,
                                )
                            torch.cuda.synchronize()
                            elapsed = time.perf_counter() - t
                            answer = tok.decode(out[0, size:], skip_special_tokens=True).strip()
                            row.update(
                                status="ok",
                                answer=answer,
                                truth=truth,
                                correct=(answer == truth),
                                seconds=round(elapsed, 4),
                                peak_allocated=int(torch.cuda.max_memory_allocated()),
                                peak_reserved=int(torch.cuda.max_memory_reserved()),
                                peak_allocated_mib=round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
                                peak_reserved_mib=round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1),
                            )
                            del out
                        except torch.cuda.OutOfMemoryError:
                            row.update(
                                status="oom",
                                peak_allocated_mib=round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
                                peak_reserved_mib=round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1),
                            )
                            torch.cuda.empty_cache()
                    line = json.dumps(row)
                    fh.write(line + "\n")
                    fh.flush()
                    print(line, flush=True)


if __name__ == "__main__":
    main()
