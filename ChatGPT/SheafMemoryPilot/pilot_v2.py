#!/usr/bin/env python3
"""
SheafMemoryPilot v2 — Calibrated Prompt Schema + SDPA (Flash/Memory-Efficient Attention).
Preserves original `pilot.py` untouched and uses the exact `cases()` streams and seeds.

Changes from `pilot.py`:
  1. Concise system prompt with 1 worked example showing column-vector decoding
     ([[0,1,0],[0,0,1],[-1,0,0]] -> col0=[0,0,-1]=-Z, col1=[1,0,0]=+X -> `-Z +X`).
  2. `attn_implementation="sdpa"` so the `long` full-transcript baseline gets a fair,
     memory-efficient O(T) Flash/SDPA attention fight on the 24 GB RTX 4090.
  3. `enable_thinking=False` for Qwen3, `max_new_tokens=32`, and both `strict_correct`
     (exact string match) and `parsed_correct` (regex `[+-][XYZ] [+-][XYZ]`) metrics.
  4. Strict 24 GB VRAM boundary (`set_per_process_memory_fraction(0.95, 0)`), no CPU offload.
"""

import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from pilot import cases

SYSTEM_PROMPT = (
    "You report the final 3D orientation of a target frame as TWO signed world axes "
    "(local +X direction, then local +Y direction), separated by one space, using only "
    "+X, -X, +Y, -Y, +Z, -Z.\n"
    "If a 3x3 orientation matrix `axes: [row0, row1, row2]` is provided, its COLUMNS are "
    "the world vectors for local +X (column 0) and local +Y (column 1), where row 0=X, row 1=Y, row 2=Z.\n"
    "Example: `axes: [[0, 1, 0], [0, 0, 1], [-1, 0, 0]]` has col0=[0,0,-1]=-Z and col1=[1,0,0]=+X, "
    "so the answer is:\n"
    "-Z +X\n"
    "Reply with ONLY the two signed axes (no explanation)."
)

AXIS_RE = re.compile(r"([+-][XYZ])\s+([+-][XYZ])")


def parse_axes(text: str) -> str:
    m = AXIS_RE.search(text.upper())
    return f"{m.group(1)} {m.group(2)}" if m else ""


def load_model_sdpa(model_id: str, model_dir: Path, force_4bit: bool):
    t0 = time.perf_counter()
    snap = str(model_dir)
    rev = model_dir.name
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    is_gemma3 = "gemma-3" in model_id.lower()
    cls = AutoModelForImageTextToText if is_gemma3 else AutoModelForCausalLM

    kwargs = {
        "local_files_only": True,
        "device_map": {"": "cuda:0"},
        "attn_implementation": "sdpa",
    }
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
    return tok, model, rev, round(time.perf_counter() - t0, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--force-4bit", action="store_true")
    parser.add_argument("--no-think", action="store_true")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 1024, 8192])
    parser.add_argument("--out-jsonl", type=Path, required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    torch.cuda.set_per_process_memory_fraction(0.95, 0)

    tok, model, rev, load_sec = load_model_sdpa(args.model_id, args.model_dir, args.force_4bit)
    encode = lambda s: tok.encode(s, add_special_tokens=False)
    text_cfg = getattr(model.config, "text_config", model.config)
    max_pos = getattr(text_cfg, "max_position_embeddings", 32768)
    is_gemma3 = "gemma-3" in args.model_id.lower()

    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for n in args.lengths:
            for trial in range(args.trials):
                for row, prompt, truth in cases(680000 + trial, n, trial, encode):
                    if is_gemma3:
                        msgs = [{"role": "user", "content": SYSTEM_PROMPT + "\n\n" + prompt}]
                    else:
                        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
                    tmpl_kwargs = {"tokenize": False, "add_generation_prompt": True}
                    if args.no_think:
                        tmpl_kwargs["enable_thinking"] = False
                    text = tok.apply_chat_template(msgs, **tmpl_kwargs)
                    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
                    size = int(ids.shape[1])
                    row.update(
                        tokens=size,
                        model=args.model_id,
                        revision=rev,
                        quant="4bit-nf4",
                        attn="sdpa",
                        load_seconds=load_sec,
                    )
                    cap = min(32768 if row["mode"] == "long" else 8192, max_pos)
                    if size + 32 > cap:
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
                                    max_new_tokens=32,
                                    do_sample=False,
                                    use_cache=True,
                                )
                            torch.cuda.synchronize()
                            elapsed = time.perf_counter() - t
                            answer = tok.decode(out[0, size:], skip_special_tokens=True).strip()
                            parsed = parse_axes(answer)
                            row.update(
                                status="ok",
                                answer=answer,
                                parsed=parsed,
                                truth=truth,
                                strict_correct=(answer == truth),
                                parsed_correct=(parsed == truth),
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
