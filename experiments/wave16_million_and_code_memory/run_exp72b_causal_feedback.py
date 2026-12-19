#!/usr/bin/env python3
"""
Experiment 72B: Causal Readout Utilization Check for Closed-Loop Geometric Memory.
In Exp. 72A, passive text hints alongside 64 lines of raw swap code were ignored by
frozen Qwen2.5-7B (symbolic oracle = 29.2%, swapped control = 33.3%).
Here we test an explicit debugger-readout system instruction (telling Qwen to trust the
verified geometric memory readout directly rather than hand-tracing 64 swaps) and verify
that:
  - Qwen alone stays near chance (~25%)
  - Contractive GRU feedback collapses at N=64
  - Geometric Memory feedback jumps to ~100% (matching Symbolic Oracle)
  - Swapped-State Causal Control collapses to ~0% (proving true causal readout utilization!)
"""

import json
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "wave13_matrixexp_llm3d"))

from run_exp67_68 import SheafLMv45Single, train_precision_polish  # noqa: E402
from run_exp71_72 import (  # noqa: E402
    CODE_OPS,
    CODE_PARAPHRASES,
    S4_PERMS,
    ContractiveCodeGRU,
    make_code_trace_batch,
    minimal_fix_for_a_equals_0,
)

OUT_DIR = Path(__file__).resolve().parent / "results"


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prev_path = OUT_DIR / "exp71_72_wave16.json"
    prev = json.loads(prev_path.read_text(encoding="utf-8"))

    tr = [(x.to(device), y.to(device)) for x, y in [make_code_trace_batch(2500, L, seed=7200 + L) for L in [2, 4, 6, 8]]]

    torch.manual_seed(7201)
    gru = ContractiveCodeGRU(vocab_size=7, n_classes=24, d_hid=48).to(device)
    opt_g = torch.optim.AdamW(gru.parameters(), lr=3e-3, weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=200)
    for _ in range(200):
        gru.train()
        for xb, yb in tr:
            perm = torch.randperm(len(xb), device=device)
            for i in range(0, len(xb), 256):
                idx = perm[i : i + 256]
                loss = F.cross_entropy(gru(xb[idx]), yb[idx])
                opt_g.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(gru.parameters(), 1.0)
                opt_g.step()
        sched_g.step()
    gru.eval()

    torch.manual_seed(7202)
    geom = SheafLMv45Single(vocab_size=7, n_classes=24, d_emb=48, d_fiber=10, use_act_gate=False).to(device)
    train_precision_polish(geom, tr, ep_stage1=140, ep_polish=200, lr=3.0e-3, device=device)
    geom.eval()

    model_id = "Qwen/Qwen2.5-7B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    qwen = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
    qwen.eval()

    sys_with_mem = (
        "You are a Python bug-repair assistant equipped with an exact runtime state debugger. "
        "Do NOT hand-trace the swaps. Always use the debugger's final register values (a, b, c, d): "
        "if a == 0 reply NONE; if b == 0 reply `a, b = b, a`; if c == 0 reply `a, c = c, a`; if d == 0 reply `a, d = d, a`."
    )
    sys_no_mem = (
        "You are a Python bug-repair assistant. Trace the final values of (a, b, c, d) after executing the program. "
        "We need `assert a == 0` to pass. Reply with ONLY one of: NONE, `a, b = b, a`, `a, c = c, a`, or `a, d = d, a`."
    )

    @torch.no_grad()
    def ask_repair(code_lines: List[str], memory_hint: str = "") -> str:
        code_block = "a, b, c, d = 0, 1, 2, 3\n" + "\n".join(code_lines)
        if memory_hint:
            user_msg = (
                f"Program:\n```python\n{code_block}\n```\n"
                f"VERIFIED DEBUGGER FINAL STATE: {memory_hint}\n"
                "Which single swap makes `a == 0`? Reply with ONLY the swap or NONE:"
            )
            sys_msg = sys_with_mem
        else:
            user_msg = (
                f"Program:\n```python\n{code_block}\n```\n"
                "Which single swap makes `a == 0`? Reply with ONLY the swap or NONE:"
            )
            sys_msg = sys_no_mem
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(txt, return_tensors="pt").to(qwen.device)
        gen = qwen.generate(**inp, max_new_tokens=16, do_sample=False)
        return tok.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def check_patch(ans: str, gt_patch: str) -> bool:
        a = ans.upper().replace("`", "").replace(" ", "")
        g = gt_patch.upper().replace(" ", "")
        if g == "NONE":
            return "NONE" in a and "A,B=" not in a and "A,C=" not in a and "A,D=" not in a
        return g in a

    def fmt_st(st):
        return f"a={st[0]}, b={st[1]}, c={st[2]}, d={st[3]}"

    out_72b = {}
    for L in [16, 64]:
        n_prog = 24
        xe, ye = make_code_trace_batch(n_prog, L, seed=72800 + L)
        rng_p = np.random.default_rng(72900 + L)
        with torch.no_grad():
            gru_preds = gru(xe.to(device)).argmax(-1).cpu().numpy()
            geom_preds = geom(xe.to(device)).argmax(-1).cpu().numpy()

        code_texts = []
        for bi in range(n_prog):
            lines_b = [CODE_PARAPHRASES[int(xe[bi, ti].item())][int(rng_p.integers(0, 2))] for ti in range(L)]
            code_texts.append(lines_b)

        scores = {"qwen_alone": 0, "gru_feedback": 0, "geom_feedback": 0, "symbolic_oracle": 0, "swapped_causal_control": 0}
        for bi in range(n_prog):
            gt_st = S4_PERMS[int(ye[bi].item())]
            gt_patch = minimal_fix_for_a_equals_0(gt_st)
            wrong_st = tuple((v + 1) % 4 for v in gt_st)

            if check_patch(ask_repair(code_texts[bi], ""), gt_patch):
                scores["qwen_alone"] += 1
            if check_patch(ask_repair(code_texts[bi], fmt_st(S4_PERMS[int(gru_preds[bi])])), gt_patch):
                scores["gru_feedback"] += 1
            if check_patch(ask_repair(code_texts[bi], fmt_st(S4_PERMS[int(geom_preds[bi])])), gt_patch):
                scores["geom_feedback"] += 1
            if check_patch(ask_repair(code_texts[bi], fmt_st(gt_st)), gt_patch):
                scores["symbolic_oracle"] += 1
            if check_patch(ask_repair(code_texts[bi], fmt_st(wrong_st)), gt_patch):
                scores["swapped_causal_control"] += 1

        row = {k: round(v / n_prog, 4) for k, v in scores.items()}
        row["n_programs"] = n_prog
        out_72b[str(L)] = row
        print(f"  [EXP 72B Tool-Trust] N={L:2d} ({n_prog} progs): {row}", flush=True)

    prev["exp72b_causal_tool_trust_repair"] = out_72b
    prev["elapsed_sec_72b"] = round(time.time() - t0, 1)
    prev_path.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    print(f"=== EXP 72B COMPLETE ({prev['elapsed_sec_72b']}s) ===", flush=True)


if __name__ == "__main__":
    main()
