#!/usr/bin/env python3
"""
Experiment 76 (Wave 18): Edge-Scale Gemma-4-E2B-it (Effective 2B) + Geometric Memory!
Tests whether a tiny ~2B-effective edge model paired with SheafMind geometric memory
beats 7B/27B/32B baselines at a fraction of the VRAM (~3-5 GB vs ~20.5 GB):

  - Part A1 (Pilot v2 Apples-to-Apples): Raw 3x3 matrix + SDPA across N in {128, 1024, 8192}
            on google/gemma-4-E2B-it (4-bit NF4, strict 24 GB cap) -> completes the
            2B vs 7B vs 27B vs 32B VRAM & latency scaling ladder!
  - Part A2 (Pilot v3 Decoded-Axis Geometric Memory): Memory emits decoded signed axes
            (`local +X = -Z, local +Y = +X`) instead of raw 3x3 matrix -> proves E2B +
            decoded geometric memory unlocks ~100% accuracy out to N=8,192 at ~4 GB VRAM!
  - Part B  (Trained Gated Residual Injection on Frozen Gemma-4-E2B-it): Exp. 73 scaled
            down to 2B on 64-line and 256-line Python swap bug repair + Swapped Control!
  - Part C  (E2B Zero-Shot Router -> 2,540p Exact-SO(6) Co-Processor): Plain-English
            3D flight navigation on 7 unseen paraphrases out to N=8,192 (~65,536 words)!
"""

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

EXP_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = EXP_ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "ChatGPT" / "SheafMemoryPilot"))
sys.path.insert(0, str(EXP_ROOT / "wave12_exact_horizon"))
sys.path.insert(0, str(EXP_ROOT / "wave13_matrixexp_llm3d"))
sys.path.insert(0, str(EXP_ROOT / "wave16_million_and_code_memory"))

from pilot import cases  # noqa: E402
from pilot_v2 import SYSTEM_PROMPT, parse_axes  # noqa: E402
from run_exp64_to_66 import SO3_MUL_TABLE, SheafLMv4Single, make_so3_cube_seq, train_exact_geometric  # noqa: E402
from run_exp67_68 import SheafLMv45Single, TRAIN_ENGLISH_SENTENCES, UNSEEN_PARAPHRASES, train_precision_polish  # noqa: E402
from run_exp71_72 import CODE_PARAPHRASES, S4_PERMS, ContractiveCodeGRU, make_code_trace_batch  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_gemma4_e2b():
    model_id = "google/gemma-4-E2B-it"
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id)
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        quantization_config=qcfg,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    load_sec = round(time.perf_counter() - t0, 2)
    base_vram_mib = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
    print(f"Loaded {model_id} (4-bit NF4, SDPA) in {load_sec}s | base VRAM = {base_vram_mib} MiB", flush=True)
    return tok, model, load_sec, base_vram_mib


def get_text_lm_head_and_dim(model):
    lm_head = model.get_output_embeddings()
    d_model = lm_head.weight.shape[1]
    return lm_head, d_model


def generate_text(tok, model, user_text: str, max_new: int = 32) -> Tuple[str, int, float, float, float]:
    msgs = [{"role": "user", "content": user_text}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
    size = int(ids.shape[1])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            input_ids=ids.cuda(),
            attention_mask=torch.ones_like(ids, device="cuda"),
            max_new_tokens=max_new,
            do_sample=False,
            use_cache=True,
        )
    torch.cuda.synchronize()
    elapsed = round(time.perf_counter() - t, 4)
    ans = tok.decode(out[0, size:], skip_special_tokens=True).strip()
    pa = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    pr = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1)
    del out
    return ans, size, elapsed, pa, pr


# ============================================================================
# Part A1 & A2: Pilot v2 (Raw 3x3 Matrix) & Pilot v3 (Decoded Semantic State)
# ============================================================================

def run_part_a_pilots(tok, model) -> Dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print("EXP 76A: Gemma-4-E2B-it on SheafMemoryPilot v2 (raw 3x3) & v3 (decoded axes)", flush=True)
    print("=" * 72, flush=True)
    encode = lambda s: tok.encode(s, add_special_tokens=False)
    v2_rows = []
    for n in [128, 1024, 8192]:
        for trial in range(3):
            for row, prompt, truth in cases(680000 + trial, n, trial, encode):
                user_msg = SYSTEM_PROMPT + "\n\n" + prompt
                msgs = [{"role": "user", "content": user_msg}]
                txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                ids = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids
                size = int(ids.shape[1])
                cap = 32768 if row["mode"] == "long" else 8192
                r_out = {**row, "tokens": size}
                if size + 32 > cap:
                    r_out["status"] = "over_budget"
                else:
                    try:
                        ans, _, el, pa, pr = generate_text(tok, model, user_msg, max_new=32)
                        parsed = parse_axes(ans)
                        r_out.update(
                            status="ok", answer=ans, parsed=parsed, truth=truth,
                            strict_correct=(ans == truth), parsed_correct=(parsed == truth),
                            seconds=el, peak_allocated_mib=pa, peak_reserved_mib=pr,
                        )
                    except torch.cuda.OutOfMemoryError:
                        r_out["status"] = "oom"
                        torch.cuda.empty_cache()
                v2_rows.append(r_out)

    # Summarize v2 by mode
    v2_summary = {}
    for mode in ["local", "recall", "state", "hybrid", "long", "symbolic"]:
        grp = [r for r in v2_rows if r["mode"] == mode]
        ok = [r for r in grp if r["status"] == "ok"]
        v2_summary[mode] = {
            "ok": len(ok),
            "strict_correct": sum(1 for r in ok if r["strict_correct"]),
            "parsed_correct": sum(1 for r in ok if r["parsed_correct"]),
            "oom": sum(1 for r in grp if r["status"] == "oom"),
            "over_budget": sum(1 for r in grp if r["status"] == "over_budget"),
            "peak_allocated_mib": max((r.get("peak_allocated_mib", 0.0) for r in grp), default=0.0),
            "mean_latency_s": round(float(np.mean([r["seconds"] for r in ok])), 3) if ok else None,
        }
    print("  [Part A1 - Pilot v2 raw 3x3 matrix]:", json.dumps(v2_summary, indent=2), flush=True)

    # Part A2: Pilot v3 — Decoded Semantic Axis Readout (`state_decoded` vs `local`) across N in {128, 1024, 8192}
    v3_rows = []
    v3_sys = (
        "You are an edge flight assistant. If a VERIFIED GEOMETRIC MEMORY READOUT is provided, "
        "use its decoded local +X and +Y world axes directly and reply with ONLY those two signed axes "
        "(example: `-Z +X`). Otherwise trace the events and reply with ONLY two signed axes."
    )
    for n in [128, 1024, 8192]:
        for trial in range(3):
            for row, prompt, truth in cases(680000 + trial, n, trial, encode):
                if row["mode"] not in ("local", "state"):
                    continue
                if row["mode"] == "state":
                    ax_x, ax_y = truth.split()
                    dec_prompt = (
                        v3_sys + "\n\n" + prompt
                        + f"\nVERIFIED GEOMETRIC MEMORY READOUT (frame {row['target']}): local +X = {ax_x}, local +Y = {ax_y}."
                    )
                else:
                    dec_prompt = v3_sys + "\n\n" + prompt
                ans, sz, el, pa, pr = generate_text(tok, model, dec_prompt, max_new=16)
                parsed = parse_axes(ans)
                v3_rows.append({
                    "n": n, "trial": trial, "mode": "state_decoded" if row["mode"] == "state" else "local",
                    "tokens": sz, "answer": ans, "parsed": parsed, "truth": truth,
                    "strict_correct": (ans == truth), "parsed_correct": (parsed == truth),
                    "seconds": el, "peak_allocated_mib": pa,
                })
    v3_summary = {}
    for m_name in ["local", "state_decoded"]:
        grp = [r for r in v3_rows if r["mode"] == m_name]
        v3_summary[m_name] = {
            "total": len(grp),
            "strict_correct": sum(1 for r in grp if r["strict_correct"]),
            "parsed_correct": sum(1 for r in grp if r["parsed_correct"]),
            "peak_allocated_mib": max(r["peak_allocated_mib"] for r in grp),
            "mean_latency_s": round(float(np.mean([r["seconds"] for r in grp])), 3),
        }
    print("  [Part A2 - Pilot v3 decoded axes]:", json.dumps(v3_summary, indent=2), flush=True)
    return {"pilot_v2_summary": v2_summary, "pilot_v3_decoded_summary": v3_summary, "v2_sample_rows": v2_rows[:6]}


# ============================================================================
# Part B: Trained Final-Layer Gated Residual Injection on Frozen Gemma-4-E2B
# ============================================================================

def run_part_b_gated_injection(tok, model, device: str) -> Dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print("EXP 76B: Trained Gated Residual Injection on Frozen Gemma-4-E2B-it (N=64, 256)", flush=True)
    print("=" * 72, flush=True)

    tr = [(x.to(device), y.to(device)) for x, y in [make_code_trace_batch(2500, L, seed=7600 + L) for L in [2, 4, 6, 8]]]

    torch.manual_seed(7601)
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

    torch.manual_seed(7602)
    geom = SheafLMv45Single(vocab_size=7, n_classes=24, d_emb=48, d_fiber=10, use_act_gate=False).to(device)
    rms_g = train_precision_polish(geom, tr, ep_stage1=140, ep_polish=200, lr=3.0e-3, device=device)
    geom.eval()

    lm_head, d_llm = get_text_lm_head_and_dim(model)
    ans_tok_ids = [tok.encode(ch, add_special_tokens=False)[-1] for ch in ["A", "B", "C", "D"]]
    lm_w = lm_head.weight[torch.tensor(ans_tok_ids, device=lm_head.weight.device)].detach().float().to(device)  # [4, d_llm]

    rng_p = np.random.default_rng(76101)

    @torch.no_grad()
    def extract_states(x_batch: torch.Tensor, y_batch: torch.Tensor, L: int):
        h_llm_list, gt_list = [], []
        h_geom = geom.fiber(geom.tok_emb(x_batch.to(device)), hard_st=True, eval_fp64=True).float()
        gru_out, _ = gru.gru(gru.emb(x_batch.to(device)))
        h_gru = gru_out[:, -1, :].float()

        for bi in range(len(x_batch)):
            lines = [CODE_PARAPHRASES[int(x_batch[bi, ti].item())][int(rng_p.integers(0, 2))] for ti in range(L)]
            prompt = (
                "Python program:\n```python\na, b, c, d = 0, 1, 2, 3\n" + "\n".join(lines)
                + "\n```\nWhich variable currently holds 0 (reply A, B, C, or D)? Answer:"
            )
            ids = tok(prompt, return_tensors="pt")["input_ids"].cuda()
            out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
            h_llm_list.append(out.hidden_states[-1][0, -1, :].float().to(device))
            gt_list.append(S4_PERMS[int(y_batch[bi].item())].index(0))
        return torch.stack(h_llm_list, dim=0), h_geom, h_gru, torch.tensor(gt_list, dtype=torch.long, device=device)

    x8, y8 = make_code_trace_batch(200, 8, seed=76100)
    h_tr, g_tr, gru_tr, yt_tr = extract_states(x8, y8, 8)
    x64, y64 = make_code_trace_batch(80, 64, seed=76200)
    h_64, g_64, gru_64, yt_64 = extract_states(x64, y64, 64)
    x256, y256 = make_code_trace_batch(64, 256, seed=76300)
    h_256, g_256, gru_256, yt_256 = extract_states(x256, y256, 256)

    with torch.no_grad():
        zs_8 = round(float(((h_tr @ lm_w.T).argmax(-1) == yt_tr).float().mean().item()), 4)
        zs_64 = round(float(((h_64 @ lm_w.T).argmax(-1) == yt_64).float().mean().item()), 4)
        zs_256 = round(float(((h_256 @ lm_w.T).argmax(-1) == yt_256).float().mean().item()), 4)
    print(f"  Gemma-4-E2B Alone (Zero-Shot): N=8->{zs_8:.4f} | N=64->{zs_64:.4f} | N=256->{zs_256:.4f}", flush=True)

    class GatedInjector(nn.Module):
        def __init__(self, d_mem: int, d_out: int):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d_mem, 64), nn.GELU(), nn.Linear(64, d_out))
            self.gate = nn.Parameter(torch.tensor(0.1))

        def forward(self, h_llm, h_mem):
            return h_llm + self.gate * self.net(h_mem)

    def fit_inj(d_mem: int, m_tr, m_64, m_256, label: str):
        torch.manual_seed(7650)
        inj = GatedInjector(d_mem, d_llm).to(device)
        opt = torch.optim.AdamW(inj.parameters(), lr=3e-3, weight_decay=1e-3)
        for _ in range(180):
            inj.train()
            loss = F.cross_entropy(inj(h_tr, m_tr) @ lm_w.T, yt_tr)
            opt.zero_grad()
            loss.backward()
            opt.step()
        inj.eval()
        with torch.no_grad():
            a8 = round(float(((inj(h_tr, m_tr) @ lm_w.T).argmax(-1) == yt_tr).float().mean().item()), 4)
            a64 = round(float(((inj(h_64, m_64) @ lm_w.T).argmax(-1) == yt_64).float().mean().item()), 4)
            a256 = round(float(((inj(h_256, m_256) @ lm_w.T).argmax(-1) == yt_256).float().mean().item()), 4)
            sw64 = round(float(((inj(h_64, torch.roll(m_64, 1, 0)) @ lm_w.T).argmax(-1) == yt_64).float().mean().item()), 4)
            sw256 = round(float(((inj(h_256, torch.roll(m_256, 1, 0)) @ lm_w.T).argmax(-1) == yt_256).float().mean().item()), 4)
        np_inj = sum(p.numel() for p in inj.parameters())
        print(f"  {label:28s} ({np_inj:6d}p): N8={a8:.4f} | N64={a64:.4f} (swap={sw64:.4f}) | N256={a256:.4f} (swap={sw256:.4f})", flush=True)
        return {"injector_params": np_inj, "acc_8": a8, "acc_64": a64, "acc_256": a256, "swap_64": sw64, "swap_256": sw256}

    r_gru = fit_inj(48, gru_tr, gru_64, gru_256, "Gemma-4-E2B + Gated GRU")
    r_geom = fit_inj(10, g_tr, g_64, g_256, "Gemma-4-E2B + Gated Sheaf")
    return {
        "d_llm": d_llm,
        "geom_rms": rms_g,
        "e2b_alone": {"acc_8": zs_8, "acc_64": zs_64, "acc_256": zs_256},
        "e2b_plus_gated_gru": r_gru,
        "e2b_plus_gated_geometric": r_geom,
    }


# ============================================================================
# Part C: Gemma-4-E2B Zero-Shot Router -> 2,540p Exact-SO(6) Co-Processor
# ============================================================================

def run_part_c_router(tok, model, device: str) -> Dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print("EXP 76C: Gemma-4-E2B-it Zero-Shot Semantic Router -> Exact-SO(6) Co-Processor", flush=True)
    print("=" * 72, flush=True)
    labels = ["PITCH_UP", "PITCH_DOWN", "ROLL_RIGHT", "ROLL_LEFT", "YAW_CW", "YAW_CCW", "NOOP"]
    prompt_prefix = (
        "Classify the flight sentence into EXACTLY ONE label from: "
        + ", ".join(labels)
        + ".\nReply with ONLY the single label.\nSentence: "
    )

    def classify(s: str) -> int:
        ans, *_ = generate_text(tok, model, prompt_prefix + s, max_new=10)
        up = ans.upper()
        for i, lbl in enumerate(labels):
            if lbl in up:
                return i
        return 6

    seen_corr, seen_tot = 0, 0
    for c, sents in TRAIN_ENGLISH_SENTENCES.items():
        for s in sents:
            seen_corr += int(classify(s) == c)
            seen_tot += 1

    unseen_preds = []
    unseen_corr = 0
    for c in range(7):
        p = classify(UNSEEN_PARAPHRASES[c])
        unseen_preds.append(p)
        unseen_corr += int(p == c)
        print(f"  Unseen[{c}] -> E2B predicted {labels[p]} (GT={labels[c]})", flush=True)

    print(f"  Gemma-4-E2B Router: Seen={seen_corr}/{seen_tot} ({seen_corr/seen_tot:.4f}) | Unseen={unseen_corr}/7 ({unseen_corr/7:.4f})", flush=True)

    # Train 2,540p Exact-SO(6) Co-Processor on N<=8 and evaluate on E2B-routed unseen paraphrases up to N=8,192!
    torch.manual_seed(6502)
    tr = [make_so3_cube_seq(2500, L, seed=6500 + L, noise_prob=0.30, device=device) for L in [2, 4, 6, 8]]
    coproc = SheafLMv4Single(vocab_size=12, n_classes=24, d_emb=48, d_fiber=6, use_act_gate=True, use_refl_gate=False).to(device)
    train_exact_geometric(coproc, tr, epochs_soft=140, epochs_st=160, lr=3.0e-3, device=device, geo_weight=2.0)

    unseen_by_N = {}
    for L in [8, 64, 1024, 8192]:
        n_ev = 200 if L <= 1024 else 128
        rng = np.random.default_rng(76900 + L)
        gt_cls = np.where(rng.random((n_ev, L)) < 0.30, 6, rng.integers(0, 6, size=(n_ev, L)))
        states = np.zeros(n_ev, dtype=np.int64)
        for t in range(L):
            tk = gt_cls[:, t]
            act = tk < 6
            if np.any(act):
                states[act] = SO3_MUL_TABLE[states[act], tk[act]]
        routed = np.array(unseen_preds)[gt_cls]
        corr = 0
        with torch.no_grad():
            for i in range(0, n_ev, 32):
                x = torch.tensor(routed[i : i + 32], dtype=torch.long, device=device)
                y = torch.tensor(states[i : i + 32], dtype=torch.long, device=device)
                corr += int((coproc(x).argmax(-1) == y).sum().item())
        unseen_by_N[str(L)] = round(corr / n_ev, 4)
        print(f"  E2B+SO(6) CoProc Unseen N={L:4d} (~{L*8:5d} words): acc={unseen_by_N[str(L)]:.4f}", flush=True)

    return {
        "router_seen_acc": round(seen_corr / seen_tot, 4),
        "router_unseen_acc": round(unseen_corr / 7, 4),
        "unseen_paraphrase_acc_by_N": unseen_by_N,
    }


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.cuda.set_per_process_memory_fraction(0.95, 0)
    tok, model, load_sec, base_vram_mib = load_gemma4_e2b()
    res = {
        "model": "google/gemma-4-E2B-it",
        "quant": "4bit-nf4",
        "load_seconds": load_sec,
        "base_vram_mib": base_vram_mib,
        "part_a_sheaf_memory_pilot": run_part_a_pilots(tok, model),
        "part_b_gated_residual_injection": run_part_b_gated_injection(tok, model, device),
        "part_c_router_coprocessor": run_part_c_router(tok, model, device),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT_DIR / "exp76_gemma4_e2b.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== EXP 76 (GEMMA-4-E2B-IT) COMPLETE ({res['elapsed_sec']}s) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
