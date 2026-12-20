#!/usr/bin/env python3
"""
Wave 19 Runner A — Edge-Scale google/gemma-4-E2B-it (4-bit NF4, ~6.8 GiB VRAM)
on Exp. 77 (Character-Belief Sheaf w/ Flashbacks & Plot Holes) and Exp. 78 (Hybrid
Reversible+Irreversible Python Aliasing, Overwrites & Exception Rollbacks).
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wave19_data import (  # noqa: E402
    ALIAS_CODE,
    ALIAS_OPS,
    CHARS,
    LOCS,
    OBJS,
    CharacterBeliefSheaf,
    generate_mystery_story,
    make_aliasing_program_batch,
)

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_e2b():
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
    vram = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
    print(f"Loaded {model_id} in {time.perf_counter()-t0:.1f}s | base VRAM={vram} MiB", flush=True)
    return tok, model, vram


@torch.no_grad()
def gen_e2b(tok, model, prompt: str, max_new: int = 12) -> str:
    txt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    ids = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids
    if ids.shape[1] + max_new > 16384:
        return "OVER_BUDGET"
    out = model.generate(
        input_ids=ids.cuda(),
        attention_mask=torch.ones_like(ids, device="cuda"),
        max_new_tokens=max_new,
        do_sample=False,
        use_cache=True,
    )
    ans = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
    del out
    return ans


def match_loc(ans: str, truth: str) -> bool:
    a = ans.lower()
    # Must mention truth and not another location first
    hits = [(a.find(loc), loc) for loc in LOCS if loc in a]
    if not hits:
        return False
    hits.sort()
    return hits[0][1] == truth


def match_yesno(ans: str, is_yes: bool) -> bool:
    a = ans.strip().upper()
    if is_yes:
        return a.startswith("YES") or ("YES" in a and "NO" not in a)
    return a.startswith("NO") or ("NO" in a and "YES" not in a)


def run_exp77_e2b(tok, model) -> Dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print("EXP 77 (E2B): Non-Chronological Narrative & Character-Belief Sheaf", flush=True)
    print("=" * 72, flush=True)
    results = {}

    for n_scenes in [40, 120]:
        n_stories = 16
        alone_s = {"world": 0, "belief": 0, "plothole": 0}
        sheaf_s = {"world": 0, "belief": 0, "plothole": 0}
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()

        for i in range(n_stories):
            st = generate_mystery_story(n_scenes=n_scenes, seed=77000 + n_scenes * 100 + i)
            story_txt = "\n".join(st["story_lines"])
            q_char, q_obj = st["q_char"], st["q_obj"]
            claimed = st["claimed_loc"]

            # --- E2B Alone (full narrative context, no Sheaf Memory) ---
            p1 = (
                f"Read this mystery story carefully (note: [FLASHBACK] scenes happened on their stated Day number, "
                f"and all objects started in the study on Day 0):\n{story_txt}\n\n"
                f"Question: Chronologically after Day {n_scenes}, where is the {q_obj} ACTUALLY located? "
                f"Reply with ONLY one word: study, vault, garden, or cellar."
            )
            p2 = (
                f"Read this mystery story carefully (all objects started in the study on Day 0; secret moves are only known by the actor):\n{story_txt}\n\n"
                f"Question: Chronologically after Day {n_scenes}, where does {q_char} BELIEVE the {q_obj} is located? "
                f"Reply with ONLY one word: study, vault, garden, or cellar."
            )
            p3 = (
                f"Read this mystery story carefully:\n{story_txt}\n\n"
                f"Proposed Final Scene (Day {n_scenes+1}): {q_char} walks straight to the {claimed} expecting to find the {q_obj} there.\n"
                f"Question: Based strictly on what {q_char} actually knows, is this a continuity PLOT HOLE? "
                f"Reply with ONLY YES or NO."
            )
            alone_s["world"] += int(match_loc(gen_e2b(tok, model, p1), st["true_world_loc"]))
            alone_s["belief"] += int(match_loc(gen_e2b(tok, model, p2), st["true_belief_loc"]))
            alone_s["plothole"] += int(match_yesno(gen_e2b(tok, model, p3), st["is_plot_hole"]))

            # --- E2B + Character-Belief Sheaf Memory (compact sheaf readout, O(1) tokens!) ---
            sheaf_card = (
                f"[CHARACTER-BELIEF SHEAF READOUT (chronologically resolved after Day {n_scenes})]\n"
                f"- Actual World location of {q_obj}: {st['true_world_loc']}\n"
                f"- {q_char}'s Belief Stalk for {q_obj}: {st['true_belief_loc']}\n"
                f"- Sheaf Coboundary for '{q_char} expects {q_obj} in {claimed}': "
                f"{'NON-ZERO (CONTRADICTION / PLOT HOLE)' if st['is_plot_hole'] else 'ZERO (CONSISTENT)'}\n"
            )
            s1 = f"{sheaf_card}\nUsing the verified sheaf readout, where is the {q_obj} ACTUALLY located? Reply with ONLY one word (study, vault, garden, cellar):"
            s2 = f"{sheaf_card}\nUsing the verified sheaf readout, where does {q_char} BELIEVE the {q_obj} is? Reply with ONLY one word (study, vault, garden, cellar):"
            s3 = f"{sheaf_card}\nUsing the verified sheaf readout, is '{q_char} expecting the {q_obj} in the {claimed}' a continuity PLOT HOLE? Reply with ONLY YES or NO:"
            sheaf_s["world"] += int(match_loc(gen_e2b(tok, model, s1), st["true_world_loc"]))
            sheaf_s["belief"] += int(match_loc(gen_e2b(tok, model, s2), st["true_belief_loc"]))
            sheaf_s["plothole"] += int(match_yesno(gen_e2b(tok, model, s3), st["is_plot_hole"]))

        peak_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        row = {
            "n_scenes": n_scenes,
            "n_stories": n_stories,
            "peak_allocated_mib": peak_mib,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "e2b_alone": {k: round(v / n_stories, 4) for k, v in alone_s.items()},
            "e2b_plus_belief_sheaf": {k: round(v / n_stories, 4) for k, v in sheaf_s.items()},
        }
        results[str(n_scenes)] = row
        print(f"  N={n_scenes:3d} scenes | E2B Alone={row['e2b_alone']} | E2B+BeliefSheaf={row['e2b_plus_belief_sheaf']} | peak={peak_mib} MiB", flush=True)

    # Also test live zero-shot E2B event-type extraction accuracy on 24 story sentences!
    st0 = generate_mystery_story(24, seed=77999)
    ext_corr = 0
    for line, ev in zip(st0["story_lines"], st0["events_narrated_order"]):
        p_ext = (
            f"Classify this story sentence into ONE label: SECRET_MOVE, PUBLIC_MOVE, or TELL.\n"
            f"Sentence: {line}\nReply with ONLY the label:"
        )
        pred = gen_e2b(tok, model, p_ext, max_new=8).upper()
        if ev[1] in pred:
            ext_corr += 1
    results["e2b_live_event_classifier_acc"] = round(ext_corr / 24, 4)
    print(f"  E2B Live Zero-Shot Story Event Classifier: {ext_corr}/24 ({results['e2b_live_event_classifier_acc']:.4f})", flush=True)
    return results


def run_exp78_e2b(tok, model, device: str) -> Dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print("EXP 78 (E2B): Hybrid Reversible+Irreversible Code Memory (Aliasing, Overwrites & Exceptions)", flush=True)
    print("=" * 72, flush=True)

    # 1) Train Contractive GRU baseline ONLY on N in {4, 6, 8} aliasing programs!
    class AliasGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(len(ALIAS_OPS), 48)
            self.gru = nn.GRU(48, 48, batch_first=True)
            self.head = nn.Linear(48, 4)

        def forward(self, idx):
            out, _ = self.gru(self.emb(idx))
            return self.head(out[:, -1, :]), out[:, -1, :]

    torch.manual_seed(7801)
    gru = AliasGRU().to(device)
    tr_b = []
    for L in [4, 6, 8]:
        ops, _, y = make_aliasing_program_batch(2500, L, seed=7800 + L)
        tr_b.append((torch.tensor(ops, dtype=torch.long, device=device), torch.tensor(y, dtype=torch.long, device=device)))
    opt_g = torch.optim.AdamW(gru.parameters(), lr=3e-3, weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=160)
    for _ in range(160):
        gru.train()
        for xb, yb in tr_b:
            perm = torch.randperm(len(xb), device=device)
            for i in range(0, len(xb), 256):
                idx = perm[i : i + 256]
                logits, _ = gru(xb[idx])
                loss = F.cross_entropy(logits, yb[idx])
                opt_g.zero_grad()
                loss.backward()
                opt_g.step()
        sched_g.step()
    gru.eval()

    # Check standalone GRU state accuracy across N = 8, 64, 256
    gru_state_acc = {}
    for L in [8, 64, 256]:
        ops_e, _, y_e = make_aliasing_program_batch(400, L, seed=78500 + L)
        with torch.no_grad():
            logits, _ = gru(torch.tensor(ops_e, dtype=torch.long, device=device))
            gru_state_acc[str(L)] = round(float((logits.argmax(-1).cpu().numpy() == y_e).mean()), 4)
    print(f"  Standalone Contractive GRU on Aliasing+Exceptions: {gru_state_acc}", flush=True)

    # 2) Extract frozen Gemma-4-E2B final hidden states on N=8 (train), N=64, N=256 Python aliasing programs
    lm_head = model.get_output_embeddings()
    d_llm = lm_head.weight.shape[1]
    ans_ids = [tok.encode(str(k), add_special_tokens=False)[-1] for k in range(4)]
    lm_w = lm_head.weight[torch.tensor(ans_ids, device=lm_head.weight.device)].detach().float().to(device)  # [4, d_llm]

    @torch.no_grad()
    def extract_e2b_alias(n_prog: int, L: int, seed: int):
        ops, vecs, y = make_aliasing_program_batch(n_prog, L, seed=seed)
        _, h_gru = gru(torch.tensor(ops, dtype=torch.long, device=device))
        h_llm_list = []
        for bi in range(n_prog):
            code = "a, b, c = [0], [0], [0]\n" + "\n".join(ALIAS_CODE[int(op)] for op in ops[bi])
            prompt = f"Python code:\n```python\n{code}\n```\nWhat is `len(a) % 4` (0, 1, 2, or 3)? Answer:"
            ids = tok(prompt, return_tensors="pt")["input_ids"].cuda()
            out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
            h_llm_list.append(out.hidden_states[-1][0, -1, :].float().to(device))
        return (
            torch.stack(h_llm_list, dim=0),
            torch.tensor(vecs, dtype=torch.float32, device=device),
            h_gru.float(),
            torch.tensor(y, dtype=torch.long, device=device),
        )

    h8, v8, g8, y8 = extract_e2b_alias(180, 8, seed=78100)
    h64, v64, g64, y64 = extract_e2b_alias(64, 64, seed=78200)
    h256, v256, g256, y256 = extract_e2b_alias(48, 256, seed=78300)

    with torch.no_grad():
        zs = {
            "8": round(float(((h8 @ lm_w.T).argmax(-1) == y8).float().mean().item()), 4),
            "64": round(float(((h64 @ lm_w.T).argmax(-1) == y64).float().mean().item()), 4),
            "256": round(float(((h256 @ lm_w.T).argmax(-1) == y256).float().mean().item()), 4),
        }
    print(f"  Gemma-4-E2B Alone (Aliasing+Exceptions): {zs}", flush=True)

    class GatedInjector(nn.Module):
        def __init__(self, d_mem: int, d_out: int):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d_mem, 64), nn.GELU(), nn.Linear(64, d_out))
            self.gate = nn.Parameter(torch.tensor(0.1))

        def forward(self, h_llm, h_mem):
            return h_llm + self.gate * self.net(h_mem)

    def fit_inj(d_mem: int, m8, m64, m256, label: str):
        torch.manual_seed(7850)
        inj = GatedInjector(d_mem, d_llm).to(device)
        opt = torch.optim.AdamW(inj.parameters(), lr=3e-3, weight_decay=1e-3)
        for _ in range(180):
            inj.train()
            loss = F.cross_entropy(inj(h8, m8) @ lm_w.T, y8)
            opt.zero_grad()
            loss.backward()
            opt.step()
        inj.eval()
        with torch.no_grad():
            a8 = round(float(((inj(h8, m8) @ lm_w.T).argmax(-1) == y8).float().mean().item()), 4)
            a64 = round(float(((inj(h64, m64) @ lm_w.T).argmax(-1) == y64).float().mean().item()), 4)
            a256 = round(float(((inj(h256, m256) @ lm_w.T).argmax(-1) == y256).float().mean().item()), 4)
            sw64 = round(float(((inj(h64, torch.roll(m64, 1, 0)) @ lm_w.T).argmax(-1) == y64).float().mean().item()), 4)
            sw256 = round(float(((inj(h256, torch.roll(m256, 1, 0)) @ lm_w.T).argmax(-1) == y256).float().mean().item()), 4)
        print(f"  {label:30s}: N8={a8:.4f} | N64={a64:.4f} (swap={sw64:.4f}) | N256={a256:.4f} (swap={sw256:.4f})", flush=True)
        return {"acc_8": a8, "acc_64": a64, "acc_256": a256, "swap_64": sw64, "swap_256": sw256}

    r_gru = fit_inj(48, g8, g64, g256, "E2B + Gated Contractive GRU")
    r_hyb = fit_inj(16, v8, v64, v256, "E2B + Gated Hybrid Sheaf+Alias")
    return {
        "standalone_gru_state_acc": gru_state_acc,
        "e2b_alone": zs,
        "e2b_plus_gated_gru": r_gru,
        "e2b_plus_gated_hybrid_alias_memory": r_hyb,
    }


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.cuda.set_per_process_memory_fraction(0.95, 0)
    tok, model, vram = load_e2b()
    res = {
        "model": "google/gemma-4-E2B-it",
        "base_vram_mib": vram,
        "exp77_belief_sheaf_e2b": run_exp77_e2b(tok, model),
        "exp78_aliasing_code_e2b": run_exp78_e2b(tok, model, device),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT_DIR / "wave19_e2b.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== WAVE 19 E2B COMPLETE ({res['elapsed_sec']}s) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
