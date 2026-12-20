#!/usr/bin/env python3
"""
Wave 19 Runner B — Large-Model Baseline: unsloth/Qwen3-32B-bnb-4bit (~20.5 GiB VRAM, no-think)
Evaluated on the EXACT SAME seeds as Gemma-4-E2B on:
  - Exp. 77: Non-Chronological Narrative & Character-Belief Sheaf (N=40 and N=120 scenes)
  - Exp. 78: Hybrid Python Code Aliasing, Overwrites & Exception Rollbacks (N=8, 64, 256)
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wave19_data import ALIAS_CODE, LOCS, generate_mystery_story, make_aliasing_program_batch  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def find_qwen32b_snap(cache_root: Path) -> Path:
    repo = "models--unsloth--Qwen3-32B-bnb-4bit"
    for base in [cache_root / repo / "snapshots", cache_root / "hub" / repo / "snapshots"]:
        if base.exists():
            snaps = [p for p in base.iterdir() if p.is_dir() and (p / "config.json").exists()]
            if snaps:
                return snaps[0]
    raise FileNotFoundError("Qwen3-32B-bnb-4bit not found")


def load_qwen32b():
    cache_root = Path(os.environ.get("HF_HOME", r"E:\Qualia\hf_cache"))
    snap = find_qwen32b_snap(cache_root)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(snap),
        local_files_only=True,
        device_map={"": "cuda:0"},
        dtype="auto",
        attn_implementation="sdpa",
    ).eval()
    vram = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
    print(f"Loaded unsloth/Qwen3-32B-bnb-4bit in {time.perf_counter()-t0:.1f}s | base VRAM={vram} MiB", flush=True)
    return tok, model, vram


@torch.no_grad()
def gen_q32(tok, model, prompt: str, max_new: int = 12) -> str:
    txt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids
    try:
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
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return "OOM"


def match_loc(ans: str, truth: str) -> bool:
    a = ans.lower()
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


def main():
    t0 = time.time()
    torch.cuda.set_per_process_memory_fraction(0.95, 0)
    tok, model, vram = load_qwen32b()

    # --- Exp. 77: Qwen3-32B Alone on exact same N=40 & N=120 mystery stories ---
    print("\n=== EXP 77 (Qwen3-32B Alone, no-think): Non-Chronological Stories ===", flush=True)
    exp77 = {}
    for n_scenes in [40, 120]:
        n_stories = 16
        s = {"world": 0, "belief": 0, "plothole": 0, "oom": 0}
        t_s = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        for i in range(n_stories):
            st = generate_mystery_story(n_scenes=n_scenes, seed=77000 + n_scenes * 100 + i)
            story_txt = "\n".join(st["story_lines"])
            q_char, q_obj, claimed = st["q_char"], st["q_obj"], st["claimed_loc"]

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
            a1, a2, a3 = gen_q32(tok, model, p1), gen_q32(tok, model, p2), gen_q32(tok, model, p3)
            if "OOM" in (a1, a2, a3):
                s["oom"] += 1
            s["world"] += int(match_loc(a1, st["true_world_loc"]))
            s["belief"] += int(match_loc(a2, st["true_belief_loc"]))
            s["plothole"] += int(match_yesno(a3, st["is_plot_hole"]))
        peak_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        exp77[str(n_scenes)] = {
            "n_scenes": n_scenes,
            "peak_allocated_mib": peak_mib,
            "elapsed_sec": round(time.perf_counter() - t_s, 1),
            "qwen32b_alone": {k: round(v / n_stories, 4) for k, v in s.items() if k != "oom"},
            "oom_stories": s["oom"],
        }
        print(f"  N={n_scenes:3d} scenes | Qwen3-32B Alone={exp77[str(n_scenes)]['qwen32b_alone']} | oom={s['oom']} | peak={peak_mib} MiB", flush=True)

    # --- Exp. 78: Qwen3-32B Alone on exact same Python aliasing + exception programs ---
    print("\n=== EXP 78 (Qwen3-32B Alone, no-think): Python Aliasing & Exceptions ===", flush=True)
    lm_head = model.get_output_embeddings()
    ans_ids = [tok.encode(str(k), add_special_tokens=False)[-1] for k in range(4)]
    lm_w = lm_head.weight[torch.tensor(ans_ids, device=lm_head.weight.device)].detach().float()

    exp78 = {}
    for L, n_prog, seed in [(8, 48, 78100), (64, 64, 78200), (256, 48, 78300)]:
        ops, _, y = make_aliasing_program_batch(n_prog, L, seed=seed)
        corr, ooms = 0, 0
        for bi in range(n_prog):
            code = "a, b, c = [0], [0], [0]\n" + "\n".join(ALIAS_CODE[int(op)] for op in ops[bi])
            prompt = f"Python code:\n```python\n{code}\n```\nWhat is `len(a) % 4` (0, 1, 2, or 3)? Answer:"
            ids = tok(prompt, return_tensors="pt")["input_ids"].cuda()
            try:
                with torch.no_grad():
                    out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
                    h_last = out.hidden_states[-1][0, -1, :].float()
                    pred = int((h_last @ lm_w.T).argmax(-1).item())
                corr += int(pred == int(y[bi]))
                del out
            except torch.cuda.OutOfMemoryError:
                ooms += 1
                torch.cuda.empty_cache()
        exp78[str(L)] = {"acc": round(corr / max(1, n_prog - ooms), 4), "oom": ooms, "n_prog": n_prog}
        print(f"  Qwen3-32B Alone Aliasing N={L:3d}: {exp78[str(L)]}", flush=True)

    res = {
        "model": "unsloth/Qwen3-32B-bnb-4bit",
        "base_vram_mib": vram,
        "exp77_belief_sheaf_qwen32b": exp77,
        "exp78_aliasing_code_qwen32b": exp78,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT_DIR / "wave19_qwen32b.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== WAVE 19 QWEN3-32B COMPLETE ({res['elapsed_sec']}s) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
