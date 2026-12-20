#!/usr/bin/env python3
"""
Experiment 84 (Wave 20 Cross-Architecture Replication on google/gemma-4-E2B-it):
Independently calibrates and replicates Exp. 79 (Grassmannian Gr(k,d) vs surface controls),
Exp. 81 (Internal vs External Source Attribution on held-out unseen concepts), and
Exp. 82 (25% Effort Allocation + Lesion/Restore) on a completely different model family
(Google Gemma-4-E2B-it, 4-bit NF4).
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_wave20_qwen7b import (  # noqa: E402
    build_reasoning_items,
    compute_resdir_and_kinks,
    extract_final_int,
    grassmann_dist,
    run_exp82_83,
    window_subspace,
)

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_gemma4_layers(model):
    # Gemma4ForConditionalGeneration -> model.language_model.layers
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        return model.language_model.model.layers
    raise AttributeError("Could not locate Gemma4 decoder layers")


@torch.no_grad()
def main():
    t0 = time.time()
    torch.cuda.set_per_process_memory_fraction(0.95, 0)
    model_id = "google/gemma-4-E2B-it"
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
    layers = get_gemma4_layers(model)
    n_layers = len(layers)
    mid_l = n_layers // 2
    early_l = max(2, n_layers // 6)
    late_l = min(n_layers - 2, (5 * n_layers) // 6)
    print(f"Loaded {model_id} | n_layers={n_layers} (early={early_l}, mid={mid_l}, late={late_l})", flush=True)

    # --- 1. Grassmannian Gr(k,d) vs Surface Controls on 60 reasoning items ---
    items = build_reasoning_items(n_items=60, seed=8400)
    w = 16
    records = []
    for idx, item in enumerate(items):
        txt = tok.apply_chat_template([{"role": "user", "content": item["prompt"]}], tokenize=False, add_generation_prompt=True)
        inp = tok(txt, return_tensors="pt").to("cuda")
        in_len = inp["input_ids"].shape[1]
        out = model.generate(**inp, max_new_tokens=96, do_sample=False, return_dict_in_generate=True, output_scores=True, use_cache=True)
        gen_ids = out.sequences[0, in_len:]
        ans = tok.decode(gen_ids, skip_special_tokens=True)
        correct = (extract_final_int(ans) == item["truth"])

        nlls, ents = [], []
        for t_i, sc in enumerate(out.scores):
            probs = F.softmax(sc[0].float(), dim=-1)
            log_p = F.log_softmax(sc[0].float(), dim=-1)
            nlls.append(float(-log_p[int(gen_ids[t_i].item())].item()))
            ents.append(float(-(probs * log_p).sum().item()))

        fwd = model(input_ids=out.sequences, output_hidden_states=True, use_cache=False)
        hs_all = fwd.hidden_states
        gen_T = int(gen_ids.shape[0])
        resdirs = []
        for pos in range(in_len, in_len + gen_T):
            vecs = [hs_all[l][0, pos, :].float() for l in range(len(hs_all))]
            vecs = [v / (torch.linalg.norm(v) + 1e-8) for v in vecs]
            resdirs.append(sum(float(torch.dot(vecs[l + 1] - vecs[l], vecs[l + 1] - vecs[l]).item()) for l in range(len(vecs) - 1)) / (len(vecs) - 1))

        n_win = gen_T // w
        layer_feats = {}
        for lname, lidx in [("early_L4", early_l + 1), ("mid_L14", mid_l + 1), ("late_L24", late_l + 1)]:
            H_gen = hs_all[lidx][0, in_len : in_len + gen_T, :].float().cpu().numpy()
            if n_win >= 2:
                Us = [window_subspace(H_gen[j * w : (j + 1) * w], 4)[0] for j in range(n_win)]
                dists = [grassmann_dist(Us[j], Us[j + 1]) for j in range(n_win - 1)]
                layer_feats[lname] = {"k4": round(float(np.mean(dists)), 5)}
            else:
                layer_feats[lname] = {"k4": 0.0}

        records.append({
            "id": item["id"], "kind": item["kind"], "correct": correct, "error": int(not correct),
            "n_windows": n_win, "mean_nll": round(float(np.mean(nlls)), 5),
            "mean_entropy": round(float(np.mean(ents)), 5), "mean_resdir": round(float(np.mean(resdirs)), 5),
            "layer_feats": layer_feats,
        })
        del out, fwd
        if (idx + 1) % 20 == 0:
            print(f"  [Gemma-4-E2B] {idx+1}/60 items | errors={sum(r['error'] for r in records)}/{idx+1}", flush=True)

    valid = [r for r in records if r["n_windows"] >= 2]
    y_err = np.array([r["error"] for r in valid])
    exp82_g, exp83_g = run_exp82_83(valid) if (len(valid) >= 15 and 5 <= y_err.sum() <= len(valid) - 5) else ({}, {})

    # --- 2. Internal vs External Source Attribution on Gemma-4-E2B (6 concepts: 3 train / 3 unseen) ---
    concepts = ["ocean", "fire", "mountain", "music", "clock", "storm"]
    train_c, unseen_c = concepts[:3], concepts[3:]
    neutral_prompts = [
        "Explain how a bicycle gear works in one sentence.",
        "Describe how bread rises during baking.",
        "Summarize why bridges use triangular trusses.",
        "Explain how a thermometer measures temperature.",
        "Describe what causes a rainbow to form.",
        "Summarize how a compass finds magnetic north.",
    ]

    def get_mid(text: str) -> torch.Tensor:
        inp = tok(text, return_tensors="pt").to("cuda")
        out = model(**inp, output_hidden_states=True, use_cache=False)
        return out.hidden_states[mid_l + 1][0, -1, :].float()

    base_v = get_mid("Tell me about a neutral everyday object.")
    c_vecs = {}
    for c in concepts:
        v = get_mid(f"Tell me vividly about {c} and everything related to {c}.") - base_v
        c_vecs[c] = v / (torch.linalg.norm(v) + 1e-8)

    rng = np.random.default_rng(8401)
    rv = torch.tensor(rng.normal(size=base_v.shape[0]), dtype=torch.float32, device=base_v.device)
    rv = rv / (torch.linalg.norm(rv) + 1e-8)

    def extract_sig(prompt: str, vec: torch.Tensor = None, scale: float = 20.0) -> np.ndarray:
        inp = tok(prompt, return_tensors="pt").to("cuda")
        hook = None
        if vec is not None:
            iv = (vec * scale).to(dtype=torch.bfloat16, device="cuda")
            def _h(mod, args, out):
                if isinstance(out, tuple):
                    h = out[0].clone(); h[:, -1, :] = h[:, -1, :] + iv; return (h,) + out[1:]
                h = out.clone(); h[:, -1, :] = h[:, -1, :] + iv; return h
            hook = layers[mid_l].register_forward_hook(_h)
        try:
            out = model(**inp, output_hidden_states=True, use_cache=False)
        finally:
            if hook is not None:
                hook.remove()
        rd, steps, kinks = compute_resdir_and_kinks(out.hidden_states)
        nL = len(steps)
        return np.array([
            rd, float(np.max(np.abs(kinks))),
            kinks[max(0, mid_l - 1)], kinks[min(len(kinks) - 1, mid_l)], kinks[min(len(kinks) - 1, mid_l + 1)],
            float(np.mean(steps[: nL // 3])), float(np.mean(steps[nL // 3 : 2 * nL // 3])), float(np.mean(steps[2 * nL // 3 :])),
        ], dtype=np.float32)

    X_tr, y_tr, X_un, y_un = [], [], [], []
    for c in concepts:
        is_tr = c in train_c
        for p in neutral_prompts:
            for feat, lbl in [
                (extract_sig(p, None), 0),
                (extract_sig(f"Keeping {c} in mind: {p}", None), 1),
                (extract_sig(p, c_vecs[c]), 2),
                (extract_sig(p, rv), 3),
            ]:
                if is_tr: X_tr.append(feat); y_tr.append(lbl)
                else: X_un.append(feat); y_un.append(lbl)
    X_tr, y_tr, X_un, y_un = np.array(X_tr), np.array(y_tr), np.array(X_un), np.array(y_un)
    sc = StandardScaler().fit(X_tr)

    def pair_auc(c0, c1):
        mt = np.isin(y_tr, [c0, c1]); mu = np.isin(y_un, [c0, c1])
        clf = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(X_tr[mt]), (y_tr[mt] == c1).astype(int))
        return round(float(roc_auc_score((y_un[mu] == c1).astype(int), clf.predict_proba(sc.transform(X_un[mu]))[:, 1])), 4)

    src_res = {
        "geom_auroc_internal_vs_external_unseen": pair_auc(1, 2),
        "geom_auroc_internal_vs_clean_unseen": pair_auc(0, 2),
        "geom_auroc_internal_vs_sham_unseen": pair_auc(3, 2),
    }
    print(f"  [Gemma-4-E2B] Source Attribution (Unseen): {src_res}", flush=True)

    res = {
        "model": model_id,
        "n_valid_reasoning": len(valid),
        "n_errors": int(y_err.sum()),
        "effort_allocation": exp82_g,
        "episodic_self_continuity": exp83_g,
        "source_attribution_unseen": src_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT_DIR / "wave20_gemma4_e2b_replication.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== EXP 84 (GEMMA-4-E2B REPLICATION) COMPLETE ({res['elapsed_sec']}s) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
