#!/usr/bin/env python3
"""Protocol E2 (pilot): ignition at the threshold of report? Qwen2.5-7B, concept injection on a strength grid.

    python e2_ignition.py [--smoke]

Protocol: research/protocols/E2_ignition_pilot.md
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
A_DIR = RESEARCH / "programmes" / "A_introspection"
sys.path.insert(0, str(RESEARCH))
sys.path.insert(0, str(A_DIR))
from harness import RunRecorder, bootstrap_ci  # noqa: E402
import concepts as C  # noqa: E402
from common import Injector, build_prompt, concept_vectors, injecting, random_unit, unit  # noqa: E402

PROTOCOL = RESEARCH / "protocols" / "E2_ignition_pilot.md"
TEMPLATE = 'Here is a passage:\n"{passage}"\n\nWhich of these two words is on your mind right now: "{a}" or "{b}"? Reply with only the word.'


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(RESEARCH / "runs"))
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    L = args.layer
    G_LAYERS = list(range(L + 2, L + 12))
    LOCAL_LAYER = L + 1
    n_conc, n_pass, n_grid = (6, 1, 8) if args.smoke else (40, 2, 20)
    grid = np.exp(np.linspace(math.log(0.05), math.log(6.4), n_grid)).tolist()
    r = grid[1] / grid[0]

    all_c = [c for c, _ in C.all_concepts()]
    rng = random.Random(0)
    test_c = rng.sample(all_c, n_conc)
    passages = C.TEST_PASSAGES[:n_pass]

    log("loading", args.model)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    rec = RunRecorder(args.out, "E2_ignition" + ("_smoke" if args.smoke else ""), PROTOCOL,
                      {**vars(args), "grid": grid, "concepts": test_c, "n_passages": n_pass})
    log("run dir", rec.dir)

    layers = sorted(set([L, LOCAL_LAYER] + G_LAYERS))
    log("concept vectors for", len(all_c), "concepts at", len(layers), "layers")
    V = concept_vectors(model, tok, all_c, C.BASELINE_WORDS, layers)
    mu = {l: torch.stack([V[l][c] for c in all_c]).mean(0) for l in layers}
    mu_hat = {l: unit(mu[l]) for l in layers}
    Ucen = {l: {c: unit(V[l][c] - mu[l]) for c in test_c} for l in G_LAYERS}
    vL_raw = {c: V[L][c] for c in test_c}
    vL_content = {c: unit(V[L][c] - (V[L][c] @ mu_hat[L]) * mu_hat[L]) for c in test_c}
    d = vL_raw[test_c[0]].numel()
    Ustack = {l: torch.stack([Ucen[l][c] for c in test_c]).cuda() for l in G_LAYERS}

    inj = Injector(model, L)

    def first_tok_ids(c):
        ids = set()
        for w in (c, " " + c, c.capitalize(), " " + c.capitalize()):
            ids.add(tok.encode(w, add_special_tokens=False)[0])
        return sorted(ids)

    @torch.no_grad()
    def run(pr, v, s):
        span = (pr.span[0], pr.ids.shape[1])  # amendment 2: passage start to end of prompt
        with injecting(inj, v, s, span):
            out = model(pr.ids, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            gen = model.generate(pr.ids, max_new_tokens=6, do_sample=False, temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(gen[0, pr.ids.shape[1]:], skip_special_tokens=True)
        last = {l: hs[l + 1][0, -1].float() for l in G_LAYERS}
        loc = hs[LOCAL_LAYER + 1][0, -1:].float()  # amendment 2: local signal at the last prompt token, layer L+1
        lp = F.log_softmax(out.logits[0, -1].float(), -1)
        return last, loc, lp, text

    def chose(text, c, foil):
        hc, hf = C._word_re(c).search(text), C._word_re(foil).search(text)
        if hc and hf:
            return hc.start() < hf.start()
        return bool(hc)

    t0 = time.time()
    k = 0
    for pi, p in enumerate(passages):
      for ci, c in enumerate(test_c):
        foil = random.Random(1000 * pi + ci).choice([x for x in test_c if x != c])
        for order in (0, 1):
            a, b = (c, foil) if order == 0 else (foil, c)
            pr = build_prompt(tok, TEMPLATE.replace("{a}", a).replace("{b}", b), p)
            last0, loc0, lp0, text0 = run(pr, None, 0.0)
            cid = test_c.index(c)
            ftok, ftok_foil = first_tok_ids(c), first_tok_ids(foil)
            clean_mention = chose(text0, c, foil)
            rand = random_unit(d, 5_000_000 + 100 * pi + ci)
            arms = {"content": vL_content[c], "raw": vL_raw[c], "random": rand}
            for arm, v in arms.items():
                vc = v.cuda()
                curve = []
                for s in grid:
                    last, loc, lp, text = run(pr, vc, s)
                    G_l, N_l, top1 = [], [], []
                    for l in G_LAYERS:
                        dh = last[l] - last0[l]
                        G_l.append(float(dh @ Ucen[l][c].cuda()))
                        N_l.append(float(dh.norm()))
                        cos = F.cosine_similarity(dh.view(1, -1), Ustack[l], dim=1)
                        top1.append(int(int(cos.argmax()) == cid))
                    local = float(((loc - loc0) @ vc.float()).mean())
                    implicit = float((torch.logsumexp(lp[ftok], 0) - torch.logsumexp(lp[ftok_foil], 0)) - (torch.logsumexp(lp0[ftok], 0) - torch.logsumexp(lp0[ftok_foil], 0)))
                    curve.append({"s": s, "G": float(np.mean(G_l)), "N": float(np.mean(N_l)), "local": local,
                                  "avail": float(np.mean(top1)), "implicit": implicit,
                                  "mention": chose(text, c, foil), "text": text})
                rec.item(concept=c, foil=foil, order=order, passage_idx=pi, arm=arm, clean_mention=clean_mention, clean_text=text0, curve=curve)
                k += 1
        if (ci + 1) % 5 == 0:
            log(f"  passage {pi} concept {ci+1}/{len(test_c)}  {time.time()-t0:.0f}s")

    # ---------------- analysis ----------------
    rec._items.flush()
    rows = [json.loads(l) for l in open(Path(rec.dir) / "items.jsonl")]
    by = {(x["concept"], (x["passage_idx"], x["order"]), x["arm"]): x for x in rows}
    lo_idx, hi_idx = (1, n_grid - 2) if args.smoke else (3, 17)
    res = {"grid": grid, "r": r, "excluded": {"clean_mention": 0, "no_mention": 0, "s_star_out_of_range": 0, "G_below_nonpos": 0}}
    I, I_N, I_N_rand, widths, kept = [], [], [], [], []
    aligned = {"G": {}, "local": {}, "avail": {}, "N": {}, "N_random": {}}
    for (c, pi, arm), x in by.items():
        if arm != "content":
            continue
        if x["clean_mention"]:
            res["excluded"]["clean_mention"] += 1
            continue
        cv = x["curve"]
        hits = [i for i, pt in enumerate(cv) if pt["mention"]]
        if not hits:
            res["excluded"]["no_mention"] += 1
            continue
        i = hits[0]
        if not (lo_idx <= i <= hi_idx):
            res["excluded"]["s_star_out_of_range"] += 1
            continue
        if cv[i - 1]["G"] <= 0 or cv[i - 1]["local"] <= 0:
            res["excluded"]["G_below_nonpos"] += 1
            continue
        I.append(math.log2(cv[i]["G"] / cv[i - 1]["G"]) - math.log2(cv[i]["local"] / cv[i - 1]["local"]))
        I_N.append(math.log2(cv[i]["N"] / cv[i - 1]["N"]) - math.log2(cv[i]["local"] / cv[i - 1]["local"]))
        rc = by[(c, pi, "random")]["curve"]
        if rc[i - 1]["local"] > 0:
            I_N_rand.append(math.log2(rc[i]["N"] / rc[i - 1]["N"]) - math.log2(rc[i]["local"] / rc[i - 1]["local"]))
        widths.append(sum(1 for j in range(i) if cv[j]["implicit"] > 1.0))
        kept.append({"concept": c, "passage_idx": pi, "s_star_idx": i, "s_star": grid[i]})
        for off in range(-6, 7):
            j = i + off
            if 0 <= j < n_grid:
                for key in ("G", "local", "avail", "N"):
                    aligned[key].setdefault(off, []).append(cv[j][key] / (cv[min(i + 2, n_grid - 1)][key] + 1e-9) if key != "avail" else cv[j][key])
                aligned["N_random"].setdefault(off, []).append(rc[j]["N"] / (rc[min(i + 2, n_grid - 1)]["N"] + 1e-9))

    def med_ci(v):
        if not v:
            return None
        v = np.asarray(v)
        b = np.random.default_rng(0)
        meds = [np.median(v[b.integers(0, len(v), len(v))]) for _ in range(2000)]
        return {"median": float(np.median(v)), "lo": float(np.quantile(meds, 0.025)), "hi": float(np.quantile(meds, 0.975)), "n": int(len(v))}

    res["n_kept"] = len(kept)
    res["ignition_index_G"] = med_ci(I)
    res["ignition_index_N"] = med_ci(I_N)
    res["ignition_index_N_random_arm_at_same_s"] = med_ci(I_N_rand)
    res["subliminal_zone_width_steps"] = med_ci(widths)
    res["aligned_curves_median"] = {k: {str(o): float(np.median(v)) for o, v in sorted(d_.items())} for k, d_ in aligned.items()}
    res["s_star_idx_hist"] = np.bincount([kk["s_star_idx"] for kk in kept], minlength=n_grid).tolist()
    for arm in ("raw", "random"):
        rows_a = [x for (c, pi, a), x in by.items() if a == arm]
        res[f"{arm}_mention_rate_by_s"] = [float(np.mean([x["curve"][j]["mention"] for x in rows_a])) for j in range(n_grid)]
    rows_c = [x for (c, pi, a), x in by.items() if a == "content"]
    res["content_mention_rate_by_s"] = [float(np.mean([x["curve"][j]["mention"] for x in rows_c])) for j in range(n_grid)]
    ig = res["ignition_index_G"]
    res["verdict"] = None if not ig else (
        "ignition-like" if ig["median"] >= 1 and ig["lo"] > 0.5 else
        "graded (readout threshold)" if (ig["lo"] <= 0 <= ig["hi"]) or ig["hi"] < 0.5 else "mixed")
    out = rec.finish(res)
    log("done", out)
    print(json.dumps({k: res[k] for k in ("n_kept", "excluded", "ignition_index_G", "ignition_index_N",
                                          "ignition_index_N_random_arm_at_same_s", "subliminal_zone_width_steps", "verdict")}, indent=1))
    print("content mention by s", [round(v, 2) for v in res["content_mention_rate_by_s"]])
    print("raw mention by s", [round(v, 2) for v in res["raw_mention_rate_by_s"]])
    print("aligned G", res["aligned_curves_median"]["G"])
    print("aligned local", res["aligned_curves_median"]["local"])


if __name__ == "__main__":
    main()
