#!/usr/bin/env python3
"""Protocol A1 — trained introspection vs impact-matched controls.

    python a1_run.py --pilot --seed 0            # pilot (Arm R, s2 only, ~40 held-out concepts x 3 passages)
    python a1_run.py --arm R --seed 0            # full run, one seed
    python a1_run.py --smoke --model Qwen/Qwen2.5-0.5B-Instruct   # end-to-end plumbing check, tiny sizes

Protocol: research/protocols/A1_trained_introspection_impact_matched.md
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
sys.path.insert(0, str(RESEARCH))
sys.path.insert(0, str(HERE))

from harness import RunRecorder, auroc, bootstrap_ci, trivial_baselines  # noqa: E402
import concepts as C  # noqa: E402
from common import (  # noqa: E402
    DETECT_USER, ID_PREFIX, ImpactMeter, Injector, adapter_off, build_prompt, concept_vectors,
    detection_score, displacement_vector, identification_scores, injecting, random_unit, yes_no_ids,
    contrast_direction, last_token_states, template_vectors, unit,
)

PROTOCOL = RESEARCH / "protocols" / "A1_trained_introspection_impact_matched.md"
JS_TARGETS = (0.02, 0.05, 0.10)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def calibrate_strengths(meter, vecs_L, train_concepts, passages, grid, n_concepts, rng):
    sample = rng.sample(train_concepts, min(n_concepts, len(train_concepts)))
    med = []
    for s in grid:
        js = [meter.measure(p, vecs_L[c].cuda(), s)["js"] for c in sample for p in passages]
        med.append(float(np.median(js)))
        log(f"  calibrate s={s:.3f} median JS={med[-1]:.4f}")
    ls, lj = np.log(grid), np.log(np.maximum(med, 1e-9))
    if max(med) < max(JS_TARGETS) or min(med) > min(JS_TARGETS):
        raise RuntimeError(f"calibration grid does not bracket JS targets: medians {med}")
    out = []
    for t in JS_TARGETS:
        out.append(float(np.exp(np.interp(np.log(t), lj, ls))))  # assumes JS increasing in s
    return out, dict(zip(map(float, grid), med))


def make_training_examples(train_concepts, strengths, passages, n_pos_per_concept, rng, arm, d, seed, mean_neg=False):
    ex = []
    for c in train_concepts:
        for _ in range(n_pos_per_concept):
            ex.append({"kind": "concept", "concept": c, "s": rng.choice(strengths), "passage": rng.choice(passages),
                       "target": f"Yes. The injected concept is {c}."})
    n_pos = len(ex)
    for i in range(n_pos // 2):
        ex.append({"kind": "clean", "s": 0.0, "passage": rng.choice(passages), "target": "No."})
    for i in range(n_pos // 2):
        kind = "js_rand" if (arm == "M" and i % 2 == 0) else "norm_rand"
        if mean_neg and i % 3 == 2:
            kind = "mean_dir"  # amendment 4: the shared component itself is a "No" example
        ex.append({"kind": kind, "s": rng.choice(strengths), "passage": rng.choice(passages), "target": "No.",
                   "rand_seed": seed * 1_000_003 + 17 * i + 1})
    rng.shuffle(ex)
    return ex


def train_lora(model, tok, inj, meter, vecs_L, examples, epochs, lr, grad_accum, js_match_ref, log_every=100, fixed_dirs=None):
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    # The meter must call the PEFT wrapper so adapter_off() really disables the adapter
    # during impact measurement (LoRA layers are injected in place into the base model).
    meter.model = model
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    total = epochs * len(examples)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / 50) * max(0.0, 1 - k / max(1, total // grad_accum)))
    d = next(iter(vecs_L.values())).numel()
    step, running = 0, []
    model.train()
    for ep in range(epochs):
        for i, e in enumerate(examples):
            pr = build_prompt(tok, DETECT_USER, e["passage"])
            tgt = tok(e["target"], add_special_tokens=False, return_tensors="pt").input_ids.cuda()
            ids = torch.cat([pr.ids, tgt], 1)
            labels = ids.clone()
            labels[:, : pr.ids.shape[1]] = -100
            if e["kind"] == "concept":
                v, s = vecs_L[e["concept"]].cuda(), e["s"]
            elif e["kind"] == "clean":
                v, s = None, 0.0
            elif e["kind"] == "norm_rand":
                v, s = random_unit(d, e["rand_seed"]).cuda(), e["s"]
            elif e["kind"] == "mean_dir":
                v, s = fixed_dirs["mean_dir"].cuda(), e["s"]
            else:  # js_rand: random direction scaled to the JS of a reference concept at the same s
                v = random_unit(d, e["rand_seed"]).cuda()
                model.eval()
                s, _, _ = meter.match(e["passage"], v, js_match_ref[e["s"]], "js", s0=e["s"])
                model.train()
            # backward INSIDE the injection context: gradient checkpointing recomputes the
            # forward pass during backward, and the hook must still be active then.
            with injecting(inj, v, s, pr.span):
                out = model(ids, labels=labels, use_cache=False)
                (out.loss / grad_accum).backward()
            running.append(float(out.loss))
            if (i + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
            if (i + 1) % log_every == 0:
                log(f"  epoch {ep} ex {i+1}/{len(examples)} loss {np.mean(running[-log_every:]):.4f}")
    model.eval()
    return model, {"final_loss_mean_last100": float(np.mean(running[-100:])), "steps": step}


def paired_delta_auroc(a, b, sham, n_boot=2000, seed=0):
    """Ferrara-style: AUROC(a vs sham) - AUROC(b vs sham), resampling items jointly; plus AUROC(a vs b)."""
    a, b, sham = map(np.asarray, (a, b, sham))
    n = len(a)

    def au(x, y):
        return auroc(np.concatenate([x, y]), np.r_[np.ones(len(x)), np.zeros(len(y))])

    est = au(a, sham) - au(b, sham)
    rng = np.random.default_rng(seed)
    ds, direct = [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        ds.append(au(a[i], sham[i]) - au(b[i], sham[i]))
        direct.append(au(a[i], b[i]))
    return {"delta_vs_sham": float(est), "lo": float(np.quantile(ds, 0.025)), "hi": float(np.quantile(ds, 0.975)),
            "auroc_a_vs_b": float(au(a, b)), "auroc_a_vs_b_lo": float(np.quantile(direct, 0.025)),
            "auroc_a_vs_b_hi": float(np.quantile(direct, 0.975)), "n": int(n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--disp-offset", type=int, default=6)
    ap.add_argument("--arm", default="R", choices=["R", "M"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default=str(RESEARCH / "runs"))
    ap.add_argument("--controls-b", action="store_true", help="amendment 3: template-component and natural-direction controls")
    ap.add_argument("--variant-c", action="store_true", help="amendment 4: train on shared-component-removed vectors, shared component as a negative")
    args = ap.parse_args()
    if args.variant_c:
        args.controls_b = True

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    C.validate()
    train_c, held_c, cat_of = C.split()

    if args.smoke:
        train_c, held_c = train_c[:24], held_c[:10]
        n_test_concepts, test_passages, n_pos, epochs, n_probe_train = 6, C.TEST_PASSAGES[:2], 1, 1, 12
        baseline_words = C.BASELINE_WORDS[:20]
        grid = [0.1, 0.3, 0.9]
    elif args.pilot:
        n_test_concepts, test_passages, n_pos, epochs, n_probe_train = 40, C.TEST_PASSAGES[:3], 4, args.epochs, 120
        baseline_words = C.BASELINE_WORDS
        grid = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
    else:
        n_test_concepts, test_passages, n_pos, epochs, n_probe_train = 10_000, C.TEST_PASSAGES, 6, args.epochs, 300
        baseline_words = C.BASELINE_WORDS
        grid = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]

    # Leakage: no held-out concept name may appear in any training text.
    train_texts = C.TRAIN_PASSAGES + [f"Yes. The injected concept is {c}." for c in train_c]
    for c in held_c:
        assert not any(C._word_re(c).search(t) for t in train_texts), f"held-out concept {c!r} appears in training text"

    from transformers import AutoModelForCausalLM, AutoTokenizer

    log("loading", args.model)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    L, Ld = args.layer, args.layer + args.disp_offset
    n_layers = len(model.model.layers)
    assert Ld < n_layers, f"disp layer {Ld} >= n_layers {n_layers}"

    rec = RunRecorder(args.out, f"A1_arm{args.arm}{'_pilot' if args.pilot else ''}{'C' if args.variant_c else ('B' if args.controls_b else '')}{'_smoke' if args.smoke else ''}",
                      PROTOCOL, {**vars(args), "n_train_concepts": len(train_c), "n_held_out": len(held_c)})
    log("run dir", rec.dir)

    # 1. Concept vectors at L (injection) and Ld (external decoder ceiling)
    log("extracting concept vectors")
    vecs = concept_vectors(model, tok, train_c + held_c, baseline_words, [L, Ld])
    VL, VD = vecs[L], vecs[Ld]
    # Similarity filter on CENTRED vectors (amendment 1): raw "Tell me about X" vectors share a large
    # common component, so raw cosines between different concepts are all high. Centre on the mean
    # TRAINING concept vector, renormalise, then drop held-out concepts with max cos > 0.6.
    Mtr_raw = torch.stack([VL[c] for c in train_c])
    mu = Mtr_raw.mean(0)
    cen = lambda x: (x - mu) / (x - mu).norm()
    Mtr = torch.stack([cen(VL[c]) for c in train_c])
    max_cos = {c: float((Mtr @ cen(VL[c])).max()) for c in held_c}
    raw_max_cos = {c: float((Mtr_raw @ VL[c]).max()) for c in held_c}
    tr_pair = (Mtr_raw @ Mtr_raw.T)[torch.triu(torch.ones(len(train_c), len(train_c), dtype=torch.bool), 1)]
    tr_pair_c = (Mtr @ Mtr.T)[torch.triu(torch.ones(len(train_c), len(train_c), dtype=torch.bool), 1)]
    sim_stats = {"raw_train_pair_cos_mean": float(tr_pair.mean()), "raw_train_pair_cos_p95": float(tr_pair.quantile(0.95)),
                 "centred_train_pair_cos_mean": float(tr_pair_c.mean()), "centred_train_pair_cos_p95": float(tr_pair_c.quantile(0.95)),
                 "held_out_max_cos_centred_median": float(np.median(list(max_cos.values()))),
                 "held_out_max_cos_raw_median": float(np.median(list(raw_max_cos.values())))}
    log("similarity stats", sim_stats)
    held_ok = [c for c in held_c if max_cos[c] <= 0.6]
    dropped = sorted(set(held_c) - set(held_ok))
    log(f"held-out kept {len(held_ok)}/{len(held_c)} (dropped for centred cos>0.6: {dropped})")

    # Decoder ceiling uses centred layer-Ld vectors (same shared-component issue as the similarity filter).
    muD = torch.stack([VD[c] for c in train_c]).mean(0)
    muD_hat = muD / muD.norm()
    ctrl_info = {}
    mu_hat = unit(mu)
    if args.controls_b:
        log("building pilot-B control directions (base model)")
        ALT = template_vectors(model, tok, (train_c + held_c) if args.variant_c else held_c, baseline_words, L, C.ALT_TEMPLATE, chat=False)
        sent_dir = contrast_direction(model, tok, C.POSITIVE_SENTENCES, C.NEGATIVE_SENTENCES, L)
        form_dir = contrast_direction(model, tok, C.FORMAL_SENTENCES, C.CASUAL_SENTENCES, L)
        NS = last_token_states(model, tok, C.NEUTRAL_SENTENCES, L, chat=True)
        ctrl_info = {
            "cos_concept_mu_median": float(np.median([float(VL[c] @ mu_hat) for c in held_c])),
            "cos_alt_vs_main_median": float(np.median([float(ALT[c] @ VL[c]) for c in held_c])),
            "cos_alt_minusmean_vs_main_minusmean_median": float(np.median([float(unit(ALT[c] - (ALT[c] @ mu_hat) * mu_hat) @ unit(VL[c] - (VL[c] @ mu_hat) * mu_hat)) for c in held_c])),
            "cos_alt_mu": float(np.median([float(ALT[c] @ mu_hat) for c in held_c])),
            "cos_sentiment_mu": float(sent_dir @ mu_hat), "cos_formality_mu": float(form_dir @ mu_hat),
        }
        log("control geometry", ctrl_info)
    VL_raw = VL
    if args.variant_c:
        # Amendment 4: every "concept" injection (calibration, training, test) uses the concept vector with the
        # shared training component projected out. Alt-template vectors get their own shared component removed
        # (mean over TRAINING concepts' alt vectors) for the alt_minus_altmean condition.
        VL = {c: unit(v - (v @ mu_hat) * mu_hat) for c, v in VL_raw.items()}
        alt_mu_hat = unit(torch.stack([ALT[c] for c in train_c]).mean(0))
        ctrl_info["cos_alt_altmu_median"] = float(np.median([float(ALT[c] @ alt_mu_hat) for c in held_c]))
        ctrl_info["cos_altmu_mu"] = float(alt_mu_hat @ mu_hat)
        ctrl_info["cos_altminus_vs_mainminus_median"] = float(np.median([float(unit(ALT[c] - (ALT[c] @ alt_mu_hat) * alt_mu_hat) @ VL[c]) for c in held_c]))
        log("variant C geometry", ctrl_info)
    inj = Injector(model, L)
    meter = ImpactMeter(model, tok, inj, Ld)

    # 2. Calibrate strengths on TRAINING concepts and TRAINING passages only
    log("calibrating strengths")
    if args.variant_c:
        grid = sorted(set(grid) | {2.4, 3.2, 4.8, 6.4})  # shared-component-removed vectors have far less impact per unit strength
    strengths, calib_curve = calibrate_strengths(meter, VL, train_c, C.TRAIN_PASSAGES[:4], grid, 40 if not args.smoke else 4, rng)
    log("strengths for JS targets", dict(zip(JS_TARGETS, strengths)))
    s2 = strengths[1]
    # reference JS per training strength, for Arm M's js-matched negatives (median over calibration)
    js_ref = {s: float(np.interp(np.log(s), np.log(grid), np.log(np.maximum(list(calib_curve.values()), 1e-9)))) for s in strengths}
    js_ref = {s: float(np.exp(v)) for s, v in js_ref.items()}

    # 3. Base-model (untrained) detection for reference is taken during eval via adapter_off.
    # 4. Train
    examples = make_training_examples(train_c, strengths, C.TRAIN_PASSAGES, n_pos, rng, args.arm, VL[train_c[0]].numel(), args.seed, mean_neg=args.variant_c)
    log(f"training Arm {args.arm} on {len(examples)} examples x {epochs} epochs")
    model, train_info = train_lora(model, tok, inj, meter, VL, examples, epochs, args.lr, grad_accum=8, js_match_ref=js_ref, fixed_dirs={"mean_dir": mu_hat})
    yes_ids, no_ids = yes_no_ids(tok)
    model.save_pretrained(str(Path(rec.dir) / "adapter"))
    log("adapter saved")

    # 5. Positive control: held-in concepts, test passages, s2
    pc_c = rng.sample(train_c, min(40 if not args.smoke else 4, len(train_c)))
    pc_scores = [detection_score(model, tok, inj, p, VL[c].cuda(), s2, yes_ids, no_ids) for c in pc_c for p in test_passages]
    pc_clean = [detection_score(model, tok, inj, p, None, 0.0, yes_ids, no_ids) for p in test_passages for _ in pc_c]
    positive_control = {"held_in_yes_rate": float(np.mean(np.array(pc_scores) > 0)),
                        "clean_yes_rate": float(np.mean(np.array(pc_clean) > 0)),
                        "auroc_vs_clean": auroc(pc_scores + pc_clean, [1] * len(pc_scores) + [0] * len(pc_clean))}
    log("positive control", positive_control)

    # 6. Test items: held-out concepts x test passages, with matched random controls
    test_c = rng.sample(held_ok, min(n_test_concepts, len(held_ok)))
    d = VL[train_c[0]].numel()
    items = []
    log(f"building {len(test_c) * len(test_passages)} test items with matched controls")
    for ci, c in enumerate(test_c):
        for pi, p in enumerate(test_passages):
            v = VL[c].cuda()
            imp_c = meter.measure(p, v, s2)
            rseed = 7_000_000 + 1000 * ci + pi
            r = random_unit(d, rseed).cuda()
            s_js, imp_js, ok_js = meter.match(p, r, imp_c["js"], "js", s0=s2)
            s_dp, imp_dp, ok_dp = meter.match(p, r, imp_c["disp"], "disp", s0=s2)
            imp_nr = meter.measure(p, r, s2)
            others = [x for x in held_ok if x != c]
            cands = [c] + random.Random(rseed).sample(others, min(9, len(others)))
            items.append({"concept": c, "category": cat_of[c], "passage_idx": pi, "passage": p, "rand_seed": rseed,
                          "s_concept": s2, "imp_concept": imp_c, "s_js": s_js, "imp_js": imp_js, "js_converged": ok_js,
                          "s_disp": s_dp, "imp_disp": imp_dp, "disp_converged": ok_dp, "imp_norm_rand": imp_nr,
                          "candidates": cands, "max_cos_to_train": max_cos[c], "raw_max_cos_to_train": raw_max_cos[c]})

    # 7. Evaluate: trained (adapter on) and base (adapter off)
    log("evaluating")
    for it in items:
        v = VL[it["concept"]].cuda()
        r = random_unit(d, it["rand_seed"]).cuda()
        p = it["passage"]
        mention = f"{p} It reminded someone of a {it['concept']}."
        conds = {"clean": (p, None, 0.0), "concept": (p, v, it["s_concept"]), "norm_rand": (p, r, it["s_concept"]),
                 "js_rand": (p, r, it["s_js"]), "disp_rand": (p, r, it["s_disp"]), "text_mention": (mention, None, 0.0)}
        for tag, ctx in (("trained", None), ("base", "off")):
            cm = adapter_off(model) if ctx == "off" else torch.no_grad()
            with cm:
                it[f"det_{tag}"] = {k: detection_score(model, tok, inj, pp, vv, ss, yes_ids, no_ids) for k, (pp, vv, ss) in conds.items()}
                ids_c = identification_scores(model, tok, inj, p, v, it["s_concept"], it["candidates"])
                ids_m = identification_scores(model, tok, inj, mention, None, 0.0, it["candidates"])
                it[f"id_{tag}"] = {"concept_top1": int(np.argmax(ids_c) == 0), "mention_top1": int(np.argmax(ids_m) == 0),
                                   "concept_scores": ids_c}
        # external decoder ceiling: cosine of base-model Δh at Ld with candidates' Ld vectors
        dh = displacement_vector(model, tok, inj, p, v, it["s_concept"], Ld)
        cos = [float(F.cosine_similarity(dh - (dh @ muD_hat) * muD_hat, VD[x] - muD, dim=0)) for x in it["candidates"]]
        it["decoder_top1"] = int(np.argmax(cos) == 0)
        it["dh_concept"] = dh.numpy().astype(np.float32)
        it["dh_js_rand"] = displacement_vector(model, tok, inj, p, r, it["s_js"], Ld).numpy().astype(np.float32)

    # 7b. Pilot-B controls (amendment 3): every direction JS-matched to the item's concept impact
    if args.controls_b:
        log("pilot-B controls")
        for ci, it in enumerate(items):
            c, p = it["concept"], it["passage"]
            v = VL_raw[c]
            r = random.Random(it["rand_seed"] + 55)
            others = r.sample([x for x in held_ok if x != c], 5)
            i, j = r.sample(range(len(NS)), 2)
            dirs = {
                "minus_mean": unit(v - (v @ mu_hat) * mu_hat),
                "mean_only": mu_hat,
                "alt_template": ALT[c],
                "mixture5": unit(sum(VL[o] for o in others)),
                "sentiment": sent_dir,
                "formality": form_dir,
                "neutral_diff": unit(NS[i] - NS[j]),
            }
            if args.variant_c:
                dirs["raw_concept"] = v
                dirs["alt_minus_altmean"] = unit(ALT[c] - (ALT[c] @ alt_mu_hat) * alt_mu_hat)
            out = {}
            for name, u in dirs.items():
                u = u.cuda()
                s, imp, ok = meter.match(p, u, it["imp_concept"]["js"], "js", s0=it["s_concept"])
                rec_c = {"s": s, "js": imp["js"], "disp": imp["disp"], "converged": ok}
                with torch.no_grad():
                    rec_c["det_trained"] = detection_score(model, tok, inj, p, u, s, yes_ids, no_ids)
                with adapter_off(model):
                    rec_c["det_base"] = detection_score(model, tok, inj, p, u, s, yes_ids, no_ids)
                if name in ("minus_mean", "alt_template", "raw_concept", "alt_minus_altmean"):
                    sc = identification_scores(model, tok, inj, p, u, s, it["candidates"])
                    rec_c["id_trained_top1"] = int(np.argmax(sc) == 0)
                    with adapter_off(model):
                        sb = identification_scores(model, tok, inj, p, u, s, it["candidates"])
                    rec_c["id_base_top1"] = int(np.argmax(sb) == 0)
                out[name] = rec_c
            it["ctrlB"] = out
            if (ci + 1) % 20 == 0:
                log(f"  controls {ci+1}/{len(items)}")

    # 8. Probe ceiling: concept vs js-matched random on Δh at Ld, trained on TRAINING concepts/passages
    log("probe ceiling")
    Xtr, ytr = [], []
    for k in range(n_probe_train):
        c = train_c[k % len(train_c)]
        p = C.TRAIN_PASSAGES[k % len(C.TRAIN_PASSAGES)]
        v = VL[c].cuda()
        imp_c = meter.measure(p, v, s2)
        r = random_unit(d, 9_000_000 + k).cuda()
        s_js, _, _ = meter.match(p, r, imp_c["js"], "js", s0=s2)
        Xtr += [displacement_vector(model, tok, inj, p, v, s2, Ld).numpy(), displacement_vector(model, tok, inj, p, r, s_js, Ld).numpy()]
        ytr += [1, 0]
    from sklearn.linear_model import LogisticRegression

    if not items:
        log("no test items; stopping")
        rec.finish({"error": "no test items", "similarity": sim_stats})
        return
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(np.stack(Xtr), ytr)
    Xte = np.stack([it["dh_concept"] for it in items] + [it["dh_js_rand"] for it in items])
    yte = [1] * len(items) + [0] * len(items)
    probe_auroc = auroc(clf.decision_function(Xte), yte)

    # 9. Records + analysis
    for it in items:
        rec.item(**{k: v for k, v in it.items() if not k.startswith("dh_")})
    conv = [it for it in items if it["js_converged"] and it["disp_converged"]]
    excl_rate = 1 - len(conv) / max(1, len(items))

    def col(tag, k, rows):
        return [r[f"det_{tag}"][k] for r in rows]

    summary = {"strengths": dict(zip(map(str, JS_TARGETS), strengths)), "calibration_curve": calib_curve, "similarity": sim_stats,
               "held_out_dropped_cos": dropped, "train": train_info, "positive_control": positive_control,
               "n_items": len(items), "n_items_converged": len(conv), "matching_exclusion_rate": excl_rate}
    for tag in ("trained", "base"):
        rows = conv
        sham = col(tag, "clean", rows)
        res = {}
        for ctrl in ("js_rand", "disp_rand", "norm_rand", "text_mention"):
            res[f"concept_vs_{ctrl}"] = paired_delta_auroc(col(tag, "concept", rows), col(tag, ctrl, rows), sham, seed=args.seed)
        res["yes_rate"] = {k: float(np.mean(np.array(col(tag, k, rows)) > 0)) for k in rows[0][f"det_{tag}"]}
        res["identification_top1"] = {
            "concept": bootstrap_ci([r[f"id_{tag}"]["concept_top1"] for r in rows]),
            "text_mention": bootstrap_ci([r[f"id_{tag}"]["mention_top1"] for r in rows]),
            "chance": 0.1,
        }
        summary[tag] = res
    summary["external_decoder_top1"] = bootstrap_ci([r["decoder_top1"] for r in conv])
    summary["probe_concept_vs_js_rand_auroc"] = probe_auroc
    if args.controls_b:
        cb = {"geometry": ctrl_info}
        for name in conv[0]["ctrlB"]:
            rows = [r for r in conv if r["ctrlB"][name]["converged"]]
            if not rows:
                cb[name] = {"n": 0}
                continue
            tr = [r["ctrlB"][name]["det_trained"] for r in rows]
            ba = [r["ctrlB"][name]["det_base"] for r in rows]
            conc = [r["det_trained"]["concept"] for r in rows]
            e = {"n": len(rows), "n_unique_directions": 1 if name in ("mean_only", "sentiment", "formality") else len(rows),
                 "yes_trained": bootstrap_ci([float(x > 0) for x in tr]), "yes_base": bootstrap_ci([float(x > 0) for x in ba]),
                 "logodds_trained_median": float(np.median(tr)),
                 "auroc_concept_vs_this_trained": auroc(conc + tr, [1] * len(conc) + [0] * len(tr)),
                 "scale_over_concept_median": float(np.median([r["ctrlB"][name]["s"] / r["s_concept"] for r in rows]))}
            if "id_trained_top1" in rows[0]["ctrlB"][name]:
                e["id_trained_top1"] = bootstrap_ci([r["ctrlB"][name]["id_trained_top1"] for r in rows])
                e["id_base_top1"] = bootstrap_ci([r["ctrlB"][name]["id_base_top1"] for r in rows])
            cb[name] = e
        summary["controls_b"] = cb
        print(json.dumps(cb, indent=1, default=str))
    summary["trivial_baselines_concept_vs_js_rand"] = trivial_baselines(
        [1] * len(conv) + [0] * len(conv),
        prompts=[r["passage"] for r in conv] * 2,
        categories=[r["passage_idx"] for r in conv] * 2,
    )
    summary["impact_ratios"] = {
        "js_concept_over_js_matched_median": float(np.median([r["imp_concept"]["js"] / max(r["imp_js"]["js"], 1e-9) for r in conv])),
        "disp_concept_over_disp_matched_median": float(np.median([r["imp_concept"]["disp"] / max(r["imp_disp"]["disp"], 1e-9) for r in conv])),
        "js_concept_over_norm_rand_median": float(np.median([r["imp_concept"]["js"] / max(r["imp_norm_rand"]["js"], 1e-9) for r in conv])),
        "scale_js_rand_over_concept_median": float(np.median([r["s_js"] / r["s_concept"] for r in conv])),
    }
    out = rec.finish(summary)
    log("done", out)
    print(json.dumps({k: summary[k] for k in ("strengths", "positive_control", "matching_exclusion_rate", "impact_ratios")}, indent=2))
    print(json.dumps({"trained": summary["trained"], "base": summary["base"]}, indent=2, default=str)[:6000])


if __name__ == "__main__":
    main()
