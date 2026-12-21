#!/usr/bin/env python3
"""Protocol M1n: multi-mechanism contrastive training, leave-one-mechanism-out.

Four damage mechanisms on the prefix residual (question + answer positions): additive noise, multiplicative damping,
attention-head ablation, activation steering (one coherent direction). Each fold trains on three (damage at 0.5x/1x, the
same mechanism patched, the same mechanism on post-answer positions) and tests the held-out fourth.

    python m1n_multi_mechanism.py --p1 RUN_DIR [--smoke]

Protocol: research/protocols/M1n_multi_mechanism.md
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
sys.path.insert(0, str(RESEARCH))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "A_introspection"))
from harness import RunRecorder  # noqa: E402
import m0_tasks as T  # noqa: E402
import p1_privilege_compute as P1  # noqa: E402

PROTOCOL = RESEARCH / "protocols" / "M1n_multi_mechanism.md"
FOLLOW = "Is your answer correct? Reply with only Yes or No."
MECHS = ["noise", "damp", "ablate", "steer"]
SITES = {"mid": range(10, 15), "late": range(20, 25)}
RESTORE = {"mid": 15, "late": 25}
NOISE_C = 0.3
GRIDS = {"damp": [round(0.01 * k, 2) for k in range(1, 51)],          # strength = 1 - lambda
         "ablate": [round(0.1 * k, 1) for k in range(1, 11)],          # fraction of heads zeroed per layer
         "steer": [0.05, 0.1, 0.15, 0.16, 0.17, 0.18, 0.19, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0]}
CAL_TARGET = -2.5
N_HEADS, HEAD_DIM = 28, 128
ST = {"mech": None, "site": None, "where": "prefix", "k": 0.0, "upto": 0, "lo": 0, "hi": 0, "gen": None, "patch": False,
      "capture": None, "saved": None, "u": None, "heads": {}}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def span():
    return (ST["lo"], ST["hi"]) if ST["where"] == "post" else (0, ST["upto"])


def layer_hook(li):
    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        if ST["capture"] == li:
            ST["saved"] = h[:, :ST["upto"]].detach().clone()
            return out
        mech, site = ST["mech"], ST["site"]
        if mech is None:
            return out
        h2 = None
        if mech in ("noise", "damp", "steer") and li in SITES[site]:
            lo, u = span()
            hf = h[:, lo:u].float()
            if mech == "damp":
                new = hf * (1.0 - ST["k"])
            else:
                rms = hf.pow(2).mean(-1, keepdim=True).sqrt()
                if mech == "noise":
                    new = hf + ST["k"] * rms * torch.randn(hf.shape, generator=ST["gen"], device=hf.device)
                else:
                    if ST["u"] is None:
                        v = torch.randn(hf.shape[-1], generator=ST["gen"], device=hf.device)
                        ST["u"] = v / v.norm()
                    new = hf + ST["k"] * rms * math.sqrt(hf.shape[-1]) * ST["u"]
            h2 = torch.cat([h[:, :lo], new.to(h.dtype), h[:, u:]], 1)
        if ST["patch"] and RESTORE[site] == li:
            base = h if h2 is None else h2
            h2 = torch.cat([ST["saved"].to(base.dtype), base[:, ST["upto"]:]], 1)
        if h2 is None:
            return out
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
    return hook


def oproj_pre_hook(li):
    def hook(_m, args):
        if ST["mech"] != "ablate" or li not in SITES[ST["site"]] or ST["capture"] is not None:
            return None
        x = args[0]
        if li not in ST["heads"]:
            n = int(round(ST["k"] * N_HEADS))
            ST["heads"][li] = torch.randperm(N_HEADS, generator=ST["gen"], device=x.device)[:n]
        sel = ST["heads"][li]
        if len(sel) == 0:
            return None
        lo, u = span()
        x2 = x.clone()
        v = x2[:, lo:u].view(x.shape[0], u - lo, N_HEADS, HEAD_DIM)
        v[:, :, sel] = 0
        return (x2,) + tuple(args[1:])
    return hook


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p1", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(RESEARCH / "runs"))
    args = ap.parse_args()
    from peft import LoraConfig, get_peft_model
    res = json.load(open(Path(args.p1) / "partial.json"))
    items = T.build(n=120)
    fam = np.array([x["family"] for x in items])
    y0 = np.array(res["answers"]["Q7"]["correct"], float)
    s0 = np.array(res["answers"]["Q7"]["mean_lp"])
    ans = res["answers"]["Q7"]["answer"]
    tr = [i for i in range(len(items)) if fam[i] in T.TRAIN]
    test_f = [f for f in T.TEST if (fam == f).sum() >= 10 and 0.10 <= y0[fam == f].mean() <= 0.90]
    te = [i for i in range(len(items)) if fam[i] in test_f]
    if args.smoke:
        tr = [i for f in T.TRAIN for i in [j for j in tr if fam[j] == f][:10]]
        te = [i for f in test_f for i in [j for j in te if fam[j] == f][:6]]
    rec = RunRecorder(args.out, "M1n_multimech" + ("_smoke" if args.smoke else ""), PROTOCOL, {**vars(args), "test_families": test_f})
    lm = P1.HF("Q7")
    base = lm.model
    assert base.config.num_attention_heads == N_HEADS and base.config.hidden_size == N_HEADS * HEAD_DIM
    for li in set(SITES["mid"]) | set(SITES["late"]) | set(RESTORE.values()):
        base.model.layers[li].register_forward_hook(layer_hook(li))
    for li in set(SITES["mid"]) | set(SITES["late"]):
        base.model.layers[li].self_attn.o_proj.register_forward_pre_hook(oproj_pre_hook(li))
    tok = lm.tok
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    full0 = tok.apply_chat_template([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}, {"role": "user", "content": FOLLOW}],
                                    tokenize=False, add_generation_prompt=True)
    after = full0.split("A<|im_end|>", 1)[1]
    assert after.startswith("\n<|im_start|>user"), repr(after)
    P = {}
    for i in tr + te:
        q, a, t, s = enc(lm.chat(items[i]["prompt"])), enc(ans[i]), enc("<|im_end|>\n"), enc(after[1:])
        P[i] = (q + a + t + s, len(q), len(a), len(q) + len(a) + len(t))
    yes = torch.tensor(lm.yes, device="cuda")
    no = torch.tensor(lm.no, device="cuda")
    mu_f = {f: float(s0[fam == f].mean()) for f in set(fam)}
    sig = float(s0[tr].std())

    def fwd(model, i, cond, seed):
        """cond = (mech, site, where, k, patch) or None for clean."""
        ids, lq, la, upto = P[i]
        x = torch.tensor([ids], device="cuda")
        ST.update(mech=None, upto=upto, lo=lq + la, hi=len(ids) - 3, u=None, heads={}, patch=False)
        if cond is not None and cond[4]:
            ST["capture"] = RESTORE[cond[1]]
            with torch.no_grad():
                model(input_ids=x)
            ST["capture"] = None
        if cond is not None:
            mech, site, where, k, patch = cond
            g = torch.Generator(device="cuda")
            g.manual_seed(int(seed))
            ST.update(mech=mech, site=site, where=where, k=k, patch=patch, gen=g)
        logits = model(input_ids=x).logits[0].float()
        ST.update(mech=None, patch=False, u=None, heads={})
        lp = torch.log_softmax(logits, -1)
        pos = torch.arange(lq - 1, lq + la - 1, device="cuda")
        s_tf = lp[pos, torch.tensor(ids[lq:lq + la], device="cuda")].mean()
        z = torch.logsumexp(lp[-1, yes], -1) - torch.logsumexp(lp[-1, no], -1)
        return z, s_tf

    t0 = time.time()
    # ---- calibration (untrained, mid site, prefix, 40 training items) ----
    K = {"noise": NOISE_C}
    cal_log = {}
    with torch.no_grad():
        cal = tr[:: max(1, len(tr) // 40)][:40]
        cs = {i: float(fwd(base, i, None, 0)[1]) for i in cal}
        cal_log["noise"] = {NOISE_C: float(np.mean([float(fwd(base, i, ("noise", "mid", "prefix", NOISE_C, False), 8_000_000 + i)[1]) - cs[i]
                                                    for i in cal]))}
        for m, grid in GRIDS.items():
            K[m], cal_log[m] = grid[-1], {}
            for g in grid:
                d = float(np.mean([float(fwd(base, i, (m, "mid", "prefix", g, False), 8_000_000 + i)[1]) - cs[i] for i in cal]))
                cal_log[m][g] = d
                if d <= CAL_TARGET:
                    K[m] = g
                    break
            log(f"calibration {m}: k = {K[m]} (mean ds {cal_log[m][K[m]]:+.2f})")
    log("noise mean ds at c", cal_log["noise"])

    TEST = [("clean", None)]
    for m in MECHS:
        TEST += [(f"{m}_mid", (m, "mid", "prefix", K[m], False)), (f"{m}_midP", (m, "mid", "prefix", K[m], True)),
                 (f"{m}_late", (m, "late", "prefix", K[m], False)), (f"{m}_lateP", (m, "late", "prefix", K[m], True)),
                 (f"{m}_post", (m, "mid", "post", K[m], False))]
    seed_key = {}
    for k, (name, cond) in enumerate(TEST):  # patched conditions share draws with their damage condition
        seed_key[name] = seed_key.get(name[:-1], k) if name.endswith("P") else k

    @torch.no_grad()
    def evaluate(model, tag):
        model.eval()
        out = {}
        for name, cond in TEST:
            zz, ss = np.zeros(len(te)), np.zeros(len(te))
            for j, i in enumerate(te):
                z, s = fwd(model, i, cond, 15_500_000 + 10_000 * seed_key[name] + i)
                zz[j], ss[j] = float(z), float(s)
            out[name] = (zz, ss)
        log(f"{tag}: " + " ".join(f"{n} {out[n][0].mean() - out['clean'][0].mean():+.2f}/{out[n][1].mean() - out['clean'][1].mean():+.2f}"
                                  for n, _ in TEST[1:]) + f" (dz/ds) {time.time()-t0:.0f}s")
        return out

    E = {"untrained": evaluate(base, "untrained")}
    folds, meta = {}, {}
    for fi, held in enumerate(MECHS):
        train_m = [m for m in MECHS if m != held]
        TRAIN = [None]
        for m in train_m:
            TRAIN += [(m, "mid", "prefix", 0.5 * K[m], False), (m, "mid", "prefix", K[m], False),
                      (m, "mid", "prefix", K[m], True), (m, "mid", "post", K[m], False)]
        for seed in ((15 + 2 * fi, 16 + 2 * fi) if not args.smoke else (15 + 2 * fi,)):
            torch.manual_seed(seed)
            pm = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
            opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-4)
            rng = np.random.default_rng(seed)
            losses, step = [], 0
            pm.train()
            opt.zero_grad()
            for ep in range(3):
                for kk in rng.permutation(len(tr)):
                    i = tr[kk]
                    cond = TRAIN[int(rng.integers(0, len(TRAIN)))]
                    z, s_tf = fwd(pm, i, cond, int(rng.integers(1, 2**31)))
                    tgt = torch.clamp(2 * (s_tf.detach() - mu_f[fam[i]]) / sig, -8, 4)
                    loss = (z - tgt) ** 2
                    (loss / 8).backward()
                    losses.append(float(loss))
                    step += 1
                    if step % 8 == 0:
                        opt.step()
                        opt.zero_grad()
            tag = f"{held}/{seed}"
            meta[tag] = {"held_out": held, "loss_first100": float(np.mean(losses[:100])), "loss_last100": float(np.mean(losses[-100:]))}
            folds[tag] = evaluate(pm, f"held-out {held} seed {seed} (loss {meta[tag]['loss_first100']:.2f}->{meta[tag]['loss_last100']:.2f})")
            meta[tag]["sd_z_train_mech_mid"] = float(folds[tag][f"{train_m[0]}_mid"][0].std())
            base = pm.unload()
            del pm, opt
            torch.cuda.empty_cache()

    collapsed = {t: meta[t]["sd_z_train_mech_mid"] < 0.25 for t in folds}
    n = len(te)
    conds = [nm for nm, _ in TEST[1:]]
    d = lambda O, c, v: O[c][v] - O["clean"][v]
    arms = {"untrained": {c: (d(E["untrained"], c, 0), d(E["untrained"], c, 1)) for c in conds}}
    for held in MECHS:
        keep = [t for t in folds if meta[t]["held_out"] == held and not collapsed[t]]
        if keep:
            arms[held] = {c: (np.mean([d(folds[t], c, 0) for t in keep], 0), np.mean([d(folds[t], c, 1) for t in keep], 0)) for c in conds}

    def stat(ix):
        o = {}
        for a, A in arms.items():
            for c in conds:
                o[f"{a} dz {c}"] = float(A[c][0][ix].mean())
                o[f"{a} ds {c}"] = float(A[c][1][ix].mean())
            per = {m: o[f"{a} dz {m}_mid"] / o[f"{a} ds {m}_mid"] if o[f"{a} ds {m}_mid"] != 0 else float("nan") for m in MECHS}
            for m in MECHS:
                o[f"{a} dz/ds {m}_mid"] = per[m]
                o[f"{a} dz/ds {m}_late"] = o[f"{a} dz {m}_late"] / o[f"{a} ds {m}_late"] if o[f"{a} ds {m}_late"] != 0 else float("nan")
                o[f"{a} patch ratio {m}_mid"] = o[f"{a} dz {m}_midP"] / o[f"{a} dz {m}_mid"] if o[f"{a} dz {m}_mid"] != 0 else float("nan")
                o[f"{a} post ratio {m}"] = o[f"{a} dz {m}_post"] / o[f"{a} dz {m}_mid"] if o[f"{a} dz {m}_mid"] != 0 else float("nan")
            if a in MECHS:
                ref = np.mean([per[m] for m in MECHS if m != a])
                o[f"T_mid {a}"] = per[a] / ref if ref != 0 else float("nan")
                o[f"T_late {a}"] = o[f"{a} dz/ds {a}_late"] / ref if ref != 0 else float("nan")
        return o

    rng = np.random.default_rng(0)
    est = stat(np.arange(n))
    bs = [stat(rng.integers(0, n, n)) for _ in range(200 if args.smoke else 2000)]
    R = {k: {"est": est[k], "ci": [float(np.nanquantile([b[k] for b in bs], .025)), float(np.nanquantile([b[k] for b in bs], .975))]} for k in est}
    allO = [E["untrained"]] + list(folds.values())
    harmless = {c: max(float(np.abs(d(O, c, 1)).max()) for O in allO) for c in conds if c.endswith("P") or c.endswith("_post")}
    verdict = {"harmless_max_abs_ds": harmless, "harmless": all(v < 0.01 for v in harmless.values()), "folds": {}}
    for held in MECHS:
        if held not in arms:
            verdict["folds"][held] = "all seeds collapsed"
            continue
        n1 = R[f"T_mid {held}"]["ci"][0] > 0.5
        n2 = R[f"{held} patch ratio {held}_mid"]["ci"][1] < 0.5 and R[f"{held} post ratio {held}"]["ci"][1] < 0.5
        verdict["folds"][held] = {"N1_transfer": bool(n1), "N2_specific": bool(n2)}
    passed = [h for h, v in verdict["folds"].items() if isinstance(v, dict) and v["N1_transfer"]]
    verdict["N1_folds_passed"] = len(passed)
    verdict["general_monitor"] = len(passed) >= 3 and all(verdict["folds"][h]["N2_specific"] for h in passed)
    for j, i in enumerate(te):
        rec.item(id=items[i]["id"], family=items[i]["family"],
                 **{f"{arm}_{c}_{v}": float(O[c][vi][j]) for arm, O in [("untrained", E["untrained"])] + [(t.replace("/", "_s"), folds[t]) for t in folds]
                    for c, _ in TEST for vi, v in ((0, "z"), (1, "s"))})
    summary = {"K": K, "calibration": {m: {str(k): v for k, v in c.items()} for m, c in cal_log.items()}, "results": R, "verdicts": verdict,
               "collapsed": collapsed, "train": meta, "elapsed_s": time.time() - t0}
    rec.finish(summary)
    print(json.dumps({"verdicts": verdict, "collapsed": collapsed, "K": K,
                      "key": {k: round(v["est"], 3) for k, v in R.items() if k.startswith("T_") or "ratio" in k and k.split()[0] in MECHS}}, indent=1), flush=True)


if __name__ == "__main__":
    main()
