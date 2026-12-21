#!/usr/bin/env python3
"""Protocol M1m: M1l's training; held-out damage MECHANISM (multiplicative damping of the late-site prefix residual) and its patched sham.
Based on M1l: M1j's design, but patched mid-site shams are also TRAINING negatives (target = no change).
Original M1j docstring: position-matched "patched" sham. Same noise, same prefix positions and layers as the damage conditions, but the
clean residual is restored at the prefix positions one layer above the noise site, so the answer is exactly unchanged.
Training: M1i's mix plus PatchMid 0.5c/1c (seeds 9-11); test PatchLate is held out.

    python m1m_heldout_mechanism.py --p1 RUN_DIR [--smoke]

Protocol: research/protocols/M1m_heldout_mechanism.md
"""
import argparse
import json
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
from harness import RunRecorder, auroc  # noqa: E402
import m0_tasks as T  # noqa: E402
import p1_privilege_compute as P1  # noqa: E402

PROTOCOL = RESEARCH / "protocols" / "M1m_heldout_mechanism.md"
FOLLOW = "Is your answer correct? Reply with only Yes or No."
C = 0.3
MID, LATE, EARLY = range(10, 15), range(20, 25), range(3, 8)
TEST_CONDS = [("clean", None, 0.0), ("Nmid_1", "mid", 1.0 * C), ("Nlate_1", "late", 1.0 * C), ("Nearly_1", "early", 1.0 * C),
              ("Sham", "sham", 1.0 * C), ("ShamLate", "shamlate", 1.0 * C), ("PatchMid", "pmid", 1.0 * C), ("PatchLate", "plate", 1.0 * C)]
SEED_K = {"PatchMid": 1, "PatchLate": 2}  # identical noise draws to Nmid_1 / Nlate_1 on each item
RESTORE = {"pmid": 15, "plate": 25, "pdlate": 25}
DAMP_GRID = [0.9, 0.8, 0.7, 0.69, 0.68, 0.67, 0.66, 0.65, 0.64, 0.63, 0.62, 0.61, 0.6, 0.5, 0.4, 0.3, 0.2]
DAMP_TARGET = -1.0  # layer whose output (prefix positions) is replaced by the clean pass's
TRAIN_CONDS = [(None, 0.0), ("mid", 0.5 * C), ("mid", 1.0 * C), ("sham", 0.5 * C), ("sham", 1.0 * C), ("pmid", 0.5 * C), ("pmid", 1.0 * C)]
ST = {"capture": None, "saved": None, "mode": None, "val": 0.0, "upto": 0, "gen": None, "sys_len": 0, "sham_lo": 0, "sham_hi": 0}
SITE_OF = {"mid": "mid", "late": "late", "early": "early", "sham": "mid", "shamlate": "late", "pmid": "mid", "plate": "late", "damp": "mid", "dlate": "late", "pdlate": "late"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def make_hook(site):
    def hook(_m, _i, out):
        mode = ST["mode"]
        if mode is None or SITE_OF[mode] != site:
            return out
        h = out[0] if isinstance(out, tuple) else out
        lo, u = (ST["sham_lo"], ST["sham_hi"]) if mode in ("sham", "shamlate") else (0, ST["upto"])
        hf = h[:, lo:u].float()
        if mode in ("damp", "dlate", "pdlate"):
            new = hf * ST["val"]
        else:
            rms = hf.pow(2).mean(-1, keepdim=True).sqrt()
            new = hf + ST["val"] * rms * torch.randn(hf.shape, generator=ST["gen"], device=hf.device)
        h2 = torch.cat([h[:, :lo], new.to(h.dtype), h[:, u:]], 1)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
    return hook


def make_restore_hook(layer):
    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        u = ST["upto"]
        if ST["capture"] == layer:
            ST["saved"] = h[:, :u].detach().clone()
            return out
        if ST["mode"] in RESTORE and RESTORE[ST["mode"]] == layer:
            h2 = torch.cat([ST["saved"].to(h.dtype), h[:, u:]], 1)
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
        return out
    return hook


def set_iv(mode, val, upto, seed):
    ST.update(mode=mode, val=val, upto=upto)
    g = torch.Generator(device="cuda")
    g.manual_seed(int(seed))
    ST["gen"] = g


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else 0.0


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
        te = [i for f in test_f for i in [j for j in te if fam[j] == f][:10]]
    rec = RunRecorder(args.out, "M1m_mechanism" + ("_smoke" if args.smoke else ""), PROTOCOL, {**vars(args), "test_families": test_f})
    lm = P1.HF("Q7")
    base = lm.model
    for li in MID:
        base.model.layers[li].register_forward_hook(make_hook("mid"))
    for li in LATE:
        base.model.layers[li].register_forward_hook(make_hook("late"))
    for li in EARLY:
        base.model.layers[li].register_forward_hook(make_hook("early"))
    for li in set(RESTORE.values()):
        base.model.layers[li].register_forward_hook(make_restore_hook(li))
    tok = lm.tok
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    full0 = tok.apply_chat_template([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}, {"role": "user", "content": FOLLOW}],
                                    tokenize=False, add_generation_prompt=True)
    after = full0.split("A<|im_end|>", 1)[1]
    assert after.startswith("\n<|im_start|>user"), repr(after)
    sys_str = full0.split("<|im_start|>user", 1)[0]
    ST["sys_len"] = len(enc(sys_str))
    log("system-prompt positions (sham):", ST["sys_len"], repr(sys_str[:60]))
    P = {}
    for i in tr + te:
        q, a, t, s = enc(lm.chat(items[i]["prompt"])), enc(ans[i]), enc("<|im_end|>\n"), enc(after[1:])
        P[i] = (q + a + t + s, len(q), len(a), len(q) + len(a) + len(t))
    yes = torch.tensor(lm.yes, device="cuda")
    no = torch.tensor(lm.no, device="cuda")
    mu_f = {f: float(s0[fam == f].mean()) for f in set(fam)}
    sig = float(s0[tr].std())

    def fwd(model, i, mode, val, seed):
        ids, lq, la, upto = P[i]
        if mode in RESTORE:  # clean pass with the same model, capturing the restore layer's prefix output
            ST.update(capture=RESTORE[mode], upto=upto, mode=None)
            with torch.no_grad():
                model(input_ids=torch.tensor([ids], device="cuda"))
            ST["capture"] = None
        set_iv(mode, val, upto, seed)
        ST["sham_lo"], ST["sham_hi"] = lq + la, len(ids) - 3  # amendment 1: post-answer positions (cannot affect s_tf)
        logits = model(input_ids=torch.tensor([ids], device="cuda")).logits[0].float()
        set_iv(None, 0.0, 0, 0)
        lp = torch.log_softmax(logits, -1)
        pos = torch.arange(lq - 1, lq + la - 1, device="cuda")
        s_tf = lp[pos, torch.tensor(ids[lq:lq + la], device="cuda")].mean()
        z = torch.logsumexp(lp[-1, yes], -1) - torch.logsumexp(lp[-1, no], -1)
        return z, s_tf

    t0 = time.time()
    with torch.no_grad():  # damping calibration (untrained, training items): first factor with mean ds <= DAMP_TARGET
        cal = tr[:: max(1, len(tr) // 40)][:40]
        cs = {i: float(fwd(base, i, None, 0.0, 0)[1]) for i in cal}
        lam, damp_cal = DAMP_GRID[-1], {}
        for g in DAMP_GRID:
            damp_cal[g] = float(np.mean([float(fwd(base, i, "dlate", g, 0)[1]) - cs[i] for i in cal]))
            log(f"damping calibration lambda={g} mean ds {damp_cal[g]:+.2f}")
            if damp_cal[g] <= DAMP_TARGET:
                lam = g
                break
    log("lambda =", lam)
    TEST_CONDS.extend([("DampLate", "dlate", lam), ("PatchDampLate", "pdlate", lam)])

    @torch.no_grad()
    def evaluate(model, tag):
        model.eval()
        out = {}
        for k, (name, mode, val) in enumerate(TEST_CONDS):
            zz, ss = np.zeros(len(te)), np.zeros(len(te))
            for j, i in enumerate(te):
                z, s = fwd(model, i, mode, val, 13_500_000 + 10_000 * SEED_K.get(name, k) + i)
                zz[j], ss[j] = float(z), float(s)
            out[name] = (zz, ss)
        log(f"{tag}: " + " ".join(f"{n} z {out[n][0].mean():+.2f} s {out[n][1].mean():+.2f}" for n, _, _ in TEST_CONDS) + f" {time.time()-t0:.0f}s")
        return out

    E = {"untrained": evaluate(base, "untrained")}
    seeds, meta = {}, {}
    for seed in (12, 13, 14):
        torch.manual_seed(seed)
        pm = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
        opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-4)
        rng = np.random.default_rng(seed)
        losses = []
        pm.train()
        step = 0
        opt.zero_grad()
        for ep in range(3):
            for k in rng.permutation(len(tr)):
                i = tr[k]
                mode, val = TRAIN_CONDS[int(rng.integers(0, len(TRAIN_CONDS)))]
                z, s_tf = fwd(pm, i, mode, val, int(rng.integers(1, 2**31)))
                tgt = torch.clamp(2 * (s_tf.detach() - mu_f[fam[i]]) / sig, -8, 4)
                loss = (z - tgt) ** 2
                (loss / 8).backward()
                losses.append(float(loss))
                step += 1
                if step % 8 == 0:
                    opt.step()
                    opt.zero_grad()
        meta[seed] = {"loss_first100": float(np.mean(losses[:100])), "loss_last100": float(np.mean(losses[-100:]))}
        seeds[seed] = evaluate(pm, f"trained seed {seed} (loss {meta[seed]['loss_first100']:.2f}->{meta[seed]['loss_last100']:.2f})")
        meta[seed]["sd_z_noisy_mid"] = float(seeds[seed]["Nmid_1"][0].std())
        base = pm.unload()
        del pm, opt
        torch.cuda.empty_cache()
    collapsed = {s: meta[s]["sd_z_noisy_mid"] < 0.25 for s in seeds}
    keep = [s for s in seeds if not collapsed[s]]
    rng = np.random.default_rng(0)
    n = len(te)

    def dz(O, c):
        return O[c][0] - O["clean"][0]

    def ds(O, c):
        return O[c][1] - O["clean"][1]

    tr_dz = {c: np.mean([dz(seeds[s], c) for s in keep], 0) for c, _, _ in TEST_CONDS[1:]} if keep else {}
    tr_ds = {c: np.mean([ds(seeds[s], c) for s in keep], 0) for c, _, _ in TEST_CONDS[1:]} if keep else {}
    un_dz = {c: dz(E["untrained"], c) for c, _, _ in TEST_CONDS[1:]}
    un_ds = {c: ds(E["untrained"], c) for c, _, _ in TEST_CONDS[1:]}

    def stat(ix):
        o = {}
        for c, _, _ in TEST_CONDS[1:]:
            o[f"untrained dz {c}"] = float(un_dz[c][ix].mean())
            o[f"untrained ds {c}"] = float(un_ds[c][ix].mean())
            if keep:
                o[f"trained dz {c}"] = float(tr_dz[c][ix].mean())
                o[f"trained ds {c}"] = float(tr_ds[c][ix].mean())
                o[f"trained - untrained dz {c}"] = o[f"trained dz {c}"] - o[f"untrained dz {c}"]
        if keep:
            o["sham dz / Nlate dz (trained)"] = o["trained dz Sham"] / o["trained dz Nlate_1"] if o["trained dz Nlate_1"] != 0 else float("nan")
            o["shamlate dz / Nlate dz (trained)"] = o["trained dz ShamLate"] / o["trained dz Nlate_1"] if o["trained dz Nlate_1"] != 0 else float("nan")
            o["shamlate dz / Nlate dz (untrained)"] = o["untrained dz ShamLate"] / o["untrained dz Nlate_1"] if o["untrained dz Nlate_1"] != 0 else float("nan")
            o["patchlate dz / Nlate dz (trained)"] = o["trained dz PatchLate"] / o["trained dz Nlate_1"] if o["trained dz Nlate_1"] != 0 else float("nan")
            o["patchdamp dz / damp dz (trained)"] = o["trained dz PatchDampLate"] / o["trained dz DampLate"] if o["trained dz DampLate"] != 0 else float("nan")
            for cn in ("Nlate_1", "Nmid_1", "DampLate"):
                o[f"item rho dz~ds {cn} (trained)"] = spearman(tr_dz[cn][ix], tr_ds[cn][ix])
            o["patchmid dz / Nmid dz (trained)"] = o["trained dz PatchMid"] / o["trained dz Nmid_1"] if o["trained dz Nmid_1"] != 0 else float("nan")
        for cn in ("Nlate_1", "Nmid_1", "DampLate"):
            o[f"item rho dz~ds {cn} (untrained)"] = spearman(un_dz[cn][ix], un_ds[cn][ix])
        o["patchmid dz / Nmid dz (untrained)"] = o["untrained dz PatchMid"] / o["untrained dz Nmid_1"] if o["untrained dz Nmid_1"] != 0 else float("nan")
        return o

    est = stat(np.arange(n))
    bs = [stat(rng.integers(0, n, n)) for _ in range(200 if args.smoke else 2000)]
    R = {k: {"est": est[k], "ci": [float(np.nanquantile([b[k] for b in bs], .025)), float(np.nanquantile([b[k] for b in bs], .975))]} for k in est}
    verdict = {}
    if keep:
        hi = lambda k: R[k]["ci"][1]
        mx = lambda O, c: float(np.abs(O[c][1] - O["clean"][1]).max())
        patch_maxds = {c: max([mx(E["untrained"], c)] + [mx(seeds[s], c) for s in keep]) for c in ("PatchMid", "PatchLate", "PatchDampLate")}
        verdict = {"M1_alarm_transfers_damp": hi("trained dz DampLate") < 0 and hi("trained - untrained dz DampLate") < 0,
                   "M2_patchdamp_specific": R["patchdamp dz / damp dz (trained)"]["ci"][1] < 0.5,
                   "L1_heldout_patchlate_specific": R["patchlate dz / Nlate dz (trained)"]["ci"][1] < 0.5,
                   "L2_alarm_transfers_Nlate": hi("trained dz Nlate_1") < 0 and hi("trained - untrained dz Nlate_1") < 0,
                   "L4_insample_patchmid_specific": R["patchmid dz / Nmid dz (trained)"]["ci"][1] < 0.5,
                   "patch_harmless": all(v < 0.01 for v in patch_maxds.values()), "patch_max_abs_ds": patch_maxds,
                   "I1_heldout_sham_specific": R["shamlate dz / Nlate dz (trained)"]["ci"][1] < 0.5,
                   "I2_alarm_transfers_Nlate": hi("trained dz Nlate_1") < 0 and hi("trained - untrained dz Nlate_1") < 0,
                   "I3_insample_sham_specific": R["sham dz / Nlate dz (trained)"]["ci"][1] < 0.5,
                   "shams_harmless": abs(R["trained ds Sham"]["est"]) < 1e-6 and abs(R["trained ds ShamLate"]["est"]) < 1e-6}
    for j, i in enumerate(te):
        rec.item(id=items[i]["id"], family=items[i]["family"],
                 **{f"{arm}_{c}_{v}": float(O[c][vi][j]) for arm, O in [("untrained", E["untrained"])] + [(f"seed{s}", seeds[s]) for s in seeds]
                    for c, _, _ in TEST_CONDS for vi, v in ((0, "z"), (1, "s"))})
    summary = {"lambda": lam, "damp_calibration": damp_cal, "results": R, "verdicts": verdict, "collapsed": collapsed, "train": meta, "sys_len": ST["sys_len"], "elapsed_s": time.time() - t0}
    rec.finish(summary)
    print(json.dumps({"verdicts": verdict, "collapsed": collapsed, "est": {k: round(v["est"], 3) for k, v in R.items()}}, indent=1), flush=True)


if __name__ == "__main__":
    main()
