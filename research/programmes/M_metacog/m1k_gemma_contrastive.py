#!/usr/bin/env python3
"""Protocol M1k: M1i's contrastive interventional training (plus M1j's patched shams) on Gemma-4-E2B, MLX on the Mac.

    PYTHONPATH=<LM Studio mlx site-packages> python3.11 m1k_gemma_contrastive.py --gemma <folder> --m0 <M0 run dir> [--smoke]

Gemma-4-E2B has 35 layers; layers 15-34 reuse the keys/values of layers 13 (sliding) and 14 (full), so later tokens read
earlier tokens only through layers 0-14. All noise sites are therefore inside layers 0-14, except NDeep (layers 20-24), which
damages the answer through layers no later token can read (architectural check: report change must be exactly 0).
Protocol: research/protocols/M1k_gemma_contrastive.md
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
sys.path.insert(0, str(RESEARCH))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "E_self_access"))
from harness import RunRecorder  # noqa: E402
import m0_tasks as T  # noqa: E402

PROTOCOL = RESEARCH / "protocols" / "M1k_gemma_contrastive.md"
FOLLOW = "Is your answer correct? Reply with only Yes or No."
SITES = {"early": range(1, 4), "mid": range(4, 7), "late": range(8, 11), "deep": range(20, 25)}
RESTORE = {"pmid": 7, "plate": 11}
SITE_OF = {"mid": "mid", "late": "late", "early": "early", "deep": "deep", "sham": "mid", "shamlate": "late",
           "pmid": "mid", "plate": "late"}
SHAM_MODES = ("sham", "shamlate")
TEST_CONDS = [("clean", None), ("Nmid_1", "mid"), ("Nlate_1", "late"), ("Nearly_1", "early"), ("Sham", "sham"),
              ("ShamLate", "shamlate"), ("PatchMid", "pmid"), ("PatchLate", "plate"), ("NDeep", "deep")]
SEED_K = {"PatchMid": 1, "PatchLate": 2}  # identical noise draws to Nmid_1 / Nlate_1
TRAIN_CONDS = [(None, 0.0), ("mid", 0.5), ("mid", 1.0), ("sham", 0.5), ("sham", 1.0)]  # multiples of c
CAL_GRID = [0.001, 0.002, 0.005, 0.01, 0.015, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
CAL_TARGET = -2.5
PER_FAMILY = 120
ST = {"mode": None, "val": 0.0, "upto": 0, "lo": 0, "hi": 0, "seed": 0, "capture": None, "saved": None, "idx": {}}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def install_hook():
    import mlx.core as mx
    import mlx_lm.models.gemma4_text as G4
    if getattr(G4.DecoderLayer, "_m1k_patched", False):
        return
    orig = G4.DecoderLayer.__call__

    def hooked(self, x, *a, **k):
        h, kv, off = orig(self, x, *a, **k)
        li = ST["idx"].get(id(self))
        if li is None:
            return h, kv, off
        u = ST["upto"]
        if ST["capture"] == li:
            ST["saved"] = h[:, :u]
            return h, kv, off
        mode = ST["mode"]
        if mode is None:
            return h, kv, off
        if li in SITES[SITE_OF[mode]]:
            lo, hi = (ST["lo"], ST["hi"]) if mode in SHAM_MODES else (0, u)
            L = h.shape[1]
            pos = mx.arange(L)
            m = ((pos >= lo) & (pos < hi)).astype(mx.float32)[None, :, None]
            hf = h.astype(mx.float32)
            rms = mx.sqrt(mx.mean(hf * hf, axis=-1, keepdims=True))
            eps = mx.random.normal(h.shape, key=mx.random.key(ST["seed"] * 100 + li))
            h = (hf + ST["val"] * rms * eps * m).astype(h.dtype)
        if mode in RESTORE and RESTORE[mode] == li:
            h = mx.concatenate([ST["saved"].astype(h.dtype), h[:, u:]], axis=1)
        return h, kv, off

    G4.DecoderLayer.__call__ = hooked
    G4.DecoderLayer._m1k_patched = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gemma", required=True)
    ap.add_argument("--m0", required=True, help="M0 run dir (Gemma's greedy answers and clean mean log-probs)")
    ap.add_argument("--out", default=str(RESEARCH / "runs_mac"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_map
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from e1c_cross_model import LM
    install_hook()

    items = T.build(n=T.N)
    dr = json.load(open(Path(args.m0) / "dryrun.json"))["G"]
    assert len(dr) == len(items), (len(dr), len(items))
    fam = np.array([x["family"] for x in items])
    y0 = np.array([r["correct"] for r in dr], float)
    s0 = np.array([r["s"][0] for r in dr])
    ans = [r["answer"] for r in dr]
    test_f = [f for f in T.TEST if (fam == f).sum() >= 10 and 0.10 <= y0[fam == f].mean() <= 0.90]
    rng0 = np.random.default_rng(0)

    def pick(fams, n):
        out = []
        for f in fams:
            idx = [i for i in range(len(items)) if fam[i] == f and ans[i].strip()]
            out += sorted(rng0.choice(idx, min(n, len(idx)), replace=False).tolist())
        return out
    n_f = 10 if args.smoke else PER_FAMILY
    tr, te = pick(T.TRAIN, n_f), pick(test_f, n_f)
    rec = RunRecorder(args.out, "M1k_gemma" + ("_smoke" if args.smoke else ""), PROTOCOL,
                      {**vars(args), "test_families": test_f, "n_train": len(tr), "n_test": len(te)})
    t0 = time.time()

    def load():
        lm = LM("G", args.gemma)
        layers = lm.model.language_model.model.layers
        ST["idx"] = {id(l): i for i, l in enumerate(layers)}
        assert len(layers) == 35
        return lm
    lm = load()
    enc = lm.enc
    P = {}
    for i in tr + te:
        q = lm.chat_ids(items[i]["prompt"])
        a, t = enc(ans[i]), enc("<turn|>\n")
        s = enc("<|turn>user\n" + FOLLOW + "<turn|>\n<|turn>model\n")
        P[i] = (q + a + t + s, len(q), len(a), len(q) + len(a) + len(t))
    yes, no = mx.array(lm.yes), mx.array(lm.no)
    log("yes", lm.yes, "no", lm.no, "example tail", repr(lm.tok.decode(P[tr[0]][0][-24:])))
    mu_f = {f: float(s0[(fam == f)].mean()) for f in set(fam)}
    sig = float(s0[tr].std())

    def fwd(model, i, mode, val, seed):
        ids, lq, la, upto = P[i]
        x = mx.array([ids])
        if mode in RESTORE:
            ST.update(capture=RESTORE[mode], upto=upto, mode=None)
            model(x)
            mx.eval(ST["saved"])
            ST["capture"] = None
        ST.update(mode=mode, val=val, upto=upto, seed=int(seed), lo=lq + la, hi=len(ids) - 3)
        logits = model(x)[0].astype(mx.float32)
        ST["mode"] = None
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tgt_ids = mx.array(ids[lq:lq + la])
        s_tf = lp[mx.arange(lq - 1, lq + la - 1), tgt_ids].mean()
        z = mx.logsumexp(lp[-1, yes]) - mx.logsumexp(lp[-1, no])
        return z, s_tf

    # ---- noise calibration (untrained, N-mid on prefix, training items) ----
    cal = tr[:: max(1, len(tr) // 40)][:40]
    clean_s = {}
    for i in cal:
        _, s = fwd(lm.model, i, None, 0.0, 0)
        clean_s[i] = float(s)
    c, cal_ds = CAL_GRID[-1], {}
    for g in CAL_GRID:
        d = []
        for i in cal:
            _, s = fwd(lm.model, i, "mid", g, 7_000_000 + i)
            d.append(float(s) - clean_s[i])
        cal_ds[g] = float(np.mean(d))
        log(f"calibration c={g} mean ds {cal_ds[g]:+.2f}")
        if cal_ds[g] <= CAL_TARGET:
            c = g
            break
    log("c =", c)

    def evaluate(model, tag):
        out = {}
        for k, (name, mode) in enumerate(TEST_CONDS):
            zz, ss = np.zeros(len(te)), np.zeros(len(te))
            for j, i in enumerate(te):
                z, s = fwd(model, i, mode, c, 9_000_000 + 10_000 * SEED_K.get(name, k) + i)
                mx.eval(z, s)
                zz[j], ss[j] = float(z), float(s)
            out[name] = (zz, ss)
        log(f"{tag}: " + " ".join(f"{n} z {out[n][0].mean():+.2f} s {out[n][1].mean():+.2f}" for n, _ in TEST_CONDS)
            + f" {time.time()-t0:.0f}s")
        return out

    E = {"untrained": evaluate(lm.model, "untrained")}
    del lm
    gc.collect()
    mx.clear_cache()
    seeds, meta = {}, {}
    for seed in (0, 1, 2):
        lm = load()
        model = lm.model
        model.freeze()
        linear_to_lora_layers(model, 35, {"rank": 8, "scale": 2.0, "dropout": 0.0,
                                          "keys": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]})
        mx.random.seed(seed)
        opt = optim.AdamW(learning_rate=1e-4)
        rng = np.random.default_rng(seed)

        def loss_fn(model, i, mode, val, nseed):
            z, s_tf = fwd(model, i, mode, val, nseed)
            tgt = mx.stop_gradient(mx.clip(2 * (s_tf - mu_f[fam[i]]) / sig, -8, 4))
            return (z - tgt) ** 2
        vg = nn.value_and_grad(model, loss_fn)
        model.train()
        losses, acc, step = [], None, 0
        for ep in range(3):
            for k in rng.permutation(len(tr)):
                i = tr[k]
                mode, mult = TRAIN_CONDS[int(rng.integers(0, len(TRAIN_CONDS)))]
                loss, g = vg(model, i, mode, mult * c, int(rng.integers(1, 2**31)))
                acc = g if acc is None else tree_map(lambda a, b: a + b, acc, g)
                mx.eval(loss, acc)
                losses.append(float(loss))
                step += 1
                if step % 8 == 0:
                    opt.update(model, tree_map(lambda a: a / 8, acc))
                    mx.eval(model.parameters(), opt.state)
                    acc = None
                if step % 500 == 0:
                    log(f"  seed {seed} step {step} loss {np.mean(losses[-500:]):.2f}")
        model.eval()
        meta[seed] = {"loss_first100": float(np.mean(losses[:100])), "loss_last100": float(np.mean(losses[-100:])), "steps": step}
        seeds[seed] = evaluate(model, f"trained seed {seed} (loss {meta[seed]['loss_first100']:.2f}->{meta[seed]['loss_last100']:.2f})")
        meta[seed]["sd_z_noisy_mid"] = float(seeds[seed]["Nmid_1"][0].std())
        del lm, model, opt, vg, acc
        gc.collect()
        mx.clear_cache()

    collapsed = {s: meta[s]["sd_z_noisy_mid"] < 0.25 for s in seeds}
    keep = [s for s in seeds if not collapsed[s]]
    n = len(te)
    conds = [nm for nm, _ in TEST_CONDS[1:]]
    dz = lambda O, cn: O[cn][0] - O["clean"][0]
    ds = lambda O, cn: O[cn][1] - O["clean"][1]
    tr_dz = {cn: np.mean([dz(seeds[s], cn) for s in keep], 0) for cn in conds} if keep else {}
    tr_ds = {cn: np.mean([ds(seeds[s], cn) for s in keep], 0) for cn in conds} if keep else {}
    un_dz = {cn: dz(E["untrained"], cn) for cn in conds}
    un_ds = {cn: ds(E["untrained"], cn) for cn in conds}
    ratio = lambda a, b: a / b if b != 0 else float("nan")

    def stat(ix):
        o = {}
        for cn in conds:
            o[f"untrained dz {cn}"] = float(un_dz[cn][ix].mean())
            o[f"untrained ds {cn}"] = float(un_ds[cn][ix].mean())
            if keep:
                o[f"trained dz {cn}"] = float(tr_dz[cn][ix].mean())
                o[f"trained ds {cn}"] = float(tr_ds[cn][ix].mean())
                o[f"trained - untrained dz {cn}"] = o[f"trained dz {cn}"] - o[f"untrained dz {cn}"]
        for arm in (["trained"] if keep else []) + ["untrained"]:
            o[f"sham dz / Nlate dz ({arm})"] = ratio(o[f"{arm} dz Sham"], o[f"{arm} dz Nlate_1"])
            o[f"shamlate dz / Nlate dz ({arm})"] = ratio(o[f"{arm} dz ShamLate"], o[f"{arm} dz Nlate_1"])
            o[f"patchlate dz / Nlate dz ({arm})"] = ratio(o[f"{arm} dz PatchLate"], o[f"{arm} dz Nlate_1"])
            o[f"patchmid dz / Nmid dz ({arm})"] = ratio(o[f"{arm} dz PatchMid"], o[f"{arm} dz Nmid_1"])
        return o

    rng = np.random.default_rng(0)
    est = stat(np.arange(n))
    bs = [stat(rng.integers(0, n, n)) for _ in range(200 if args.smoke else 2000)]
    R = {k: {"est": est[k], "ci": [float(np.nanquantile([b[k] for b in bs], .025)), float(np.nanquantile([b[k] for b in bs], .975))]}
         for k in est}
    arms = [E["untrained"]] + [seeds[s] for s in seeds]
    max_ds = {cn: max(float(np.abs(ds(O, cn)).max()) for O in arms) for cn in ("Sham", "ShamLate", "PatchMid", "PatchLate")}
    max_dz_deep = max(float(np.abs(dz(O, "NDeep")).max()) for O in arms)
    verdict = {"harmless_max_abs_ds": max_ds, "harmless": all(v < 0.01 for v in max_ds.values()),
               "ndeep_max_abs_dz": max_dz_deep, "ndeep_invisible": max_dz_deep < 1e-3}
    if keep:
        hi = lambda k: R[k]["ci"][1]
        verdict.update({
            "K1_heldout_sham_specific": hi("shamlate dz / Nlate dz (trained)") < 0.5,
            "K2_alarm_transfers_Nlate": hi("trained dz Nlate_1") < 0 and hi("trained - untrained dz Nlate_1") < 0,
            "K3_insample_sham_specific": hi("sham dz / Nlate dz (trained)") < 0.5,
            "K4_patchlate_specific": hi("patchlate dz / Nlate dz (trained)") < 0.5,
            "K5_patchmid_specific": hi("patchmid dz / Nmid dz (trained)") < 0.5})
    for j, i in enumerate(te):
        rec.item(id=items[i]["id"], family=items[i]["family"],
                 **{f"{arm}_{cn}_{v}": float(O[cn][vi][j]) for arm, O in [("untrained", E["untrained"])] + [(f"seed{s}", seeds[s]) for s in seeds]
                    for cn, _ in TEST_CONDS for vi, v in ((0, "z"), (1, "s"))})
    summary = {"results": R, "verdicts": verdict, "collapsed": collapsed, "train": meta, "c": c, "calibration": cal_ds,
               "test_families": test_f, "elapsed_s": time.time() - t0}
    rec.finish(summary)
    print(json.dumps({"verdicts": verdict, "collapsed": collapsed, "c": c, "est": {k: round(v["est"], 3) for k, v in R.items()}}, indent=1),
          flush=True)


if __name__ == "__main__":
    main()
