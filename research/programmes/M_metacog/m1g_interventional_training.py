#!/usr/bin/env python3
"""Protocol M1g: interventional training of Qwen-7B's self-check to read its own processing disruption; held-out mechanisms.

    python m1g_interventional_training.py --p1 RUN_DIR [--smoke]

Protocol: research/protocols/M1g_interventional_training.md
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

PROTOCOL = RESEARCH / "protocols" / "M1g_interventional_training.md"
FOLLOW = "Is your answer correct? Reply with only Yes or No."
C = 0.3
MID, LATE = range(10, 15), range(20, 25)
TEST_CONDS = [("clean", None, 0.0), ("Nmid_0.5", "mid", 0.5 * C), ("Nmid_1", "mid", 1.0 * C),
              ("Nlate_0.5", "late", 0.5 * C), ("Nlate_1", "late", 1.0 * C), ("Damp", "damp", 0.85)]
ST = {"mode": None, "val": 0.0, "upto": 0, "gen": None}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def make_hook(site):
    def hook(_m, _i, out):
        mode = ST["mode"]
        if mode is None or (mode == "late") != (site == "late"):
            return out
        h = out[0] if isinstance(out, tuple) else out
        u = ST["upto"]
        hf = h[:, :u].float()
        if mode == "damp":
            new = hf * ST["val"]
        else:
            rms = hf.pow(2).mean(-1, keepdim=True).sqrt()
            new = hf + ST["val"] * rms * torch.randn(hf.shape, generator=ST["gen"], device=hf.device)
        h2 = torch.cat([new.to(h.dtype), h[:, u:]], 1)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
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
    rec = RunRecorder(args.out, "M1g_interv" + ("_smoke" if args.smoke else ""), PROTOCOL, {**vars(args), "test_families": test_f})
    lm = P1.HF("Q7")
    base = lm.model
    for li in MID:
        base.model.layers[li].register_forward_hook(make_hook("mid"))
    for li in LATE:
        base.model.layers[li].register_forward_hook(make_hook("late"))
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

    def fwd(model, i, mode, val, seed):
        ids, lq, la, upto = P[i]
        set_iv(mode, val, upto, seed)
        logits = model(input_ids=torch.tensor([ids], device="cuda")).logits[0].float()
        set_iv(None, 0.0, 0, 0)
        lp = torch.log_softmax(logits, -1)
        pos = torch.arange(lq - 1, lq + la - 1, device="cuda")
        s_tf = lp[pos, torch.tensor(ids[lq:lq + la], device="cuda")].mean()
        z = torch.logsumexp(lp[-1, yes], -1) - torch.logsumexp(lp[-1, no], -1)
        return z, s_tf

    t0 = time.time()

    @torch.no_grad()
    def evaluate(model, tag):
        model.eval()
        out = {}
        for k, (name, mode, val) in enumerate(TEST_CONDS):
            zz, ss = np.zeros(len(te)), np.zeros(len(te))
            for j, i in enumerate(te):
                z, s = fwd(model, i, mode, val, 500_000 + 10_000 * k + i)
                zz[j], ss[j] = float(z), float(s)
            out[name] = (zz, ss)
        log(f"{tag}: " + " ".join(f"{n} z {out[n][0].mean():+.2f} s {out[n][1].mean():+.2f}" for n, _, _ in TEST_CONDS) + f" {time.time()-t0:.0f}s")
        return out

    E = {"untrained": evaluate(base, "untrained")}
    seeds, meta = {}, {}
    for seed in (0, 1, 2):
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
                lvl = float(rng.choice([0.0, 0.5, 1.0]))
                z, s_tf = fwd(pm, i, "mid" if lvl > 0 else None, lvl * C, int(rng.integers(1, 2**31)))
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
        meta[seed]["sd_z_noisy_mid"] = float(np.concatenate([seeds[seed]["Nmid_0.5"][0], seeds[seed]["Nmid_1"][0]]).std())
        base = pm.unload()
        del pm, opt
        torch.cuda.empty_cache()
    collapsed = {s: meta[s]["sd_z_noisy_mid"] < 0.25 for s in seeds}
    keep = [s for s in seeds if not collapsed[s]]
    te_a = np.array(te)
    f_te = fam[te_a]
    yv = y0[te_a]
    plen = np.array([P[i][3] for i in te], float)
    fidx = {f: np.where(f_te == f)[0] for f in test_f if (f_te == f).sum() >= 5}
    MECH = {"Nmid": ["Nmid_0.5", "Nmid_1"], "Nlate": ["Nlate_0.5", "Nlate_1"], "Damp": ["Damp"]}

    def resid(v, x):
        X = np.c_[np.ones(len(x)), x]
        return v - X @ np.linalg.lstsq(X, v, rcond=None)[0]

    def rho(O, conds, fi, partial=False):
        vals = []
        for c in conds:
            dz, ds = O[c][0] - O["clean"][0], O[c][1] - O["clean"][1]
            for ix in fi.values():
                a, b = dz[ix], ds[ix]
                if partial:
                    a, b = resid(a, plen[ix]), resid(b, plen[ix])
                vals.append(spearman(a, b))
        return float(np.mean(vals))

    def stats(fi):
        o = {}
        for mname, conds in MECH.items():
            o[f"rho untrained {mname}"] = rho(E["untrained"], conds, fi)
            if keep:
                o[f"rho trained {mname}"] = float(np.mean([rho(seeds[s], conds, fi) for s in keep]))
                o[f"trained - untrained {mname}"] = o[f"rho trained {mname}"] - o[f"rho untrained {mname}"]
                o[f"rho trained {mname} (length-partialled)"] = float(np.mean([rho(seeds[s], conds, fi, True) for s in keep]))
        cf = {f: ix for f, ix in fi.items() if 0 < yv[ix].sum() < len(ix)}
        ca = lambda O: float(np.mean([auroc(O["clean"][0][ix].tolist(), yv[ix].astype(int).tolist()) for ix in cf.values()]))
        o["clean AUROC untrained"] = ca(E["untrained"])
        if keep:
            o["clean AUROC trained"] = float(np.mean([ca(seeds[s]) for s in keep]))
        return o

    rng = np.random.default_rng(0)
    est = stats(fidx)
    bs = [stats({f: ix[rng.integers(0, len(ix), len(ix))] for f, ix in fidx.items()}) for _ in range(100 if args.smoke else 2000)]
    R = {k: {"est": est[k], "ci": [float(np.quantile([b[k] for b in bs], .025)), float(np.quantile([b[k] for b in bs], .975))]} for k in est}
    verdict = {}
    if keep:
        verdict = {"G0_learnable_Nmid": R["rho trained Nmid"]["ci"][0] > 0,
                   "G1_transfers_Nlate": R["rho trained Nlate"]["ci"][0] > 0 and R["trained - untrained Nlate"]["ci"][0] > 0,
                   "G2_transfers_Damp": R["rho trained Damp"]["ci"][0] > 0 and R["trained - untrained Damp"]["ci"][0] > 0}
    drift = {arm: {c: {"mean_dz": float((O[c][0] - O["clean"][0]).mean()), "mean_ds": float((O[c][1] - O["clean"][1]).mean())}
                   for c, _, _ in TEST_CONDS[1:]} for arm, O in [("untrained", E["untrained"])] + [(f"seed{s}", seeds[s]) for s in seeds]}
    for j, i in enumerate(te):
        rec.item(id=items[i]["id"], family=items[i]["family"], y=int(yv[j]), prefix_len=int(plen[j]),
                 **{f"{arm}_{c}_{v}": float(O[c][vi][j]) for arm, O in [("untrained", E["untrained"])] + [(f"seed{s}", seeds[s]) for s in seeds]
                    for c, _, _ in TEST_CONDS for vi, v in ((0, "z"), (1, "s"))})
    summary = {"results": R, "verdicts": verdict, "collapsed": collapsed, "train": meta, "drift": drift, "elapsed_s": time.time() - t0}
    rec.finish(summary)
    print(json.dumps({"verdicts": verdict, "collapsed": collapsed, "est": {k: round(v["est"], 3) for k, v in R.items()}, "drift": drift},
                     indent=1), flush=True)


if __name__ == "__main__":
    main()
