#!/usr/bin/env python3
"""Protocol M1e: distil Qwen-7B's within-family answer confidence into its retrospective self-check report.

    python m1e_retro_distill.py --p1 RUN_DIR

Protocol: research/protocols/M1e_retro_distill.md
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

PROTOCOL = RESEARCH / "protocols" / "M1e_retro_distill.md"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p1", required=True)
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
    rec = RunRecorder(args.out, "M1e_retro_distill", PROTOCOL, {**vars(args), "test_families": test_f})
    lm = P1.HF("Q7")
    base = lm.model
    texts = {i: lm.chat(P1.VERIFY_YOU.format(q=items[i]["prompt"], a=ans[i])) for i in tr + te}
    yes = torch.tensor(lm.yes, device="cuda")
    no = torch.tensor(lm.no, device="cuda")
    target = np.zeros(len(s0))
    for f in set(fam):
        m = fam == f
        target[m] = 2 * (s0[m] - s0[m].mean()) / (s0[m].std() + 1e-6)

    def z_of(model, ids):
        enc = lm.tok([texts[i] for i in ids], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        lp = torch.log_softmax(model(**enc).logits[:, -1, :].float(), -1)
        return torch.logsumexp(lp[:, yes], -1) - torch.logsumexp(lp[:, no], -1)

    @torch.no_grad()
    def score(model, ids, bs=16):
        model.eval()
        return np.concatenate([z_of(model, ids[b:b + bs]).cpu().numpy() for b in range(0, len(ids), bs)])

    t0 = time.time()
    Z = {"untrained": score(base, te)}
    seeds, meta = {}, {}
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        pm = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
        opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-4)
        rng = np.random.default_rng(seed)
        losses = []
        pm.train()
        for ep in range(4):
            order = rng.permutation(len(tr))
            for b in range(0, len(order), 8):
                ids = [tr[k] for k in order[b:b + 8]]
                loss = torch.nn.functional.mse_loss(z_of(pm, ids), torch.tensor(target[ids], device="cuda", dtype=torch.float32))
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss))
        s = score(pm, te)
        seeds[seed] = s
        meta[seed] = {"loss_first20": float(np.mean(losses[:20])), "loss_last20": float(np.mean(losses[-20:])), "test_sd_z": float(s.std())}
        log(f"seed {seed}: loss {meta[seed]['loss_first20']:.2f}->{meta[seed]['loss_last20']:.2f} test sd {s.std():.2f} {time.time()-t0:.0f}s")
        base = pm.unload()
        del pm, opt
        torch.cuda.empty_cache()
    collapsed = {s: bool(v.std() < 0.25) for s, v in seeds.items()}
    keep = [s for s in seeds if not collapsed[s]]
    te_a = np.array(te)
    f_te = fam[te_a]
    yv = y0[te_a]
    arms = {"untrained": Z["untrained"], "conf": s0[te_a]}
    if keep:
        arms["distilled"] = np.mean([seeds[s] for s in keep], 0)
    fidx = {f: np.where(f_te == f)[0] for f in test_f if 0 < yv[f_te == f].sum() < (f_te == f).sum()}
    rng = np.random.default_rng(0)

    def stats(fi):
        o = {k: float(np.mean([auroc(v[ix].tolist(), yv[ix].astype(int).tolist()) for ix in fi.values()])) for k, v in arms.items()}
        if "distilled" in o:
            o["E1 distilled - untrained"] = o["distilled"] - o["untrained"]
            o["E2 distilled - conf"] = o["distilled"] - o["conf"]
        return o

    est = stats(fidx)
    bs = [stats({f: ix[rng.integers(0, len(ix), len(ix))] for f, ix in fidx.items()}) for _ in range(2000)]
    R = {k: {"est": est[k], "ci": [float(np.quantile([b[k] for b in bs], .025)), float(np.quantile([b[k] for b in bs], .975))]} for k in est}
    verdict = {}
    if "distilled" in arms:
        lo, hi = R["E2 distilled - conf"]["ci"]
        verdict = {"E1_training_improves_self_check": R["E1 distilled - untrained"]["ci"][0] > 0,
                   "E2_vs_conf": "beats" if lo > 0 else ("below" if hi < 0 else "matches")}
    corr = {f: float(np.corrcoef(arms["distilled"][f_te == f], s0[te_a][f_te == f])[0, 1]) for f in test_f} if "distilled" in arms else {}
    for j, i in enumerate(te):
        rec.item(id=items[i]["id"], family=items[i]["family"], y=int(yv[j]), **{"s_" + k: float(v[j]) for k, v in arms.items()})
    summary = {"results": R, "verdicts": verdict, "collapsed": collapsed, "train": meta, "corr_with_conf_by_family": corr,
               "elapsed_s": time.time() - t0}
    rec.finish(summary)
    print(json.dumps({"verdicts": verdict, "collapsed": collapsed, "est": {k: round(v["est"], 3) for k, v in R.items()}, "corr": corr},
                     indent=1), flush=True)


if __name__ == "__main__":
    main()
