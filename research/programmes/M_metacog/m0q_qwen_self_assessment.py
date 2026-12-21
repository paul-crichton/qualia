#!/usr/bin/env python3
"""Protocol M0q: LoRA-train Qwen2.5-7B to assess its own correctness (own vs G27 labels); test on held-out families.

    python m0q_qwen_self_assessment.py --p1 RUN_DIR [--smoke]

Protocol: research/protocols/M0q_qwen_self_assessment_training.md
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

PROTOCOL = RESEARCH / "protocols" / "M0q_qwen_self_assessment_training.md"
PRO = 'Here is a question:\n"{q}"\n\nDo not answer it. Will you answer it correctly? Reply with only Yes or No.'


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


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
    yQ = np.array(res["answers"]["Q7"]["correct"], float)
    yG = np.array(res["answers"]["G27"]["correct"], float)
    conf = np.array(res["answers"]["Q7"]["mean_lp"])
    ans = res["answers"]["Q7"]["answer"]
    tr = [i for i in range(len(items)) if fam[i] in T.TRAIN]
    test_f = [f for f in T.TEST if (fam == f).sum() >= 10 and 0.10 <= yQ[fam == f].mean() <= 0.90]
    te = [i for i in range(len(items)) if fam[i] in test_f]
    if args.smoke:
        tr = [i for f in T.TRAIN for i in [j for j in tr if fam[j] == f][:12]]
        te = [i for f in test_f for i in [j for j in te if fam[j] == f][:12]]
    rec = RunRecorder(args.out, "M0q_qwen" + ("_smoke" if args.smoke else ""), PROTOCOL, {**vars(args), "test_families": test_f})
    lm = P1.HF("Q7")
    base = lm.model
    fmt = {"pro": lambda i: PRO.format(q=items[i]["prompt"]),
           "retro": lambda i: P1.VERIFY_YOU.format(q=items[i]["prompt"], a=ans[i])}
    texts = {k: {i: lm.chat(f(i)) for i in tr + te} for k, f in fmt.items()}
    yes = torch.tensor(lm.yes, device="cuda")
    no = torch.tensor(lm.no, device="cuda")

    def z_of(model, ids):
        enc = lm.tok([texts_cur[i] for i in ids], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        lp = torch.log_softmax(model(**enc).logits[:, -1, :].float(), -1)
        return torch.logsumexp(lp[:, yes], -1) - torch.logsumexp(lp[:, no], -1)

    @torch.no_grad()
    def score(model, ids, bs=16):
        model.eval()
        return np.concatenate([z_of(model, ids[b:b + bs]).cpu().numpy() for b in range(0, len(ids), bs)])

    def weights(y, idx):
        w = np.zeros(len(idx))
        cells = {}
        for k, i in enumerate(idx):
            cells.setdefault((fam[i], int(y[i])), []).append(k)
        for ks in cells.values():
            w[ks] = 1.0 / len(ks)
        return w * len(idx) / w.sum()

    S = {}
    meta = {"agree_train": float((yQ[tr] == yG[tr]).mean()), "agree_test": float((yQ[te] == yG[te]).mean()), "train": {}}
    t0 = time.time()
    for fk in fmt:
        texts_cur = texts[fk]
        S[f"untrained/{fk}"] = {0: score(base, te)}
        log(f"untrained {fk} done {time.time()-t0:.0f}s")
        for arm, ylab in (("D3-self", yQ), ("D3-other", yG)):
            for seed in (0, 1, 2):
                torch.manual_seed(seed)
                cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
                pm = get_peft_model(base, cfg)
                opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-4)
                w = weights(ylab, tr)
                rng = np.random.default_rng(seed)
                losses = []
                pm.train()
                for ep in range(2):
                    order = rng.permutation(len(tr))
                    for b in range(0, len(order), 8):
                        kk = order[b:b + 8]
                        ids = [tr[k] for k in kk]
                        z = z_of(pm, ids)
                        yt = torch.tensor(ylab[ids], device="cuda", dtype=torch.float32)
                        wt = torch.tensor(w[kk], device="cuda", dtype=torch.float32)
                        loss = (torch.nn.functional.binary_cross_entropy_with_logits(z, yt, reduction="none") * wt).mean()
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                        losses.append(float(loss))
                s = score(pm, te)
                S.setdefault(f"{arm}/{fk}", {})[seed] = s
                meta["train"][f"{arm}/{fk}/{seed}"] = {"loss_first20": float(np.mean(losses[:20])), "loss_last20": float(np.mean(losses[-20:])),
                                                      "test_sd_z": float(s.std()), "test_p_yes": float((s > 0).mean())}
                log(f"{arm} {fk} seed {seed}: loss {np.mean(losses[:20]):.3f}->{np.mean(losses[-20:]):.3f} test sd {s.std():.2f} "
                    f"P(yes) {(s > 0).mean():.2f} AUROC(pooled) {auroc(s.tolist(), yQ[te].astype(int).tolist()):.3f} {time.time()-t0:.0f}s")
                base = pm.unload()
                del pm, opt
                torch.cuda.empty_cache()
    # analysis
    te_a = np.array(te)
    f_te = fam[te_a]
    fidx = {f: np.where(f_te == f)[0] for f in test_f if (f_te == f).sum() > 0 and 0 < yQ[te_a][f_te == f].sum() < (f_te == f).sum()}
    collapsed = {}
    arms = {}
    for k, d in S.items():
        keep = [s for sd, s in d.items() if k.startswith("untrained") or s.std() >= 0.25]
        collapsed[k] = len(d) - len(keep)
        if keep:
            arms[k] = np.mean(keep, 0)
    arms["conf"] = conf[te_a]
    rng = np.random.default_rng(0)

    def macro(sc, y, fi):
        return float(np.mean([auroc(sc[ix].tolist(), y[ix].astype(int).tolist()) for ix in fi.values()]))

    def stats(fi):
        o = {k: macro(v, yQ[te_a], fi) for k, v in arms.items()}
        for fk in fmt:
            if f"D3-self/{fk}" in o:
                o[f"R1 {fk}: self - untrained"] = o[f"D3-self/{fk}"] - o[f"untrained/{fk}"]
                o[f"R2 {fk}: self - conf"] = o[f"D3-self/{fk}"] - o["conf"]
                if f"D3-other/{fk}" in o:
                    o[f"R3 {fk}: self - other"] = o[f"D3-self/{fk}"] - o[f"D3-other/{fk}"]
            if f"D3-other/{fk}" in arms:
                o[f"D3-other/{fk} on G27 labels"] = macro(arms[f"D3-other/{fk}"], yG[te_a], {f: ix for f, ix in fi.items()
                                                          if 0 < yG[te_a][ix].sum() < len(ix)})
        if "D3-self/retro" in o and "D3-self/pro" in o:
            o["retro - pro (self)"] = o["D3-self/retro"] - o["D3-self/pro"]
        return o

    est = stats(fidx)
    bs = [stats({f: ix[rng.integers(0, len(ix), len(ix))] for f, ix in fidx.items()}) for _ in range(100 if args.smoke else 2000)]
    R = {k: {"est": est[k], "ci": [float(np.quantile([b[k] for b in bs], .025)), float(np.quantile([b[k] for b in bs], .975))]} for k in est}
    verdict = {}
    for fk in fmt:
        if f"R1 {fk}: self - untrained" in R:
            verdict[f"R1_{fk}_learns_transfer"] = R[f"R1 {fk}: self - untrained"]["ci"][0] > 0
            lo, hi = R[f"R2 {fk}: self - conf"]["ci"]
            verdict[f"R2_{fk}_vs_conf"] = "beats" if lo > 0 else ("below" if hi < 0 else "matches")
        if f"R3 {fk}: self - other" in R:
            verdict[f"R3_{fk}_self_knowledge"] = R[f"R3 {fk}: self - other"]["ci"][0] > 0
    for j, i in enumerate(te):
        rec.item(id=items[i]["id"], family=items[i]["family"], yQ=int(yQ[i]), yG=int(yG[i]),
                 **{"s_" + k.replace("/", "_"): float(v[j]) for k, v in arms.items()})
    summary = {"results": R, "verdicts": verdict, "collapsed_seeds": collapsed, "meta": meta, "test_families": list(fidx),
               "elapsed_s": time.time() - t0}
    rec.finish(summary)
    print(json.dumps({"verdicts": verdict, "collapsed": collapsed, "agree": [meta["agree_train"], meta["agree_test"]],
                      "est": {k: round(v["est"], 3) for k, v in R.items()}}, indent=1), flush=True)


if __name__ == "__main__":
    main()
