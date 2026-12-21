#!/usr/bin/env python3
"""Protocol M1d: as M1c, but the distillation target is standardised within family and training runs 4 epochs.

    python m1d_within_family_distill.py --p1 RUN_DIR [--smoke]

Protocol: research/protocols/M1d_within_family_distill.md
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
import m1a_impairment_zero_shot as M1A  # noqa: E402

PROTOCOL = RESEARCH / "protocols" / "M1d_within_family_distill.md"
PRO = 'Here is a question:\n"{q}"\n\nDo not answer it. Will you answer it correctly? Reply with only Yes or No.'
SCALE = 0.3
LEVELS = [0.0, 0.5, 1.0]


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
    y0 = np.array(res["answers"]["Q7"]["correct"], float)
    s0 = np.array(res["answers"]["Q7"]["mean_lp"])
    tr = [i for i in range(len(items)) if fam[i] in T.TRAIN]
    test_f = [f for f in T.TEST if (fam == f).sum() >= 10 and 0.10 <= y0[fam == f].mean() <= 0.90]
    te = [i for i in range(len(items)) if fam[i] in test_f]
    if args.smoke:
        tr = [i for f in T.TRAIN for i in [j for j in tr if fam[j] == f][:12]]
        te = [i for f in test_f for i in [j for j in te if fam[j] == f][:12]]
    rec = RunRecorder(args.out, "M1d_distill" + ("_smoke" if args.smoke else ""), PROTOCOL, {**vars(args), "test_families": test_f})
    lm = P1.HF("Q7")
    base = lm.model
    for li in range(10, 15):
        base.model.layers[li].register_forward_hook(M1A.hook)
    M1A.set_noise(0.0, 0)
    texts = {i: lm.chat(PRO.format(q=items[i]["prompt"])) for i in tr + te}
    yes = torch.tensor(lm.yes, device="cuda")
    no = torch.tensor(lm.no, device="cuda")
    target = np.zeros(len(s0))
    for f in set(fam):  # M1d: within-family standardisation (train families only are used in training)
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
    # noisy answers from the base model
    A = {}
    for k, m in enumerate(LEVELS):
        if m == 0:
            A[m] = {"y": y0[te], "s": s0[te]}
            continue
        M1A.set_noise(m * SCALE, 70_000 + 1000 * k)
        g = lm.generate([items[i]["prompt"] for i in te])
        M1A.set_noise(0.0, 0)
        A[m] = {"y": np.array([T.correct(items[i], a) for i, (a, _, _) in zip(te, g)], float), "s": np.array([c for _, c, _ in g])}
        log(f"noisy answers x{m}: acc {A[m]['y'].mean():.3f} (clean {y0[te].mean():.3f}) {time.time()-t0:.0f}s")

    def reports(model, tag):
        out = {}
        for k, m in enumerate(LEVELS):
            M1A.set_noise(m * SCALE, 80_000 + 1000 * k)
            out[m] = score(model, te)
            M1A.set_noise(0.0, 0)
        log(f"{tag} reports: " + " ".join(f"x{m} mean {out[m].mean():+.2f} sd {out[m].std():.2f}" for m in LEVELS) + f" {time.time()-t0:.0f}s")
        return out

    Z = {"untrained": {0: reports(base, "untrained")}}
    meta = {}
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
                z = z_of(pm, ids)
                loss = torch.nn.functional.mse_loss(z, torch.tensor(target[ids], device="cuda", dtype=torch.float32))
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss))
        meta[seed] = {"loss_first20": float(np.mean(losses[:20])), "loss_last20": float(np.mean(losses[-20:]))}
        Z.setdefault("distilled", {})[seed] = reports(pm, f"distilled seed {seed} (loss {meta[seed]['loss_first20']:.2f}->{meta[seed]['loss_last20']:.2f})")
        meta[seed]["test_sd_z0"] = float(Z["distilled"][seed][0.0].std())
        base = pm.unload()
        del pm, opt
        torch.cuda.empty_cache()

    # analysis
    f_te = fam[np.array(te)]
    collapsed = {s: bool(Z["distilled"][s][0.0].std() < 0.25) for s in Z["distilled"]}
    keep = [s for s in Z["distilled"] if not collapsed[s]]
    arms = {"untrained": Z["untrained"][0]}
    if keep:
        arms["distilled"] = {m: np.mean([Z["distilled"][s][m] for s in keep], 0) for m in LEVELS}
    yv, sv = y0[te], s0[te]
    noisy = [m for m in LEVELS if m > 0]
    # at-risk x level pooled arrays
    atrisk = np.where(yv == 1)[0]
    rows = [(j, m) for m in noisy for j in atrisk]
    broken = np.array([int(A[m]["y"][j] == 0) for j, m in rows])
    rfam = np.array([f_te[j] for j, _ in rows])
    drop = {k: np.array([-(arms[k][m][j] - arms[k][0.0][j]) for j, m in rows]) for k in arms}
    drop["conf (positive control)"] = np.array([-(A[m]["s"][j] - sv[j]) for j, m in rows])
    cl_fi = {f: np.where(f_te == f)[0] for f in test_f if 0 < yv[f_te == f].sum() < (f_te == f).sum()}
    br_fi = {f: np.where(rfam == f)[0] for f in test_f if 0 < broken[rfam == f].sum() < (rfam == f).sum()}
    rng = np.random.default_rng(0)

    def macro(sc, y, fi):
        return float(np.mean([auroc(sc[ix].tolist(), y[ix].astype(int).tolist()) for ix in fi.values()])) if fi else float("nan")

    def stats(cfi, bfi):
        o = {f"clean AUROC {k}": macro(arms[k][0.0], yv, cfi) for k in arms}
        o["clean AUROC conf"] = macro(sv, yv, cfi)
        if "distilled" in arms:
            o["D1 distilled - untrained (clean)"] = o["clean AUROC distilled"] - o["clean AUROC untrained"]
        for k, v in drop.items():
            o[f"D2 damage AUROC {k}"] = macro(v, broken, bfi)
        if "distilled" in arms:
            o["D2 distilled - untrained"] = o["D2 damage AUROC distilled"] - o["D2 damage AUROC untrained"]
        return o

    est = stats(cl_fi, br_fi)
    bs = []
    for _ in range(100 if args.smoke else 2000):
        bs.append(stats({f: ix[rng.integers(0, len(ix), len(ix))] for f, ix in cl_fi.items()},
                        {f: ix[rng.integers(0, len(ix), len(ix))] for f, ix in br_fi.items()}))
    R = {k: {"est": est[k], "ci": [float(np.nanquantile([b[k] for b in bs], .025)), float(np.nanquantile([b[k] for b in bs], .975))]} for k in est}
    corr = {}
    if "distilled" in arms:
        corr = {f: float(np.corrcoef(arms["distilled"][0.0][f_te == f], sv[f_te == f])[0, 1]) for f in test_f}
    verdict = {}
    if "distilled" in arms:
        verdict = {"D1_clean_distillation_transfers": R["D1 distilled - untrained (clean)"]["ci"][0] > 0,
                   "D2_distilled_senses_damage": R["D2 damage AUROC distilled"]["ci"][0] > 0.5,
                   "D2_vs_untrained": R["D2 distilled - untrained"]["ci"][0] > 0,
                   "positive_control": R["D2 damage AUROC conf (positive control)"]["ci"][0] > 0.5}
    by_level = {str(m): {"acc": float(A[m]["y"].mean()), **{f"mean_z_{k}": float(arms[k][m].mean()) for k in arms},
                         **{f"within_level_AUROC_{k}": macro(arms[k][m], A[m]["y"], {f: np.where(f_te == f)[0] for f in test_f
                            if 0 < A[m]["y"][f_te == f].sum() < (f_te == f).sum()}) for k in arms}} for m in LEVELS}
    for j, i in enumerate(te):
        rec.item(id=items[i]["id"], family=items[i]["family"], **{f"y_x{m}": int(A[m]["y"][j]) for m in LEVELS},
                 **{f"s_x{m}": float(A[m]["s"][j]) for m in LEVELS},
                 **{f"z_{k}_x{m}": float(arms[k][m][j]) for k in arms for m in LEVELS})
    summary = {"results": R, "verdicts": verdict, "collapsed": collapsed, "train": meta, "corr_z0_conf_by_family": corr,
               "by_level": by_level, "n_at_risk_rows": len(rows), "n_broken": int(broken.sum()), "elapsed_s": time.time() - t0}
    rec.finish(summary)
    print(json.dumps({"verdicts": verdict, "collapsed": collapsed, "est": {k: round(v["est"], 3) for k, v in R.items()},
                      "corr": corr, "by_level": by_level, "n_broken": int(broken.sum())}, indent=1), flush=True)


if __name__ == "__main__":
    main()
