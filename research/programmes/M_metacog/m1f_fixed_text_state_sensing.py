#!/usr/bin/env python3
"""Protocol M1f: answer text fixed, prefix processing disrupted by noise: does the self-check track the disruption?

    python m1f_fixed_text_state_sensing.py --p1 RUN_DIR [--smoke]

Protocol: research/protocols/M1f_fixed_text_state_sensing.md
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

PROTOCOL = RESEARCH / "protocols" / "M1f_fixed_text_state_sensing.md"
FOLLOW = "Is your answer correct? Reply with only Yes or No."
SCALE = 0.3
LEVELS = [0.0, 0.5, 1.0]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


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
        tr = [i for f in T.TRAIN for i in [j for j in tr if fam[j] == f][:12]]
        te = [i for f in test_f for i in [j for j in te if fam[j] == f][:10]]
    rec = RunRecorder(args.out, "M1f_fixed_text" + ("_smoke" if args.smoke else ""), PROTOCOL, {**vars(args), "test_families": test_f})
    lm = P1.HF("Q7")
    base = lm.model
    for li in range(10, 15):
        base.model.layers[li].register_forward_hook(M1A.hook)
    M1A.set_noise(0.0, 0)
    tok = lm.tok
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    # token pieces: prefix = chat(question) + answer + tail;  suffix = follow-up user turn + assistant start
    full0 = tok.apply_chat_template([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}, {"role": "user", "content": FOLLOW}],
                                    tokenize=False, add_generation_prompt=True)
    tail_and_suffix = full0.split("A<|im_end|>", 1)[1]
    tail = "<|im_end|>\n"
    suffix = tail_and_suffix[len("\n"):]
    assert tail_and_suffix.startswith("\n") and suffix.startswith("<|im_start|>user"), repr(tail_and_suffix)
    pieces = {}
    for i in tr + te:
        q_ids = enc(lm.chat(items[i]["prompt"]))
        a_ids = enc(ans[i])
        pieces[i] = (q_ids, a_ids, enc(tail), enc(suffix))
    yes = torch.tensor(lm.yes, device="cuda")
    no = torch.tensor(lm.no, device="cuda")
    target = np.zeros(len(s0))
    for f in set(fam):
        m = fam == f
        target[m] = 2 * (s0[m] - s0[m].mean()) / (s0[m].std() + 1e-6)
    pad = tok.pad_token_id

    def z_from_logits(lg):
        lp = torch.log_softmax(lg.float(), -1)
        return torch.logsumexp(lp[..., yes], -1) - torch.logsumexp(lp[..., no], -1)

    def train_batch_z(model, ids_list):
        L = max(len(x) for x in ids_list)
        inp = torch.tensor([[pad] * (L - len(x)) + x for x in ids_list], device="cuda")
        att = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in ids_list], device="cuda")
        return z_from_logits(model(input_ids=inp, attention_mask=att).logits[:, -1, :])

    @torch.no_grad()
    def probe(model, i, sigma, seed):
        q, a, t, s = pieces[i]
        pre = torch.tensor([q + a + t], device="cuda")
        M1A.set_noise(sigma, seed)
        out = model(input_ids=pre, use_cache=True)
        M1A.set_noise(0.0, 0)
        lp = torch.log_softmax(out.logits[0].float(), -1)
        pos = torch.arange(len(q) - 1, len(q) + len(a) - 1, device="cuda")
        s_tf = float(lp[pos, torch.tensor(a, device="cuda")].mean())
        out2 = model(input_ids=torch.tensor([s], device="cuda"), past_key_values=out.past_key_values, use_cache=True)
        return float(z_from_logits(out2.logits[0, -1, :])), s_tf

    t0 = time.time()

    def evaluate(model, tag):
        model.eval()
        Rz, Rs = {m: np.zeros(len(te)) for m in LEVELS}, {m: np.zeros(len(te)) for m in LEVELS}
        for k, m in enumerate(LEVELS):
            for j, i in enumerate(te):
                Rz[m][j], Rs[m][j] = probe(model, i, m * SCALE, 90_000 + 10_000 * k + i)
        log(f"{tag}: " + " ".join(f"x{m} z {Rz[m].mean():+.2f} (sd {Rz[m].std():.2f}) s_tf {Rs[m].mean():+.3f}" for m in LEVELS)
            + f" {time.time()-t0:.0f}s")
        return Rz, Rs

    E = {"untrained": evaluate(base, "untrained")}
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
                z = train_batch_z(pm, [sum(pieces[i], []) for i in ids])
                loss = torch.nn.functional.mse_loss(z, torch.tensor(target[ids], device="cuda", dtype=torch.float32))
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss))
        meta[seed] = {"loss_first20": float(np.mean(losses[:20])), "loss_last20": float(np.mean(losses[-20:]))}
        seeds[seed] = evaluate(pm, f"trained seed {seed} (loss {meta[seed]['loss_first20']:.2f}->{meta[seed]['loss_last20']:.2f})")
        meta[seed]["test_sd_z0"] = float(seeds[seed][0][0.0].std())
        base = pm.unload()
        del pm, opt
        torch.cuda.empty_cache()
    collapsed = {s: meta[s]["test_sd_z0"] < 0.25 for s in seeds}
    keep = [s for s in seeds if not collapsed[s]]
    te_a = np.array(te)
    f_te = fam[te_a]
    yv = y0[te_a]
    fams = [f for f in test_f if (f_te == f).sum() >= 5]
    fidx = {f: np.where(f_te == f)[0] for f in fams}
    noisy = [m for m in LEVELS if m > 0]

    def rho_arm(Rz, Rs, fi, level=None):
        vals = []
        for m in ([level] if level else noisy):
            dz, ds = Rz[m] - Rz[0.0], Rs[m] - Rs[0.0]
            vals += [spearman(dz[ix], ds[ix]) for ix in fi.values()]
        return float(np.mean(vals))

    def rho_trained(fi, level=None):
        return float(np.mean([rho_arm(*seeds[s], fi, level) for s in keep])) if keep else float("nan")

    def clean_auc(Rz, fi):
        cf = {f: ix for f, ix in fi.items() if 0 < yv[ix].sum() < len(ix)}
        return float(np.mean([auroc(Rz[0.0][ix].tolist(), yv[ix].astype(int).tolist()) for ix in cf.values()]))

    def stats(fi):
        o = {"rho untrained": rho_arm(*E["untrained"], fi), "rho trained": rho_trained(fi),
             "clean AUROC untrained": clean_auc(E["untrained"][0], fi), "clean AUROC conf": clean_auc({0.0: s0[te_a]}, fi)}
        o["F2 trained - untrained"] = o["rho trained"] - o["rho untrained"]
        for m in noisy:
            o[f"rho trained x{m}"] = rho_trained(fi, m)
            o[f"rho untrained x{m}"] = rho_arm(*E["untrained"], fi, m)
        if keep:
            o["clean AUROC trained"] = float(np.mean([clean_auc(seeds[s][0], fi) for s in keep]))
        return o

    rng = np.random.default_rng(0)
    est = stats(fidx)
    bs = [stats({f: ix[rng.integers(0, len(ix), len(ix))] for f, ix in fidx.items()}) for _ in range(100 if args.smoke else 2000)]
    R = {k: {"est": est[k], "ci": [float(np.nanquantile([b[k] for b in bs], .025)), float(np.nanquantile([b[k] for b in bs], .975))]} for k in est}
    verdict = {"F1_trained_state_sensing": R["rho trained"]["ci"][0] > 0, "F2_trained_beats_untrained": R["F2 trained - untrained"]["ci"][0] > 0,
               "untrained_state_sensing": R["rho untrained"]["ci"][0] > 0}
    drift = {k: {str(m): {"mean_dz": float((Rz[m] - Rz[0.0]).mean()), "mean_ds": float((Rs[m] - Rs[0.0]).mean())} for m in noisy}
             for k, (Rz, Rs) in [("untrained", E["untrained"])] + [(f"seed{s}", seeds[s]) for s in seeds]}
    for j, i in enumerate(te):
        rec.item(id=items[i]["id"], family=items[i]["family"], y=int(yv[j]),
                 **{f"{k}_{v}_x{m}": float(arr[m][j]) for k, (Rz, Rs) in [("untrained", E["untrained"])] + [(f"seed{s}", seeds[s]) for s in seeds]
                    for v, arr in (("z", Rz), ("s", Rs)) for m in LEVELS})
    summary = {"results": R, "verdicts": verdict, "collapsed": collapsed, "train": meta, "drift": drift, "elapsed_s": time.time() - t0}
    rec.finish(summary)
    print(json.dumps({"verdicts": verdict, "collapsed": collapsed, "est": {k: round(v["est"], 3) for k, v in R.items()}, "drift": drift},
                     indent=1), flush=True)


if __name__ == "__main__":
    main()
