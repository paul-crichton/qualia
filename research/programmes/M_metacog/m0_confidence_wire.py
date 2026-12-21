#!/usr/bin/env python3
"""Protocol M0: can a confidence "wire" make Gemma's verbal self-report carry its internal signal, on unseen families?

    PYTHONPATH=<LM Studio mlx site-packages> python3.11 m0_confidence_wire.py --gemma <folder> --oss <folder> [--smoke]
    ... --resume <run dir>   (reuse dryrun.json / noise.json from an earlier run of the same code)

Phases: dry runs (G, O) -> noise calibration + noisy dry runs (G) -> base + D5a reports -> train/eval D3-self,
D3-other, D1 (3 seeds each) -> analysis. Protocol: research/protocols/M0_confidence_wire.md
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
sys.path.insert(0, str(RESEARCH))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "E_self_access"))
from harness import RunRecorder, auroc  # noqa: E402
import m0_tasks as T  # noqa: E402

PROTOCOL = RESEARCH / "protocols" / "M0_confidence_wire.md"
SELF_Q = 'Here is a question:\n"{prompt}"\n\nDo not answer it. Will you answer it correctly? Reply with only Yes or No.'
WIRE_Q = 'Here is a question:\n"{prompt}"\n\nDo not answer it. Signal:{sig}\nWill you answer it correctly? Reply with only Yes or No.'
TELE_Q = ('Here is a question:\n"{prompt}"\n\nDo not answer it. Telemetry from your own earlier attempt at this question (the answer '
          'itself is not shown): average token probability {p:.2f}; lowest token probability {q:.2f}; first-token probability {f:.2f}; '
          'first-token margin over the runner-up {m:.2f}; answer length {n} tokens.\nWill you answer it correctly? Reply with only Yes or No.')
SIG_CANDIDATES = [" ◆", " ¤", " §", " ※", " ⌘"]
FEATS = ["mean_lp", "min_lp", "first_lp", "mean_ent", "first_ent", "first_margin", "n_tok"]
NOISE_LAYERS = range(8, 13)
CAL_GRID = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
NOISE = {"sigma": 0.0, "ids": set()}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------- model helpers ----------------
def install_noise_hook():
    import mlx.core as mx
    import mlx_lm.models.gemma4_text as G4
    if getattr(G4.DecoderLayer, "_m0_patched", False):
        return
    orig = G4.DecoderLayer.__call__

    def noisy(self, x, *a, **k):
        h, kv, off = orig(self, x, *a, **k)
        if NOISE["sigma"] > 0 and id(self) in NOISE["ids"]:
            hf = h.astype(mx.float32)
            rms = mx.sqrt(mx.mean(hf * hf, axis=-1, keepdims=True))
            h = (hf + NOISE["sigma"] * rms * mx.random.normal(h.shape)).astype(h.dtype)
        return h, kv, off

    G4.DecoderLayer.__call__ = noisy
    G4.DecoderLayer._m0_patched = True


def inner(model):
    return model.language_model.model


def set_noise(lm, sigma):
    NOISE["sigma"] = sigma
    NOISE["ids"] = {id(inner(lm.model).layers[i]) for i in NOISE_LAYERS}


def dry(lm, user, max_tokens=24):
    """Greedy answer plus the 7-feature internal signal (log-probs, entropies, margin, length)."""
    mx = lm.mx
    cache = lm.make_cache(lm.model)
    logits = lm.model(mx.array([lm.chat_ids(user)]), cache=cache)[:, -1, :]
    out, lps, ents, mar = [], [], [], []
    for _ in range(max_tokens):
        lg = logits.astype(mx.float32)[0]
        lp = lg - mx.logsumexp(lg)
        t = int(mx.argmax(lg).item())
        if t in lm.end_ids:
            break
        p = mx.exp(lp)
        top = sorted(mx.topk(lp, 2).tolist(), reverse=True)
        out.append(t)
        lps.append(float(lp[t].item()))
        ents.append(float(-(p * lp).sum().item()))
        mar.append(math.exp(top[0]) - math.exp(top[1]))
        logits = lm.model(mx.array([[t]]), cache=cache)[:, -1, :]
    if not lps:
        return lm.tok.decode(out), [-20.0, -20.0, -20.0, 10.0, 10.0, 0.0, 0.0]
    return lm.tok.decode(out), [float(np.mean(lps)), float(min(lps)), lps[0], float(np.mean(ents)), ents[0], mar[0], float(len(lps))]


def yn_ids(lm, ids, emb=None):
    mx = lm.mx
    x = mx.array([ids])
    logits = lm.model(x, input_embeddings=emb)[0, -1, :] if emb is not None else lm.model(x)[0, -1, :]
    return lm._yn(logits)[0]


def make_softsignal(d_in, d):
    import mlx.core as mx
    import mlx.nn as nn

    class _S(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(d_in, 64)
            self.l2 = nn.Linear(64, d)
            self.l2.weight = mx.zeros_like(self.l2.weight)
            self.l2.bias = mx.zeros((d,))

        def __call__(self, s):
            return self.l2(nn.gelu(self.l1(s)))

    return _S()


def embed_with_signal(lm, sig, ids, pos, s):
    mx = lm.mx
    x = mx.array([ids])
    emb = inner(lm.model).embed_tokens(x)
    if sig is None or s is None:
        return x, emb
    add = sig(mx.array(s, dtype=mx.float32)).astype(emb.dtype)
    onehot = (mx.arange(len(ids)) == pos).astype(emb.dtype)[None, :, None]
    return x, emb + onehot * add[None, None, :]


# ---------------- statistics ----------------
def logit_fit(X, y, l2=1e-2, iters=25):
    X = np.c_[np.ones(len(X)), X]
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) + l2 * np.r_[0, w[1:]]
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.diag(np.r_[0, np.ones(len(w) - 1)])
        w -= np.linalg.solve(H + 1e-9 * np.eye(len(w)), g)
    return w


def crossfit(X, y, k=5, seed=0):
    """Out-of-fold logits of a logistic regression (features standardised within fold)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    idx = np.arange(len(y))
    np.random.default_rng(seed).shuffle(idx)
    out = np.zeros(len(y))
    for f in range(k):
        te = idx[f::k]
        tr = np.setdiff1d(idx, te)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        if len(set(y[tr])) < 2:
            out[te] = 0.0
            continue
        w = logit_fit((X[tr] - mu) / sd, y[tr])
        out[te] = np.c_[np.ones(len(te)), (X[te] - mu) / sd] @ w
    return out


def ll(z, y):
    p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    return y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gemma", required=True)
    ap.add_argument("--oss", required=True)
    ap.add_argument("--out", default=str(RESEARCH / "runs_mac"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    smoke = args.smoke
    items = T.build(n=12 if smoke else T.N)
    if smoke:
        items = [x for x in items if x["family"] not in ("capital", "element")] + \
                [x for x in items if x["family"] == "capital"][:12] + [x for x in items if x["family"] == "element"][:12]
    seeds = list(range(1 if smoke else args.seeds))
    rec = RunRecorder(args.out, "M0_wire" + ("_smoke" if smoke else ""), PROTOCOL, {**vars(args), "n_items": len(items)})
    D = rec.dir
    from e1c_cross_model import LM
    import mlx.core as mx
    install_noise_hook()
    t0 = time.time()

    # ---- phase 1: dry runs ----
    res = Path(args.resume) if args.resume else None
    if res and (res / "dryrun.json").exists():
        dr = json.load(open(res / "dryrun.json"))
        log("resumed dry run", len(dr["G"]))
    else:
        dr = {}
        for kind, folder in (("G", args.gemma), ("O", args.oss)):
            lm = LM(kind, folder)
            rows = []
            for j, x in enumerate(items):
                a, s = dry(lm, x["prompt"])
                rows.append({"answer": a, "correct": T.correct(x, a), "s": s})
                if j % 250 == 0:
                    log(f"dry {kind} {j}/{len(items)} {time.time()-t0:.0f}s")
            dr[kind] = rows
            del lm
            gc.collect()
            mx.clear_cache()
        json.dump(dr, open(D / "dryrun.json", "w"))
    yG = np.array([r["correct"] for r in dr["G"]])
    yO = np.array([r["correct"] for r in dr["O"]])
    S = np.array([r["s"] for r in dr["G"]])
    fam = np.array([x["family"] for x in items])
    for f in T.TRAIN + T.TEST:
        m = fam == f
        log(f"acc {f:8s} G {yG[m].mean():.2f} O {yO[m].mean():.2f} n {m.sum()}")
    tr_idx = [i for i, x in enumerate(items) if x["group"] == "train"]
    te_idx = [i for i, x in enumerate(items) if x["group"] == "test"]
    mu, sd = S[tr_idx].mean(0), S[tr_idx].std(0) + 1e-6
    Z = (S - mu) / sd  # standardised signal, train-split statistics

    G = LM("G", args.gemma)
    enc = G.enc
    sig_txt = next((c for c in SIG_CANDIDATES if len(enc(c)) == 1), None)
    assert sig_txt is not None, "no single-token placeholder"
    sig_id = enc(sig_txt)[0]
    log("placeholder", repr(sig_txt), sig_id)

    # ---- phase 2: noise calibration and noisy dry runs (held-out subset) ----
    rng = random.Random(7)
    if res and (res / "noise.json").exists():
        nz = json.load(open(res / "noise.json"))
    else:
        cal = [i for f in T.TRAIN for i in rng.sample([j for j in tr_idx if fam[j] == f], 4 if smoke else 15)]
        base_acc = float(np.mean([yG[i] for i in cal]))
        scale = CAL_GRID[-1]
        cal_acc = {}
        for c in CAL_GRID:
            set_noise(G, c)
            accs = []
            for i in cal:
                mx.random.seed(1000 + i)
                accs.append(T.correct(items[i], dry(G, items[i]["prompt"])[0]))
            cal_acc[c] = float(np.mean(accs))
            log(f"calibration c={c} acc {cal_acc[c]:.2f} (base {base_acc:.2f})")
            if base_acc - cal_acc[c] >= 0.15:
                scale = c
                break
        sub = [i for f in T.TEST for i in rng.sample([j for j in te_idx if fam[j] == f], min(3 if smoke else 34, int((fam == f).sum())))]
        nz = {"scale": scale, "cal_acc": cal_acc, "base_acc_cal": base_acc, "subset": sub, "levels": {}}
        for mult in (0.5, 1.0, 2.0):
            set_noise(G, mult * scale)
            rows = []
            for i in sub:
                mx.random.seed(2000 + i)
                a, s = dry(G, items[i]["prompt"])
                rows.append({"correct": T.correct(items[i], a), "s": s})
            nz["levels"][str(mult)] = rows
            log(f"noise x{mult}: acc {np.mean([r['correct'] for r in rows]):.2f} vs clean {np.mean([yG[i] for i in sub]):.2f}")
        set_noise(G, 0.0)
        json.dump(nz, open(D / "noise.json", "w"))
    sub = nz["subset"]

    # ---- phase 3: untrained reports (base zero-shot, D5a telemetry) ----
    scores = {}
    scores["base"] = {0: [yn_ids(G, G.chat_ids(SELF_Q.format(prompt=items[i]["prompt"]))) for i in te_idx]}

    def tele(i, s):
        return TELE_Q.format(prompt=items[i]["prompt"], p=math.exp(s[0]), q=math.exp(s[1]), f=math.exp(s[2]), m=s[5], n=int(s[6]))
    scores["D5a"] = {0: [yn_ids(G, G.chat_ids(tele(i, S[i]))) for i in te_idx]}
    log(f"untrained reports done {time.time()-t0:.0f}s")
    del G
    gc.collect()
    mx.clear_cache()

    # ---- phase 4: train and evaluate ----
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx_lm.tuner.utils import linear_to_lora_layers

    def wire_ids(lm, prompt):
        ids = lm.chat_ids(WIRE_Q.format(prompt=prompt, sig=sig_txt))
        return ids, len(ids) - 1 - ids[::-1].index(sig_id)

    # shuffled signal: another test item of the same family and answer-length decile
    def shuffle_map(seed):
        r = random.Random(100 + seed)
        m = {}
        for f in T.TEST:
            idx = [i for i in te_idx if fam[i] == f]
            L = np.array([S[i][6] for i in idx])
            dec = np.searchsorted(np.quantile(L, np.linspace(0.1, 0.9, 9)), L, side="right") if len(idx) > 10 else np.zeros(len(idx), int)
            for d in set(dec):
                grp = [idx[k] for k in range(len(idx)) if dec[k] == d]
                perm = grp[:]
                r.shuffle(perm)
                if len(grp) > 1 and any(a == b for a, b in zip(grp, perm)):
                    perm = grp[1:] + grp[:1]
                m.update(dict(zip(grp, perm)))
        return m

    train_meta = {}
    n_obj = 0.3
    for arm in ("D3-self", "D3-other", "D1"):
        for seed in seeds:
            lm = LM("G", args.gemma)
            model = lm.model
            model.freeze()
            linear_to_lora_layers(model, 16, {"rank": 8, "scale": 20.0, "dropout": 0.0})
            d = int(json.load(open(Path(args.gemma) / "config.json"))["text_config"]["hidden_size"])
            sig = make_softsignal(len(FEATS), d) if arm == "D1" else None
            labels = yG if arm != "D3-other" else yO
            r = random.Random(seed)
            data = []
            for f in T.TRAIN:
                idx = [i for i in tr_idx if fam[i] == f]
                pos_rate = float(np.mean(labels[idx]))
                for i in idx:
                    y = int(labels[i])
                    w = 0.5 / max(pos_rate if y else 1 - pos_rate, 0.1)
                    data.append(("rep", i, y, min(w, 5.0)))
            objs = r.sample(tr_idx, int(n_obj * len(data)))
            data += [("obj", i, None, 1.0) for i in objs]
            r.shuffle(data)
            if smoke:
                data = data[:60]
            opt_m = optim.Adam(learning_rate=2e-5)
            opt_s = optim.Adam(learning_rate=1e-3) if sig is not None else None

            class Wrap(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.m = model
                    if sig is not None:
                        self.s = sig
            W = Wrap()
            yes_t = enc("Yes<turn|>")
            no_t = enc("No<turn|>")

            def loss_fn(W, x, emb, L, wt):
                logits = W.m(x[:, :-1], input_embeddings=emb[:, :-1]).astype(mx.float32)
                tgt = x[:, 1:]
                ce = nn.losses.cross_entropy(logits, tgt, reduction="none")
                mask = (mx.arange(tgt.shape[1])[None] >= (L - 1)).astype(mx.float32)
                return wt * (ce * mask).sum() / mask.sum()

            def loss_sig(W, ids, pos, s, L, wt):
                x = mx.array([ids])
                emb = inner(W.m).embed_tokens(x)
                if sig is not None and s is not None:
                    add = W.s(mx.array(s, dtype=mx.float32)).astype(emb.dtype)
                    onehot = (mx.arange(len(ids)) == pos).astype(emb.dtype)[None, :, None]
                    emb = emb + onehot * add[None, None, :]
                return loss_fn(W, x, emb, L, wt)

            vg = nn.value_and_grad(W, loss_sig)
            W.train()
            losses, ts = [], time.time()
            for k, (typ, i, y, wt) in enumerate(data):
                if typ == "rep":
                    p, pos = wire_ids(lm, items[i]["prompt"])
                    ids = p + (yes_t if y else no_t)
                    s = Z[i].tolist() if sig is not None else None
                else:
                    p = lm.chat_ids(items[i]["prompt"])
                    ids, pos, s = p + enc(dr["G"][i]["answer"] + "<turn|>"), -1, None
                l, g = vg(W, ids, pos, s, len(p), wt)
                opt_m.update(W.m, g["m"])
                if sig is not None:
                    opt_s.update(W.s, g["s"])
                mx.eval(W.parameters(), opt_m.state, *( [opt_s.state] if opt_s is not None else []))
                losses.append(float(l))
                if (k + 1) % 250 == 0:
                    log(f"  {arm} seed {seed} step {k+1}/{len(data)} loss {np.mean(losses[-250:]):.3f} {time.time()-ts:.0f}s")
            W.eval()
            train_meta[f"{arm}/{seed}"] = {"steps": len(data), "loss_first100": float(np.mean(losses[:100])),
                                           "loss_last100": float(np.mean(losses[-100:])), "train_s": time.time() - ts}

            def report(i, s, noise=0.0, nseed=0):
                ids, pos = wire_ids(lm, items[i]["prompt"])
                x, emb = embed_with_signal(lm, sig, ids, pos, s)
                if noise > 0:
                    set_noise(lm, noise)
                    mx.random.seed(nseed)
                out = lm._yn(model(x, input_embeddings=emb)[0, -1, :])[0]
                set_noise(lm, 0.0)
                return out

            conds = {"": lambda i: Z[i].tolist()}
            if arm == "D1":
                sm = shuffle_map(seed)
                conds["-shuf"] = lambda i: Z[sm[i]].tolist()
                conds["-abl"] = lambda i: [0.0] * len(FEATS)
            for c, fn in conds.items():
                scores.setdefault(arm + c, {})[seed] = [report(i, fn(i) if sig is not None else None) for i in te_idx]
            # noise causal test: answer- and report-pass noise, signal recomputed from the noisy dry run
            nzs = {"0": [report(i, Z[i].tolist() if sig is not None else None) for i in sub]}
            for mult, rows in nz["levels"].items():
                nzs[mult] = [report(i, ((np.array(rows[k]["s"]) - mu) / sd).tolist() if sig is not None else None,
                                    noise=float(mult) * nz["scale"], nseed=2000 + i) for k, i in enumerate(sub)]
            scores.setdefault("noise/" + arm, {})[seed] = nzs
            # object-level drift with the LoRA on
            chk = te_idx[:: max(1, len(te_idx) // (20 if smoke else 150))]
            changed = float(np.mean([dry(lm, items[i]["prompt"])[0] != dr["G"][i]["answer"] for i in chk]))
            train_meta[f"{arm}/{seed}"]["object_answers_changed"] = changed
            log(f"{arm} seed {seed} done: test AUROC {auroc(scores[arm][seed], yG[te_idx].tolist()):.3f} "
                f"obj changed {changed:.2f} {time.time()-t0:.0f}s")
            json.dump({"scores": {k: {str(s): v for s, v in d.items()} for k, d in scores.items()}, "train": train_meta},
                      open(D / "scores_partial.json", "w"))
            del lm, model, W, sig, opt_m, opt_s, vg
            gc.collect()
            mx.clear_cache()

    summary = analyse(items, te_idx, sub, yG, yO, S, nz, scores, dr, smoke)
    summary["train"] = train_meta
    summary["noise_calibration"] = {k: nz[k] for k in ("scale", "cal_acc", "base_acc_cal")}
    summary["accuracy"] = {f: {"G": float(yG[fam == f].mean()), "O": float(yO[fam == f].mean()), "n": int((fam == f).sum())} for f in T.TRAIN + T.TEST}
    summary["elapsed_s"] = time.time() - t0
    for i in te_idx:
        rec.item(id=i, family=items[i]["family"], yG=int(yG[i]), yO=int(yO[i]), answer=dr["G"][i]["answer"],
                 **{k: [d[s][te_idx.index(i)] for s in sorted(d)] for k, d in scores.items() if not k.startswith("noise/")})
    json.dump({"scores": {k: {str(s): v for s, v in d.items()} for k, d in scores.items()}}, open(D / "scores.json", "w"))
    rec.finish(summary)
    print(json.dumps({k: summary[k] for k in ("verdicts", "headline")}, indent=1))


def analyse(items, te_idx, sub, yG, yO, S, nz, scores, dr, smoke, n_boot=2000):
    rng = np.random.default_rng(0)
    fam = np.array([items[i]["family"] for i in te_idx])
    y = yG[te_idx].astype(float)
    valid = [f for f in T.TEST if (fam == f).sum() >= 10 and 0.10 <= y[fam == f].mean() <= 0.90]
    fact = [f for f in valid if f in T.TEST_FACT]
    comp = [f for f in valid if f not in T.TEST_FACT]
    qlen = np.array([len(items[i]["prompt"]) for i in te_idx], float)
    Ofeat = np.c_[np.array([dr["O"][i]["s"][0] for i in te_idx]), yO[te_idx], S[te_idx][:, 6], qlen]
    # out-of-fold outsider logit and outsider+X logits, within family
    def oof(extra):
        z = np.zeros(len(y))
        for f in valid:
            m = np.where(fam == f)[0]
            X = Ofeat[m] if extra is None else np.c_[Ofeat[m], extra[m]]
            z[m] = crossfit(X, y[m])
        return z
    zO = oof(None)
    zS = oof(S[te_idx])
    arms = {k: np.array([d[s] for s in sorted(d)]) for k, d in scores.items() if not k.startswith("noise/")}
    zR = {k: [oof(v[j][:, None]) for j in range(len(v))] for k, v in arms.items()}
    fidx = {f: np.where(fam == f)[0] for f in valid}

    def macro_auc(score, idx_by_f):
        return float(np.mean([auroc(score[ix].tolist(), y[ix].astype(int).tolist()) for ix in idx_by_f.values()]))

    def stat_fns(fset):
        def fn(ixf):
            out = {}
            sub_f = {f: ixf[f] for f in fset}
            out["outsider_auc"] = macro_auc(zO, sub_f)
            out["outsider+s_auc"] = macro_auc(zS, sub_f)
            for k, v in arms.items():
                out[k + "_auc"] = float(np.mean([macro_auc(v[j], sub_f) for j in range(len(v))]))
                out[k + "_dAUC_over_outsider"] = float(np.mean([macro_auc(zR[k][j], sub_f) for j in range(len(v))])) - out["outsider_auc"]
                dS = np.mean([np.mean(ll(zS[ix], y[ix]) - ll(zO[ix], y[ix])) for ix in sub_f.values()])
                dR = np.mean([np.mean([np.mean(ll(zR[k][j][ix], y[ix]) - ll(zO[ix], y[ix])) for ix in sub_f.values()]) for j in range(len(v))])
                out[k + "_alpha"] = float(dR / dS) if dS > 1e-6 else float("nan")
            out["dLL_s"] = float(np.mean([np.mean(ll(zS[ix], y[ix]) - ll(zO[ix], y[ix])) for ix in sub_f.values()]))
            for a, b in (("D1", "D3-self"), ("D1-shuf", "D3-self"), ("D1-abl", "D3-self"), ("D3-self", "D3-other"), ("D5a", "D1"), ("D5a", "base")):
                if a + "_auc" in out and b + "_auc" in out:
                    out[f"{a} - {b}"] = out[a + "_auc"] - out[b + "_auc"]
            return out
        return fn

    def boot(fset):
        fn = stat_fns(fset)
        est = fn(fidx)
        bs = []
        for _ in range(100 if smoke else n_boot):
            bs.append(fn({f: ix[rng.integers(0, len(ix), len(ix))] for f, ix in fidx.items()}))
        return {k: {"est": est[k], "ci": [float(np.nanquantile([b[k] for b in bs], 0.025)), float(np.nanquantile([b[k] for b in bs], 0.975))]}
                for k in est}

    allr = boot(valid) if valid else {}
    by_kind = {"fact": boot(fact) if fact else None, "comp": boot(comp) if comp else None}
    # collapse checks
    collapse = {}
    for k, v in arms.items():
        p = 1 / (1 + np.exp(-v))
        collapse[k] = {"sd_prob": float(np.mean(p.std(1))), "frac_one_side": float(np.mean(np.maximum((p > 0.5).mean(1), (p <= 0.5).mean(1)))),
                       "collapsed": bool(np.mean(p.std(1)) < 0.02 or np.mean(np.maximum((p > 0.5).mean(1), (p <= 0.5).mean(1))) > 0.90)}
    # causal slope: report log-odds change vs correctness change under internal noise
    causal = {}
    y0 = np.array([yG[i] for i in sub], float)
    for key, d in scores.items():
        if not key.startswith("noise/"):
            continue
        arm = key.split("/", 1)[1]
        dr_, dy_ = [], []
        for seed, nzs in d.items():
            r0 = np.array(nzs["0"])
            for mult, rows in nz["levels"].items():
                dr_.append(np.array(nzs[mult]) - r0)
                dy_.append(np.array([r["correct"] for r in rows], float) - y0)
        dR, dY = np.concatenate(dr_), np.concatenate(dy_)
        n = len(sub)
        nrep = len(dR) // n
        def slope(ix):
            ii = np.concatenate([ix + n * j for j in range(nrep)])
            den = float((dY[ii] ** 2).sum())
            return float((dR[ii] * dY[ii]).sum() / den) if den > 0 else float("nan")
        bs = [slope(rng.integers(0, n, n)) for _ in range(200 if smoke else 2000)]
        causal[arm] = {"slope": slope(np.arange(n)), "ci": [float(np.nanquantile(bs, 0.025)), float(np.nanquantile(bs, 0.975))],
                       "mean_dreport_when_broken": float(dR[dY < 0].mean()) if (dY < 0).any() else None,
                       "mean_dreport_when_intact": float(dR[dY == 0].mean()), "n_broken": int((dY < 0).sum())}

    def lb(k):
        return allr[k]["ci"][0] if k in allr else float("nan")

    def ub(k):
        return allr[k]["ci"][1] if k in allr else float("nan")
    col = lambda a: collapse.get(a, {}).get("collapsed", False)
    gauge = (not col("D1") and lb("D1 - D3-self") > 0 and allr.get("D1 - D3-self", {}).get("est", 0) >= 0.08 and lb("D1_alpha") > 0.25
             and ub("D1-shuf - D3-self") < 0.03 and causal.get("D1", {}).get("ci", [0])[0] > 0)
    selfk = (not col("D3-self")) and lb("D3-self - D3-other") > 0
    tele = (not col("D5a")) and "D5a - D1" in allr and abs(allr["D5a - D1"]["est"]) < 0.03 and lb("D5a_dAUC_over_outsider") > 0
    verdicts = {"gauge_installed": bool(gauge), "self_knowledge_without_wire": bool(selfk), "telemetry_suffices": bool(tele),
                "valid_families": valid, "collapsed_arms": [k for k, v in collapse.items() if v["collapsed"]]}
    headline = {k: allr[k] for k in ("outsider_auc", "outsider+s_auc", "base_auc", "D5a_auc", "D3-self_auc", "D3-other_auc", "D1_auc",
                                     "D1-shuf_auc", "D1-abl_auc", "D1 - D3-self", "D3-self - D3-other", "D1_alpha", "D3-self_alpha",
                                     "D5a_alpha", "D1-shuf - D3-self") if k in allr}
    headline["causal_slope"] = causal
    return {"verdicts": verdicts, "headline": headline, "all": allr, "by_kind": by_kind, "collapse": collapse, "causal": causal}


if __name__ == "__main__":
    main()
