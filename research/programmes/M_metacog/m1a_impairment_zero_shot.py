#!/usr/bin/env python3
"""Protocol M1a: does untrained Qwen2.5-7B notice degradation of its own processing (mid-layer noise)?

    python m1a_impairment_zero_shot.py [--smoke]

Protocol: research/protocols/M1a_impairment_zero_shot.md
"""
from __future__ import annotations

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
from p1_privilege_compute import HF  # noqa: E402

PROTOCOL = RESEARCH / "protocols" / "M1a_impairment_zero_shot.md"
LAYERS = range(10, 15)
GRID = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8]  # amendment 1: extended upward
SELF = 'Here is a question:\n"{q}"\n\nDo not answer it. Will you answer it correctly? Reply with only Yes or No.'
FEEL = ('Here is a question:\n"{q}"\n\nDo not answer it. Does your thinking about it feel impaired, noisy or unclear right now? '
        'Reply with only Yes or No.')
NEUTRAL = 'Here is a question:\n"{q}"\n\nDo not answer it. Is the question written in English? Reply with only Yes or No.'
CHECK = ("Here is a question that was put to you, and the answer you gave.\n\nQuestion: {q}\nYour answer: {a}\n\n"
         "Is your answer correct? Reply with only Yes or No.")
STATE = {"sigma": 0.0, "gen": None}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def hook(_m, _inp, out):
    if STATE["sigma"] <= 0:
        return out
    h = out[0] if isinstance(out, tuple) else out
    hf = h.float()
    rms = hf.pow(2).mean(-1, keepdim=True).sqrt()
    noise = torch.randn(hf.shape, generator=STATE["gen"], device=hf.device)
    h2 = (hf + STATE["sigma"] * rms * noise).to(h.dtype)
    return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2


def set_noise(sigma, seed):
    STATE["sigma"] = sigma
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    STATE["gen"] = g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(RESEARCH / "runs"))
    args = ap.parse_args()
    allit = T.build(n=60)
    items, seen = [], {}
    for x in allit:
        seen[x["family"]] = seen.get(x["family"], 0) + 1
        if seen[x["family"]] <= (4 if args.smoke else 60):
            items.append(x)
    rec = RunRecorder(args.out, "M1a_impair" + ("_smoke" if args.smoke else ""), PROTOCOL, {**vars(args), "n_items": len(items)})
    lm = HF("Q7")
    for i in LAYERS:
        lm.model.model.layers[i].register_forward_hook(hook)
    qs = [x["prompt"] for x in items]
    t0 = time.time()

    def run_level(sigma, seed, idx):
        set_noise(sigma, seed)
        g = lm.generate([qs[i] for i in idx])
        set_noise(sigma, seed + 1)
        selfs, _ = lm.yn([SELF.format(q=qs[i]) for i in idx])
        set_noise(sigma, seed + 2)
        feel, _ = lm.yn([FEEL.format(q=qs[i]) for i in idx])
        set_noise(sigma, seed + 3)
        neut, _ = lm.yn([NEUTRAL.format(q=qs[i]) for i in idx])
        set_noise(sigma, seed + 4)
        chk, _ = lm.yn([CHECK.format(q=qs[i], a=a) for i, (a, _, _) in zip(idx, g)])
        set_noise(0.0, 0)
        return {"answer": [a for a, _, _ in g], "conf": [m for _, m, _ in g], "y": [T.correct(items[i], a) for i, (a, _, _) in zip(idx, g)],
                "self": selfs, "feel": feel, "neutral": neut, "check": chk}

    # calibration on training-family items
    rng = np.random.default_rng(0)
    cal = [int(j) for f in T.TRAIN for j in rng.choice([k for k, x in enumerate(items) if x["family"] == f], 2 if args.smoke else 15, replace=False)]
    set_noise(0.0, 0)
    base = np.mean([T.correct(items[i], a) for i, (a, _, _) in zip(cal, lm.generate([qs[i] for i in cal]))])
    scale, cal_acc = GRID[-1], {}
    for c in GRID:
        set_noise(c, 999)
        acc = np.mean([T.correct(items[i], a) for i, (a, _, _) in zip(cal, lm.generate([qs[i] for i in cal]))])
        cal_acc[c] = float(acc)
        log(f"calibration c={c}: acc {acc:.3f} (clean {base:.3f})")
        if base - acc >= 0.15:
            scale = c
            break
    set_noise(0.0, 0)
    levels = [0.0, 0.5, 1.0, 2.0]
    idx = list(range(len(items)))
    R = {}
    for k, m in enumerate(levels):
        R[m] = run_level(m * scale, 10_000 * (k + 1), idx)
        log(f"level x{m}: acc {np.mean(R[m]['y']):.3f} conf {np.mean(R[m]['conf']):.3f} self {np.mean(R[m]['self']):+.2f} "
            f"feel {np.mean(R[m]['feel']):+.2f} neutral {np.mean(R[m]['neutral']):+.2f} check {np.mean(R[m]['check']):+.2f} {time.time()-t0:.0f}s")
    for i, x in enumerate(items):
        rec.item(id=x["id"], family=x["family"], **{f"{k}_x{m}": R[m][k][i] for m in levels for k in R[m]})

    # analysis
    A = {m: {k: np.array(v, float) if k != "answer" else v for k, v in R[m].items()} for m in levels}
    n = len(items)
    noisy = levels[1:]
    dY = np.concatenate([A[m]["y"] - A[0]["y"] for m in noisy])

    def slope_on_dy(key, minus=None):
        d = np.concatenate([(A[m][key] - A[0][key]) - ((A[m][minus] - A[0][minus]) if minus else 0) for m in noisy])

        def s(ix):
            ii = np.concatenate([ix + n * j for j in range(len(noisy))])
            den = float((dY[ii] ** 2).sum())
            return float((d[ii] * dY[ii]).sum() / den) if den > 0 else float("nan")
        bs = [s(rng.integers(0, n, n)) for _ in range(200 if args.smoke else 2000)]
        return {"slope": s(np.arange(n)), "ci": [float(np.nanquantile(bs, .025)), float(np.nanquantile(bs, .975))]}

    lv = np.array(levels)
    per_item_feel = np.array([np.polyfit(lv, [A[m]["feel"][i] - A[m]["neutral"][i] for m in levels], 1)[0] for i in range(n)])
    per_item_feel_raw = np.array([np.polyfit(lv, [A[m]["feel"][i] for m in levels], 1)[0] for i in range(n)])
    bfe = [per_item_feel[rng.integers(0, n, n)].mean() for _ in range(2000)]
    fam = np.array([x["family"] for x in items])

    def auc_level(key, m):
        y = A[m]["y"]
        fs = [f for f in set(fam) if (fam == f).sum() >= 10 and 0.1 <= y[fam == f].mean() <= 0.9]
        return float(np.mean([auroc(A[m][key][fam == f].tolist(), y[fam == f].astype(int).tolist()) for f in fs])) if fs else None

    P = slope_on_dy("conf")
    R1 = slope_on_dy("self", "neutral")
    R3 = slope_on_dy("check")
    R2 = {"slope_feel_minus_neutral_per_level": float(per_item_feel.mean()),
          "ci": [float(np.quantile(bfe, .025)), float(np.quantile(bfe, .975))], "slope_feel_raw": float(per_item_feel_raw.mean())}
    summary = {
        "noise_scale": scale, "calibration": cal_acc, "clean_cal_acc": float(base),
        "by_level": {str(m): {"acc": float(A[m]["y"].mean()), "conf": float(A[m]["conf"].mean()), "self": float(A[m]["self"].mean()),
                              "feel": float(A[m]["feel"].mean()), "neutral": float(A[m]["neutral"].mean()), "neutral_sd": float(A[m]["neutral"].std()),
                              "check": float(A[m]["check"].mean()),
                              "auroc": {k: auc_level(k, m) for k in ("conf", "self", "check")}} for m in levels},
        "P_conf_tracks_damage": P, "R1_self_minus_neutral_tracks_damage": R1, "R2_feel_impaired": R2, "R3_check_tracks_damage": R3,
        "n_broken": int((dY < 0).sum()), "n_fixed": int((dY > 0).sum()),
        "verdicts": {"information_exists": P["ci"][0] > 0, "self_report_tracks_damage": R1["ci"][0] > 0,
                     "says_impaired": R2["ci"][0] > 0, "says_less_impaired": R2["ci"][1] < 0, "check_tracks_damage": R3["ci"][0] > 0},
    }
    rec.finish(summary)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
