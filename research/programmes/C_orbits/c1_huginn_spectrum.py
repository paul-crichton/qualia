#!/usr/bin/env python3
"""Protocol C1: Jacobian spectrum of Huginn's recurrent core at x_64 (and x_8), plus trajectory statistics.

    python c1_huginn_spectrum.py [--smoke] [--selftest-only]

Protocol: research/protocols/C1_huginn_dynamics_spectrum.md
"""
from __future__ import annotations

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
from harness import RunRecorder  # noqa: E402

PROTOCOL = RESEARCH / "protocols" / "C1_huginn_dynamics_spectrum.md"

REASONING = [
    "Tom has 3 boxes with 7 apples each. He gives away 5 apples and buys 9 more. How many apples does he have now?",
    "A train leaves at 2 pm and travels 60 miles per hour for 3 hours, then 40 miles per hour for 2 hours. How far does it go?",
    "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Explain briefly.",
    "Sara is older than Ben. Ben is older than Kim. Kim is older than Lou. Who is the second youngest?",
    "A shop sells pens at 4 dollars each. Anna buys 6 pens and pays with a 50 dollar note. How much change does she get?",
    "There are 12 birds on a tree. A third fly away, then 5 more arrive. How many birds are on the tree now?",
    "What is 17 times 6, minus 38, divided by 4? Work it out step by step.",
    "A rectangle has a perimeter of 30 cm and one side of 9 cm. What is its area?",
    "If it rains, the match is cancelled. The match was not cancelled. Did it rain? Explain the reasoning.",
    "Five friends share 3 pizzas equally, each cut into 8 slices. How many slices does each friend get, and how many are left?",
    "A tank holds 200 litres. It is filled at 15 litres per minute and drains at 5 litres per minute. How long until it is full?",
    "Which number comes next in the sequence 2, 6, 12, 20, 30, and why?",
    "Mia reads 25 pages a day. Her book has 340 pages and she has read 115. How many more days does she need?",
    "If a coin is flipped three times, how many outcomes have exactly two heads? List the reasoning.",
    "A farmer has chickens and cows, 20 heads and 56 legs in total. How many cows are there?",
    "Jake walks 3 km north, 4 km east, then 3 km south. How far is he from where he started?",
    "If today is Wednesday, what day of the week will it be 100 days from now?",
    "A recipe needs 3 eggs for every 2 cups of flour. How many eggs are needed for 7 cups of flour?",
    "Two numbers add to 50 and differ by 14. What are the two numbers? Show the steps.",
    "A clock shows 3:15. What is the angle between the hour and minute hands?",
]
CONTROL = [
    "The old library stands at the corner of the street, with tall windows and a heavy wooden door facing the square.",
    "In the morning the market fills with people buying bread, fruit and flowers while music plays from a small radio.",
    "The river runs slowly past the fields, and in summer the water turns green and warm under the bright sun.",
    "Her kitchen is painted yellow, with a round table, four chairs and a shelf of blue plates above the sink.",
    "On the hill above the town there is a white chapel surrounded by olive trees and a low stone wall.",
    "The train station is busy at noon, with travellers carrying bags and pigeons walking between the benches.",
    "A small cafe on the harbour serves coffee and cake, and fishing boats rock gently on the water outside.",
    "The garden behind the house has roses along the fence, a wooden bench and a narrow path of grey stones.",
    "In winter the mountain village is quiet, the roofs covered in snow and smoke rising from every chimney.",
    "The museum hall is cool and dim, with paintings in gold frames and a polished floor that echoes footsteps.",
    "Along the beach there are colourful huts, a line of palm trees and a long pier stretching into the sea.",
    "The classroom has rows of desks, a green board covered in chalk and a window looking over the playground.",
    "At dusk the city lights come on one by one, and the sky above the towers fades from orange to purple.",
    "The forest path is soft with fallen leaves, and tall pines block most of the light from the cloudy sky.",
    "Her studio is full of canvases leaning on the walls, jars of brushes and a large table stained with paint.",
    "The farmhouse kitchen smells of fresh bread, and a black cat sleeps on a chair beside the warm stove.",
    "The bridge crosses the canal in a single stone arch, with iron lamps on each side and ivy on the walls.",
    "In the square an old fountain sprays water into a round basin, and children chase each other around it.",
    "The hotel lobby has marble floors, a large mirror, green plants in pots and a desk with a small brass bell.",
    "The orchard rows are long and straight, and in autumn the branches bend low under red and yellow apples.",
]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def arnoldi(matvec, n, m, device, seed=1, dtype=torch.float64):
    g = torch.Generator(device="cpu").manual_seed(seed)
    v = torch.randn(n, generator=g, dtype=dtype).to(device)
    v /= v.norm()
    Q = torch.zeros((m + 1, n), dtype=dtype, device=device)
    H = torch.zeros((m + 1, m), dtype=dtype)
    Q[0] = v
    for j in range(m):
        w = matvec(Q[j]).to(dtype)
        for _ in range(2):  # full reorthogonalisation, twice
            h = Q[: j + 1] @ w
            w = w - h @ Q[: j + 1]
            H[: j + 1, j] += h.cpu()
        H[j + 1, j] = w.norm().cpu()
        if H[j + 1, j] < 1e-12:
            m = j + 1
            break
        Q[j + 1] = w / H[j + 1, j].to(device)
    Hm = H[:m, :m].numpy()
    evals, evecs = np.linalg.eig(Hm)
    resid = np.abs(H[m, m - 1].item() * evecs[-1, :])
    order = np.argsort(-np.abs(evals))
    return evals[order], resid[order]


def selftest(device):
    n = 20000
    rng = np.random.default_rng(0)
    # block-diagonal map: one rotation-scaling 2x2 block (0.95, 0.5 rad), one real 0.8, rest uniform in [-0.5, 0.5]
    diag = torch.tensor(rng.uniform(-0.5, 0.5, n), dtype=torch.float64, device=device)
    diag[2] = 0.8
    a, th = 0.95, 0.5

    def mv(x):
        y = diag * x
        y[0] = a * (math.cos(th) * x[0] - math.sin(th) * x[1])
        y[1] = a * (math.sin(th) * x[0] + math.cos(th) * x[1])
        return y

    ev, _ = arnoldi(mv, n, 40, device)
    top = ev[:3]
    ok = (abs(abs(top[0]) - 0.95) < 0.02 and abs(abs(np.angle(top[0])) - 0.5) < 0.02 and
          any(abs(e - 0.8) < 0.02 for e in ev[:4]))
    return bool(ok), [complex(e) for e in ev[:5]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--selftest-only", action="store_true")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--m", type=int, default=40)
    ap.add_argument("--out", default=str(RESEARCH / "runs"))
    ap.add_argument("--model", default=r"E:\Qualia\hf_cache\models--tomg-group-umd--huginn-0125\snapshots\bb6621b65e90b6a4b9b29ef88dc83866d450470c")
    args = ap.parse_args()
    dev = "cuda"
    ok, ev = selftest(dev)
    log("Arnoldi self-test", "PASS" if ok else "FAIL", [f"{abs(e):.3f}∠{np.angle(e):.3f}" for e in ev])
    if not ok:
        raise SystemExit("Arnoldi self-test failed")
    if args.selftest_only:
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer
    mid = args.model  # local snapshot of tomg-group-umd/huginn-0125 (revision bb6621b6)
    tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
    # Huginn's remote code declares _tied_weights_keys as a list; transformers 5.x expects {target: source}.
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    cls = get_class_from_dynamic_module("raven_modeling_minimal.RavenForCausalLM", mid)
    cls._tied_weights_keys = {"lm_head.weight": "transformer.wte.weight"}
    model = cls.from_pretrained(mid, dtype=torch.float32).to(dev).eval()
    assert model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr() or torch.equal(model.lm_head.weight, model.transformer.wte.weight)
    with torch.no_grad():  # sanity: the model still predicts sensibly
        ids = tok("The capital of France is", return_tensors="pt").input_ids.to(dev)
        nxt = model(ids, num_steps=32).logits[0, -1].argmax()
        log("sanity next token:", repr(tok.decode([int(nxt)])))
    log("loaded", mid, "test_time_noise", getattr(model.config, "test_time_noise", None))

    prompts = [("reasoning", p) for p in REASONING] + [("control", p) for p in CONTROL]
    lens = {g: [len(tok(p).input_ids) for gg, p in prompts if gg == g] for g in ("reasoning", "control")}
    log("token lengths: reasoning mean", np.mean(lens["reasoning"]), "control mean", np.mean(lens["control"]))
    if args.smoke:
        prompts = prompts[:2] + prompts[20:22]
    rec = RunRecorder(args.out, "C1_huginn" + ("_smoke" if args.smoke else ""), PROTOCOL,
                      {**vars(args), "selftest": [str(e) for e in ev], "token_lengths": lens})

    T = model.transformer

    @torch.no_grad()
    def prep(ids):
        freqs = model.freqs_cis[:, : ids.shape[1]]
        e = T.wte(ids)
        if model.emb_scale != 1:
            e = e * model.emb_scale
        bi = torch.tensor(-1, dtype=torch.long)
        for block in T.prelude:
            bi += 1
            e = block(e, freqs, bi, None, None)
        return e, freqs, bi

    @torch.no_grad()
    def F(x, e, freqs, bi):
        return model.core_block_forward(x, e, freqs, None, None, bi, 0)[0]

    t0 = time.time()
    for idx, (group, p) in enumerate(prompts):
        ids = tok(p, return_tensors="pt").input_ids.to(dev)
        e, freqs, bi = prep(ids)
        torch.manual_seed(0)
        x = model.initialize_state(e)
        traj_norm, deltas = [], []
        states = {}
        prev = x
        for k in range(args.K):
            x = F(x, e, freqs, bi)
            d_ = (x - prev).flatten()
            deltas.append(d_.cpu() if k >= args.K - 17 else None)
            traj_norm.append(float(d_.norm()))
            prev = x
            if k + 1 in (8, args.K):
                states[k + 1] = x.clone()
        ratios = [traj_norm[k + 1] / max(traj_norm[k], 1e-30) for k in range(args.K - 17, args.K - 1)]
        rho_emp = float(np.exp(np.mean(np.log(np.maximum(ratios, 1e-30)))))
        dl = [d for d in deltas if d is not None]
        coss = [float(torch.nn.functional.cosine_similarity(dl[i], dl[i + 1], dim=0)) for i in range(len(dl) - 1)]
        out = {"group": group, "prompt": p, "n_tokens": int(ids.shape[1]), "delta_norms": traj_norm,
               "rho_emp": rho_emp, "succ_cos_mean": float(np.mean(coss)), "succ_cos": coss}
        for kk, xs in states.items():
            shape = xs.shape
            xn = float(xs.norm())

            def mv(v, xs=xs, shape=shape, xn=xn):
                v32 = v.to(torch.float32).view(shape)
                eps = 1e-3 * xn / float(v32.norm())
                return ((F(xs + eps * v32, e, freqs, bi) - F(xs - eps * v32, e, freqs, bi)) / (2 * eps)).flatten().to(torch.float64)

            if idx < 3 and kk == args.K:  # epsilon check
                g = torch.Generator(device="cpu").manual_seed(5)
                v = torch.randn(xs.numel(), generator=g).to(dev)
                v /= v.norm()
                a = mv(v)
                v32 = v.to(torch.float32).view(shape)
                eps = 0.25e-3 * xn
                b = ((F(xs + eps * v32, e, freqs, bi) - F(xs - eps * v32, e, freqs, bi)) / (2 * eps)).flatten().to(torch.float64)
                out["eps_check_rel_diff"] = float((a - b).norm() / a.norm())
            evs, res = arnoldi(mv, xs.numel(), args.m, dev)
            out[f"ritz_{kk}"] = [[float(abs(z)), float(np.angle(z))] for z in evs[:10]]
            out[f"ritz_resid_{kk}"] = [float(r) for r in res[:10]]
        rec.item(**out)
        l1 = out[f"ritz_{args.K}"][0]
        log(f"[{idx+1}/{len(prompts)}] {group:9s} T={out['n_tokens']:3d} |λ1|={l1[0]:.3f} arg={l1[1]:+.3f} ρ_emp={rho_emp:.3f} "
            f"succcos={out['succ_cos_mean']:+.3f} λ1@8={out['ritz_8'][0][0]:.3f}∠{out['ritz_8'][0][1]:+.3f} {time.time()-t0:.0f}s")

    rows = [json.loads(l) for l in open(Path(rec.dir) / "items.jsonl")]
    K = args.K
    mod = np.array([r[f"ritz_{K}"][0][0] for r in rows]); ang = np.array([abs(r[f"ritz_{K}"][0][1]) for r in rows])
    rho = np.array([r["rho_emp"] for r in rows]); grp = np.array([r["group"] for r in rows])
    m_mod, m_ang = float(np.median(mod)), float(np.median(ang))
    verdict = ("unitary-like oscillator" if m_mod >= 0.95 and m_ang >= 0.2 else
               "contractive with rotation" if m_mod < 0.95 and m_ang >= 0.2 else
               "contractive, monotone" if m_mod < 0.95 else "marginal / non-contractive")

    def perm_p(v):
        a, b = v[grp == "reasoning"], v[grp == "control"]
        obs = a.mean() - b.mean()
        rng = np.random.default_rng(0)
        cnt = 0
        for _ in range(5000):
            s = rng.permutation(v)
            cnt += abs(s[: len(a)].mean() - s[len(a):].mean()) >= abs(obs)
        return {"reasoning_mean": float(a.mean()), "control_mean": float(b.mean()), "diff": float(obs), "perm_p": cnt / 5000}

    summary = {
        "verdict": verdict, "median_abs_lambda1": m_mod, "median_abs_arg_lambda1": m_ang,
        "median_rho_emp": float(np.median(rho)), "frac_rho_within_0.1_of_lambda1": float(np.mean(np.abs(rho - mod) <= 0.1)),
        "median_succ_cos": float(np.median([r["succ_cos_mean"] for r in rows])),
        "x8_median_abs_lambda1": float(np.median([r["ritz_8"][0][0] for r in rows])),
        "x8_median_abs_arg_lambda1": float(np.median([abs(r["ritz_8"][0][1]) for r in rows])),
        "lambda1_type_x64": {kind: float(np.mean([(abs(r[f"ritz_{K}"][0][1]) < 0.05) if kind == "real_positive" else
                                                    (abs(r[f"ritz_{K}"][0][1]) > np.pi - 0.05) if kind == "real_negative" else
                                                    (0.05 <= abs(r[f"ritz_{K}"][0][1]) <= np.pi - 0.05) for r in rows]))
                             for kind in ("real_positive", "real_negative", "complex")},
        "median_abs_lambda1_complex_only": float(np.median([r[f"ritz_{K}"][0][0] for r in rows if 0.05 <= abs(r[f"ritz_{K}"][0][1]) <= np.pi - 0.05] or [np.nan])),
        "frac_top10_complex_x64": float(np.mean([np.mean([abs(a_) > 1e-6 for _, a_ in r[f"ritz_{K}"]]) for r in rows])),
        "eps_check": [r.get("eps_check_rel_diff") for r in rows if "eps_check_rel_diff" in r],
        "reasoning_vs_control": {"abs_lambda1": perm_p(mod), "abs_arg_lambda1": perm_p(ang), "rho_emp": perm_p(rho)} if len(set(grp)) == 2 else None,
    }
    rec.finish(summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
