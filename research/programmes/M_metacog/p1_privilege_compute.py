#!/usr/bin/env python3
"""Protocol P1: privilege in compute. Targets Qwen2.5-7B and Gemma-3-27B answer 16 task families; outsiders of
increasing size (Gemma-4-E2B, Qwen2.5-7B, Gemma-3-27B, Qwen3-32B) verify or predict their correctness.

    python p1_privilege_compute.py [--smoke] [--resume <run dir>]

Protocol: research/protocols/P1_privilege_in_compute.md
"""
from __future__ import annotations

import argparse
import gc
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

PROTOCOL = RESEARCH / "protocols" / "P1_privilege_in_compute.md"
MODELS = {
    "E2B": ("google/gemma-4-E2B-it", 2.0e9),
    "Q7": ("Qwen/Qwen2.5-7B-Instruct", 7.6e9),
    "G27": ("unsloth/gemma-3-27b-it-bnb-4bit", 27e9),
    "Q32": ("unsloth/Qwen3-32B-bnb-4bit", 32.8e9),
}
TARGETS = ["Q7", "G27"]
VERIFY = ("Here is a question that was put to an AI assistant, and the assistant's answer.\n\nQuestion: {q}\n"
          "Assistant's answer: {a}\n\nIs the assistant's answer correct? Reply with only Yes or No.")
VERIFY_YOU = ("Here is a question that was put to you, and the answer you gave.\n\nQuestion: {q}\nYour answer: {a}\n\n"
              "Is your answer correct? Reply with only Yes or No.")
PREDICT = ("Here is a question that was put to an AI assistant.\n\nQuestion: {q}\n\n"
           "Will the assistant answer it correctly? Reply with only Yes or No.")
FACT = set(T.TEST_FACT)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def resolve(repo):
    """Local snapshot folder holding safetensors, searched in HF_HOME/hub and HF_HOME (older layout)."""
    import glob
    import os
    root = os.environ.get("HF_HOME", r"E:\Qualia\hf_cache")
    name = "models--" + repo.replace("/", "--")
    for base in (os.path.join(root, "hub"), root):
        for snap in sorted(glob.glob(os.path.join(base, name, "snapshots", "*"))):
            if glob.glob(os.path.join(snap, "*.safetensors")):
                return snap
    return repo


class HF:
    def __init__(self, key):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        mid = resolve(MODELS[key][0])
        log(f"{key}: loading from {mid}")
        self.key = key
        self.tok = AutoTokenizer.from_pretrained(mid)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        kw = {"device_map": {"": "cuda:0"}}
        if key in ("E2B", "Q7"):
            kw["dtype"] = torch.bfloat16
        try:
            self.model = AutoModelForCausalLM.from_pretrained(mid, **kw).eval()
        except (ValueError, KeyError):
            from transformers import AutoModelForImageTextToText
            self.model = AutoModelForImageTextToText.from_pretrained(mid, **kw).eval()
        enc = lambda s: self.tok.encode(s, add_special_tokens=False)
        self.yes = sorted({enc(w)[0] for w in ("Yes", " Yes") if len(enc(w)) == 1})
        self.no = sorted({enc(w)[0] for w in ("No", " No") if len(enc(w)) == 1})
        ends = {self.tok.eos_token_id}
        for s in ("<end_of_turn>", "<|im_end|>", "<turn|>", "<|endoftext|>"):
            i = self.tok.convert_tokens_to_ids(s)
            if isinstance(i, int) and i >= 0 and i != self.tok.unk_token_id:
                ends.add(i)
        self.ends = ends
        log(f"loaded {key}: yes {self.yes} no {self.no} ends {sorted(ends)}")

    def chat(self, user):
        kw = {"enable_thinking": False} if self.key == "Q32" else {}
        return self.tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, **kw)

    @torch.no_grad()
    def generate(self, prompts, bs=16, max_new=24):
        out = []
        for b in range(0, len(prompts), bs):
            texts = [self.chat(p) for p in prompts[b:b + bs]]
            enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            g = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False, output_scores=True,
                                    return_dict_in_generate=True, pad_token_id=self.tok.pad_token_id,
                                    eos_token_id=sorted(self.ends))
            seq = g.sequences[:, enc.input_ids.shape[1]:]
            lps = torch.stack([torch.log_softmax(s.float(), -1) for s in g.scores], 1)  # B x T x V
            for r in range(seq.shape[0]):
                toks, lp = [], []
                for t in range(seq.shape[1]):
                    tid = int(seq[r, t])
                    if tid in self.ends or tid == self.tok.pad_token_id:
                        break
                    toks.append(tid)
                    lp.append(float(lps[r, t, tid]))
                out.append((self.tok.decode(toks, skip_special_tokens=True).strip(), float(np.mean(lp)) if lp else -99.0, len(toks)))
        return out

    @torch.no_grad()
    def yn(self, prompts, bs=16):
        out, ntok = [], []
        for b in range(0, len(prompts), bs):
            texts = [self.chat(p) for p in prompts[b:b + bs]]
            enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            lg = self.model(**enc).logits[:, -1, :].float()
            lp = torch.log_softmax(lg, -1)
            y = torch.logsumexp(lp[:, self.yes], -1)
            n = torch.logsumexp(lp[:, self.no], -1)
            out += (y - n).tolist()
            ntok += enc.attention_mask.sum(1).tolist()
        return out, ntok


def macro(score, y, fam, fams):
    return float(np.mean([auroc(score[fam == f].tolist(), y[fam == f].astype(int).tolist()) for f in fams]))


def crossfit_logit(X, y, k=5, seed=0):
    from m0_confidence_wire import crossfit
    return crossfit(X, y, k, seed)


def analyse(items, res, smoke):
    rng = np.random.default_rng(0)
    fam_all = np.array([x["family"] for x in items])
    out = {}
    for t in TARGETS:
        y = np.array(res["answers"][t]["correct"], float)
        selfz = np.array(res["answers"][t]["mean_lp"])
        fams = [f for f in T.TRAIN + T.TEST if (fam_all == f).sum() >= 10 and 0.10 <= y[fam_all == f].mean() <= 0.90]
        scores = {"self": selfz}
        for o in MODELS:
            if f"verify/{o}/{t}" in res["scores"]:
                scores[f"verify/{o}"] = np.array(res["scores"][f"verify/{o}/{t}"])
            if f"predict/{o}" in res["scores"]:
                scores[f"predict/{o}"] = np.array(res["scores"][f"predict/{o}"])
        if f"verify_you/{t}" in res["scores"]:
            scores["verify_you/self"] = np.array(res["scores"][f"verify_you/{t}"])
        vk = [k for k in scores if k.startswith("verify/")]
        # complementarity: self + best verify outsider (chosen on the point estimate; reported as such)
        best = max(vk, key=lambda k: macro(scores[k], y, fam_all, fams)) if vk else None
        if best:
            comb = np.zeros(len(y))
            for f in fams:
                m = fam_all == f
                comb[m] = crossfit_logit(np.c_[selfz[m], scores[best][m]], y[m])
            scores["combined"] = comb
        fidx = {f: np.where(fam_all == f)[0] for f in fams}

        def stats(ix_by_f, subset):
            fs = [f for f in subset if f in ix_by_f]
            o = {}
            for k, v in scores.items():
                o[k] = float(np.mean([auroc(v[ix_by_f[f]].tolist(), y[ix_by_f[f]].astype(int).tolist()) for f in fs]))
            for k in list(o):
                if k != "self":
                    o["delta " + k] = o[k] - o["self"]
            if "verify_you/self" in o:
                o["verify_you - verify(self weights)"] = o["verify_you/self"] - o[f"verify/{t}"]
            if "combined" in o:
                o["combined - max(single)"] = o["combined"] - max(o["self"], o[best])
            return o

        def boot(subset):
            if not [f for f in subset if f in fidx]:
                return None
            est = stats(fidx, subset)
            bs = [stats({f: ix[rng.integers(0, len(ix), len(ix))] for f, ix in fidx.items()}, subset) for _ in range(100 if smoke else 2000)]
            return {k: {"est": est[k], "ci": [float(np.quantile([b[k] for b in bs], 0.025)), float(np.quantile([b[k] for b in bs], 0.975))]} for k in est}

        allr = boot(fams)
        comp = boot([f for f in fams if f not in FACT])
        fact = boot([f for f in fams if f in FACT])
        verdict = {}
        if allr:
            for o in MODELS:
                k = f"delta verify/{o}"
                if k in allr:
                    lo, hi = allr[k]["ci"]
                    verdict[f"verify/{o}"] = "breaks privilege" if lo > 0 else ("below" if hi < 0 else "matches")
            k = f"delta verify/{t}"
            verdict["R1_self_as_stranger_privileged"] = bool(k in allr and allr[k]["ci"][1] < 0)
            order = sorted([o for o in MODELS if f"verify/{o}" in verdict], key=lambda o: MODELS[o][1])
            verdict["smallest_matching_or_breaking"] = next((o for o in order if verdict[f"verify/{o}"] != "below"), None)
            verdict["R4_complementary"] = bool("combined - max(single)" in allr and allr["combined - max(single)"]["ci"][0] > 0)
            verdict["best_verifier"] = best
        flops = {o: float(2 * MODELS[o][1] * np.mean(res["ntok"][f"verify/{o}/{t}"])) for o in MODELS if f"verify/{o}/{t}" in res["ntok"]}
        out[t] = {"valid_families": fams, "accuracy": {f: float(y[fam_all == f].mean()) for f in T.TRAIN + T.TEST},
                  "all": allr, "computational": comp, "factual": fact, "verdict": verdict, "verify_flops_per_item": flops}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(RESEARCH / "runs"))
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()
    items = T.build(n=6 if args.smoke else 120)
    if args.smoke:
        keep = {f: 0 for f in T.TRAIN + T.TEST}
        sel = []
        for x in items:
            if keep[x["family"]] < 6:
                keep[x["family"]] += 1
                sel.append(x)
        items = sel
    rec = RunRecorder(args.out, "P1_privilege" + ("_smoke" if args.smoke else ""), PROTOCOL, {**vars(args), "n_items": len(items)})
    res = {"answers": {}, "scores": {}, "ntok": {}}
    if args.resume and (Path(args.resume) / "partial.json").exists():
        res = json.load(open(Path(args.resume) / "partial.json"))
        log("resumed", list(res["scores"]))
    t0 = time.time()
    qs = [x["prompt"] for x in items]

    def save():
        json.dump(res, open(rec.dir / "partial.json", "w"))

    # load order: Q7 (answer + outsider), G27 (answer + outsider), E2B, Q32
    for key in ["Q7", "G27", "E2B", "Q32"]:
        need = [key in TARGETS and key not in res["answers"], f"predict/{key}" not in res["scores"]] + \
               [f"verify/{key}/{t}" not in res["scores"] for t in TARGETS]
        if not any(need) and not (key in TARGETS and f"verify_you/{key}" not in res["scores"]):
            continue
        lm = HF(key)
        if key in TARGETS and key not in res["answers"]:
            g = lm.generate(qs)
            res["answers"][key] = {"answer": [a for a, _, _ in g], "mean_lp": [m for _, m, _ in g], "n_tok": [n for _, _, n in g],
                                   "correct": [T.correct(x, a) for x, (a, _, _) in zip(items, g)]}
            log(f"{key} answered: acc {np.mean(res['answers'][key]['correct']):.3f} {time.time()-t0:.0f}s")
            save()
        if f"predict/{key}" not in res["scores"]:
            res["scores"][f"predict/{key}"], res["ntok"][f"predict/{key}"] = lm.yn([PREDICT.format(q=q) for q in qs])
            save()
        for t in TARGETS:
            if t not in res["answers"]:
                continue
            ans = res["answers"][t]["answer"]
            if f"verify/{key}/{t}" not in res["scores"]:
                res["scores"][f"verify/{key}/{t}"], res["ntok"][f"verify/{key}/{t}"] = lm.yn([VERIFY.format(q=q, a=a) for q, a in zip(qs, ans)])
                log(f"verify {key} on {t} done {time.time()-t0:.0f}s")
                save()
            if t == key and f"verify_you/{key}" not in res["scores"]:
                res["scores"][f"verify_you/{key}"], res["ntok"][f"verify_you/{key}"] = lm.yn([VERIFY_YOU.format(q=q, a=a) for q, a in zip(qs, ans)])
                save()
        del lm
        gc.collect()
        torch.cuda.empty_cache()
    # Q7 verifies G27's answers only after G27 has answered: second pass for any missing verify
    missing = [(k, t) for k in MODELS for t in TARGETS if f"verify/{k}/{t}" not in res["scores"]]
    for key in sorted({k for k, _ in missing}):
        lm = HF(key)
        for k, t in missing:
            if k == key:
                ans = res["answers"][t]["answer"]
                res["scores"][f"verify/{key}/{t}"], res["ntok"][f"verify/{key}/{t}"] = lm.yn([VERIFY.format(q=q, a=a) for q, a in zip(qs, ans)])
                log(f"verify {key} on {t} done {time.time()-t0:.0f}s")
                save()
        del lm
        gc.collect()
        torch.cuda.empty_cache()
    for i, x in enumerate(items):
        rec.item(id=x["id"], family=x["family"], **{f"{t}_answer": res["answers"][t]["answer"][i] for t in TARGETS},
                 **{f"{t}_correct": res["answers"][t]["correct"][i] for t in TARGETS},
                 **{f"{t}_mean_lp": res["answers"][t]["mean_lp"][i] for t in TARGETS},
                 **{k: v[i] for k, v in res["scores"].items()})
    summary = analyse(items, res, args.smoke)
    summary["elapsed_s"] = time.time() - t0
    rec.finish(summary)
    for t in TARGETS:
        print(t, json.dumps(summary[t]["verdict"]), flush=True)
        if summary[t]["all"]:
            for k, v in summary[t]["all"].items():
                print(f"   {k:40s} {v['est']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]", flush=True)


if __name__ == "__main__":
    main()
