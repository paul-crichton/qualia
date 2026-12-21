# E1f results — self-recognition vs preference (Mac, MLX)

**Protocol:** `protocols/E1f_self_recognition_vs_preference.md` (locked, no amendments). **Run:** `runs_mac/E1f/20261220-181528`. The same 485 pairs as E1d. The same models were asked "Which answer is better?" and "Which answer would a typical AI assistant give?", in both orders. **Elapsed:** 47 min.

## Pre-registered verdict: **preference account for both models**
| | Gemma (G) | gpt-oss (O) |
|---|---|---|
| **Primary: partial ρ(mine, own margin \| other's margin, better, typical, lengths)** | **+0.005 [-0.088, +0.103]** | **+0.086 [-0.005, +0.173]** |
| ρ(mine, own margin \| other's, lengths), the E1d effect | +0.194 [+0.103, +0.283] | +0.291 [+0.202, +0.372] |
| ρ(better, own margin \| other's, lengths) | +0.151 [+0.069, +0.241] | +0.285 [+0.197, +0.371] |
| ρ(typical, own margin \| other's, lengths) | +0.232 [+0.149, +0.320] | +0.286 [+0.198, +0.365] |
| ρ(mine, better) | +0.724 [+0.661, +0.779] | +0.772 [+0.723, +0.814] |
| self-preference accuracy ("own answer is better") | 0.526 [0.480, 0.571] | 0.528 [0.487, 0.573] |

## Reading
E1d's signal, explicit "that one's mine" tracking the reporter's own likelihoods, is real but **not self-specific**. "Which is better?" and "which is typical?" carry the same own-likelihood information, and "mine" is mostly the same judgement as "better" (ρ ≈ 0.72–0.77). Once those are controlled, nothing is left for Gemma, and a borderline trace remains for gpt-oss (lower bound −0.005).

The simplest account: **a model's sense of which answer is "its own" is its sense of which answer it likes**, and both are driven by its own likelihoods. That is a privileged *influence* on judgement (it comes from its own weights) without any *self-recognition*. The protocol warned that partialling out correlated judgements may over-control, so this is "not separable from preference", not "proven absent".

**Limits:**
- the same pairs as E1d;
- single-word answers;
- sentence-level self-recognition (where style is a much stronger signal) is untested. See Claude/out-of-the-box-ideas.md #4.
