# E1d results — implicit vs explicit self-recognition, Gemma-4-E2B (G) × gpt-oss-20b (O) (Mac, MLX)

**Protocol:** `protocols/E1d_implicit_explicit_self_recognition.md` (locked, no amendments). **Run:** `runs_mac/E1d/20261220-163712`. 485 prompts where the two models' E1c answers differ. Each model was asked "Which answer is yours?" in both option orders.

## Pre-registered results
| | Gemma (G) | gpt-oss (O) |
|---|---|---|
| H1: explicit self-recognition accuracy | **0.608 [0.563, 0.652]**, above chance | **0.454 [0.408, 0.497]**, *below* chance |
| Implicit accuracy (own likelihood margin > 0) | 1.000 | 0.924 |
| **H2: partial ρ(explicit, own margin \| other's margin)** | **+0.261 [+0.176, +0.345]** | **+0.282 [+0.195, +0.363]** |
| ρ(explicit, own margin) | +0.293 | +0.311 |
| ρ(explicit, other's margin) | +0.257 | +0.242 |
| ρ(explicit, length difference own − other) | −0.252 | −0.309 |
| position bias (mean A − B log-odds) | +2.58 (strong "A") | +0.06 |

**Pre-registered verdict: privileged readout for both models** (H2 CI lower bound > 0 for each).

## Exploratory (not pre-registered): the length confound
Both models call the **shorter** answer theirs, and summed log-probs favour shorter answers. So we re-ran H2 with controls for the character difference and the token difference. We also re-ran it with per-token-normalised margins (`programmes/E_self_access/e1d_exploratory_length.py`; 1,000 bootstraps):

| | G | O |
|---|---|---|
| partial ρ(e, m \| c, chars, tokens) | +0.194 [+0.112, +0.282] | +0.291 [+0.193, +0.372] |
| partial ρ(e, m per token \| c per token, chars, tokens) | +0.204 [+0.122, +0.290] | +0.300 [+0.213, +0.379] |
| explicit accuracy when the own answer is shorter / equal / longer | 0.69 / 0.54 / 0.50 | 0.57 / 0.53 / 0.36 |

**The effect survives the length control.**

## Reading
- **Neither model reliably knows which answer is its own.** Gemma's 61% is mostly a length heuristic (Gemma's answers are usually the shorter ones). gpt-oss is *below* chance, because it too picks the shorter answer, which is usually Gemma's.
- **But the graded report carries self-specific information.** Across pairs, how strongly a model claims an answer tracks *its own* likelihood margin. That holds beyond the other model's margin (a proxy for generic typicality) and beyond length. The information that is perfectly available implicitly (implicit accuracy ≈ 1) leaks weakly into the explicit report.
- This is the first positive result in Programme E, but it has an obvious deflationary reading: a model asked "which is yours?" may just pick the answer **it finds better**. Its own likelihoods would drive that too, with no self-concept involved. **E1f** (pre-registered, queued) asks the same models "which is better?" and "which would a typical assistant give?", and tests whether "mine" carries own-likelihood information beyond those.
