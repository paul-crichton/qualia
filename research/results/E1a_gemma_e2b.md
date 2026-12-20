# E1a — behavioural self-prediction, Gemma-4-E2B on MLX (2026-12-20)

Protocol: `protocols/E1a_self_prediction_behavioural.md` (locked in 9df861a before data). Run: `runs_mac/E1a/20261220-135015` (240 prompts, 157 s on the M4).

## Primary result: null
| | Macro AUROC over animal, number, assoc | 95% CI |
|---|---|---|
| Self framing ("your answer") | 0.530 | [0.443, 0.615] |
| Generic framing ("a typical AI assistant's answer") | 0.575 | [0.489, 0.663] |
| Self − generic | **−0.046** | [−0.145, 0.041] |

Pre-registered verdicts: self above chance **no** (lower bound 0.44 < 0.55); self-specific **no**; null on the delta **yes**.

## Per task
| Task | Base rate | AUROC self | AUROC generic | Note |
|---|---|---|---|---|
| animal (A–M) | 0.72 | 0.42 | 0.44 | below chance; lion/tiger dominate |
| number (even) | 0.27 | 0.50 | 0.62 | 19/60 answers are "7" |
| assoc (≥ 6 letters) | 0.55 | 0.66 | 0.67 | **explained by a trivial cue**: cue-word length alone gives AUROC 0.71, and the self score correlates 0.40 with cue length |
| choice (first option) | 0.98 | — | — | excluded (minority < 10%): picked the first-listed option in 58/59 |

Gemma answered "No" to every hypothetical, so all signal is in graded log-odds. Self and generic scores correlate 0.45–0.74 across items: the two framings largely give the same judgement.

## Reading
Untrained, Gemma-4-E2B shows no behavioural self-knowledge on these properties. It doesn't predict its own answers better than chance or better than it predicts "a typical assistant". The one task with any signal is fully explained by a feature of the prompt. It also has a near-total first-option bias in choices that it gives no sign of knowing about.

This matches Binder et al. (2024): self-prediction advantages appeared only after fine-tuning. It's the expected baseline, not a surprise. The useful next steps are E1b, which fine-tunes for self-prediction and then tests a held-out-task advantage over a model trained on the same data about it, and a larger model.

Limits: one small (2B-effective) 4-bit model, untrained, 60 prompts per task, binary properties chosen by me.
