# E1b results — trained self-prediction, Gemma-4-E2B (Mac, MLX)

**Protocol:** `protocols/E1b_trained_self_prediction.md` (locked, 2 pre-data amendments). **Run:** `runs_mac/E1b/20261220-140818` (seed 0). **Elapsed:** 72 min.

## Pre-registered verdicts
| Rule | Result |
|---|---|
| Learnable (S macro AUROC CI lower bound > 0.60) | **No**: S = 0.643 [0.556, 0.728] |
| Beyond surface features (S − NG CI lower bound > 0.05) | **No**: NG − S = 0.049 [-0.042, 0.142]; the n-gram observer is numerically *better* |
| Transfers to held-out tasks (S − SH CI lower bound > 0.05) | **No**: S − SH = 0.036 [-0.043, 0.114]; S = 0.500 [0.432, 0.567] on city and food |

## M1 — held-out prompts of the training tasks (AUROC)
| Task | Base rate | S | SH | NG | Base |
|---|---|---|---|---|---|
| animal | 0.76 | 0.594 | 0.546 | 0.684 | 0.654 |
| assoc | 0.44 | 0.520 | 0.640 | 0.440 | 0.606 |
| country | 0.86 | 0.797 | 0.663 | 0.801 | 0.508 |
| number | 0.36 | 0.791 | 0.186 | 0.816 | 0.722 |
| petname | 0.18 | 0.512 | 0.619 | 0.721 | 0.428 |
| **Macro** | | 0.643 [0.556, 0.728] | 0.531 [0.441, 0.618] | 0.692 [0.623, 0.762] | 0.584 [0.497, 0.669] |

- **S − SH** = 0.112 [0.010, 0.223]: training with the true labels beats shuffled labels on the training tasks, but an n-gram model of the *prompts alone* does as well (NG − SH = 0.162 [0.044, 0.290]).
- **Generic framing after training** ("a typical AI assistant"): S = 0.610, close to self framing (0.643). Whatever S learned is not specific to "you".
- **M3 (held-out property, number > n/2):** S = 0.565 [0.406, 0.715], SH = 0.488 [0.316, 0.660], base = 0.605 [0.442, 0.761].
- **Object-level drift:** 35% of S's test answers changed after training (the threat in §4). S partly predicts a model it no longer is. That works against S but doesn't explain NG ≥ S.

## Reading
Following Binder et al., we fine-tuned Gemma on its own behaviour. It learned what can be learned from the prompts (e.g. "country" answers starting A–M follow from which countries the prompt invites), and no more. A 1–4-gram logistic regression on the question text matches it. Together with E1a (untrained: chance), there is so far **no evidence that Gemma-E2B has any access to its own dispositions beyond what the question text gives away**.

**Limits:**
- small model (E2B), one seed, 100 training prompts per task;
- the LoRA also shifted object-level behaviour;
- an in-context "strong outsider" baseline was not part of E1b. That is E1c (gpt-oss-20b vs Gemma, crossed).
