# E1c results — crossed self- vs other-prediction, Gemma-4-E2B (G) × gpt-oss-20b (O) (Mac, MLX)

**Protocol:** `protocols/E1c_cross_model_self_prediction.md` (locked; 1 pre-data amendment). **Run:** `runs_mac/E1c/20261220-154107`. 5 tasks × 100 in-context examples × 50 test prompts, 8 cells. **Elapsed:** 54 min.

**Checks:**
- E1b labels reproduced exactly (250/250);
- all 5 tasks valid for both targets;
- every observer always answered in the Yes/No format;
- prefix-cache deviations ≤ 0.32 nats (abort threshold 1).

G and O gave the same answer on 34% of prompts.

## AUROC, observer → target (neutral frame)
| | target G | target O |
|---|---|---|
| **observer G** | 0.615 [0.520, 0.708] | 0.608 [0.534, 0.678] |
| **observer O** | 0.704 [0.632, 0.774] | 0.633 [0.564, 0.702] |

## Pre-registered results
| Rule | Result |
|---|---|
| Diagonal advantage D = [G→G − O→G] + [O→O − G→O] | **-0.065 [-0.196, +0.056]**. Verdict: **inconclusive** (privileged needs lower bound > 0; "no self-advantage" needs upper bound < 0.05) |
| Gemma's term: G→G − O→G | -0.089 [-0.195, +0.008]. The bigger model predicts Gemma *better* than Gemma does |
| gpt-oss's term: O→O − G→O | +0.024 [-0.061, +0.109] |
| Secondary 1: O→G − E1b's trained S | +0.061 [-0.034, +0.159]. An outsider with the same evidence matches fine-tuned self-prediction (rule met) |
| Secondary 2: true-self boost from the "you" frame | G: +0.025 [-0.059, +0.118]; O: -0.039 [-0.119, +0.048]. None. "These are your answers" *lowered* O→O (-0.062 [-0.120, -0.002]) |
| Floor | all 4 neutral cells above chance |

For reference on Gemma's target: E1b's NG 0.692 [0.619, 0.761], S 0.643 [0.559, 0.726], base 0.584 [0.497, 0.668].

## Reading
This is Binder et al.'s test of privileged self-prediction, run with in-context evidence. Neither model shows an advantage at predicting itself:
- **Gemma:** the point estimates go the wrong way. gpt-oss, about 10× larger, predicts Gemma's answers better (0.70) than Gemma predicts its own (0.62). It also beats Gemma fine-tuned on its own behaviour (0.64), and it's on par with a 1–4-gram model of the prompts (0.69).
- **gpt-oss:** essentially tied with Gemma at predicting gpt-oss.
- **Framing:** telling a model the answers are its own doesn't help, whether or not it's true.

By the pre-registered rule the CI is too wide to call "no self-advantage" (upper bound 0.06 vs 0.05), so formally this is inconclusive. Together with E1a and E1b, it shows **no sign of privileged self-knowledge in either model, at these scales and with this kind of property**.

**Limits:**
- in-context, not fine-tuned, observers;
- two models;
- one seed;
- simple surface properties of single-word answers.

Binder found effects with fine-tuned GPT-4-class models on richer properties; this design couldn't reproduce that regime on a Mac.
