# M0q results: training helps Qwen-7B check its own answers a little, but its own labels add nothing

**Protocol:** `protocols/M0q_qwen_self_assessment_training.md` (locked, no amendments).
**Run:** `runs/M0q_qwen/20261220-235133` (RTX 4090, 15 min).
**Setup:**
- train on 7 families (840 items); test on 5 held-out families (sort, weekday, shift, modsq, wordlen; 600 items);
- LoRA on Q7, weighted BCE on the Yes−No log-odds;
- label agreement between Q7 and G27: 0.68 (train), 0.69 (test).

## Collapse (pre-registered rule: test SD(z) < 0.25)
| Arm | Collapsed seeds | Status |
|---|---|---|
| D3-self / pro | 3 / 3 | **Void** |
| D3-other / pro | 3 / 3 | **Void** |
| D3-self / retro | 0 / 3 | Valid |
| D3-other / retro | 2 / 3 | Valid, only seed 0 survives |

## Results (retrospective format; macro within-family AUROC for Q7's correctness)
| | AUROC |
|---|---|
| Untrained, prospective | 0.659 [0.614, 0.704] |
| Untrained, retrospective | 0.717 [0.675, 0.759] |
| **D3-self, retro** (own labels) | **0.748** [0.706, 0.788] |
| D3-other, retro (G27's labels) | 0.752 [0.711, 0.792] |
| Q7's answer confidence | **0.784** [0.742, 0.823] |

| Rule | Result | Verdict |
|---|---|---|
| R1: D3-self − untrained | +0.031 [+0.011, +0.052] | **Learns a transferable self-assessment (small)** |
| R2: D3-self − confidence | −0.035 [−0.085, +0.015] | Matches |
| R3: D3-self − D3-other | −0.004 [−0.029, +0.023] | **No self-knowledge advantage** |
| D3-other's AUROC for *G27's* correctness | 0.563 [0.454, 0.673] | It didn't learn to predict G27 |

## Reading
- **The prospective format collapses under training** for both label sources. That is the same failure as M0's Gemma D3 arms, now on a different model with a different loss. Predicting your own success from the question alone gives the training gradient little item-level signal, beyond family base rates the class-weighting removes. The easiest solution is a constant.
- **The retrospective format trains stably,** and training improves self-checking on unseen families by +0.03.
- **The improvement is generic verification, not self-knowledge.** G27's labels teach Q7 just as well as its own (R3 null). The G27-trained model still can't predict G27's own correctness (0.56): it learned "check whether this answer is right", which works on anyone's labels because they agree 69% of the time.
- **The trained report still doesn't beat the raw confidence** (0.748 vs 0.784; CI includes 0). T1's integration gap narrows a little with training but doesn't close.
- **Across M0 (interim), T1 and M0q, the picture is consistent:**
  - the model's confidence signal is the best self-information available (0.72–0.78);
  - verbal self-assessment is worse;
  - telling the model the number barely helps (T1);
  - fine-tuning the report on outcome labels helps a little and generically (M0q);
  - nothing so far makes the *verbal* channel carry information beyond what the logits already have.
- **Next design implication (for M1):** train the report *against* the confidence: distil the logit signal into the verbal report, with the noise intervention as a held-out test. Don't train on outcome labels, whose self-specific component is small when two models' labels agree 69% of the time.
