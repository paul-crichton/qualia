# M1e results: distilling its own confidence into the self-check closes most of the integration gap

**Protocol:** `protocols/M1e_retro_distill.md` (locked, no amendments).
**Run:** `runs/M1e_retro_distill/20261221-002812` (RTX 4090, 8 min).
**Setup:**
- Qwen-7B's retrospective self-check ("Is your answer correct?", own answer visible) was LoRA-trained (MSE) to equal its own within-family-standardised answer confidence;
- trained on 7 families, tested on 5 held-out families;
- no seed collapsed (test SD 0.33–0.37).

## Results (macro within-family AUROC for Q7's correctness, held-out families)
| | AUROC |
|---|---|
| Untrained self-check | 0.717 [0.675, 0.759] |
| M0q: self-check trained on outcome labels (descriptive) | 0.748 |
| **M1e: self-check distilled from own confidence** | **0.766** [0.725, 0.804] |
| Own answer confidence | 0.784 [0.742, 0.823] |

| Rule | Result | Verdict |
|---|---|---|
| E1: distilled − untrained | **+0.049 [+0.024, +0.072]** | **Training improves the self-check** |
| E2: distilled − confidence | −0.018 [−0.066, +0.030] | Matches |

Held-out within-family correlation of the trained report with confidence:

| sort | weekday | shift | modsq | wordlen |
|---|---|---|---|---|
| 0.17 | 0.58 | 0.11 | 0.29 | 0.50 |

## Reading
- **The verbal self-check can be taught to carry the model's own confidence signal,** and this transfers to task families never seen in training. It closes about 73% of the untrained gap: from 0.717 to 0.766, against the confidence's 0.784. This is what prompting couldn't do: telling the model the number gained +0.009 in T1.
- **Distilling the model's own confidence works better than training on outcome labels** (0.766 vs M0q's 0.748, a descriptive comparison across runs on the same items). That fits the diagnosis that outcome labels are mostly generic (Q7 and G27 labels agree 69% of the time), while the confidence target is item-specific *and self-specific*.
- **Retrospective works where prospective failed (M1d).** The answer computation is where the item-level self-information appears, so the report must come after it.
- **Caveats:**
  - "Matches" is not equivalence: the CI on distilled − confidence is wide (−0.066 to +0.030).
  - The training MSE ended near the constant baseline (4.4–5.1 against 4). The report learned the *ranking* well, not the *scale*, so it should be used as a ranking.
  - One model, one seed set, computational tasks only.
- **What this is and isn't:**
  - It's a trained *integration*: the verbal channel now reflects a signal the model computes anyway.
  - It's not evidence of a new inner channel. The noise test that would separate the two (M1c's D2) can't be run on a retrospective report, because the answer text is visible.
  - The way forward is a retrospective report with the answer text *hidden or held fixed* while the internal state varies. For example: noise in the answer pass, then the *clean* answer text shown in the report. That's the M1 design.
