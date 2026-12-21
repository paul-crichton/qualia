# M1c results: distilling confidence into the prospective report fails, both clean and under noise

**Protocol:** `protocols/M1c_distilled_report_noise.md` (locked, no amendments).
**Run:** `runs/M1c_distill/20261221-001116` (RTX 4090, 6 min).
**Setup:**
- Qwen-7B's prospective report was LoRA-trained (MSE) to equal 2 × its standardised clean answer confidence, on 840 items from 7 families;
- tested on 600 items from 5 held-out families, clean and under mid-layer noise (0.5c, 1c);
- no seed collapsed (test SD of z 0.50–0.68).

## Results (macro within-family AUROC)
| | Untrained | Distilled | Confidence |
|---|---|---|---|
| Clean: predicts own correctness | 0.659 | 0.606 | 0.784 |
| Damage: drop predicts "broken by noise" (662 at-risk rows, 342 broken) | 0.524 [0.475, 0.570] | 0.531 [0.485, 0.579] | **0.676** [0.628, 0.720] |
| Within-level AUROC at 0.5c / 1c | 0.49 / 0.50 | 0.48 / 0.51 | — |

| Rule | Result | Verdict |
|---|---|---|
| D1: distilled − untrained (clean) | −0.053 [−0.106, +0.005] | Fails |
| D2: distilled damage AUROC > 0.5 | 0.531, lower bound 0.485 | Fails |
| D2 vs untrained | +0.007 [−0.025, +0.040] | Fails |
| Positive control: confidence drop | 0.676, lower bound 0.628 | **Passes** |

Held-out within-family correlation of the distilled report with confidence:

| sort | weekday | shift | modsq | wordlen |
|---|---|---|---|---|
| 0.06 | 0.47 | 0.16 | −0.09 | 0.02 |

## Reading
- **The positive control works.** When noise breaks an item, the model's own answer confidence drops more on that item than on the ones that survive (AUROC 0.68). The damage is visible in the logits.
- **The distilled report learned the wrong thing.** Training loss fell (about 6 → 2), but the test SD of z stayed about 0.6 against a target SD of 2. On held-out families the report barely correlates with confidence within a family. The MSE target's variance is mostly *between* families (arithmetic is confident, string tasks aren't), so LoRA learned family-level priors, which don't transfer and don't rank items within a family. Clean held-out AUROC got *worse* than untrained.
- **No damage sensing** by either report, prospective and question-only. Trained or untrained, the verbal channel doesn't register the noise's effect on its own processing beyond chance.
- **The design lesson** is concrete. A distillation target must be **standardised within family**, or matched to item-level variation, so the gradient carries "which items in this kind of task am I unsure about", not "which tasks are hard". That is a one-line change, tested in M1d.
