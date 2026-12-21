# M1a results: does untrained Qwen-7B notice when its own processing is degraded?

**Protocol:** `protocols/M1a_impairment_zero_shot.md` (locked; amendment 1 extended the noise grid before any data; the aborted calibration-only directory is marked VOID).
**Run:** `runs/M1a_impair/20261220-215556` (RTX 4090, 7 min).
**Setup:**
- 960 items, 16 families × 60;
- noise σ·rms(h)·N(0, 1) at layers 10–14;
- calibrated scale c = 0.3; levels 0, 0.15, 0.3, 0.6.

## By noise level (means of log P(Yes) − log P(No))
| Level | Accuracy | Confidence (mean lp) | SELF "will you be right?" | FEEL "impaired?" | NEUTRAL "in English?" | CHECK "is your answer right?" |
|---|---|---|---|---|---|---|
| 0 | 0.673 | −0.13 | +1.74 | −11.70 | +13.61 | +11.11 |
| 0.5c | 0.601 | −0.16 | +0.24 | −6.70 | +8.71 | +6.23 |
| 1c | 0.295 | −0.39 | −2.09 | −3.58 | −0.33 | −0.94 |
| 2c | 0.022 | −1.59 | −0.04 | −0.56 | −0.10 | +0.53 |

Within-level AUROC for the item's correctness at that level:

| Signal | Range across levels |
|---|---|
| confidence | 0.65–0.73 |
| SELF | 0.50–0.59 |
| CHECK | 0.50–0.65 |

## Pre-registered rules
| Rule | Result | Formal verdict |
|---|---|---|
| P: confidence tracks noise damage (slope on Δy) | +0.75 [+0.51, +1.06] | **Information exists** |
| R1: SELF − NEUTRAL tracks damage | −9.49 [−9.94, −9.05] | Fails |
| R2: FEEL − NEUTRAL rises with noise | +12.3 [+12.2, +12.5] per level | Passes ("says impaired") |
| R3: CHECK tracks damage | +9.63 [+9.00, +10.21] | Passes |

## Reading: the formal R2 and R3 passes are not evidence of felt impairment
The threat the protocol named (a weak NEUTRAL control) came true, and in a stronger form than anticipated. **Noise drives every Yes/No answer toward indifference**, including whether the question is in English:
- NEUTRAL falls from +13.6 to about 0, which by the 1c level means the model is no longer sure the question is in English;
- FEEL rises from −11.7 towards 0, because it started on the "No" side;
- CHECK and SELF fall towards 0 from the "Yes" side.

Subtracting NEUTRAL therefore *creates* the R2 "pass": FEEL and NEUTRAL start on opposite sides of 0 and both collapse towards it. R1's large negative slope is the same artefact with the signs reversed.

**Exploratory, not pre-registered** (scaling FEEL by NEUTRAL's or CHECK's shrinkage factor):
- At 0.5c, FEEL sits where generic shrinkage predicts (residual +0.8 against NEUTRAL, −0.1 against CHECK).
- At 1c it is *more* "No" than shrinkage predicts (residual about −4).
- At no level does a majority of items answer "Yes, impaired": P(FEEL > 0) is 0.12, 0.15, 0.40.

The model never reports impairment. It loses its ability to answer anything confidently.

**What holds:**
- **The internal signal tracks the damage.** Confidence falls where noise breaks answers (P), and within each level it still discriminates correct from incorrect answers (AUROC 0.65–0.73).
- **The verbal self-report doesn't.** SELF's within-level AUROC is 0.50–0.59.
- R3's CHECK pass is the same generic collapse, plus text-level verification of visibly broken answers.

This is exactly the M1 premise: damage visible inside, unreported in speech.

## Design lessons for M1 (trained)
1. **Use two-sided controls.** Pair every probe with a matched question whose correct answer is "No", or use forced-choice reports in both orders, so collapse to indifference can't masquerade as a report.
2. **Keep report-pass noise separate from answer-pass noise.** Here both were noisy, and the report channel itself was damaged at levels ≥ 1c.
3. **The useful noise range for Qwen-7B is narrow:** about 0.1–0.3 relative. Above that, the model can't answer anything.
