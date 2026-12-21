# T1 results: models barely use their own confidence even when it is written into the prompt

**Protocol:** `protocols/T1_told_confidence.md` (locked; 1 output-naming amendment, made before any data).
**Run:** `runs/T1_told_conf/20261220-233930` (RTX 4090, 7 min).
**Setup:** P1's items and answers, on P1's valid computational families. The line "your average probability per token was p%" (p = exp of the mean answer log-prob) is added to the self-check prompt.

## Results (macro within-family AUROC for the target's own correctness)
| | Q7 | G27 |
|---|---|---|
| Self (the number itself) | **0.720** | **0.689** |
| Self-check, plain (P1) | 0.663 | 0.671 |
| Self-check + own confidence | 0.672 | 0.669 |
| Self-check + *shuffled* confidence | 0.652 | 0.664 |
| Qwen3-32B verify, plain (P1) | 0.858 | 0.751 |
| Qwen3-32B verify + target's confidence | 0.866 | 0.767 |

| Rule | Q7 | G27 |
|---|---|---|
| **T1, uses the number** (conf − plain) | +0.008 [−0.007, +0.023]: no | −0.002 [−0.013, +0.009]: no |
| **T2, reads the value** (conf − shuffled) | +0.019 [+0.007, +0.032]: **yes, weakly** | +0.005 [−0.001, +0.011]: no |
| **T3, conf − self** | −0.048 [−0.090, −0.005]: **falls short** | −0.020 [−0.069, +0.029]: "integrates fully" (see below) |
| **T4, Qwen3-32B integrates** (conf − max) | +0.008 [−0.001, +0.016]: no | +0.015 [+0.001, +0.029]: **yes, slightly** |

**G27's T3 verdict is formally "integrates fully", but only because the CI includes 0.** G27's self-check was already close to its confidence (0.671 vs 0.689), so there was little gap to close. Adding the number moved it by −0.002. That is not integration.

## Reading
- **Handing models their own telemetry as text does almost nothing.** Q7's self-check moves from 0.663 to 0.672 when told its confidence, while the number on its own scores 0.720. The shuffled-number control shows Q7 is *slightly* sensitive to the value (+0.02), but it weights its own reading of the transcript far above it.
- **Even Qwen3-32B integrates the number only slightly** (+0.008 to +0.015). P1's cross-fitted logistic combination showed this information adds nothing for Q7 and only a little for G27, so the strong verifier may be right to ignore it. The targets are not: for them, the number is the best signal available.
- **This sharpens the "self-reading gap" from P1/P1b/P1c.**
  - It's an *integration* failure, not an *access* failure. The models don't fail to judge their answers well because the confidence is hidden; they fail even when it's spelled out.
  - This matches M0's interim result: in the D5a arm, telemetry-as-text gave Gemma's self-report 0.61, *below* its plain zero-shot 0.67.
- **For the adapter plan:**
  - The D5a "just write it in the prompt" baseline is weak, so a learned pathway has room to add value.
  - But the target isn't "give the model access". It's training it to *weight* a signal it already receives. That is a credit-assignment problem, which argues for M1's training (or a calibration head) over more wiring.
