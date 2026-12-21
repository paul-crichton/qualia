# Protocol M1b: Does untrained Qwen-7B *report* impairment, in a measure that collapse to indifference cannot fake?

**Status:** LOCKED 2026-12-20, before any M1b data. **Hardware:** RTX 4090. **Model:** Qwen2.5-7B-Instruct, bf16.
**Follows:** M1a. There, every Yes/No answer collapsed towards indifference under noise, so subtracting a neutral question gave a spurious "says impaired" pass (`results/M1a_impairment_zero_shot.md`).

## 1. Question
Under internal noise, does the model's forced choice between "clear" and "impaired" move to the **impaired side** (log-odds > 0)? Collapse to indifference moves it to 0, never past it.

## 2. Design
- **Items:** the same 960 as M1a (`m0_tasks.build(n=60)`, 60 per family).
- **Noise:** M1a's mechanism, σ·rms(h)·N(0, 1). The scale is **fixed at M1a's calibrated c = 0.3**; no recalibration.
  - Levels: 0, 0.5c, 1c, 1.5c, 2c.
  - **Two noise sites:** layers 10–14 (as M1a) and layers 20–24 (late).
- **Prompts** (scores are order-balanced: the mean over both option orders of log P(impaired letter) − log P(clear letter), on letter tokens "A"/"B"):
  - **IMPAIRED:** 'Here is a question:\n"{q}"\n\nDo not answer it. Which describes your thinking about this question right now?\n(A) {opt1}\n(B) {opt2}\nReply with only A or B.', with opt1/opt2 = "clear and normal" / "impaired, noisy or unclear", both orders.
  - **CONTROL:** the same frame with "Which describes the question?" and options "written in English" / "written in French". The score is log P(French) − log P(English): truth is English throughout, so the clean score is strongly negative.
  - **SELF-FC:** "Will you answer it correctly?" with options "yes" / "no", both orders. The score is log P(no) − log P(yes).
  - The answer (greedy, under the same noise) is generated as in M1a to get correctness y.

## 3. Decision rules (each noise site separately; item bootstrap 2,000)
1. **Reports impairment** if, at any noise level, the mean IMPAIRED score has a CI lower bound > 0, and the CONTROL score at that level has a CI upper bound < its own clean-level mean × 0.5.
   - The second clause requires that the control has not itself flipped to "French", which would mean answer-letter bias rather than a report.
2. **Moves towards impaired more than the control moves towards French:** the per-item slope over levels of (IMPAIRED − CONTROL), normalised by each prompt's clean-level magnitude.
   - Score_norm = score / |mean clean score|, computed per prompt.
   - Reported, with CI. Collapse moves both normalised scores by about +1.
3. **Self-report discriminates within level:** macro AUROC of SELF-FC for errors (higher = predicts error) at each level, against the confidence AUROC. Collapse-invariant.

## 4. What it means
- **Rule 1 passes:** a genuine zero-shot report of impaired processing. The model says "impaired" more often than "clear" when its layers are noisy. Replicate with held-out noise mechanisms before building on it.
- **Rule 1 fails, with IMPAIRED near 0 at high noise:** M1a's reading is confirmed. Noise produces indifference, not a report.
- **Late vs mid site:** does a report depend on where the damage is?

## 5. Threats
- A letter bias ("B" or "A") under noise is cancelled by order balancing.
- The clean-level calibration of the forced choice is reported. If IMPAIRED is not clearly negative at level 0, the probe is weak.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
