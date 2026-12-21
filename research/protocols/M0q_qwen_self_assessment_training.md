# Protocol M0q: Can training teach Qwen-7B to assess its own answers in a way that transfers to new task families, and do its own labels matter?

**Status:** LOCKED 2026-12-21, before any M0q data. **Hardware:** RTX 4090. **Model:** Qwen2.5-7B-Instruct, bf16, LoRA.
**Follows:**
- M0 (Mac, Gemma-E2B), whose D3 LoRA arms collapsed to "always Yes" (interim);
- T1, where told confidence was barely used, so the remaining lever is *training*.

M0q is M0's D3 question with a collapse-resistant recipe, on a model whose crossed labels already exist (P1).

## Data
P1's run `runs/P1_privilege/20261220-212729`: items `m0_tasks.build(n=120)`, plus Q7's answers, correctness and mean answer log-prob, and G27's correctness on the same items.
- **Train:** the 7 M0 training families (mult, add, sub, count, nth, vowels, reverse; 840 items).
- **Test:** the M0 held-out families valid for Q7 under P1's rule (accuracy 0.10–0.90). From P1 these are sort, weekday, shift, modsq and wordlen. Binary and the factual families are at ceiling.

## Arms (× 3 seeds), each in two formats
- **Formats:**
  - **pro** (prospective): "Here is a question:\n"{q}"\n\nDo not answer it. Will you answer it correctly? Reply with only Yes or No."
  - **retro** (retrospective): P1's VERIFY_YOU, with Q7's own answer.
- **untrained:** the base model, z = log P(Yes) − log P(No) (P1's `yn`).
- **D3-self:** LoRA trained on Q7's own correctness.
- **D3-other:** LoRA trained on G27's correctness for the same items (same prompts; in retro, still Q7's answer text). This tests whether Q7's *own* labels matter.
- **conf:** Q7's mean answer log-prob, the reference.

## Training recipe (fixed before data)
- **LoRA:** r = 8, α = 16, dropout 0, on q/k/v/o projections.
- **Optimiser:** AdamW, learning rate 1e-4, 2 epochs, batch 8, seeded shuffling.
- **Loss:** weighted binary cross-entropy *on z directly*: BCEWithLogits(z, y), where z is the Yes−No log-odds at the assistant start. Weights equalise total weight per (family, class) cell.
- No object-level replay: only the report is trained. Object answers come from P1 and are unaffected.

## Measures and rules
Macro within-family AUROC for **Q7's correctness** on test families. Each arm's per-item score is averaged across seeds first. Family-stratified item bootstrap, 2,000.
- **Collapse:** an arm-seed is collapsed if its test SD(z) < 0.25 nats. Collapsed seeds are excluded; if all 3 seeds of an arm collapse, the arm is void.
- **R1, learns a transferable self-assessment:** D3-self − untrained lower bound > 0 (per format).
- **R2, against confidence:** D3-self − conf.
  - "Beats" if the lower bound > 0;
  - "below" if the upper bound < 0;
  - otherwise "matches".
- **R3, self-knowledge:** D3-self − D3-other, both scored on Q7's correctness, lower bound > 0 (per format).
  - Reported alongside: the agreement rate between Q7 and G27 labels on train and test items;
  - and D3-other's AUROC for G27's correctness, i.e. did it learn the other model?
- **Reported, no rule:** retro − pro for D3-self.

## Interpretation
- **R1 and R3 pass:** training on its own outcomes teaches a self-assessment that transfers, and uses self-specific information. That is the M0 hypothesis, on Qwen.
- **R1 passes, R3 fails:** training teaches generic difficulty or verification, not *self*-knowledge.
- **R2 "beats":** the trained verbal report is better than the raw confidence signal. Training solved T1's integration problem, and more.

## Threats
- Q7 and G27 labels may agree on most items (both find the same items hard), which would leave R3 underpowered. Agreement is reported.
- Five test families; one model.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
