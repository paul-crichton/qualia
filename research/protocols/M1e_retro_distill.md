# Protocol M1e: Can training make a model's check of its own answer as good as its own confidence?

**Status:** LOCKED 2026-12-21, before any M1e data. **Hardware:** RTX 4090. **Model:** Qwen2.5-7B-Instruct, bf16, LoRA.
**Follows:**
- T1: told its confidence, the model barely uses it.
- M0q: retrospective training on outcome labels reaches 0.748, against the confidence's 0.784.
- M1d: the prospective report can't learn item-level confidence.

M1e trains the **retrospective** self-check (P1's VERIFY_YOU, own answer visible) to reproduce its own confidence on the answer.

## Design
- **Data and families:** M0q's (P1 run `20261220-212729`; train on M0's 7 training families, test on sort, weekday, shift, modsq and wordlen).
- **Target:** M1d's within-family standardised clean confidence, t = 2·(s₀ − μ_f)/σ_f.
- **Training:** MSE on z (the Yes−No log-odds), with M1d's LoRA recipe (r 8, α 16, q/k/v/o, AdamW 1e-4, 4 epochs, batch 8), seeds 0–2.
- **Collapse:** test SD(z) < 0.25; collapsed seeds excluded.
- **Arms:** untrained (VERIFY_YOU), distilled (seed-average of non-collapsed seeds), conf (s₀).
- No noise test: the answer text is visible, so damage sensing can't be separated from text verification.

## Rules (macro within-family AUROC for Q7's correctness; family-stratified bootstrap, 2,000)
- **E1, training improves the self-check:** distilled − untrained, lower bound > 0.
- **E2, against confidence:**
  - "beats" if the lower bound > 0;
  - "below" if the upper bound < 0;
  - otherwise "matches".
- **Reported:** within-family correlation of distilled z with s₀ on test families, and comparison with M0q's D3-self/retro (0.748, descriptive).

## Interpretation
- **E2 "matches" or "beats":** training on its own confidence closes the integration gap that prompting couldn't close (T1). The verbal check comes to carry the logit signal on new task families.
- **E1 passes but E2 is "below":** partial integration.
- **All seeds collapse:** like M1d, even with the answer visible, the report can't learn to mirror the confidence.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
