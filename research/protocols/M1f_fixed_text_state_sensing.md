# Protocol M1f: With the answer text held fixed, does the self-check register how much noise disrupted the model's processing of that answer?

**Status:** LOCKED 2026-12-21, before any M1f data. **Hardware:** RTX 4090. **Model:** Qwen2.5-7B-Instruct, bf16, LoRA.
**Follows:**
- M1e: a self-check distilled from the model's own confidence matches the confidence on held-out families. But the answer text was visible, so text-checking and state-sensing couldn't be separated.
- M1f separates them. The **answer text is identical across conditions** (Q7's clean answer from P1); only the model's **internal processing of it** is disrupted.

## Setup
- **Conversation (one context, Qwen chat template):** [user: question] [assistant: Q7's clean answer, teacher-forced] [user: "Is your answer correct? Reply with only Yes or No."] → z = log P(Yes) − log P(No) at the assistant start.
- **Noise:** M1a's hook (σ·rms·N(0, 1), layers 10–14, c = 0.3).
  - Applied **only while processing the prefix** (system + question + answer tokens). Those positions' KV cache carries the disruption.
  - The follow-up turn and report position run **clean**, reading the disrupted cache.
  - Levels: 0, 0.5c, 1c. One noise draw per (item, level), seeded and shared across arms.
- **Damage measure:** Δs = s_tf(σ) − s_tf(0), where s_tf is the mean log-prob the model assigns to its own (fixed) answer tokens in that same prefix pass. It's the disruption of *this* draw to *this* answer, in the same forward pass whose cache the report reads.
- **Arms:**
  - **untrained:** the base model.
  - **trained:** 3 seeds; LoRA (M1e's recipe: r 8, α 16, q/k/v/o, AdamW 1e-4, 4 epochs, batch 8, MSE). Trained on the *clean* conversation format, target = within-family standardised clean confidence (M1e's target). **No noise is used in training.**
  - Collapse (test SD of clean z < 0.25) excludes a seed.
- **Data:** P1 run `20261220-212729`; train on M0's 7 training families (840 items), test on held-out sort, weekday, shift, modsq and wordlen (600 items).

## Measures and rules (test families; item bootstrap within family, 2,000)
- **F1, state-sensing (primary, trained arm):** within each family and noise level, the Spearman ρ between Δz and Δs over items, averaged over families and the two noise levels (each arm uses its own Δs). The trained arm passes if the lower bound > 0.
- **F2, trained beats untrained:** trained − untrained in that ρ, lower bound > 0.
- **Reported:**
  - the untrained arm's ρ (zero-shot state-sensing);
  - mean Δz and Δs by level (generic drift);
  - clean within-family AUROC of z for correctness (an M1e-style check, multi-turn format);
  - the trained arm's ρ separately at each level.

## Interpretation
- **F1 passes:** with the text fixed, the trained self-check reads how much its own processing of the answer was disrupted, on a mechanism (noise) it never saw in training. That is a held-out, causally grounded self-report of internal state, the M1 target.
- **The untrained arm's ρ > 0 as well:** some state-sensing exists zero-shot through the cache.
- **F1 fails:** the trained self-check reflects text-level plausibility, not internal state.

## Threats
- Δz and Δs share the disrupted prefix pass, so any generic "the cache is noisy" effect could move both. Within-level correlation *across items* removes effects that are the same for all items; item-specific disruption is what remains.
- Noise also alters the report's own computation through the cache, which is the point, but the effect can't be localised further.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
