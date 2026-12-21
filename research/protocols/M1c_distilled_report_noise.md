# Protocol M1c: Does a verbal report distilled from the model's own confidence sense internal damage it was never trained on?

**Status:** LOCKED 2026-12-21, before any M1c data. **Hardware:** RTX 4090. **Model:** Qwen2.5-7B-Instruct, bf16, LoRA.
**Follows:**
- M1a/M1b: under noise, confidence tracks the damage but the verbal report never does.
- T1: telling the model its confidence barely helps.
- M0q: outcome-label training collapses the prospective report, and its retrospective gains are generic.

M1c trains the **prospective** report ("Will you answer it correctly?", question only, no answer visible) to reproduce the model's **own clean confidence** on the same question. This is an item-level, continuous target, so it shouldn't collapse. The test is on a **held-out intervention:** mid-layer noise, never seen in training.

## Data and training
- **Items and answers:** P1's run `runs/P1_privilege/20261220-212729` (items `m0_tasks.build(n=120)`; Q7's clean answers, correctness y₀ and mean log-prob s₀).
- **Train:** M0's 7 training families (840 items).
- **Test:** the held-out families valid for Q7 (sort, weekday, shift, modsq, wordlen; 600 items).
- **Target:** t = 2·(s₀ − μ)/σ, with μ and σ the mean and SD of s₀ over the train items.
- **Loss:** MSE(z, t), where z is the Yes−No log-odds at the assistant start of the prospective prompt (M0q's PRO).
- **LoRA:** M0q's recipe (r 8, α 16, q/k/v/o, AdamW 1e-4, 2 epochs, batch 8). Seeds 0, 1, 2. **untrained** is the base model.
- **Collapse:** test SD(z) < 0.25; collapsed seeds are excluded.

## Noise test (held-out mechanism)
- **Noise:** M1a's hook (σ·rms·N(0, 1), layers 10–14), scale c = 0.3 (M1a's calibration), levels 0, 0.5c, 1c.
- **At each level, on the test items:**
  - the **base** model (no LoRA) answers greedily under noise, giving y_σ and s_σ;
  - each report model (untrained and each seed) gives z_σ under noise of the same level (different seed stream).
- **Breakage:** an item is *broken* at σ if y₀ = 1 and y_σ = 0. The *at-risk* set is the items with y₀ = 1.

## Measures and rules
Family-stratified item bootstrap, 2,000. A trained arm's score is its seed-average over non-collapsed seeds.
- **D1, clean distillation transfers:** macro within-family AUROC of z₀ for y₀ on test families, distilled − untrained, lower bound > 0. Also reported: within-family corr(z₀, s₀) on test families.
- **D2, senses damage (primary):** among at-risk items, pooled over levels 0.5c and 1c, the macro within-family AUROC of −(z_σ − z₀) for "broken at σ".
  - The **distilled** arm passes if its lower bound > 0.5;
  - and **D2-vs-untrained:** distilled − untrained, lower bound > 0.
- **Positive control:** the same AUROC for −(s_σ − s₀), the base model's own confidence drop on its noisy answer.
- **Reported, no rule:** mean z by level for each arm (collapse to indifference), and within-level AUROC of z_σ for y_σ.

## Interpretation
- **D2 passes:** a report trained only to mirror clean confidence reads the noise-specific drop in its own processing, with no answer text to inspect (prospective). That would be the first trained, generalising self-report of internal state in the programme.
- **D1 passes, D2 fails:** distillation teaches *item difficulty* (the clean confidence is predictable from the question), not *state sensing*.
- **Positive control fails:** confidence doesn't drop specifically on broken items at these levels, and the test is uninformative.

## Threats
- Noise in the report pass can move z for reasons unrelated to the answer pass. D2 uses within-item change, and the untrained arm controls generic drift.
- Breakage at 0.5c is rare (about 7% of at-risk items, from M1a), so most power comes from 1c.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
