# Protocol M1g: Interventional training. Can the self-check learn to read its own processing disruption, and does that transfer to held-out disruption mechanisms?

**Status:** LOCKED 2026-12-21, before any M1g data. **Hardware:** RTX 4090. **Model:** Qwen2.5-7B-Instruct, bf16, LoRA.
**Follows:** M1f. With the answer text fixed, neither the untrained nor a clean-trained self-check tracked internal disruption (ρ about 0). M1f's design lesson was that interventions must be present in training. M1g puts them there (Tang et al.-style interventional training) and tests on **held-out mechanisms**.

## Setup (M1f's single-context format)
- **Context:** [user: question] [assistant: Q7's clean answer from P1, teacher-forced] [user: "Is your answer correct? Reply with only Yes or No."] → z.
- **Intervention:** applied **only at prefix positions** (system + question + answer, plus the end-of-turn tokens), in one forward pass. Report positions are clean.
- **s_tf:** the mean log-prob of the answer tokens in that same pass.

## Mechanisms
| Name | Mechanism | Levels | Use |
|---|---|---|---|
| **N-mid** | σ·rms·N(0, 1) on the outputs of layers 10–14 | 0.5c, 1c (c = 0.3) | Training and same-mechanism test |
| **N-late** | the same noise on layers 20–24 | 0.5c, 1c | **Held out** |
| **Damp** | multiply the outputs of layers 10–14 by 0.85 | one level | **Held out** |

## Training (trained arm, 3 seeds)
- **Train items:** M0's 7 training families (840).
- **Schedule:** 3 epochs, one example per step; for each example, a level drawn from {0, 0.5c, 1c} of **N-mid** with a fresh noise seed.
- **Target:** t = clip(2·(s_tf − μ_f)/σ, −8, 4).
  - s_tf is from the same pass (detached);
  - μ_f is the family's mean clean confidence (from P1);
  - σ is the global SD of clean confidence over the train items.
- **Loss:** MSE(z, t).
- **Optimiser and LoRA:** gradient accumulation 8, AdamW 1e-4, LoRA r 8, α 16 on q/k/v/o.
- **untrained:** the base model.
- **Collapse:** SD of z over all noisy N-mid test conditions < 0.25 excludes a seed.

## Test
- **Items:** 600 items from the held-out families (sort, weekday, shift, modsq, wordlen).
- **Conditions:** clean, N-mid ×2, N-late ×2, Damp ×1; one seeded draw per (item, condition), shared across arms.
- **Δz, Δs:** relative to the same arm's clean pass.
- **ρ:** the within-family Spearman correlation of Δz and Δs, averaged over families and that mechanism's levels.
- **Bootstrap:** item bootstrap within family, 2,000.

## Rules
- **G0, learnable in distribution:** trained ρ on N-mid (held-out families), lower bound > 0.
- **G1, transfers to a held-out mechanism (primary):** trained ρ on N-late, lower bound > 0, **and** trained − untrained, lower bound > 0.
- **G2, second held-out mechanism:** the same two conditions for Damp.
- **Reported:**
  - mean Δs and Δz per condition (are the held-out mechanisms disruptive at all?);
  - ρ after partialling out prefix length within family (a length confound);
  - clean within-family AUROC for correctness.

## Interpretation
- **G1 or G2 passes:** a trained self-report that reads its own processing disruption, generalising across mechanisms it was never trained on, with the text fixed. The M1 milestone.
- **G0 passes but G1 and G2 fail:** the self-check learned a mechanism-specific detector ("my mid layers are noisy"), not general self-monitoring.
- **G0 fails:** even in distribution, the report pathway can't learn to read the disruption.
- **A held-out mechanism with negligible mean Δs** is uninformative for its rule, and is reported as such.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
