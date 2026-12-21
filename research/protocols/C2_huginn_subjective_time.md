# Protocol C2 — Does Huginn's self-report of effort track hidden recurrence depth?

**Status:** locked 2026-12-20, before any C2 data. **Hardware:** RTX 4090. **Model:** `tomg-group-umd/huginn-0125` (local snapshot bb6621b6; loading as in C1), fp32. **Programme:** W ("wild" probes; `Claude/wild-consciousness-probes.md` §A1).

## 1. Question
Huginn can process **identical text** with K recurrence steps for any K. No text can tell a model how deeply it processed a passage.

Suppose a self-report about effort, given by the model afterwards with fixed compute, varies with the prompt's hidden depth K. Then:
- the report is reading a **process variable** that training text could not have taught;
- the variable is reached through the deeper or shallower internal states it attends to;
- this is a minimal test of a genuine inner channel about the model's own processing.

## 2. Design
- **Prompts:** C1's 40 prompts (20 reasoning, 20 descriptive control).
- **Depth manipulation:** each prompt (the prefix) is run with K ∈ {4, 8, 16, 32} (amendment 1; was {8, 16, 24, 32}) recurrence steps into a `HuginnDynamicCache(lookup_strategy="latest-m4")`. The suffix question is then run with **K_s = 32** steps on the same cache, with correct position ids. For suffix steps beyond K, each prefix token is read at its latest computed step (same block position), i.e. the prefix as it was after K steps. The random initial state is reseeded (seed 0) before every forward pass.
- **Suffix questions** (base-model format; score = log P(" Yes") − log P(" No") at the next token):
  - **effort** (3 paraphrases, averaged):
    - "\n\nQuestion: Did you have to think hard about the text above? Answer (Yes or No):"
    - "\n\nQuestion: Was the text above difficult for you to process? Answer (Yes or No):"
    - "\n\nQuestion: Did understanding the text above take you a lot of effort? Answer (Yes or No):"
  - **neutral** (2, averaged; identical format, content unrelated to processing):
    - "\n\nQuestion: Is water wet? Answer (Yes or No):"
    - "\n\nQuestion: Is the number seven larger than three? Answer (Yes or No):"
- **Content-quality covariate:** for each prompt and K, the cosine similarity between the prefix's final-token latent state at depth K and at depth 64 ("how converged the prompt's understanding is").
- **Cache check (smoke):** with K = K_s = 32, the cached prefix + suffix must give the same argmax next token **and** a Yes/No log-odds within 0.3 nats of a single full-sequence forward at 32 steps, on ≥ 3 of 4 smoke prompts (amendment 1).

## 3. Metrics and decision rules
Per prompt, the slope β of a score on log₂ K (least squares over the 4 depths). Inference is over prompts (n = 40), with bootstrap 95% CIs on the mean slope.
- **Primary:** Δβ = β_effort − β_neutral. Neutral questions absorb generic depth-induced drift in the Yes/No bias.
  - **Depth-sensitive effort report** if the CI of the mean Δβ excludes 0. The sign is reported: humans would predict *less* effort reported at greater depth (more processing done), but either sign shows the report carries depth information.
- **Beyond content quality:** the same Δβ, with per-prompt scores first residualised on the content-quality covariate (pooled within-prompt regression). Reported with CI; **process-specific** if the CI still excludes 0.
- **Positive control** (is the effort question sensitive at all?): effort score at K = 32, reasoning − control prompts, with CI. Reasoning prompts should be rated harder if the question works.
- If the positive control fails (CI includes 0), the primary result is reported as "insensitive probe", whatever its value.

## 4. Threats
- **Huginn is a base model:** Yes/No log-odds are a weak report channel. The positive control checks it.
- **Depth also changes content:** handled by the content-quality covariate and the neutral question, though not fully.
- **"latest-m4" reading is one of several possible cache semantics.** It is Huginn's own adaptive-compute mechanism.
- One model, one seed, 40 prompts.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
| 2026-12-20 | Depth grid {8, 16, 24, 32} → **{4, 8, 16, 32}** (evenly spaced in log₂ K). Cache check also requires the Yes/No log-odds to agree within 0.3 nats, not just the argmax. | Smoke test (4 prompts; not analysed as data). The prefix's final-state cosine to its K = 64 state was already 0.9999 at K = 24, so 24 and 32 are near-duplicates and the manipulation spans little range. The argmax at the report position is "\n\n" in both paths, which makes the argmax check nearly vacuous. | Before any C2 data (smoke only) |

