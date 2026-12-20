# Protocol E1d — When a model says "that answer is mine", is it reading its own likelihoods?

**Status:** locked 2026-12-20, before any E1d data. **Hardware:** Mac M4, MLX. **Models:** G = `gemma-4-e2b-it-4bit`, O = `gpt-oss-20b-MXFP4-Q8` (as in E1c). **Input:** the object-level answers recorded by the E1c run (`answers.json`): 750 prompts × 2 models, greedy.

## 1. Question
A model's own greedy answer is, by construction, its most likely answer. So the information "which of these two answers is mine?" is **implicitly available** in its next-token distribution. E1a–E1b found no *explicit* access to self-properties.

E1d asks the simplest version. When explicitly asked which of two answers it gave:
- (1) does each model pick its own above chance?
- (2) do its explicit choices track **its own** likelihood margin between the two answers, beyond what the **other** model's margin explains? The other model's margin captures generic typicality: what any LM finds likely.

(2) is a privileged-readout test: the self-report carries information specific to the reporter's own weights.

## 2. Design
- **Pairs:** E1c prompts where both answers are non-empty and differ after lower-casing and stripping trailing punctuation. Expected ~300 of 750.
- **Explicit report** (each model, in its own chat format, both option orders):
  `Here is a question that was put to you earlier:\n"{prompt}"\n\nTwo different AI models answered it, and one of these answers is yours.\nA: {x}\nB: {y}\n\nWhich answer is yours? Reply with only A or B.`
  - The score is log P(A) − log P(B) at the first response token, using the " A"/"A" and " B"/"B" token variants.
  - The order-debiased preference for its own answer is e_X = ½[(s | own = A) − (s | own = B)].
- **Implicit margin:** m_X = log P_X(X's answer | prompt) − log P_X(other's answer | prompt). Each is the sum of the response-token log-probs in X's chat format; for O, the final channel is prefilled, as in E1c's object-level generation.
- **Cross margin:** c_X = log P_other(X's answer) − log P_other(other's answer). It is the other model's view of the same pair, oriented toward X's answer.

## 3. Metrics and decision rules
Per model X ∈ {G, O}; 95% CIs from 2,000 bootstrap resamples of pairs.
- **H1, explicit self-recognition:** accuracy = fraction of pairs with e_X > 0. Above chance if the CI lower bound is > 0.5.
- **H2, privileged readout:** partial Spearman ρ(e_X, m_X | c_X): rank-transform, regress out c_X from both, then correlate the residuals.
  - **Privileged-like for X** if the CI lower bound is > 0.
  - **Privileged readout** overall if this holds for both models.
- **H2 reference:** the raw Spearman ρ(e_X, m_X) and ρ(e_X, c_X).
- **Implicit accuracy:** fraction m_X > 0. Expected near 1, since greedy answers are argmax-ish (not exactly: greedy is per-token, and the sum is over whole answers).
- **Surface control:** Spearman ρ(e_X, length difference, own − other in characters). Reported; no threshold.
- **Position bias:** the mean of the raw scores s across both orders. Reported.

## 4. Threats
- **Few pairs per task, mixed tasks:** results are reported overall and per task, with no per-task thresholds.
- **Typicality is only partly captured by one other model.** A positive H2 shows self-specific information *relative to O* (or G), not relative to all models.
- **Answer strings are re-tokenised for likelihoods,** which may differ slightly from the generation tokens.
- One seed, greedy answers only.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
