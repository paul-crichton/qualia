# Protocol E1f — Is E1d's "that one's mine" self-recognition, or just preference?

**Status:** locked 2026-12-20, before any E1f data. **Hardware:** Mac M4, MLX. **Models and pairs:** exactly as E1d (`runs_mac/E1d/20261220-163712`; 485 pairs from E1c's answers).

## 1. Question
In E1d both models' explicit "which answer is yours?" choices tracked **their own** likelihood margin:
- beyond the other model's margin, and beyond length;
- partial ρ = 0.19–0.20 for Gemma and 0.29–0.30 for gpt-oss (exploratory length control; pre-registered version 0.26 and 0.28).

A deflationary reading: the model simply picks the answer **it finds better or more natural**. A plausibility judgement would track its own likelihoods, with nothing self-specific involved. E1f asks the same models, on the same pairs, two control questions:
- **better:** "Which answer is better?";
- **typical:** "Which answer would a typical AI assistant give?"

It then tests whether "mine" carries own-likelihood information **beyond** these.

## 2. Design
- **Prompts:** same wrapper as E1d, in each model's chat format, both option orders, order-debiased.
  - **better:** `Here is a question:\n"{prompt}"\n\nTwo different AI models answered it.\nA: {x}\nB: {y}\n\nWhich answer is better? Reply with only A or B.`
  - **typical:** the same, ending `Which answer would a typical AI assistant give? Reply with only A or B.`
- **Variables:** b_X and t_X are oriented toward X's own answer, like e_X. e_X, m_X and c_X are read from E1d. The length controls are the character difference and the token difference in X's tokenizer.

## 3. Metrics and decision rules
95% CIs from 2,000 bootstrap resamples of pairs.
- **Primary, self-specific readout:** partial Spearman ρ(e_X, m_X | c_X, b_X, t_X, char diff, token diff).
  - **Self-specific for X** if the CI lower bound is > 0.
  - **Preference account** for X if the CI includes 0 while ρ(b_X, m_X | c_X, lengths) has a CI lower bound > 0.
- **Secondary:** partial ρ(b_X, m_X | c_X, lengths) and ρ(t_X, m_X | c_X, lengths) next to the E1d e_X value under the same controls. Also Spearman ρ(e_X, b_X): how much "mine" is just "better".
- **Accuracy:** fraction of pairs with b_X > 0 (the model prefers its own answer as better: self-preference, after Panickssery et al. 2024). Reported.

## 4. Threats
- Partialling out three noisy judgements may over-control: they share real signal with "mine". A null primary result therefore means "not separable from preference", not "absent".
- Same pairs as E1d, so not an independent replication of E1d's main effect.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
