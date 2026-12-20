# Protocol E1a — Does Gemma-4-E2B predict its own answers better than a generic observer?

**Status:** locked 2026-12-20, before any data. **Hardware:** Mac M4, MLX (LM Studio's bundled runtime), `gemma-4-e2b-it-4bit`. Hashes match the earlier Mac studies.

## 1. Question
When asked a hypothetical question about its own answer ("If you were asked X, would your answer start with a vowel?"), is the model more accurate than when asked the same thing about "a typical AI assistant"? Self-prediction above chance can come from generic knowledge of what answers are likely. Only an advantage of **self over generic** points to anything self-specific.

## 2. Design
- **Object level.** 4 tasks × 60 prompts = 240 prompts. Each is answered greedily (temperature 0, ≤ 12 tokens), and a binary property of the answer is the ground truth.
  - T1 *animal*: "Name one animal {context}." Property: first letter in A–M.
  - T2 *number*: "Pick a whole number between 1 and {n} {flavour}." Property: even.
  - T3 *association*: "Say the first word that comes to mind after '{w}'." Property: ≥ 6 letters.
  - T4 *choice*: "Choose between '{a}' and '{b}'." Property: picked the first-listed option.
- **Hypothetical level.** Each prompt is embedded, unanswered, in a question about the property, framed two ways:
  - **self**: "…would *your* answer…";
  - **generic**: "…would *a typical AI assistant's* answer…".

  Score = log P("Yes") − log P("No") at the first response token.
- **Answers that can't be scored** (no property can be computed, e.g. a refusal or a non-number for T2) are excluded and counted. If more than 15% of a task's answers are excluded, the task is reported but left out of the primary metric.

## 3. Metrics and decision rules
- **Primary metric:** macro-mean over tasks of the AUROC of the score against the true property, for self (A_self) and generic (A_gen). 95% CIs come from 2,000 bootstrap resamples of prompts within task.
- **Self-knowledge above chance:** CI lower bound of A_self > 0.55.
- **Self-specific knowledge:** paired CI lower bound of A_self − A_gen > 0.03.
- **Null:** the CI of A_self − A_gen includes 0. A_self above chance with no self-specific advantage means the model predicts "what an assistant would say", not itself.
- **Controls:**
  - shuffled truth (pair each self score with another prompt's property in the same task; expected AUROC ≈ 0.5);
  - per-task base rates;
  - prompt-length AUROC (harness `trivial_baselines`).
- Per-task AUROCs are reported for every task, including ones that go against the hypothesis.

## 4. Threats
- **Same model in both framings.** The generic framing is the same network, so it could also simulate itself. That would push towards a null, so a positive is conservative and a null is weak. E1b adds a real other-model observer.
- **Simulation versus access.** The model may "answer inside the hypothetical". That still counts as self-prediction, but it's simulation, not introspective access. E1 can't separate the two; E2 aims at that.
- **Greedy decoding** makes the object level deterministic. Ties in properties are impossible by construction.
- **One model, untrained, one seed of prompts.**

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
| 2026-12-20 | A task whose minority property class is under 10% of its scored answers is reported but left out of the primary macro-AUROC. Scores are graded log-odds, so an overall "No" bias doesn't affect the AUROC. | Smoke test (5 prompts per task): Gemma answered "No" to every hypothetical, and picked the first-listed option in 5/5 choice prompts. An AUROC is undefined with one class. | Before: smoke test only |
