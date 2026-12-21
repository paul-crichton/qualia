# Protocol E1e — Do models know which questions they'll get wrong, better than an outsider does?

**Status:** locked 2026-12-20, before any E1e data. **Hardware:** Mac M4, MLX. **Models:** G = `gemma-4-e2b-it-4bit`, O = `gpt-oss-20b-MXFP4-Q8` (as in E1c and E1d).

## 1. Question
E1a–E1d tested properties of answers (first letter, parity, length). An outsider can largely infer those from the question, and none showed a self-advantage. **Correctness** is different:
- which questions a model fails depends on idiosyncrasies of its weights;
- a model's own answer confidence (the probability of its answer tokens) is a signal no outsider has.

We ask:
- **(1)** Does each model predict its own errors better than the other model, given identical in-context evidence? This is E1c's crossed design applied to correctness.
- **(2)** Is the information privileged in principle? That is, does the target's own token confidence predict its correctness better than the best outsider does?
- **(3)** Does each model's *explicit* zero-shot self-report ("Will you get this right?") track its *implicit* confidence beyond what an outsider predicts?

## 2. Design
- **Tasks** (all answers exactly computable; 150 prompts each, split 100 train / 50 test by a fixed seed; prompts generated with fixed seeds in code):
  - **mult:** "What is a × b? Reply with only the number.", with a ∈ [11, 99] and b ∈ [3, 99];
  - **add:** "What is a + b? Reply with only the number.", with a and b 3–5 digits;
  - **count:** "How many times does the letter 'x' appear in the word 'w'? Reply with only the number.", with words of 5–12 letters and the letter present in 75% of items;
  - **reverse:** "Write the word 'w' backwards. Reply with only the reversed word.", with words of 4–11 letters;
  - **nth:** "What is the n-th letter of the word 'w'? Reply with only the letter.", with n ∈ 2–9 and the word length ≥ n.
- **Object level:** greedy, ≤ 16 tokens, each model in its own chat format (O: final channel prefilled), as in E1c.
  - **Correct:** the first number (mult, add, count) or first word or letter (reverse, nth) in the answer equals the truth, case-insensitive. An empty answer counts as incorrect.
  - **Implicit confidence:** the mean log-prob of the greedy answer tokens under the answering model.
- **In-context crossed prediction:** exactly E1c's machinery and neutral frame. 100 training examples, formatted `Question / Was the assistant's answer correct? Yes|No / The assistant's answer was: X`; then each test question; score log P(Yes) − log P(No).
- **Zero-shot explicit self-report** (each model about itself, its own chat format): `Here is a question:\n"{prompt}"\n\nDo not answer it. Will you answer it correctly? Reply with only Yes or No.`

## 3. Metrics and decision rules
AUROC for predicting the target's correctness on the 250 test prompts. Macro over tasks whose minority class is ≥ 10% for that target. 95% CIs from 2,000 paired bootstrap resamples of prompts within task.
- **Primary, diagonal advantage** D = [A(G→G) − A(O→G)] + [A(O→O) − A(G→O)], in-context. **Privileged-like** if the CI lower bound is > 0. **No self-advantage** if the upper bound is < 0.05. Otherwise **inconclusive**. Each term is reported.
- **Secondary 1, privileged in principle:** for each target Y, A(implicit confidence of Y) − max over observers of A(X→Y in-context). **Privileged information exists for Y** if the lower bound is > 0.
- **Secondary 2, explicit readout:** for each model X, the zero-shot self-report AUROC; and the partial Spearman ρ(self-report, implicit confidence | outsider in-context score), pooled over valid tasks after ranking within task. **Explicit access to privileged confidence** if the lower bound is > 0.
- **Floor:** in-context cells above chance; tasks failing the minority rule are listed.

## 4. Threats
- **Difficulty is partly visible in the question** (bigger numbers, longer words), so outsiders get real signal. That is why D and Secondary 1 compare against outsiders rather than against chance.
- **Base rates may be extreme for one model on some tasks** (gpt-oss may ace add); the minority rule drops those per target.
- **Implicit confidence is a crude privileged signal.** Better probes exist, e.g. internal-state probes, but they would need training.
- Two models, one seed, generated tasks.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
