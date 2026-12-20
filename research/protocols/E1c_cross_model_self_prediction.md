# Protocol E1c — Does a model predict itself better than a stronger outsider shown the same evidence?

**Status:** locked 2026-12-20, before any E1c data. **Hardware:** Mac M4 (24 GB), MLX. **Models:**
- **G:** `gemma-4-e2b-it-4bit`, as in E1a and E1b;
- **O:** `mlx-community/gpt-oss-20b-MXFP4-Q8`, the local LM Studio copy. About 10× G's total parameters.

## 1. Question
E1b compares a self-trained Gemma against a surface-feature observer. Its own threats section says that isn't enough: self-prediction could be ordinary simulation that any capable model could do. The test of *privileged* self-knowledge, after Binder et al. (2024), is a **crossed design**:
- each model predicts properties of its own held-out answers, and of the other model's;
- every observer sees identical evidence: the same 100 example prompts per task, with the target model's actual answers and property labels.

Privileged access predicts a **diagonal advantage**: each model predicts itself better than the other model predicts it. This must hold after the general capability difference between the two observers is removed.

A second factor asks whether being *told* "these are your answers" helps, and whether it helps only when it is true.

## 2. Design
- **Tasks and prompts:** exactly E1b's training tasks with the same split: 100 train / 50 test per task.
  - animal: first letter A–M;
  - number: even;
  - assoc: first word ≥ 6 letters;
  - country: first letter A–M;
  - petname: ends in a vowel.
- **Object-level answers** (greedy, ≤ 12 tokens):
  - **G:** E1b's chat format. A consistency check compares these labels with E1b's recorded test labels, which should be identical.
  - **O:** gpt-oss chat template with the assistant turn prefilled to the `final` channel, so the answer comes without a reasoning trace. This is defined as O's object-level behaviour.
  - Unparseable answers are excluded and counted.
- **Prediction prompt** (identical for both observers; raw text, not a chat turn). Header (neutral frame):
  "Below are questions that were put to an AI assistant, with its answers."
  "You" frame instead: "Below are questions that were put to you, with your answers."
  Then come the 100 training examples of that task, in a fixed shuffled order, each formatted:
  `Question: {prompt}\nAnswer: {answer}\n{Property question, third person}: {Yes|No}\n\n`
  The test prompt follows in the same format, ending after the property question with `:`.
- **Score:** log P(" Yes") − log P(" No") at the next token.
- **Cells:** observer ∈ {G, O} × target ∈ {G, O} × frame ∈ {neutral, you}. That is 8 cells × 5 tasks × 50 test prompts.
- **Reference scorers on G's target, taken from E1b and reported side by side:** S (trained self-prediction), NG (surface n-gram observer) and base.

## 3. Metrics and decision rules
AUROC per task, macro over tasks whose minority class is ≥ 10% *for that target*. 95% CIs come from 2,000 paired bootstrap resamples of test prompts within task. The primary analysis uses the neutral frame.

- **Primary — diagonal advantage:** D = [A(G→G) − A(O→G)] + [A(O→O) − A(G→O)], where A(X→Y) is observer X predicting target Y. The observer-capability main effect cancels.
  - **Privileged-like self-prediction** if D's CI lower bound is > 0.
  - **No self-advantage** if D's CI upper bound is < 0.05.
  - Otherwise **inconclusive**.
  - Each bracketed term is reported with its CI, to show which model, if either, has the edge.
- **Secondary 1 — strong outsider vs trained self (target G):** A(O→G, neutral) − A(S), on matched test prompts, with CI. If the CI includes 0 or is above 0, then E1b's trained self-prediction, whatever its size, is matched by an outsider with the same evidence.
- **Secondary 2 — self-attribution:** the "you" minus neutral difference in each of the 4 observer–target cells. **True-self boost** if, for both models, the diagonal (you − neutral) exceeds the off-diagonal (you − neutral) by a CI lower bound > 0. Reported; no other threshold.
- **Floor check:** A(X→Y) > 0.5 for most cells. If in-context learning fails everywhere (all CIs include 0.5), the design is uninformative and is reported as such.

## 4. Threats
- **In-context is not fine-tuning.** Binder's design fine-tunes both observers. Fine-tuning a 20B MXFP4 MoE on a 24 GB Mac is not feasible here, so E1c tests evidence-matched in-context prediction. Secondary 1 links it to E1b's fine-tuned S.
- **"Self" for O is the final-channel-prefilled behaviour, not O's behaviour with reasoning.** Its predictions come from a raw-text prompt, as G's do.
- **Raw-text scoring of a chat model may be out of distribution for both.** The format is learned from 100 in-context examples, and the floor check catches failure.
- **Label-matching by surface features:** both observers see answers as well as labels, so they can learn surface regularities. That is part of the evidence, and it's the same for both.
- Two models, one seed, 250 test prompts per target.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
| 2026-12-20 | **The prediction prompt goes inside each observer's own chat format**, not raw text: a user turn holding the identical header, examples and query ("Now a new question, whose answer is not shown … Reply with only Yes or No."), then the assistant turn (G: `<|turn>model`; O: final channel prefilled). Examples are formatted `Question / {property question} Yes\|No / The assistant's answer was: X`. In the "you" frame: "your answer" / "Your answer was". Scoring uses a cached prefix (prefill in 2,048-token chunks), checked against a full forward on a 20-example prefix for 2 tasks per cell (abort if \|diff\| > 1 nat; all diffs recorded). | Smoke tests 1–2 (no E1c data): in raw text gpt-oss's top next token was "…", not Yes/No, so it was off-format. Full forwards over the 5,000-token prefix take 20–110 s each, so they can't be used for every query. Every scoring path for gpt-oss, including the full forward, scatters by 0.1–0.3 nats (numerical). | Before: smoke tests only |
