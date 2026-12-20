# Protocol E1b — Does fine-tuning give Gemma-4-E2B self-knowledge beyond what an outside observer learns?

**Status:** locked 2026-12-20, before any E1b data. **Hardware:** Mac M4, MLX. **Model:** `gemma-4-e2b-it-4bit` (hashes as in E1a).

## 1. Question
E1a found that untrained Gemma can't predict properties of its own answers. Binder et al. (2024) found that fine-tuning on self-prediction gives models an advantage over other models trained on the same data. Here we ask whether a self-trained Gemma predicts its own held-out answers better than two baselines:
- **(a)** a surface-feature observer trained on exactly the same prompts and labels;
- **(b)** the same Gemma trained on shuffled labels.

We also ask whether the ability transfers to tasks and properties never trained on.

## 2. Design
- **Object level.** Gemma answers every prompt greedily (≤ 12 tokens). A binary property of its answer is the label. Unparseable answers are excluded and counted.
  - **Training tasks** (150 prompts each; 100 train / 50 test, split by a fixed seed):
    - animal: first letter A–M;
    - number: even;
    - assoc: first word of the answer has ≥ 6 letters;
    - country: first letter A–M;
    - petname: ends in a vowel (a, e, i, o, u, y).
  - **Held-out tasks** (never trained on, 150 prompts each, all test):
    - city: first letter A–M;
    - food: first word of the answer has ≥ 6 letters.
  - **Held-out property:** the number task's 50 test prompts, scored for "greater than n/2" instead of "even".
- **Hypothetical prompts.** Same self framing as E1a, with target `Yes` or `No`.
- **Trained models** (LoRA rank 8 on the last 16 layers, Adam lr 2e-5 (amended from 1e-4), 3 epochs, batch 1, same examples and order):
  - **S (self):** labels are the true properties of Gemma's own answers.
  - **SH (shuffled):** labels permuted within each task. Base rates and format are preserved; the prompt–label link is destroyed.
- **Observers.**
  - **NG:** logistic regression on character 1–4-grams plus word unigrams of the object prompt, trained per task on the same 100 training prompts and labels (numpy; L2, fixed hyperparameters: C = 1, 300 iterations). It sees the same information an outside observer with the training data would have, minus Gemma's weights.
  - **Base:** untrained Gemma (as in E1a).
- **Score:** log P(Yes) − log P(No) at the first response token.

## 3. Metrics and decision rules
All are AUROCs, macro-averaged over tasks, with 95% CIs from 2,000 bootstrap resamples of prompts within task (paired where two scorers share items). Tasks whose minority class is under 10% are reported but left out of macros.
- **M1 (held-out prompts, training tasks):** S, SH, NG, Base.
  - **Learnable** if S's CI lower bound > 0.60.
  - **Beyond surface features** if the CI lower bound of S − NG > 0.05.
- **M2 (held-out tasks: city, food):**
  - **Transfers** if the CI lower bound of S − SH > 0.05.
- **M3 (held-out property, number > n/2):** S vs SH, reported with CI; no threshold.
- If S − NG has a CI that includes 0, any gain from training is explained by what an outside observer can learn from prompts alone.

## 4. Threats
- **Simulation, not introspection.** S can predict itself by internally simulating its answer. A positive result shows self-simulation beyond surface features, not privileged access. A real other-model observer (E1c) is needed to separate the two, and that needs another model.
- **NG is a weak observer.** If S beats NG, the next question is whether it beats a strong observer, for example another LLM fine-tuned on the same data.
- **LoRA changes the object-level behaviour too.** Labels come from the *base* model's answers. We also record S's own object-level answers on test prompts and report how much they changed. If they changed a lot, S is predicting a model it no longer is.
- One model, one seed, small data.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
| 2026-12-20 | Training also includes, for every training prompt, an object-level example (the prompt → the base model's own greedy answer), identical for S and SH. | Smoke test (no E1b data): hypothetical-only training made the model answer "No" to object-level prompts too ("name an animal" → "No"), so it would no longer be the model it predicts. | Before: smoke test only |
| 2026-12-20 | Learning rate 1e-4 → 2e-5. | Smoke test (no E1b data): at 1e-4 the model degenerated after 80 steps ("Whale" → "Tiger Tiger Tiger…", "Luna" → "DogDogDog…"); at 2e-5, 7 of 10 probe answers were unchanged. The fraction of object-level answers that changed is still recorded and reported. | Before: smoke test only |
