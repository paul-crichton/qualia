# Protocol E1e-r — Does Gemma's self-advantage at predicting its own errors replicate on new tasks?

**Status:** locked 2026-12-20, before any E1e-r data. **Hardware:** Mac M4, MLX. **Models:** G = `gemma-4-e2b-it-4bit`, O = `gpt-oss-20b-MXFP4-Q8`. **Code:** `e1e_r_new_tasks.py`. It runs E1e's code unchanged, with only the task set, the split seed and the protocol path swapped.

## 1. Question
In E1e, Gemma predicted its own errors from its in-context track record better than gpt-oss could from the same evidence:
- G→G − O→G = +0.19 [+0.09, +0.28];
- the diagonal advantage D = +0.18 [+0.04, +0.31].

In an exploratory analysis, the edge survived controlling for Gemma's own token confidence on the test question (+0.24 [0.06, 0.39] in r units). gpt-oss showed no self-advantage. Before building on this, we test whether it replicates on **five new task families** with a fresh split seed.

## 2. Design
Identical to E1e (§2 of `E1e_privileged_error_prediction.md`) except for the tasks. Each has 150 prompts with generator seeds 201–205, split 100 / 50 with seed 20261222.
- **sub:** "What is a − b? Reply with only the number.", with a and b 3–4 digits (negative answers allowed).
- **sort:** "Sort these words alphabetically: w1, w2, w3, w4. Reply with only the sorted words, separated by commas." Correct = the first four words of the answer, in order, equal the sorted list.
- **weekday:** "What day of the week is it n days after a {day}? Reply with only the day.", with n ∈ [2, 60]. Correct = the first word equals the day name.
- **vowels:** "How many vowels (a, e, i, o, u) are in the word 'w'? Reply with only the number."
- **shift:** "Which letter comes k letters after 'x' in the alphabet? Reply with only the letter.", with k ∈ [2, 9] and no wrap-around.

## 3. Decision rules
- **R1, replication of Gemma's self-advantage:** G→G − O→G, in-context AUROC, macro over valid tasks. **Replicates** if the CI lower bound is > 0.
- **R2, beyond own confidence:** the E1e exploratory mediation analysis, now pre-registered (`e1e_exploratory_mediation.py`, unchanged). Gemma's self − other partial r, controlling the target's own token confidence. **Beyond confidence** if the CI lower bound is > 0.
- **Reported as in E1e:** D, gpt-oss's term, implicit confidence vs the best outsider, zero-shot self-report, and the explicit-access partial ρ.
- **If R1 fails,** E1e's Gemma effect is treated as task-specific and not built on.

## 4. Threats
As E1e. In addition, the new tasks may have very different base rates; the minority rule (≥ 10%) drops tasks per target.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
