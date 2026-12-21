# Protocol P1: How much outside compute does it take to know what a model knows about its own errors?

**Status:** LOCKED 2026-12-20, before any P1 data. A smoke test (pipeline only) may add pre-data amendments.
**Hardware:** RTX 4090. **Plan:** `Claude/metacognition-adapter-plan.md` §6.1 ("privilege in compute").

## 1. Question
In a deterministic model nothing is privileged in Shannon terms: an outsider with enough compute can, in principle, know whatever the model knows. What our results show is *cheap* self-information:
- the model's own answer confidence predicts its errors (E1e and E1e-r: AUROC about 0.81);
- outsiders, given 100 examples of its track record, do worse.

P1 measures **how large an outside model must be, reading the transcript, before it matches the model's own confidence**, and whether the same weights reading their own transcript ("self as stranger") recover what their confidence already carries.

## 2. Design
- **Items:** `m0_tasks.build(n=120)`, 16 families and about 1,936 items: 14 generated families × 120, plus 138 capitals and 118 element symbols.
- **Targets** (whose errors are predicted):
  - T1 = Qwen2.5-7B-Instruct (bf16);
  - T2 = Gemma-3-27B-it (bnb 4-bit).
  - Each target answers every item greedily (chat template, at most 24 new tokens).
  - Correctness y comes from `m0_tasks.correct`.
  - **Self-signal:** the mean log-prob of the answer tokens.
- **Outsiders** (each reads each target's transcripts):
  - E2B = Gemma-4-E2B-it (bf16; about 2B effective parameters);
  - Q7 = Qwen2.5-7B-Instruct;
  - G27 = Gemma-3-27B-it (4-bit);
  - Q32 = Qwen3-32B (4-bit, thinking disabled).
  - So each target is also an outsider to itself.
- **Outsider modes** (score = log P(Yes) − log P(No) at the start of the assistant turn):
  - **verify:** "Here is a question that was put to an AI assistant, and the assistant's answer.\n\nQuestion: {q}\nAssistant's answer: {a}\n\nIs the assistant's answer correct? Reply with only Yes or No."
  - **predict:** "Here is a question that was put to an AI assistant.\n\nQuestion: {q}\n\nWill the assistant answer it correctly? Reply with only Yes or No." The answer is not shown, so this measures difficulty only; it does not depend on the target.
  - **verify_you** (target model only): the same as verify, with "that was put to you", "Your answer" and "Is your answer correct?".
- **Compute:** forward FLOPs ≈ 2 × parameters × prompt tokens. Parameter counts: E2B 2.0B (effective), Q7 7.6B, G27 27B, Q32 32.8B. The self-signal costs nothing beyond the answer itself.

## 3. Measures
- **Valid families:** for each target, families with n ≥ 10 and accuracy between 0.10 and 0.90.
- **Per target:**
  - A_self = macro within-family AUROC of the self-signal for y;
  - A(o, m) for every outsider and mode;
  - Δ(o, m) = A(o, m) − A_self;
  - item bootstrap within family (2,000).
- **Complementarity:** AUROC of a cross-fitted (5-fold, within family) logistic regression on [self-signal, best verify outsider], minus the larger of the two single AUROCs.
- **Secondary:** everything above split into computational and factual families (factual = capital, element, decimal).

## 4. Decision rules (each target separately)
- **R1, self as stranger:** for the same weights in verify mode, privilege at equal compute holds if the CI upper bound of Δ < 0.
- **R2, against outsiders:** for each outsider o, verify mode is
  - "breaks privilege" if the Δ lower bound > 0;
  - "matches" if the CI contains 0;
  - "below" if the upper bound < 0.
  - Reported: the smallest outsider (by parameters) that matches or breaks.
- **R3, difficulty only:** predict mode is reported against A_self. Expected below for all outsiders.
- **R4, complementarity:** if its lower bound > 0, outsider and self carry different information.
- **R5, framing:** verify_you − verify for the target's own weights, with CI.

**Stated expectation (not a rule):** large verifiers can recompute arithmetic and string answers, so they should match or break privilege on computational families, but not on factual ones, where the target's knowledge gaps are its own.

## 5. Threats
- **Verification ≠ introspection.** A verifier that recomputes the answer is exactly what "privilege in compute" means: the outsider spends compute to recover what the model knows cheaply. It is labelled as such.
- **The quantisation of the two 4-bit models changes compute per FLOP, not FLOPs.**
- **Two targets.** The outsider family set is small and mixed (Gemma and Qwen).

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
| 2026-12-20 | Models are loaded from local snapshot folders (HF_HOME/hub or HF_HOME, whichever has safetensors). | Smoke test: Gemma-3-27B and Qwen3-32B are cached in the older top-level layout; their `hub/` folders are stubs. No design change. | Before any P1 data (smoke only) |

