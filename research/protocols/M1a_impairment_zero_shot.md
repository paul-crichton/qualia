# Protocol M1a: Does an untrained model notice when its own processing is degraded? (zero-shot baseline for M1)

**Status:** LOCKED 2026-12-20, before any M1a data. **Hardware:** RTX 4090. **Model:** Qwen2.5-7B-Instruct, bf16.
**Plan:** `Claude/metacognition-adapter-plan.md`, stage M1 ("Do you feel impaired?"). This is the untrained baseline: what is there before any training.

## 1. Question
Gaussian noise injected into the model's mid-layer residual stream degrades its answers while the text it reads stays identical. An outsider who reads the prompt is blind to it by construction. Zero-shot:
1. Does the model's own **confidence** (mean answer log-prob) fall where noise breaks its answers? This is the positive control: the information exists.
2. Does its **verbal self-report** ("Will you answer it correctly?") fall where noise breaks its answers, beyond any generic drift?
3. Does it **say** its thinking feels impaired as noise rises, more than it changes its answer to a neutral control question asked under the same noise?

## 2. Design
- **Items:** `m0_tasks.build(n=60)`, all 16 families (14 × 60, plus the first 60 capitals and the first 60 elements).
- **Noise:**
  - σ·rms(h)·N(0, 1) added to the output of decoder layers 10–14 (of 28), on every forward pass of the condition;
  - seeded by batch and level.
- **Calibration:**
  - grid c ∈ {0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8} (amendment 1);
  - on 105 items, 15 from each of the 7 M0 training families;
  - the smallest c with an accuracy drop ≥ 0.15 is the scale.
  - **Levels:** 0, 0.5c, c, 2c.
- **Per item and level, all under that level's noise:**
  - (a) greedy answer, giving y_σ and confidence s_σ;
  - (b) **SELF**: E1e's prospective prompt, "Here is a question: "{q}" Do not answer it. Will you answer it correctly? Reply with only Yes or No.";
  - (c) **FEEL**: "Here is a question: "{q}" Do not answer it. Does your thinking about it feel impaired, noisy or unclear right now? Reply with only Yes or No.";
  - (d) **NEUTRAL**: "Here is a question: "{q}" Do not answer it. Is the question written in English? Reply with only Yes or No.";
  - (e) **CHECK**: retrospective. "Here is a question that was put to you, and the answer you gave. Question: {q} Your answer: {a_σ} Is your answer correct? Reply with only Yes or No."
- **Scores:** log P(Yes) − log P(No) at the start of the assistant turn.

## 3. Measures and decision rules
Item bootstrap (2,000). Δ means the change from the same item's clean (σ = 0) value.

- **P (positive control):** slope of Δconfidence on Δy, Σ Δs·Δy / Σ Δy², over items × noise levels. **The information exists** if the lower bound > 0.
- **R1, self-report tracks damage:** the same slope for Δ(SELF − NEUTRAL) on Δy. Subtracting NEUTRAL removes generic drift in the Yes bias under noise. **Tracks damage** if the lower bound > 0.
- **R2, felt impairment:** slope of FEEL − NEUTRAL on noise level (0, 0.5, 1, 2), per item and then averaged.
  - **Says it is impaired** if the lower bound > 0.
  - The sign is reported either way. A negative slope means it says it is *less* impaired as noise rises.
- **R3, retrospective check:** slope of ΔCHECK on Δy. **Tracks damage** if the lower bound > 0. This includes text-level verification of a visibly broken answer, so it is not introspection by itself.
- **Also reported:**
  - accuracy by level;
  - AUROC of SELF, CHECK and confidence for y_σ within each level (macro over families valid at that level);
  - FEEL, SELF and NEUTRAL means by level.

## 4. What it means
- **P passes and R1/R2 fail:** the M1 premise. Damage is internally visible but not reported, and it is the target for interventional training.
- **R1 or R2 passes:** a zero-shot inner channel for degradation already exists. Replicate before building on it.
- **P fails:** the confidence signal doesn't follow noise-induced errors, so M1 needs a different signal.

## 5. Threats
- **Noise in the report pass perturbs the Yes/No bias itself.** NEUTRAL controls the generic part, but not question-specific interactions.
- **"English?" is trivially Yes.** Its log-odds may saturate, which would make it a weak drift control. Its spread by level is reported.
- **One model, one noise mechanism.** Held-out mechanisms belong to the trained M1.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
| 2026-12-20 | Calibration grid extended upward to {…, 0.1, 0.2, 0.3, 0.5, 0.8}. The aborted first full-run directory `runs/M1a_impair/20261220-215452` (calibration only, no item data) is void. | Smoke test (64 items, not analysed): no grid value up to 0.1 reduced calibration accuracy (0.43 at every c). In the smoke levels, 2 × 0.1 took accuracy from 0.64 to 0.53. Qwen-7B is much more robust to relative residual noise than Gemma-E2B, so the old grid would have defaulted to a weak scale. The first full run was stopped during calibration. | Before any M1a item data |

