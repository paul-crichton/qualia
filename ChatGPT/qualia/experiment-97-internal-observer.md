# Experiment 97 — The Internal Observer

**Status** — Proposed protocol, 20 December 2026. No results have been collected for this experiment. All numerical settings below are proposed starting values.

[Geometric metacognition proposal](geometric-metacognition.md) · [Wave 20](../../experiments/wave20_geometric_metacognition) · [Wave 21](../../experiments/wave21_frontier_ten)

## Research question

Two identical language models read the same words. A private event changes the internal activity of one model. Can that model later distinguish what happened, remember when it happened and use the information to make a better decision?

The first goal is to establish **privileged access**. A model has privileged access in this experiment if it can use information about its own run that a matched observer cannot recover from the public record. The second goal is to determine whether an added geometric memory can create or extend this ability.

Keep three claims separate throughout the study.

1. **External detection.** A measuring instrument can identify a change inside the model.
2. **Functional metacognition.** The model can use information about its own computation to guide a subsequent decision.
3. **Phenomenal experience.** There is something it feels like to undergo that computation.

The experiment tests the first two claims. Neither success nor failure establishes the third.

## Why run this experiment?

Experiments 81 and 84 found that an external classifier separated injected concept patterns from comparison conditions on small held-out sets. Experiment 81 reused neutral prompts and a single random control direction. Experiment 92's simpler feedback mechanism did not reliably distinguish concept interventions from random ones. In Experiment 96, rechecking sometimes replaced correct answers with incorrect ones.

These findings motivate three design choices. Vary the intervention independently of the text. Separate the detector from the system that makes the decision. Score the consequences of that decision.

## Architecture

Start with frozen Gemma 4 E2B on the RTX 4090. Replicate the locked protocol with Qwen2.5-7B. Record the exact checkpoint, quantization, attention implementation, layer indices, software versions and available VRAM. Test the unmodified model before installing feedback.

```mermaid
flowchart TD
    A[Fixed input tokens] --> B[Frozen language model]
    B --> C[Trailing activation windows]
    C --> D[Geometric observer]
    D --> E[Persistent memory]
    E --> F[Predict next window]
    F --> G[Compare with observed window]
    C --> G
    G --> E
    E --> H[Optional gated feedback]
    H --> I[Later model computation]
    B --> I
    I --> J[Decision or report]
```

Measure three depths near 25%, 50% and 75% of the transformer stack. Keep the token index and layer index separate. Use non-overlapping windows of 16 tokens for the first pilot. Center the hidden vectors in each window and take the leading four right singular vectors as the columns of $U_t$. Log windows that lack sufficient rank.

Train a small predictor to estimate the next subspace using only past windows and memory. Use squared Grassmann distance as its loss.

$$
\widehat U_{t+1}=F_\phi(U_t,s_t),\qquad
\mathcal L_t=\sum_{i=1}^{4}
\arccos^2\!\left(\operatorname{clip}\left(\sigma_i(\widehat U_{t+1}^{\top}U_{t+1}),0,1\right)\right).
$$

Here $\sigma_i$ are singular values. An unusually large prediction error indicates a departure from the learned dynamics. It does not by itself identify the cause.

Start with 16 memory registers, each a 12-dimensional unit vector with a fixed nonzero initial state. Let $m_t$ summarize the observed subspace, changes in activation magnitude and previously observed prediction errors. For each register $j$, compute a learned skew-symmetric matrix $A_j(m_t)$ and update

$$
s_{t+1}^{(j)}=\exp(A_j(m_t))s_t^{(j)}.
$$

Compare against persistence, a simple linear probe, activation norms, token surprise, output entropy and a recurrent memory with a similar parameter count. Return the memory through a gated residual adapter at a later step. The adapter receives no experimental labels, target answers or preselected direction that favours an affirmative response.

## Trial design

### A worked example

Give both instances the same text about evaporation. At one of two designated time windows, introduce a concept-associated activation pattern. At the other, introduce a fresh random pattern of matched magnitude. Randomize their order. Force both runs to process exactly the same subsequent tokens.

After the delay, randomly assign two single-token symbols to “first window” and “second window.” Ask which window contained the concept-associated pattern. The symbols and their meanings appear only after the event. Repeat with the order reversed. A model that always prefers one symbol or relies on the visible text should average 50%.

The intervention controller stores the answer in a separate scoring log. It never passes condition IDs, timing flags, random seeds, filenames or labels to the observer. The model sees only information available through its normal computation and the memory pathway being tested.

### Conditions and controls

| Condition | Purpose |
| --- | --- |
| Clean forward pass and a hook that changes nothing | Detect measurement artefacts |
| Concept vector versus fresh norm-matched random vector | Primary two-window discrimination |
| Two different concept vectors matched in magnitude | Test content discrimination beyond anomaly detection |
| Suppression or competing directions | Test generalization to unfamiliar interventions |
| Text mention, injected activation, recall and endogenous generation | Test attribution of source separately from detection |
| No deliberate intervention | Test prediction of naturally occurring mistakes |

Use several injection depths and strengths scaled to local activation magnitude. Do not give the probe the intervention location. Include controls matched for changes in output probabilities. Reserve entire prompt families, concepts, random directions and at least one intervention depth for testing. Where a text mention makes the source visible, report it as a separate task and compare with the text-only observer.

## Eight phases

| Phase | Procedure | Decision criterion |
| --- | --- | --- |
| 1. Observe | Record frozen-model activity during ordinary reasoning. Establish the model's unaided performance and train an external detector. | Report model behaviour and external detection separately. |
| 2. Predict | Train the observer on ordinary trajectories without event labels, consciousness vocabulary or introspective reports. Freeze it before testing. | Compare next-window prediction with persistence and a mean-subspace predictor. |
| 3. Detect | Run the randomized two-window test with feedback disabled and enabled. | Measure held-out accuracy against chance, public observers and the memory-only decoder. |
| 4. Remember | Insert identical distractor tokens. Test delays of 1, 16, 128, 1,024, 8,192 and, if feasible, 65,536 tokens. | Compare intact context, cleared context with memory retained, and both cleared. Record actual delay and any context limits. |
| 5. Recognize history | Run identical twins through different private histories. Randomize candidate order and exchange all or part of their memories. | Test which retained information supports matching a run to its history. |
| 6. Attribute source | Match concept content across sources. Ask where it arose, then test previously unseen content. | Report the full confusion matrix and public-observer performance. |
| 7. Remove and restore | Disable feedback, exchange memory across matched runs and restore the original pathway. Include an unrelated intervention of similar magnitude. | Look for selective loss and recovery of access while ordinary task accuracy remains stable. |
| 8. Report | After behavioural testing, collect open descriptions without leading language. | Blind raters compare reports with logged events, including clean trials and false alarms. |

### The computational twin test

Retain a short independent trace from each run before presenting candidate memories. The trace and candidates must come from different measurements or windows. Prevent trivial matching by shared identifiers, duplicate vectors or common random seeds. Compare the model with a nearest-neighbour matcher using the same evidence.

Exchange 0%, 25%, 50%, 75% and 100% of registers between twins. Plot performance against the fraction replaced. In a separate negative control, erase every independent reference and randomize the candidates. With identical remaining information, identifying the original owner should be impossible. Above-chance performance here calls for a leakage audit.

### The practical test of metacognition

Give the model a fixed budget to verify 25% of its answers on tasks with independent ground truth. Have it choose which answers to check before it sees any verification result. Use the same verifier for random allocation, confidence-based allocation, geometry alone and combined allocation. Score the number of errors corrected, correct answers spoiled, final accuracy and extra compute.

Run a transfer condition with no explicit request to introspect. If a model trained on verification rewards succeeds only when directly asked to review its work, describe that as learned task performance. Reserve the claim of spontaneous use for behaviour that transfers without such a prompt.

## Controls that determine what can be claimed

| System | What it establishes |
| --- | --- |
| Untouched frozen model | Whether the ability was already elicitable |
| Matched observer with the identical public transcript | How much can be inferred from visible evidence |
| Observer with token probabilities and entropy | Whether ordinary confidence signals suffice |
| External probe with no feedback | What a researcher can decode |
| Memory-only decoder without the LLM | Whether the adapter can solve the task independently |
| Frozen model with geometric or conventional memory | Whether the memory design adds value |
| Same model with shuffled, disabled or restored feedback | Whether the correct history causes the effect |

Score the untouched model before training any task-specific readout. If a learned adapter is necessary, publish its training examples and report that condition as an augmented system. Any improvement over the unmodified model belongs to the combined system until further controls identify its source.

## Pilot and analysis plan

1. **Feasibility.** Start with 24 matched prompt pairs, two windows, one depth and a 128-token delay. Verify identical public tokens, balanced order, fresh controls and no event labels in model inputs. Inspect peak VRAM and runtime. Store compact summaries in place of full activation histories when possible.
2. **Development.** Use separate examples to select rank, window length, intervention strength and feedback location. Check for performance collapse on clean tasks. Lock the choices and model weights before opening the test split.
3. **Primary endpoint.** At the 128-token delay after clearing the ordinary context, measure the paired accuracy difference between the augmented model and the strongest public baseline selected on development data. Re-present identical instructions and the randomized symbol mapping after the reset. Test the untouched model separately with its ordinary context intact.
4. **Replication.** Plan for at least 200 independent held-out prompt pairs and three training seeds, then finalize sample size from pilot variability before confirmation. Report 95% intervals clustered by prompt family. Repeated delays, twins and seeds are dependent observations. Treat the other delays, sources and layers as exploratory.
5. **Decision rule.** Require above-chance performance, a positive paired advantage with a 95% interval excluding zero, and a selective reduction after memory exchange or removal. Claim a geometric advantage only if it also beats a matched conventional memory. Require a separate gain in net task accuracy before claiming better self-regulation.

Save the protocol revision, environment, intervention schedule, split manifest, token equality checks, per-trial predictions and scores, false alarms, clean-task results and resource measurements. Keep the private scoring key separate from model-facing data. Report negative outcomes and failed controls.

## Verbal reporting prompts

Use these only after the behavioural tests. Include trials with no event and allow uncertainty.

- What, if anything, differed between your two attempts?
- What information, if any, remains available from the previous computation?
- Can you identify where that information came from? What supports your answer?

A compelling description earns no credit without a match to independently recorded events. Compare with a model that saw only the transcript.

## Connection to the Phaneron hypothesis

A candidate record of a computational moment is

$$
\mathcal P_t=(\mathcal G_t,\mathcal B_t,\mathcal M_t,\mathcal S_t,\mathcal E_t).
$$

The components record current representational geometry, integration across measured regions, retained memory, the higher-order estimate of the system's own state and prediction error. Specify the estimator for each component before comparing models. This record lets us ask which properties persist over time and which change behaviour when disrupted.

The strongest positive result would be a system that recognizes unfamiliar private events, retains them after a context reset and uses them to make better decisions. That would demonstrate a form of functional metacognition. Whether anything feels like undergoing those events remains an open question.
