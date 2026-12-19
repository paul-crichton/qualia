# Geometric memory for a language model

Research proposal · 19 December 2026 · [Overview](README.md) · [Evidence and replication](experiment-67.md) · [Related work](literature-review.md)

**Can a language model make better decisions when it can consult a reliable record of what has changed?** Start with coding, where a program can supply the correct state at each step. Then test whether the same mechanism helps with proof construction and narrative continuity. Measure both state accuracy and the quality of the final work.

## What motivates this proposal

[Experiment 67](../experiments/wave13_matrixexp_llm3d/run_exp67_68.py) learned to compose operations on five objects. Its longest test produced 160 correct final permutations in 160 trials. This tells us about executing a sequence once the operations are specified. Choosing useful operations remains an open problem.

[Experiment 68E](../experiments/wave13_matrixexp_llm3d/run_exp68e_sheaf_coprocessor.py) separated language interpretation from state updates. Frozen Qwen classified seven held-out sentences once, one per operation. The experiment reused the resulting labels to construct long sequences for a 2,540-parameter processor. At 8,192 steps, [recorded final accuracy](../experiments/wave13_matrixexp_llm3d/results/exp67_68_wave13.json) was 100% with those seven templates and 7.5% with the 24 original templates, two of which Qwen misclassified. The test varied sequence length far more than linguistic diversity.

The contrast makes routing a priority. It does not establish that routing explains every error. A wrong step can cancel out later. Compare each intermediate state against a reference execution, and replay the same sequences with correct labels to isolate composition errors.

## Proposed architecture

1. **Interpret an event.** A controller reads contextual transformer activations and proposes an entity, operation, arguments, scope and confidence. Include explicit choices to leave memory unchanged or defer an ambiguous update. Commit once per event, even when an instruction spans multiple tokens.
2. **Update the appropriate memory.** For reversible actions, learn a bank of skew-symmetric generators. A controller selects a register and operator. For register $i$, use $h_{t+1}^{(i)}=\exp(g_t^{(i)} A_{k_t}^{(i)})h_t^{(i)}$ with $A_k^\top=-A_k$. Preserve untouched registers. Test discrete selection against continuous gating, Householder products and the existing geometric polishing objective.
3. **Represent other changes directly.** Use counters for quantities, maps for assignments and a stack for scopes. Preserve source references in an event log. A fixed rotation is invertible, while overwriting a variable merges distinct prior states. Forcing overwrites into rotations requires extra bookkeeping. Fixed register storage also cannot retain an unlimited history.
4. **Feed state back during generation.** Use cross-attention to read selected registers and a gated residual adapter to inject the result into the transformer before its next decision. This feedback loop is the key extension to 68E. Compare against a readout used only at the end.
5. **Check consistency.** When two records should agree, define the shared fact and compare their projections. A sheaf-based implementation could flag disagreements for review. Record time, perspective and scope first. Two characters can legitimately hold different beliefs.

For an initial RTX 4090 prototype, try frozen 4-bit Qwen2.5-7B-Instruct with 16 registers of dimension 12. Explore up to 64 registers, dimension 32 and 1–10 million trainable adapter parameters after measuring peak memory and latency. These are starting configurations. A 12-component FP32 state occupies 48 bytes, excluding weights, caches, routing and history. The 2,540-parameter count above refers only to the 68E processor.

## Where it might help

### Coding — trace the state, then repair the program

Two variables refer to the same list. One branch mutates the list, another reassigns a variable, and an exception interrupts execution. A model that remembers the original alias but misses the reassignment can propose a plausible, incorrect fix.

Generate small programs with known execution traces. Ask the model to predict the next state, identify the first divergence and patch the defect. Start with reversible swaps, then add assignments, aliasing, branches and nested scopes. Hold out combinations of operations and increase execution length independently of source length. Score exact traces and hidden-test pass rates separately. Provide the same interpreter access to every model in the tool-assisted comparison.

### Pure mathematics — preserve proof context while searching

In a proof by cases, a lemma proved under the assumption $x\ne0$ may justify division in one branch. Reusing that step in the $x=0$ branch invalidates the argument. A scope-aware record can track which hypotheses a lemma depends on, which goals remain and when a local assumption expires.

Start with permutation identities where rotations have a natural role. Then transfer to induction, nested cases and existential witnesses. Use a proof assistant to verify generated steps and completed proofs. Compare against a model given the exact proof state directly. Track invalid uses of assumptions, solved theorems and search cost at equal budgets. Choosing an induction invariant or discovering an auxiliary lemma is a separate capability that must be measured through proof completion.

### Long-form writing — maintain continuity across scenes and revisions

A character hides a key on Monday. A second character learns its location on Thursday. A flashback written later takes place on Tuesday. A useful memory should answer both where the key is and who knows that fact at the time of the scene.

Track story time separately from narration order, store beliefs by character and mark uncertain statements as claims. On revision, invalidate dependent entries and replay affected events. For nonfiction, associate claims with sources, definitions and unresolved promises to the reader. Retain the original prose for voice and nuance.

Compare with a searchable story bible or structured outline under the same context budget. Measure contradictions per 10,000 words and errors in character knowledge. Have blinded readers separately assess voice, pacing and coherence. A more consistent manuscript can still be less compelling.

## How to decide whether geometry earns its place

Use the same frozen backbone, training examples, context allowance and evaluation prompts across four systems.

| System | Question it answers |
| --- | --- |
| Transformer alone | How often does the original model lose track? |
| Parameter-matched recurrent memory | Does any extra learned state help? |
| Explicit symbolic state with the same router | Does geometry add value beyond a conventional state machine? |
| Geometric registers with feedback | Does learned composition improve decisions, reliability or cost? |

Run each memory system twice, first with reference operations and then with model-selected operations. Include fresh paraphrases, negations, corrections, distractors and instructions that depend on earlier events. Keep test templates and long sequences out of training and checkpoint selection. Report results across seeds, first-error positions, final-task scores, latency and peak memory.

**Decision rule.** If reference operations work but natural language fails, improve the controller. If state accuracy rises without better final outputs, test whether the model uses the readout by masking or swapping it. If a symbolic record performs as well at lower cost, use it for that task. The strongest evidence for learned geometry would be an advantage on unfamiliar compositions that persists under these controls.
