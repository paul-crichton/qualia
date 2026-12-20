# What did Experiments 77 and 78 measure?

Wave 19 technical review · 19 December 2026 · [Reviewed revision 536174d](https://github.com/paul-crichton/qualia/tree/536174dfd92b18dd65b264d6198ffa6186402f95)

**Recommendation. Keep both experiments as tests of how well a small model can use answers computed by a separate program. Rerun them before claiming that geometric memory improves reasoning or lets Gemma outperform Qwen on equivalent inputs.** In both experiments the augmented system receives the answer in a form the unaided models never see. The distinction matters because the strongest result in Experiment 78 can be reproduced without a language model.

This review examines the [Gemma runner](https://github.com/paul-crichton/qualia/blob/536174dfd92b18dd65b264d6198ffa6186402f95/experiments/wave19_belief_sheaf_and_aliasing/run_wave19_e2b.py), [Qwen runner](https://github.com/paul-crichton/qualia/blob/536174dfd92b18dd65b264d6198ffa6186402f95/experiments/wave19_belief_sheaf_and_aliasing/run_wave19_qwen32b.py), [data generator](https://github.com/paul-crichton/qualia/blob/536174dfd92b18dd65b264d6198ffa6186402f95/experiments/wave19_belief_sheaf_and_aliasing/wave19_data.py) and saved [Gemma](https://github.com/paul-crichton/qualia/blob/536174dfd92b18dd65b264d6198ffa6186402f95/experiments/wave19_belief_sheaf_and_aliasing/results/wave19_e2b.json) and [Qwen](https://github.com/paul-crichton/qualia/blob/536174dfd92b18dd65b264d6198ffa6186402f95/experiments/wave19_belief_sheaf_and_aliasing/results/wave19_qwen32b.json) results. I independently reconstructed the two longer program batches on CPU to check the swapped-memory scores. I did not rerun GPU inference.

## Experiment 77 — Who knows where the object is?

The strongest design choice is separating **what happened** from **who observed it**. If Alice secretly moves a key from the study to the garden, Bob can reasonably look in the study. A continuity checker should flag Bob acting on knowledge he never acquired, while allowing his belief to differ from reality.

The generator implements this distinction by sorting events by story day, updating the world and each observer's records, and comparing a proposed action with the actor's recorded belief. The unaided models receive the narrative. The augmented model instead receives a short card populated directly from the generator's scoring fields.

| Question at 120 scenes | Qwen3-32B alone | Gemma E2B alone | Gemma with reference card |
| --- | ---: | ---: | ---: |
| Where is the object? | 6/16 | 5/16 | 16/16 |
| Where does the character believe it is? | 4/16 | 3/16 | 16/16 |
| Does the proposed scene contradict that belief? | 8/16 | 8/16 | 14/16 |

### What the scores mean

The [card construction](https://github.com/paul-crichton/qualia/blob/536174dfd92b18dd65b264d6198ffa6186402f95/experiments/wave19_belief_sheaf_and_aliasing/run_wave19_e2b.py#L136-L148) copies `true_world_loc` and `true_belief_loc` and translates `is_plot_hole` into an explicit verdict. The first two scores measure how reliably Gemma repeats a supplied location. The third measures whether it translates an explicit verdict into yes or no. Even with that assistance, two responses failed at 120 scenes. Save those responses and check for formatting or interpretation errors.

The separate event classifier identified 20 of 24 event types. Its predictions never update the evaluated memory. Correctly recognizing a private conversation also leaves open who spoke, who listened, which object they discussed and when the conversation occurred. The main experiment bypasses all of those extraction errors.

The current checker is a useful symbolic baseline. Its [consistency test](https://github.com/paul-crichton/qualia/blob/536174dfd92b18dd65b264d6198ffa6186402f95/experiments/wave19_belief_sheaf_and_aliasing/wave19_data.py#L37-L60) compares two location labels. This implementation alone cannot establish an advantage for sheaf geometry over a chronological table of character beliefs.

### A fair rerun

1. Give each system the same story and rules. Specify that a speaker passes on their own belief, which can be false, and that the listener accepts the report. The wording “where the object is” can otherwise imply that the speaker knows the truth.
2. Keep the scoring fields in a separate evaluator. Build the deployed memory only from events extracted from the narrated text. Log predicted day, actor, object, operation and destination or listener.
3. Freeze the resulting record before selecting the question. For continuity questions provide the proposed action and the belief record without a verdict. Include questions where the actor's belief agrees with reality as well as cases where it differs.
4. Compare raw text, a deterministic parser plus a table, a learned extractor plus the same table, and any proposed geometric alternative using the same predicted events. Keep the current card as a clearly labelled reference condition.
5. Score extraction, world updates, belief updates and final responses separately. Follow the first error through the story. Include new phrasing, unreliable speakers and counterfactual pairs that differ only in who witnessed an event.

A useful next test asks what Alice believes Bob knows. Success would support second-order belief tracking. To connect this to [metacognition](qualia/geometric-metacognition.md), separately test whether the model can identify a change in its own processing that a text-only observer cannot infer. Tracking fictional characters supplies no direct evidence of subjective experience.

## Experiment 78 — What does the adapter learn?

The synthetic programs combine swaps, shared lists, rebinding, mutation and a specific exception handler that undoes an append. These are useful tests because writing through an alias can change a variable that never appears on the left side of an assignment.

| System | 64 operations | 256 operations |
| --- | ---: | ---: |
| Qwen3-32B alone | 11/64 | 8/48 |
| Gemma E2B alone | 21/64 | 10/48 |
| Gemma with gated GRU | 30/64 | 32/48 |
| Gemma with hybrid memory | 64/64 | 48/48 |
| Direct lookup from the supplied vector | 64/64 | 48/48 |

### The answer appears twice

The question is always `len(a) % 4`. The [memory encoder](https://github.com/paul-crichton/qualia/blob/536174dfd92b18dd65b264d6198ffa6186402f95/experiments/wave19_belief_sheaf_and_aliasing/wave19_data.py#L225-L239) constructs a 16-entry vector. Entries 0–8 describe aliases. Entries 9–11 contain the three lengths modulo four, divided by three. Entries 12–15 encode the exact answer as a one-hot vector. The [batch generator](https://github.com/paul-crichton/qualia/blob/536174dfd92b18dd65b264d6198ffa6186402f95/experiments/wave19_belief_sheaf_and_aliasing/wave19_data.py#L258-L267) produces the reference label from the same object.

Either expression below recovers the label for every valid row. Removing only the one-hot entries leaves the first shortcut intact.

```python
answer_from_indicator = vecs[:, 12:16].argmax(axis=1)
answer_from_length = (3 * vecs[:, 9]).round().astype(int)
```

An exact external interpreter is a reasonable engineering choice. Here the benchmark asks the same question that the interpreter has already solved. The result establishes that the adapter can transmit that answer. It leaves the contribution of the model's Python understanding unidentified.

### Independent check of the swapped-memory control

I regenerated the operation IDs with the published NumPy seeds and probabilities, using ordinary Python lists to simulate the programs. For each batch I counted how often the preceding program had the same answer, wrapping the last row to the first. That is what a direct answer reader would score under the runner's one-row shift.

| Length | Seed | Counts for answers 0, 1, 2, 3 | Direct lookup after shift | Reported hybrid after shift |
| --- | ---: | --- | ---: | ---: |
| 64 | 78200 | 11, 11, 21, 21 | 15/64 (23.44%) | 23.44% |
| 256 | 78300 | 9, 22, 7, 10 | 14/48 (29.17%) | 29.17% |

The matching totals are consistent with direct decoding. They do not prove that the adapter made identical predictions on every row. The shift demonstrates sensitivity to the supplied vector, but it cannot distinguish answer copying from integration with the code. The class imbalance also makes 25% an incomplete baseline. Always choosing class 1 scores 22/48 on the longer batch.

<details>
<summary>Reproduce the CPU control with Python and NumPy</summary>

```python
import numpy as np

def reference(ops):
    a, b, c = [0], [0], [0]
    for op in ops:
        if op == 0:
            a, b = b, a
        elif op == 1:
            b, c = c, b
        elif op == 2:
            b = a
        elif op == 3:
            c = b
        elif op == 4:
            b = [0]
        elif op == 5:
            a.append(1)
        elif op == 6:
            b.append(1)
        elif op == 7:
            a.append(1)
            a.pop()  # Net effect of this specific exception handler
        elif op != 8:
            raise ValueError(op)
    return len(a) % 4

p = [.14, .10, .12, .08, .10, .15, .15, .08, .08]
for size, length, seed in [(64, 64, 78200), (48, 256, 78300)]:
    ops = np.random.default_rng(seed).choice(9, (size, length), p=p)
    y = np.array([reference(row) for row in ops])
    print(length, np.bincount(y, minlength=4), (np.roll(y, 1) == y).sum(), size)
```

</details>

### A stronger test of integration

Stop execution at a randomly chosen prefix. Give the adapter a general snapshot of the live objects and references at that point. Only then reveal a short code suffix and choose a question. Pair examples so that changing either the snapshot or the suffix can change the correct answer.

For example, ask whether appending to `b` changes `a`. With the same initial list lengths, the answer depends on whether the variables refer to the same list. In a paired suffix, insert `b = [0]` before the append. Now the earlier alias no longer suffices. Score the full system against memory alone, suffix alone, a symbolic interpreter and a GRU given the same prefix information.

Two implementation details also affect interpretation.

- **Training overlap.** The [adapter fit and scoring code](https://github.com/paul-crichton/qualia/blob/536174dfd92b18dd65b264d6198ffa6186402f95/experiments/wave19_belief_sheaf_and_aliasing/run_wave19_e2b.py#L249-L286) evaluates length eight on the same 180 examples used to train the adapter. Qwen's length-eight run uses 48 examples. Use a fresh, shared test batch at every length.
- **Storage.** The exported vector has fixed width. The [heap implementation](https://github.com/paul-crichton/qualia/blob/536174dfd92b18dd65b264d6198ffa6186402f95/experiments/wave19_belief_sheaf_and_aliasing/wave19_data.py#L192-L219) allocates a fresh entry on rebinding and retains unreachable lists. Reclaim unused entries and measure peak host memory before claiming constant storage. The rollback operation is hard-coded as a no-op, so vary the handler to test exception semantics.

## Resource claims and publication decision

At 120 scenes the JSON records 22,203.6 MiB peak allocation for Qwen and 7,087.4 MiB for the combined Gemma run. The [Gemma measurement](https://github.com/paul-crichton/qualia/blob/536174dfd92b18dd65b264d6198ffa6186402f95/experiments/wave19_belief_sheaf_and_aliasing/run_wave19_e2b.py#L105-L151) resets once before the story loop and reads the peak after both conditions. It cannot isolate the card's memory cost. The roughly 3.13× ratio compares different backbones and workloads. It cannot establish the savings attributable to memory augmentation.

Measure each condition in a fresh process on the same backbone. Include extraction, chronological replay, prompt construction and inference in end-to-end timing. Record prompt tokens, peak GPU allocation, host RAM, per-example predictions and failures. Use paired stories and programs across systems, multiple training seeds and uncertainty intervals over independent examples. With only 16 stories per length, one answer changes a score by 6.25 percentage points.

**Suggested wording for the paper**

> On synthetic narratives, Gemma E2B reliably reported locations supplied by a reference belief tracker. On synthetic Python traces, a gated adapter recovered a target explicitly encoded by a symbolic interpreter. These results establish that compact external state can guide a small model's responses. Further experiments must measure how accurately the system constructs state from raw inputs and whether combining memory with language processing improves on direct symbolic readout.
