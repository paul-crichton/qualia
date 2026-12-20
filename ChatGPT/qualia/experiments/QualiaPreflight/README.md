# Mac CPU preflight · 20 December 2026

Independent controls based on paul-crichton/qualia at 0b606ae, Wave 19B and Wave 21A. No LLM weights, training or GPU use. Run python3 controls.py and python3 balanced.py with NumPy and SciPy. The second command regenerates the two JSONL files in the current directory.

## Coding control

Reproduce the seeded operation streams using Python lists. Read the prefix snapshot. Execute the ending normally except that the shortcut skips the swap in AB and AC. It still handles appends, aliases and rebindings. In results.txt the first three rows are 78B (64 examples per length), followed by 90 familiar and 90 novel endings (60 each). The shortcut gets 59/64 on 78B at length 256 versus the saved Gemma 56/64. On the novel endings it gets 39/60 versus Gemma 12/60. The shortcut was designed after inspecting the task. These are difficulty checks, not proof of the model's strategy. Fresh tests use seeds 120000–120049, 200 programs per seed per bank. The reported model was not run on those fresh examples.

## GPU follow-up

Use the Wave 21 Experiment 90 adapter trained on its original 240 examples. Freeze before evaluation. Supply only snapshot and suffix_code from inputs.jsonl to the same prompt and adapter. Keep IDs outside the prompt. Save one prediction per ID before joining the separate scoring key. Score exact accuracy, split by swap flag, and the fraction of pairs with both answers right. The 256 pairs use 256-operation prefixes, with and without a swap before appending. Both rows of each pair have identical initial state and different correct answers. Ignoring swaps while otherwise executing correctly gives exactly 50% accuracy and zero complete pairs. All four answers are equally frequent per arm. Repeated snapshot values may occur. This deliberately selected stress test excludes cases where swaps leave the target unchanged and does not measure alias handling in general. Report it separately from natural-frequency tests.

## Transfer control

This synthetic construction is a sanity check for Experiment 108, not a test on Qwen or Gemma. For 20 seeds rotate four-dimensional subspaces in 32 dimensions. Reflect one destination coordinate. Both maps preserve pairwise distances on 24 items, but the reflection reverses the sign of the (0,1) projector entry used as a binary label. The correct map scores 100% and its reflection 0%. Fitting on 128 paired, consistently oriented bases gives perfect held-out accuracy on 128 further items. Shuffling training pairs gives about 51%. The paired bases provide more information than distances alone. Require held-out task performance and shuffled-pair controls before interpreting similarity as usable transfer.
