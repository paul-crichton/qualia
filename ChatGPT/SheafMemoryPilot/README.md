# Three-tier memory pilot and model-size experiment

[Start here for the GPU handoff](HANDOFF.md) · 19 December 2026 · CPU pilot · No model weights or GPU results included

## #4 — Working reference

Run with Python 3.10+ and NumPy. From this directory run `python3 check.py` and `python3 pilot.py`. The first checks state updates, validation, budget limits and archive replay. The second prints one JSON line per prompt, with byte lengths only. The included outputs record the original CPU run. Both commands use disposable databases.

- Short term: a bounded recent-event deque. The pilot uses 128 events and caps the prompt body at 8,192 tokens in model mode. This is a short event window, not a full sliding KV cache.
- Working state: a CPU array of 10,000 independent 3×3 FP32 frames in the stress test. Precomputed signed quarter-turn matrices implement exact reversible updates. The benchmark uses four active frames. The state is injected into the prompt as a matrix, with no transformer internals modified.
- Episodic: indexed SQLite on local disk. Retrieve up to three earlier events for the requested frame outside the recent window. Bound queries by event number. Replay committed events after reopening with the same slot count. Single writer only. Close to commit the final partial batch. Up to 511 outstanding writes may be lost on abrupt termination. The archive and replay time grow with history.

The CPU check exercises 8,192 consecutive updates on one frame followed by random updates across the bank. It checks each against independent signed-axis substitutions and compares all registers after replay. The 360,000 bytes cover only the array. The 3,305,472 bytes cover the test database and index. Neither number measures process RAM or VRAM.

**Boundary:** The pilot starts with correct event labels and a hand-coded rotation table. This is an oracle control. The symbolic reference emits the same matrix and sees the same history. A direct symbolic readout already solves this task. Testing learned SheafLM weights, natural-language routing, retrieval of historical facts, and transformer feedback beyond prompt injection requires further work.

## #6 — Does a smaller model with memory earn its cost?

**Primary comparison.** Frozen Qwen2.5-3B-Instruct with memory versus Qwen2.5-14B-Instruct with the entire available transcript up to 32,768 tokens. Use 7B with and without memory to isolate memory from parameter count. Screen 1.5B and 32B only after measuring fit. Run one checkpoint at a time on the 4090. Match 4-bit format, inference backend, KV dtype, decoding and batch size 1. Log exact checkpoint revisions, versions and card availability. No CPU offload in the primary test. Record non-fitting arms separately.

**Pilot.** After the GPU is released, use a prepared local, compatible 4-bit checkpoint and a matching PyTorch, Transformers, Accelerate and quantization runtime. Example from the extracted directory:

    python3 pilot.py --model-dir /path/to/local/checkpoint --trials 2 --lengths 128 1024 8192 > pilot-results.jsonl

Inference is opt-in and untested. It loads local files only, with the model entirely on GPU. Check checkpoint format first. A model that fails to load requires a separate run-level failure entry. The script records actual chat tokens, strict answer match, generation time and peak PyTorch allocated/reserved bytes. It skips prompts exceeding the cap including 12 output tokens and records generation OOMs. Byte counts in dry runs cannot predict model token counts. Never count an over-budget example as an incorrect answer. Keep raw outputs for parsing audits.

**Six paired conditions.** Local history only, local plus older retrieval, local plus state, all three tiers, full transcript, and symbolic state with local history. Same random streams and target per trial. The maximum history in the local arms is 128 events. The full transcript at 8,192 events may exceed 32K. Use actual tokenizer lengths to select comparable cases. Label longer streams as capacity tests. The pilot constructs all prompts in host RAM for comparison. Use streaming input for deployment measurements.

## Before a confirmatory run

1. Freeze prompts and model versions after a separate calibration set. Choose transcript bands near 2K, 8K, 16K and 30K tokens, allowing for chat wrappers. Keep only jointly fitting examples for paired accuracy and report coverage for every arm. Use separate seed ranges by length. Pilot seeds must not enter the final test.
2. Add three disjoint task families. For state, use fresh natural-language instructions, negation and corrections. For recall, query a prior event no longer implied by current state. For transfer, predict program variables after aliasing and reassignment against a sandboxed reference trace. Keep reference labels hidden from inference. Pass the same raw input to each model. Charge all routing and retrieval work to the hybrid.
3. Cross oracle labels with independently predicted labels. Compare hand-coded matrices, learned operators and a matched symbolic updater. Include an 8K sliding transcript baseline and score every arm with and without retrieval. Measure router accuracy, first state divergence and readout accuracy separately. If equal prompts give equal outputs, compare updater costs instead of claiming an accuracy win.
4. Warm each model before timing. Use isolated processes per arm and record idle usage, device-wide peak, PyTorch peaks, CPU RSS, disk growth, time to first token, end-to-end latency, generated tokens and joules per correct task where supported. The pilot times generation only. Include input processing, archive writes and inference in the final end-to-end timer. Randomize arm order and repeat timing three times.
5. Start with 50 independent streams per band to estimate discordant pairs. Lock the final sample size using that pilot before examining confirmatory outcomes. Predeclare a two percentage point noninferiority margin. Bootstrap paired differences by independent stream, keeping related questions together. Report the 95% interval and each task family separately. Call the small system competitive only if its lower accuracy bound exceeds −2 points and it uses at least 25% less median peak device memory on jointly fitting cases. Report latency and energy tradeoffs explicitly. A superiority claim requires the lower bound above zero. These thresholds are proposed design choices.

**Interpretation.** A win with oracle inputs establishes an upper bound for that routing setup. A win with real routing supports the complete pipeline on those tasks. A win over a larger model alone cannot establish that geometry was necessary. Keep proof completion and long-form writing as separate transfer studies with formal verification and blinded evaluation, respectively.
