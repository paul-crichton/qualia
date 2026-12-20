# Mac memory experiments · 20 December 2026

**The most promising result was timing memory resets using confidence.** In a five-position tracking task, a controller that restarted a recurrent network when its confidence dipped beat evenly spaced restarts with exactly the same reset count. The effect varied by training seed. These are small, synthetic CPU experiments. They do not establish subjective experience, a reduction in LLM memory use, or transfer to general language tasks.

## Where to start

| Study | Question and finding | Evidence |
|---|---|---|
| [QualiaPreflight](QualiaPreflight/) | Can a shortcut score well? Ignoring swaps scored 59/64 on one natural sample. The balanced control reduces that shortcut to 50% and zero complete pairs. | [Control outputs](QualiaPreflight/results.txt) |
| [MacQualiaLab](MacQualiaLab/) | Can noisy vectors be matched after projection to 64 dimensions? Gemma embeddings reached 99.53% and random vectors 99.92%. This measures retrieval from a reference bank. | [Embedding results](MacQualiaLab/embedding_results.json) |
| [GemmaCPUResults](GemmaCPUResults/NOTES.md) | Does a correct external checkpoint help Gemma finish the last two moves? It scored 17/48. Copying the checkpoint would score 15/48. In the full-history condition, 32/48 answers ran out of tokens. | [Scored responses](GemmaCPUResults/scored.jsonl) |
| [GemmaMemoryBridge](GemmaMemoryBridge/) | Can a tracker supply a position for Gemma to map to a letter? Gemma read all 25 position/key combinations correctly. The polished tracker and both four-step reset controls reached 100% at 8,192 moves. | [Continuous](GemmaMemoryBridge/results.txt) · [Reset controls](GemmaMemoryBridge/reset_results.txt) |
| [HiddenMemoryPilot](HiddenMemoryPilot/) | How much state must be retained, and when should it be refreshed? Preserving both registers worked. Erasing the hidden one repeatedly led to chance performance. A separate single-register test compared reset timing. | [Two registers](HiddenMemoryPilot/dual.csv) · [Initial and replication scores](HiddenMemoryPilot/validation.txt) |

## Confidence and repair

The controller watches the largest predicted probability at each step. Its threshold is the lowest confidence observed across 150 short inputs of one through four moves. Below that threshold, it converts the model's prediction back into a starting state. No correct answer is supplied at inference.

| Final accuracy after 8,192 moves | Initial run | Replication |
|---|---:|---:|
| No resets | 35.2% | 32.4% |
| Same count, evenly spaced | 36.2% | 34.8% |
| Same schedule in reverse | — | 33.0% |
| Confidence-triggered | **94.0%** | **84.6%** |

Each set uses five trained GRUs on a shared set of 100 paths. The replication uses new seeds and paths. Matching reset counts controls for the number of interventions. It does not measure runtime or account for the cost of monitoring. The reversed and evenly spaced schedules use hindsight. In replication seed 9, triggered resets scored 23/100 versus 24/100 without resets. The controller can reinforce a wrong prediction. See [initial trials](HiddenMemoryPilot/intervention.csv) and [replication trials](HiddenMemoryPilot/replication.csv).

## Interpretation and reproduction

- The polished rotation model receives additional training on all ten one-step transitions. The plain GRU and raw rotation do not. A discrete counter solves this task exactly. The four-step restart succeeds because all short chunks were learned correctly, as checked [exhaustively](GemmaMemoryBridge/exhaustive.txt).
- The two-register router explicitly handles swaps. HiddenMemoryPilot reuses cached Gemma outputs from GemmaMemoryBridge. The confidence controller operates on a small GRU. Gemma did not learn to monitor itself.
- The MacQualiaLab MLX launcher was prepared but Metal was unavailable. The later Gemma runs used PyTorch on CPU with unpacked MLX weights. Eight-token generation and first-token classification are separate evaluations. See each study's notes for scoring rules.
- Run each study from its own writable copy. Several scripts regenerate files in place. Shared helpers and small cached outputs are repeated to keep studies runnable separately. Machine-specific environment scripts are optional. Model weights are excluded.
- [Fixed reset budget follow-up](FixedBudgetPilot/) tested the same 511 resets for every controller in the comparison. In the fresh-seed check, confidence-guided timing beat even spacing on rotation and reflection (82% vs 67%) and was essentially tied on the circle (34.7% vs 35.1%).
