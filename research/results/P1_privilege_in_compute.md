# P1 results: how much outside compute matches a model's own error knowledge?

**Protocol:** `protocols/P1_privilege_in_compute.md` (locked; 1 pre-data amendment about model paths).
**Run:** `runs/P1_privilege/20261220-212729` (RTX 4090, 24 min).
**Setup:**
- 1,936 items over 16 families;
- targets Qwen2.5-7B (Q7) and Gemma-3-27B (G27);
- outsiders Gemma-4-E2B (2B), Q7 (7.6B), G27 (27B), Qwen3-32B (Q32), each reading each target's question and answer (verify) or the question alone (predict).

**Valid families** (accuracy 0.1–0.9):
- Q7: count, nth, vowels, reverse, sort, weekday, shift, modsq, wordlen;
- G27: count, nth, vowels, reverse, weekday, shift, modsq.

**All factual families were at ceiling** for both targets (capitals, element symbols and decimal comparison all 100%), so the factual-vs-computational comparison could not be made. Every result below is on computational families.

## Macro within-family AUROC for the target's own correctness
| | Q7 as target | G27 as target |
|---|---|---|
| **Own confidence (self)** | **0.720** [0.685, 0.753] | **0.689** [0.651, 0.725] |
| verify by E2B (2B; 3.0e11 FLOPs/item) | 0.614 (Δ −0.106) | 0.553 (Δ −0.135) |
| verify by Q7 (7.6B; 1.4e12) | 0.676 (Δ −0.044 [−0.086, −0.001]) | 0.587 (Δ −0.101) |
| verify by G27 (27B; 4.1e12) | 0.801 (Δ **+0.081** [+0.042, +0.119]) | 0.667 (Δ −0.022 [−0.071, +0.028]) |
| verify by Q32 (32.8B; 4.9e12) | 0.858 (Δ **+0.138** [+0.099, +0.176]) | 0.751 (Δ **+0.063** [+0.013, +0.113]) |
| verify_you (own weights, "your answer") | 0.663 | 0.671 |
| predict, best outsider (question only) | 0.623 (Q32) | 0.643 (Q32) |
| self + best verifier (cross-fitted) | 0.854; − max(single) −0.004 [−0.019, +0.010] | 0.743; −0.009 [−0.034, +0.015] |

## Pre-registered verdicts
- **R1, self as stranger:**
  - **Q7: privileged.** Its own weights, re-reading its transcript, do worse than its confidence: −0.044, upper bound −0.001 (barely).
  - **G27: not privileged.** −0.022, CI includes 0.
- **R2, against outsiders:**
  - Q7: E2B below; Q7 below; **G27 and Q32 break privilege**.
  - G27: E2B and Q7 below; G27 itself matches; **Q32 breaks privilege**.
  - The smallest outsider that matches or breaks is G27 in both cases.
- **R3, difficulty only:** every predict-mode outsider is below self for both targets. No outsider can match the self-signal without seeing the answer.
- **R4, complementarity: none.** Adding the target's confidence to the best verifier adds nothing, for either target.
- **R5, framing:** "your answer" vs "the assistant's answer" makes no difference (−0.013 [−0.031, +0.004]; +0.004 [−0.012, +0.022]).

## Reading
- **The privilege is real but shallow.** A model's free confidence signal beats outsiders of equal or smaller size reading its transcript, and beats every outsider that sees only the question. One forward pass of a verifier about 3.5× larger, roughly 4×10¹² FLOPs per item against the target's 1.4×10¹², matches or beats it. For Q7 that's a 27B Gemma or a 32B Qwen; for G27 a 32B Qwen.
- **Nothing in the self-signal is beyond the verifier's reach** (R4 null). What the model "knows about its own errors" here is a subset of what a strong enough reader can recompute. On these tasks, privilege is *computational convenience*, not inaccessible information. That fits the maths memo's framing: in a deterministic system, privilege is cheapness.
- **Self-reading is no better than other-reading.** Q7 verifying its own answer (0.676) does worse than its confidence (0.720). Telling it the answer is its own changes nothing. G27 verifying its own answer roughly matches its confidence. This is the access gap again: the information is in the confidence, and the explicit check doesn't use it.
- **For the consciousness conjecture** ("consciousness-relevant access is locally cheap, externally expensive self-information"): what these models have is cheap by a factor of about 3–4 in compute, on easily verifiable tasks. A stronger test needs tasks that can't be recomputed from the transcript, where the self-signal should hold its advantage. The planned factual families were meant to be that test, but both targets got them all right. A harder factual set (obscure facts, long-tail entities) is the obvious follow-up.

**Limits:**
- two targets, four outsiders from two families;
- Q32 is a reasoning-trained model, so its advantage may come from training as well as size;
- the 4-bit models are compared at nominal FLOPs;
- computational tasks only.
