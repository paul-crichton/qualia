# P1b results: on long-tail facts the privilege deepens for Qwen-7B but not for Gemma-27B

**Protocol:** `protocols/P1b_long_tail_facts.md` (locked, no amendments). P1's pipeline and rules are unchanged.
**Run:** `runs/P1b_longtail/20261220-230811` (RTX 4090).
**Items:** 600 (200 each of Unicode code point, Unicode name, time-zone standard offset).

**Accuracy:**

| Target | Code points | Names | Time zones |
|---|---|---|---|
| Q7 | 0.12 | 0.075 (below 0.10; excluded as pre-registered) | 0.77 |
| G27 | 0.14 | 0.145 | 0.885 |

## Pooled over valid families (macro within-family AUROC)
| | Q7 (code points, time zones) | G27 (code points, names, time zones) |
|---|---|---|
| **Self (own confidence)** | **0.790** [0.741, 0.840] | **0.778** [0.730, 0.826] |
| verify E2B / Q7 / G27 / Q32 | 0.628 / 0.616 / 0.783 / 0.840 | 0.768 / 0.709 / 0.793 / 0.895 |
| Δ verify Q32 − self | +0.050 [−0.028, +0.128]: **matches** | +0.117 [+0.048, +0.181]: **breaks** |
| best predict (question only) | 0.681 (E2B) | **0.825 (E2B)**, 0.820 (Q32) |
| verify_you (own weights, "your answer") | 0.598 (Δ −0.193) | 0.798 |
| combined self + Q32 − max(single) | **+0.060 [+0.013, +0.105]** | +0.018 [−0.007, +0.044] |

## Pre-registered verdicts against P1 (computational tasks)
| | P1, Q7 | **P1b, Q7** | P1, G27 | **P1b, G27** |
|---|---|---|---|---|
| R1, self as stranger privileged | yes | **yes** (Δ −0.174) | no | no |
| Outsiders breaking privilege | G27, Q32 | **none** (G27 and Q32 match) | Q32 | Q32 |
| R4, complementarity | no | **yes** | no | no |

## Per family (exploratory; single-family AUROC, n = 200)
| Target, family | Self | Best verifier | Best question-only |
|---|---|---|---|
| Q7, code points (acc 0.12) | **0.93** | 0.80 (G27) | 0.81 (Q32) |
| Q7, time zones (acc 0.77) | 0.65 | **0.89 (Q32)** | 0.60 |
| G27, code points (acc 0.14) | 0.86 | 0.82 | **0.91 (Q32)** |
| G27, names (acc 0.14) | 0.92 | **0.97 (Q32)** | 0.88 |
| G27, time zones (acc 0.89) | 0.55 | **0.91 (Q32)** | 0.73 |

## Reading
- **H1 holds for Q7, not for G27.** On long-tail facts, Q7's own confidence is no longer beaten by any outsider. On P1's computational tasks, a 27B and a 32B verifier both beat it. Its confidence also adds information that even Qwen3-32B reading the answer lacks (R4 passes). This is the first complementarity result in the programme.
- **The split is by whether the verifier knows the fact.**
  - *Time zones:* Qwen3-32B knows the offsets, so it just checks the answer (0.89–0.91) and beats either target's confidence.
  - *Unicode code points:* almost nobody knows them, so a verifier can only guess from how familiar the character looks. There Q7's confidence (0.93) beats every outsider by 0.12.
  - *Gemma-27B:* its confidence on code points (0.86) is beaten by a question-only guess (0.91). Gemma's own successes are on characters anyone would guess it knows (é, ĕ, common symbols), so its "privilege" is recoverable from the question alone.
- **Self-reading is again worse than one's own confidence** for Q7 (verify_you 0.60 vs 0.79). The privileged information is in the confidence signal, not in what the model says when asked.
- **For the conjecture** ("privileged access = locally cheap, externally expensive self-information"):
  - On recomputable tasks, the cost to an outsider is about 3.5× compute (P1).
  - On non-recomputable memory, the cost can be unbounded: no outsider here reached Q7's 0.93 on code points.
  - But it isn't guaranteed. Gemma's memory was predictable from the question.
  - So privilege depends on how *idiosyncratic* the model's knowledge is, not on its size.

**Limits:**
- two valid families for Q7;
- per-family results are exploratory;
- the time-zone ground truth is 2025 IANA data, and models may hold older offsets, which would add label noise for every predictor equally;
- 4-bit outsiders.
