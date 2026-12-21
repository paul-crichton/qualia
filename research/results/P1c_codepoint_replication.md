# P1c results: the code-point privilege only half-replicates

**Protocol:** `protocols/P1c_codepoint_replication.md` (locked, no amendments; confirmatory).
**Run:** `runs/P1c_codepoint/20261220-232236` (RTX 4090).
**Items:** 600 fresh characters, none reused from P1b.

**Accuracy:**

| Target | Common (U+00A1–052F) | Rare | Valid families |
|---|---|---|---|
| Q7 | 0.227 | 0.110 | both |
| G27 | 0.233 | 0.08 | common only |

## Confirmatory verdicts (Q7, macro over both families)
| Rule | Result | Verdict |
|---|---|---|
| **C1, unbeaten privilege** (every outsider Δ upper bound < 0) | verify/Q32 Δ +0.023 [−0.039, +0.084]; predict/Q32 Δ −0.047 [−0.111, +0.018] | **Fails** |
| **C1-weak, no outsider breaks** | no lower bound > 0 | **Passes** |
| **C2, complementarity** | combined − max +0.010 [−0.039, +0.036] | **Fails** |

- **Q7:** self 0.842 [0.785, 0.893]. Six of the eight outsider deltas have upper bound < 0; Qwen3-32B *matches* in both modes.
- **G27:** self 0.846. Qwen3-32B verify *breaks* (+0.080 [+0.022, +0.140]), matching P1b's G27 pattern.

## Per family (descriptive)
| | Self | Best verify | Best predict |
|---|---|---|---|
| Q7, common | 0.86 | **0.93 (Q32)** | 0.84 (Q32) |
| Q7, rare | **0.82** | 0.80 (Q32) | 0.75 |
| G27, common | 0.85 | **0.93 (Q32)** | 0.85 (Q32) |

## Reading
- **P1b's 0.93 vs 0.81 gap was partly sample luck.** On fresh characters Q7's confidence is still strong (0.84) and beats every model of its own size or smaller, and every question-only guess except Qwen3-32B's. But Qwen3-32B reading the answer catches up: it matches on rare characters and wins on common ones, where it plainly knows many code points.
- **The robust result across P1, P1b and P1c:**
  - a model's own confidence beats outsiders of equal or smaller size, and its own weights re-reading the transcript (verify_you about 0.12 lower, every time);
  - the best large verifier matches or beats it whenever that verifier *knows* the domain.
  - Complementarity appeared once (P1b) and didn't replicate.
- **For the conjecture:**
  - Privileged self-information in these models is real but not deep. It's an advantage over peers and over self-re-reading, not information beyond what a stronger model can reconstruct.
  - The strongest form (unbounded cost to outsiders) isn't supported.
  - The one consistent *gap* is the self-reading gap: models don't use their own confidence when asked to judge their own answer.
- **Aside:** E2B's question-only predictions are strongly *inverted* on common characters (0.33): it thinks the targets will fail on the characters they actually know. This is not analysed further.
