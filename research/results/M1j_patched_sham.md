# M1j results: the position-matched sham partly explains the alarm. At the held-out site the self-check responds 60% as much to perturbation that never reaches the answer

**Protocol:** `protocols/M1j_patched_sham.md` (locked, no amendments).
**Run:** `runs/M1j_patch/20261221-052759` (RTX 4090, 53 min).
**Setup:** M1i's contrastive training with fresh LoRA seeds 6–8 (none collapsed); 600 held-out-family items.
**Patched sham:** the identical noise draw as the damage condition, on the same prefix positions and layers. The clean residual is restored at the prefix one layer above the site, so the answer is exactly unchanged (max |Δs| = 0.000 in every arm).

## Results (trained = mean over seeds 6–8)
| Condition | Δs (trained) | Untrained Δz | Trained Δz |
|---|---|---|---|
| N-mid 1c (trained damage) | −2.26 | −8.72 | −3.94 |
| **PatchMid** (same noise, prefix restored at layer 15) | 0 | −2.26 | **−0.36 [−0.40, −0.32]** |
| N-late 1c (held-out damage) | −0.95 | −0.06 | −0.81 [−0.84, −0.78] |
| **PatchLate** (same noise, prefix restored at layer 25) | 0 | +0.15 | **−0.48 [−0.50, −0.46]** |
| N-early 1c | −2.50 | −9.07 | −3.38 |
| Sham (post-answer, mid) | 0 | −4.20 | +0.24 |
| ShamLate (post-answer, late) | 0 | −0.64 | −0.35 |

## Pre-registered verdicts
| Rule | Result | Verdict |
|---|---|---|
| **J1 (primary):** PatchLate / N-late < 0.5 | **0.597 [0.579, 0.614]** | **Fails** |
| J2: PatchMid / N-mid < 0.5 | 0.092 [0.083, 0.102] | Passes |
| Validity: patches leave the answer unchanged | max \|Δs\| = 0.000 | Valid |
| I1 (secondary; M1i replication): ShamLate / N-late < 0.5 | 0.426 [0.394, 0.459] | Passes (third replication) |
| I2: held-out damage alarm | −0.81; trained − untrained −0.76 [−0.87, −0.63] | Passes |
| I3: Sham / N-late < 0.5 | −0.30 | Passes |

## Reading
- **At the held-out site, most of the alarm is perturbation, not damage.**
  - PatchLate and N-late share everything up to layer 25: the same noise, positions and layers. They differ only in whether the perturbation carries on through the prefix's last two layers and so changes the answer.
  - The trained report moves −0.48 for the patched sham and −0.81 for the real damage. About 60% of its response to unseen damage is a response to the *presence of perturbation upstream*, which would have happened even if the answer were untouched.
  - The remaining ~40% (−0.33) does depend on the perturbation reaching the answer's computation.
- **The untrained model doesn't do this** (PatchLate +0.15, N-late −0.06). Training created the late-site sensitivity, but mostly as perturbation sensitivity.
- **At the training site the patch is far weaker** (PatchMid 0.09 of N-mid). That's not the same test, though: restoring at layer 15 removes the perturbation from 12 prefix layers (16–27), whereas restoring at 25 removes it from 2.
  - J2's pass is compatible with "the report reads how much and how high the prefix is perturbed", not specifically "whether the answer changed".
  - At the late site, where the patch removes the least, the report can barely tell them apart.
- **Revised picture of M1i/M1i-r.**
  - The damage-vs-sham discrimination is real and replicates three times (I1 0.46, 0.36, 0.43).
  - But it is mostly **positional/structural**: the trained self-check responds to perturbation *of the question-and-answer representations* and ignores perturbation of the follow-up turn.
  - It is weakly, not mainly, sensitive to whether that perturbation actually changes the answer.
  - Calling it a "damage detector" overstates it. "A detector of disturbance to the processing of the question and answer, partially weighted by consequence" is accurate.

## Next
- **Train with patched shams as negatives.** The contrastive move that fixed the post-answer sham (M1h → M1i), applied to the position-matched sham: train on N-mid damage plus PatchMid shams (target = no change), and test on N-late vs PatchLate, held out.
  - If the report can learn to ignore upstream perturbation that doesn't reach the answer, and that transfers to a new site, it's monitoring consequences.
  - If PatchLate still moves it, the representations visible to the report don't carry "did this reach the answer" in a learnable, transferable form.
- **Gemma (M1k, running on the Mac)** tests the same rules, K4/K5 = J1/J2, on a different architecture.
