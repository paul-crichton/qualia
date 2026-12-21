# M1m results: the trained alarm does not transfer to a new damage mechanism (multiplicative damping); training suppressed the model's own reaction to it

**Protocol:** `protocols/M1m_heldout_mechanism.md` (locked; amendment 1 refined the damping grid before any data).
**Run:** `runs/M1m_mechanism/20261221-073347` (RTX 4090, 64 min).
**Setup:**
- M1l's training (additive-noise damage plus post-answer and patched shams, mid site); LoRA seeds 12–14, none collapsed.
- **Held-out mechanism:** the late-site prefix residual multiplied by λ at each of layers 20–24. The calibration rule chose λ = 0.7 (untrained calibration Δs −1.39).

## Results (trained = mean over seeds 12–14)
| Condition | Untrained Δs | Untrained Δz | Trained Δs | Trained Δz |
|---|---|---|---|---|
| N-late 1c (held-out site, trained mechanism) | −1.38 | +0.02 | −1.13 | **−0.83 [−0.86, −0.80]** |
| PatchLate | 0 | +0.21 | 0 | −0.40 |
| **DampLate (held-out mechanism)** | −2.42 | **−5.06** | **−4.41** | **−0.46 [−0.49, −0.44]** |
| PatchDampLate | 0 | −1.93 | 0 | +0.06 |

## Pre-registered verdicts
| Rule | Result | Verdict |
|---|---|---|
| **M1 (primary):** trained Δz DampLate < 0 **and** trained − untrained < 0 | −0.46 (upper −0.44) but trained − untrained **+4.59 [+4.40, +4.79]** | **Fails** |
| M2: PatchDampLate / DampLate < 0.5 | −0.13 | Passes (trivially: the trained report barely moves for either) |
| L1 (secondary; M1l replication): PatchLate / N-late < 0.5 | 0.482 [0.464, 0.498] | Passes, narrowly (M1l 0.423) |
| I1 (secondary): ShamLate / N-late < 0.5 | 0.526 [0.493, 0.559] | Fails (as in M1l) |
| Validity | max \|Δs\| = 0 for all patches | Valid |

## Item-level grading (secondary, no threshold): Spearman ρ(Δz, Δs) over items
| Condition | Untrained | Trained |
|---|---|---|
| N-late | +0.02 | +0.01 [−0.08, +0.09] |
| N-mid (trained mechanism) | −0.05 | +0.15 [+0.07, +0.23] |
| DampLate | +0.19 | **+0.44 [+0.37, +0.51]** |

## Reading
- **The alarm is mechanism-specific.**
  - Under damping, the trained model's answers are damaged *more* than under the held-out noise (Δs −4.4 vs −1.1). Its self-check moves *less* (−0.46 vs −0.83).
  - Per unit of answer damage, the self-check is roughly 7× less sensitive to the unseen mechanism than to the unseen site.
- **Training made it worse than untrained, on this mechanism.** The untrained model's Yes/No drops strongly under damping (−5.06), the generic answer-softening seen with mid- and early-layer noise since M1a. Training on additive noise and shams removed that generic reaction, replacing it with sensitivity tuned to *additive noise*.
  - The trained check has learned what additive noise looks like, not what damage looks like.
- **Item-level grading appears for damping (+0.44),** the first sizeable item-level relationship in the M1 series (M1g found none). Within damping, items whose answer suffered more get a larger drop.
  - Because the condition-level response is tiny, this is grading *within* a mostly suppressed signal.
  - λ sits near a cliff where some items' answers collapse (Δs varies widely), and collapsed items may simply have degenerate representations that shift any readout. Exploratory; don't build on it without a dedicated test.
- **The cumulative M1 picture on Qwen (M1g–M1m):** interventional training gives a self-check that
  - transfers across task families and layers, with the answer text fixed;
  - learns to ignore each harmless perturbation it's trained against, partially generalising to unseen ones (leakage 35–60%);
  - **does not** transfer to a new kind of damage.
  - It's a learned detector of a specific perturbation signature, partly consequence-weighted. Not a general "my processing is compromised" monitor.

## What would be needed next
**Training across several damage mechanisms** (additive noise, damping, head ablation, activation steering) with held-out *mechanisms* at test. That's the obvious test of whether a general monitor can be induced at all. Either the signature-specific detector is all the report's readable state supports, or mechanism diversity in training is what's missing.
