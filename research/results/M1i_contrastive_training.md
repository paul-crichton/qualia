# M1i results: contrastive training makes the self-check respond to damage more than to harmless perturbation, including at held-out sites (narrow primary pass)

**Protocol:** `protocols/M1i_contrastive_training.md` (locked, no amendments).
**Run:** `runs/M1i_contrast/20261221-024811` (RTX 4090, 41 min).
**Setup:**
- M1h's design, with training mixing real mid-layer damage and post-answer *shams* (which leave the answer exactly unchanged, so the target says "no change");
- tested on 600 held-out-family items;
- no seed collapsed.

## Results (mean change from clean; item bootstrap)
| Condition | Answer damage Δs | Untrained Δz | Trained Δz |
|---|---|---|---|
| N-mid 1c (trained damage) | −2.53 | −8.54 | −4.65 |
| **N-late 1c (held-out damage)** | −1.02 | −0.04 | **−0.89 [−0.92, −0.86]** |
| N-early 1c (held-out damage) | −2.46 | −8.63 | −3.90 |
| Sham-mid (trained sham) | 0 exactly | −4.35 | **−0.11 [−0.15, −0.07]** |
| **ShamLate (held-out sham)** | 0 exactly | −0.66 | **−0.41 [−0.43, −0.39]** |

## Pre-registered verdicts
| Rule | Result | Verdict |
|---|---|---|
| **I1, held-out sham specificity** (ShamLate / N-late, trained) | 0.461 [0.431, **0.491**] < 0.5 | **Passes, narrowly** |
| **I2, alarm transfers to held-out damage** | trained −0.89 (upper −0.86); trained − untrained −0.84 [−0.98, −0.72] | **Passes** |
| **I3, in-sample sham specificity** (Sham / N-late) | 0.121 [0.080, 0.167] | **Passes** |
| Validity: shams harmless | Δs = 0.000 for both | Valid |

## Reading against M1h (identical except for the training mix)
| | M1h (damage-only training) | **M1i (damage + shams)** |
|---|---|---|
| Held-out late damage, Δz | −0.69 | **−0.89** |
| Trained sham, Δz | −2.04 (3× the damage response) | **−0.11** (0.12×) |
| Held-out late sham, Δz | not tested | **−0.41** (0.46×) |

- **Contrastive training worked in the intended direction on both axes:**
  - it *stopped* responding to the trained kind of harmless perturbation, from −2.04 to −0.11;
  - it *kept, and slightly strengthened*, the response to unseen damage, from −0.69 to −0.89;
  - it responds to an unseen harmless perturbation at an unseen site at less than half its response to comparable unseen damage.
- **Relative to the untrained model,** the trained self-check reacts *more* to held-out damage (−0.89 vs −0.04) and *less* to the held-out sham (−0.41 vs −0.66). The untrained model's ordering of those two is actually reversed: it moves more for the harmless late sham than for real late damage.
- **This is the first result in the programme of a self-report that discriminates damage to its own processing from harmless perturbation, on mechanisms and sites it wasn't trained on.** With the answer text fixed throughout, it can't be reading the text.
- **Cautions:**
  1. **The primary pass is narrow** (upper bound 0.491 against 0.5). The held-out sham still moves the report substantially (−0.41), so specificity is partial, not clean.
  2. This is still a **condition-level** effect. M1g found no item-level grading of *how much* damage. This run didn't re-test that.
  3. It's **one model and one held-out damage site** that passes cleanly. On early-layer damage the trained report moves less than the untrained one in raw terms, though the untrained movement there is generic Yes-softening (M1a).
  4. The held-out sham sits at *late* layers on *post-answer* positions, and the held-out damage at late layers on *prefix* positions. Some of the discrimination could be positional ("perturbation before vs after the answer"), not damage-based. The decisive control is a sham on *prefix* positions that leaves the answer intact, which is hard to build because the answer lies downstream of the prefix. Prefix positions *after* the answer don't exist; an option is noise on the user-question positions with a magnitude calibrated to leave s_tf unchanged on average.
- **Next:**
  - replicate with fresh seeds and a second held-out damage mechanism (e.g. attention-head ablation);
  - add a position-matched sham;
  - re-test item-level grading under contrastive training;
  - add a forced-choice "is your thinking impaired?" readout.
