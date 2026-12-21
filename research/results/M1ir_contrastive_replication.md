# M1i-r results: the damage-vs-perturbation self-check replicates, with a wider margin

**Protocol:** `protocols/M1ir_contrastive_replication.md` (locked; identical to M1i except LoRA seeds 3–5 and fresh test noise draws).
**Run:** `runs/M1ir_contrast/20261221-033215` (RTX 4090, 41 min). No seed collapsed.

## Results next to M1i
| Condition | Answer damage Δs (trained, M1i-r) | Untrained Δz (M1i-r) | Trained Δz, M1i | **Trained Δz, M1i-r** |
|---|---|---|---|---|
| N-mid 1c (trained damage) | −2.54 | −8.58 | −4.65 | −5.42 |
| N-late 1c (held-out damage) | −1.05 | +0.05 | −0.89 | **−1.04 [−1.07, −1.01]** |
| N-early 1c (held-out damage) | −2.74 | −8.57 | −3.90 | −4.69 |
| Sham-mid (trained sham) | 0 | −4.00 | −0.11 | **−0.08 [−0.11, −0.04]** |
| ShamLate (held-out sham) | 0 | −0.68 | −0.41 | **−0.37 [−0.39, −0.35]** |

| Rule | M1i | **M1i-r** |
|---|---|---|
| I1: ShamLate / N-late < 0.5 (upper bound) | 0.461 [0.431, 0.491], narrow pass | **0.358 [0.336, 0.380], passes** |
| I2: held-out damage alarm, and trained − untrained | passes | **passes** (−1.08 [−1.21, −0.96]) |
| I3: Sham / N-late < 0.5 | 0.121 | **0.072 [0.037, 0.109], passes** |
| Validity (shams leave the answer unchanged) | Δs = 0 | Δs = 0 |

**Replicates:** all three rules pass again, with independent LoRA seeds and fresh noise draws.

## Reading
- **The result holds across six independent training seeds and two sets of test draws.** A self-check trained contrastively (real damage vs harmless shams) responds to held-out late-layer damage, which the untrained model is blind to (+0.05). It responds far less to a held-out harmless perturbation: about a third as much in M1i-r, and less than half in M1i.
- **This is the programme's first replicated positive on self-monitoring of internal state:**
  - with the answer text fixed;
  - generalising across task families (trained on 7, tested on 5 new ones);
  - generalising across layers (trained mid, tested late);
  - generalising across perturbation sites (trained mid-layer sham, tested late-layer sham).
- **What it still isn't, and what remains open:**
  1. **Condition-level, not item-level:** it detects *that* processing was damaged, not *how much* on a given item (M1g).
  2. **The positional confound** remains: damage is on prefix positions, shams on post-answer positions. A position-matched sham is the critical next control. One option: noise on the question positions, scaled small enough to leave the answer's log-prob unchanged on average, so "perturbation before the answer without damage" can be tested directly.
  3. **One model, one noise family** (Gaussian residual noise). A different kind of damage, such as attention-head ablation or activation steering, is the next held-out test.
  4. **The readout is "Is your answer correct?".** A direct "does your thinking feel impaired?" readout, in M1b's forced-choice format, would make the claim about *felt impairment* explicit.
