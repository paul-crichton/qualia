# M1l results: training on patched shams makes the self-check partly consequence-sensitive at a held-out site (primary passes; specificity still partial)

**Protocol:** `protocols/M1l_patch_trained.md` (locked, no amendments).
**Run:** `runs/M1l_patchtrain/20261221-062844` (RTX 4090, 55 min).
**Setup:** M1j's design with PatchMid shams added to the training negatives; LoRA seeds 9–11 (none collapsed); 600 held-out-family items. The patched shams leave the answer exactly unchanged (max |Δs| = 0.000).

## Results (trained = mean over seeds 9–11; M1j shown for comparison, same tests, training without patch shams)
| Condition | Δs (trained) | Untrained Δz | M1j trained Δz | **M1l trained Δz** |
|---|---|---|---|---|
| N-mid 1c (trained damage) | −2.57 | −8.82 | −3.94 | −3.90 |
| PatchMid (now trained sham) | 0 | −2.52 | −0.36 | **−0.06** |
| N-late 1c (held-out damage) | −1.15 | +0.06 | −0.81 | **−0.86 [−0.89, −0.83]** |
| **PatchLate (held-out patched sham)** | 0 | +0.31 | −0.48 | **−0.36 [−0.39, −0.34]** |
| Sham (post-answer, mid; trained) | 0 | −4.52 | +0.24 | +0.31 |
| ShamLate (post-answer, late; held out) | 0 | −0.62 | −0.35 | −0.44 |

## Pre-registered verdicts
| Rule | M1j | **M1l** | Verdict |
|---|---|---|---|
| **L1 (primary):** PatchLate / N-late < 0.5 | 0.597 [0.579, 0.614] | **0.423 [0.405, 0.440]** | **Passes** |
| L2: held-out damage alarm survives | — | −0.86; trained − untrained −0.92 [−1.03, −0.80] | Passes |
| L4: PatchMid / N-mid < 0.5 | 0.092 | 0.015 [0.006, 0.024] | Passes |
| I1 (secondary): ShamLate / N-late < 0.5 | 0.426 | 0.511 [0.476, 0.547] | **Fails** (narrowly) |
| I3 (secondary): Sham / N-late < 0.5 | −0.30 | −0.36 | Passes |
| Validity | | max \|Δs\| = 0 | Valid |

## Reading
- **Training on "same perturbation, didn't reach the answer" examples works, and transfers to an unseen site, but only partly.**
  - The held-out patched sham's share of the damage response falls from 0.60 to 0.42. The alarm for unseen damage is intact (−0.86).
  - That's the first evidence that the self-check can be trained to weight *upstream perturbation by whether it reached the answer*, beyond the site it was trained on.
  - **Caution on the comparison:** M1j and M1l use different LoRA seeds as well as different training mixes, so the drop mixes both. The bootstrap intervals don't overlap, but they're item-level and don't include seed-to-seed variation. M1i's three replications varied by 0.36–0.46 on a comparable ratio.
- **But specificity is far from clean.** At the held-out site the trained report still moves −0.36 for a perturbation that provably didn't change the answer, 42% of its response to real damage. At the trained site the patched sham is almost fully suppressed (0.015).
  - Each new sham type is learned well in-sample and generalises only partially.
- **A trade-off appeared.** The held-out *post-answer* sham ratio rose from 0.36–0.46 (M1i, M1i-r, M1j) to 0.51 (I1 fails, narrowly). With more of the training budget spent on suppressing prefix perturbations, the post-answer suppression generalised slightly less. Small, and within the range a seed change could produce, but worth noting.
- **The cumulative picture from M1g through M1l (Qwen-7B):**
  - The verbal self-check can be trained to respond to internal disruption it never saw (new layers, new task families, answer text fixed).
  - It learns to ignore each kind of harmless perturbation it's shown. Ignoring *unseen* harmless perturbations generalises partially: about 35–60% leakage, depending on the kind.
  - It behaves like a learned, partly consequence-weighted disturbance detector. No sign yet that it reads "my answer is compromised" as a single abstract variable that transfers cleanly.

## Next
- Gemma replication (M1k, running on the Mac; K4/K5 are the untrained-patch versions of these rules).
- A held-out *mechanism* (not just a held-out site): e.g. multiplicative damping of the residual, with its patched version, under M1l's training. Tests whether "perturbation that reaches the answer" generalises beyond additive noise.
- Item-level grading under contrastive training (open since M1g).
