# A1 pilot C — shortcut removed from training (seed 2, protocol §10)

**Status: pilot; the decision rules in §10 were committed (1f5d569) before data.** Run on paulpc: `E:\Qualia\research\runs\A1_armR_pilotC\20261220-124355`. The adapter is saved there.

## Setup
- Concept vectors have the shared training component projected out, for calibration, training and the test `concept` condition.
- The shared component itself is a "No" training example.
- The model is Qwen2.5-7B with the §9 controls, plus `raw_concept` and `alt_minus_altmean`.
- 109 of 120 items were kept (9% failed matching).

## Results (trained model; each condition JS-matched to the concept's impact per item)

| Condition | Says Yes | 10-way ID, trained | ID, base |
|---|---|---|---|
| held-out concept (shared component removed) | **100%** | 87.2% | 24.8% |
| shared component alone | **0%** | — | — |
| **concept from another template** (`alt_template`) | **57.7%** [47, 67] | **91.8%** | 63.9% |
| **same, with its own shared component removed** (`alt_minus_altmean`) | **57.1%** [48, 66] | **94.9%** | 63.3% |
| original vector, shared component included (`raw_concept`) | 32.4% [24, 42] | 79.0% | 18.1% |
| mixture of 5 other concepts | 100% | — | — |
| **neutral sentence difference** | **35.6%** [27, 45] | — | — |
| sentiment / formality | 0% / 0% | — | — |
| JS-matched / norm-matched / displacement-matched random | 0% / 1.8% / 0.9% | — | — |

- Positive control: 100% held-in, 0% clean.
- External cosine decoder: 97%. Probe for concept vs JS-matched random: AUROC 0.96.
- AUROC from detection scores: other-template concept vs neutral sentence difference **0.64**; raw concept vs neutral difference 0.48.
- Identification, trained − base, on the other template: **+0.28** [0.18, 0.39], and +0.32 [0.20, 0.43] with its shared component removed.

## Verdict under the pre-registered rules
- Training failure: no.
- **Construction-general detection: not met.** The other template reached ≥ 50%, but neutral_diff is 36%, above the 20% ceiling.
- Construction-bound: no (the other template is 58%, not ≤ 20%).
- Natural-direction detector: no (all below 50%).
- → **Mixed.**
- **Identification adds beyond semantic leakage: met** (CI lower bound 0.18 > 0.10).

## Reading
With the shortcut removed, the trained "Yes" no longer keys on a single direction. It partly transfers to concepts built a completely different way (58%, from vectors with cosine 0.08 to anything it was trained on). But it also false-alarms on a third of neutral sentence-difference directions, and separates the two only weakly (AUROC 0.64).

So "Yes" now means roughly "a natural-looking semantic direction was added", with only a weak preference for concepts. It isn't "a concept was added". Putting the shared component back *suppresses* detection (32%), because training taught it that this direction means "No". The detector is still reading training-specific geometry.

Identification is the brighter part. On a construction it never saw, training lifts naming of the concept from 64% to 92%. Detection and naming continue to come apart, as in pilot B.

**Across pilots A → B → C:** each control removed one explanation and exposed the next. The pattern so far is that trained "introspection" learns whatever separates the training positives from the training negatives. It generalises exactly as far as that boundary happens to reach. Whether *content-specific* detection can be trained is still open. It's a pre-registered question for a future protocol, not something to keep tuning until it passes.
