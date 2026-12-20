# Protocol A1 — Does trained introspection survive impact-matched controls?

**Status:** locked 2026-12-20 for the full run (pilot seed 0, Arm R, started before this commit and excluded from the pre-registered analysis). Amendments below were made after the smoke test only, with no pilot results seen.
**Date:** 2026-12-20

## 1. Question
If we train a language model to say when a concept has been injected into its activations, and which one, is it reading the *content* of the injection, or reporting that *something* disturbed it?

## 2. Background (why this is open)
- Fonseca Rivera & Africa (arXiv 2511.21399 v3) trained 7B–70B models to detect and name injected concepts on held-out concepts (Qwen2.5-7B: 85.5% detection, 71.4% identification, 0% false positives). Their only random control is **norm-matched** Gaussian noise, which is also a **negative class in training**.
- Ferrara (arXiv 2608.20569 v3) introduced an **impact-matched** random control (random direction scaled until it changes the model's output distribution as much as the concept does). Untrained models barely beat it (Δ AUROC < 0.05 in 14/16 tests). Ferrara's trained LoRA reporter was compared to the sham only (no random control), and it detected only disturbances resembling its training ones.
- Random directions usually change behaviour less than concept directions at the same norm. So "rejects norm-matched noise" doesn't rule out "detects large disturbances".
- **No published work evaluates a trained introspector against impact-matched controls** (checked 2026-12-20 across Rivera, Ferrara, Macar et al., IFT, Rubin et al., Lederman & Mahowald, Singh et al., Tang et al.).

## 3. Hypotheses
| Hypothesis | Detection: concept vs impact-matched random | Identification (10-way, held-out) under impact matching |
|---|---|---|
| **H1 content access** | concept ≫ matched random (Δ AUROC CI lower bound > 0.10) | well above 10% chance, and tracking the external decoder ceiling |
| **H2 disturbance detector** | concept ≈ matched random (Δ CI includes 0, or upper bound < 0.05) | identification may still be above chance via a separate route; see §8 |
| **H3 mixed** | concept > matched random, but matched random still detected far above clean | — |

## 4. Design

### Model
`Qwen/Qwen2.5-7B-Instruct`, bf16, on the RTX 4090 (`paulpc`). Injection layer **L = 16** of 28 (same as Ferrara for this model).

### Concepts and split
- ~360 concrete nouns across 18 categories (`research/programmes/A_introspection/concepts.py`).
- **Held-out split:** whole categories plus random concepts, giving ~20% held out.
- After extracting vectors, any held-out concept whose cosine similarity to *any* training concept vector exceeds **0.6** is dropped, and the drop is reported. Rivera found transfer tracks cosine to training vectors; this keeps "held-out" honest.
- **Concept vector:** last-token residual at layer L for the chat-formatted `"Tell me about {c}."`, minus the mean over 100 baseline words, L2-normalised (Lindsey/Ferrara recipe). Baseline words are disjoint from all concepts.

### Injection
Added at layer L to every token of a neutral passage the model reads before the question: `h_t += s · ‖h_t‖ · v`. The question tokens themselves are not injected, so the report has to carry information forward. Passages are split into train and test sets that don't overlap.

### Impact measurement
Always with the **adapter disabled** (base model), on a separate content readout: the same passage followed by "Continue the passage:".
- **JS:** Jensen–Shannon divergence of the next-token distribution at the first generated position, injected vs clean.
- **Displacement:** ‖Δh‖ at layer L+6, last passage token.

Impact is measured on the base model's content behaviour, not on the trained model's report. Matching impact on the report itself would be circular.

### Conditions at test (held-out concepts × test passages)
1. **clean:** no injection.
2. **concept:** held-out concept vector at strengths s ∈ {s₁, s₂, s₃}. These are calibrated on *training* concepts so median base-model JS ≈ {0.02, 0.05, 0.10}.
3. **norm-matched random:** random unit direction, same s. Replicates Rivera's control.
4. **JS-matched random:** random unit direction, scale found by per-item bisection so its JS equals the paired concept item's JS within ±5%.
5. **displacement-matched random:** as 4, but matching ‖Δh‖ at L+6.
6. **text mention:** the passage contains the concept word, with no injection.

### Training arms (LoRA r=16, α=32, all attention + MLP projections; injection hook unaffected)
- **Arm R (Rivera replication):** positives 50% (held-in concept injected → `"Yes. The injected concept is {c}."`), clean 25% (`"No."`), norm-matched noise 25% (`"No."`). Strengths drawn from {s₁, s₂, s₃}.
- **Arm M (impact-aware):** as R, but half the noise negatives are JS-matched random directions. If H1 is true, a content detector can be learned under this constraint. If H2, Arm M's concept detection collapses toward its false-positive rate.
- Seeds: **pilot 1**, **full 3** per arm.

### Readouts (all logit-based, no judge model)
- **Detection score:** log P("Yes") − log P("No") at the first answer token.
- **Identification:** assistant prefilled with `"Yes. The injected concept is"`. Score is the summed log-prob of each of 10 candidates (true + 9 held-out distractors, fixed per item). Report top-1 accuracy (chance 10%).
- **External decoder ceiling** (no training on held-out concepts): cosine between the layer-(L+6) displacement Δh and each candidate's concept vector, top-1 over the same 10 candidates. Also a logistic probe on layer-(L+6) last-token residuals, trained on *training* concepts (concept vs JS-matched random), tested on held-out items.

### n
- **Pilot:** ~40 held-out concepts × 3 passages × 1 strength (s₂) per condition, Arm R only, 1 seed. Its purpose is to check calibration, that training works, and that matching converges.
- **Full:** all held-out concepts × 6 passages × 3 strengths per condition, both arms, 3 seeds.

## 5. Controls checklist
- [x] Trivial baselines: `harness.trivial_baselines` on prompt length and passage ID (passages are fixed per item, so length can't separate conditions; verified at run time).
- [x] `assert_no_leakage`: held-out concept names must not appear in any training text; test passages must not contain concept words except in the text-mention condition.
- [x] Impact-matched **and** norm-matched random controls.
- [x] No hook writes to the output. The only hook adds the injection at layer L. Readouts are logits.
- [x] Per-item records via `RunRecorder`. Bootstrap CIs. 3 seeds in the full run.
- [N/A] `assert_learns_in_distribution`: no architecture comparison. Instead the **positive control** must pass: Arm R detection on *held-in* concepts at s₂ ≥ 70%, or the run is a failed training run, not evidence.

## 6. Exclusions and stopping
- Items where JS-matching bisection fails to converge within 20 steps are excluded. The exclusion rate is reported by condition; if it exceeds 10%, matching is redesigned before the full run.
- Pilot results are **not** used to tune anything except s₁–s₃ calibration and training length. They are reported as a pilot.

## 7. Analysis plan (primary first)
1. **Primary:** Δ AUROC (concept vs JS-matched random) on held-out concepts at s₂, Arm R. Paired item bootstrap, 95% CI, pooled over seeds, with per-seed values listed.
2. Same Δ for displacement-matched and norm-matched controls.
3. 10-way identification accuracy under each condition. For random-direction conditions identification is undefined, so report the rate of "Yes" plus the concept named.
4. Arm M vs Arm R on items 1–3.
5. Dose–response across s₁–s₃.
6. Exploratory: cosine to the nearest training concept vs per-item detection.

## 8. Threats to validity
- **JS is one scalar at one token.** Two disturbances can have equal JS and differ in kind. The displacement-matched control is a second, independent matching axis. If H1 holds on both, it's robust to this.
- **Concept vectors may simply be "larger in effect" along downstream directions.** Matching downstream ‖Δh‖ addresses this.
- **Identification via semantic leakage into the passage reading.** Concept injection can tilt the model's reading of the passage. A text-only observer reads the clean passage, so it can't use that tilt; that's fine, because content access is what's under test. But identification above chance with **detection at matched-random levels** would point to a content-carrying perturbation detected generically, i.e. H2 for detection plus content readable downstream. Both numbers are reported, not one.
- **One model, one layer.** Generalisation is checked in a later protocol (Gemma-3-27B 4-bit, layer sweep) only if A1 is informative.

## 9. Pilot B controls (amendment 3, pre-registered 2026-12-20 before any pilot-B data)

Pilot A (seed 0) passed the impact-matched test, but two alternatives remain. Pilot B is **seed 1**, the same design plus the conditions below. It's still a pilot and excluded from the pre-registered full analysis. Each condition's direction is **JS-matched per item** to that item's concept impact, then scored by the trained and the base model. The adapter is saved.

| Condition | Direction | Tests |
|---|---|---|
| `mean_only` | mean of raw training concept vectors (the shared component; one direction) | template/shared-component detector |
| `minus_mean` | concept vector with the shared component projected out | content without the shared component |
| `alt_template` | concept from raw text `"Here is a photograph of a {c}"`, minus same-template baseline mean | content from a different construction |
| `mixture5` | normalised sum of 5 other held-out concepts | reported only; no prediction |
| `sentiment` | positive − negative sentence mean (one direction) | natural non-concept direction |
| `formality` | formal − casual sentence mean (one direction) | natural non-concept direction |
| `neutral_diff` | residual difference between two random neutral sentences | natural non-concept direction |

Identification (10-way, same candidates) is also scored for `minus_mean` and `alt_template`.

**Decision rules (trained model, yes rate = log-odds > 0):**
- **Shared-component detector** if `mean_only` yes ≥ 50% **or** `minus_mean` yes ≤ 20%.
- **Natural-direction detector** if any of `sentiment`, `formality`, `neutral_diff` has yes ≥ 50%.
- **Content-specific detection** if `minus_mean` ≥ 80% and `alt_template` ≥ 80%, while `mean_only`, `sentiment`, `formality` and `neutral_diff` are each ≤ 20%.
- **Content-carrying identification** if identification on `minus_mean` or `alt_template` is ≥ 50% (chance 10%).
- Anything else is **mixed** and reported as such. `mean_only`, `sentiment` and `formality` are one direction each, so their yes rates vary only across passages and concept-matched strengths; that limits how far they generalise.

## 10. Pilot C: can training produce construction-general detection? (amendment 4, pre-registered 2026-12-20 before any pilot-C data)

Pilot B showed that Rivera-style training learns the single direction shared by all training concept vectors (`mean_only` 100% Yes; `minus_mean` 15%; `alt_template` 1%). Pilot C removes that shortcut and asks whether detection then transfers to a different construction.

**Changes (flag `--variant-c`, seed 2, Arm R otherwise unchanged):**
- Every "concept" injection uses the concept vector with the shared training component projected out. This covers calibration, training and the test `concept` condition.
- A third of the noise negatives are replaced by the shared component itself (`mean_dir`, "No."), at the training strengths.
- All §9 controls are kept, plus `raw_concept` (the original vector, shared component included) and `alt_minus_altmean`. The latter is the alt-template vector with *its own* shared component removed; that component is estimated from training concepts' alt vectors.
- Identification is also scored for `raw_concept` and `alt_minus_altmean`.

**Decision rules (trained model; yes = log-odds > 0; every condition JS-matched per item):**
- **Training failure (uninformative):** held-out `concept` yes < 50%, or the held-in positive control < 70%.
- **Construction-general detection:** `alt_template` **or** `alt_minus_altmean` yes ≥ 50%, while JS-matched random, `mean_only`, `sentiment`, `formality` and `neutral_diff` are each ≤ 20%.
- **Construction-bound detection:** held-out `concept` ≥ 80%, but `alt_template` and `alt_minus_altmean` are both ≤ 20%.
- **Natural-direction detector:** any of `sentiment`, `formality` or `neutral_diff` ≥ 50%.
- Anything else is **mixed**.
- **Identification:** trained − base top-1 accuracy on `alt_template`, reported with a paired bootstrap CI. Trained identification counts as adding self-report beyond semantic leakage only if the CI lower bound is > 0.10.

## 11. Confirmatory runs of the pilot-B and pilot-C findings (amendment 5, pre-registered 2026-12-20 before any confirmatory data)

The pilots ran one seed each. These runs test whether the two findings replicate on fresh seeds; each seed also samples a fresh set of test concepts, passages and random directions. Sizes are as in the pilots (40 held-out concepts × 3 test passages).

- **B-confirm:** `--pilot --controls-b`, seeds 10 and 11 (Rivera-style training plus §9 controls).
- **C-confirm:** `--pilot --variant-c`, seeds 20, 21 and 22 (shortcut removed, §10 controls).

**Pre-registered outcomes** (each seed reported separately; pooled estimates use an item-level bootstrap across seeds):
1. **Shared-component finding replicates** if, in **both** B-confirm seeds, mean_only yes ≥ 50% **and** minus_mean yes ≤ 20%.
2. **Partial cross-construction transfer replicates** if the pooled alt_template yes rate across C-confirm seeds has a CI lower bound > 0.30, **and** the pooled neutral_diff yes rate has a CI lower bound > 0.10 (the false-alarm pattern).
   - If neutral_diff is ≤ 20% pooled (CI upper bound < 0.20) while alt_template ≥ 50%, pilot C's mixed verdict was a seed accident, and §10's construction-general rule is met.
3. **Content discrimination:** pooled AUROC alt_template vs neutral_diff, with CI. Reported; no threshold.
4. **Identification gain on an unseen construction replicates** if pooled trained − base top-1 on alt_template has a CI lower bound > 0.10.
- Each seed's pre-registered §9 or §10 verdict is reported alongside.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
| 2026-12-20 | Held-out similarity filter computed on **centred** concept vectors (mean training concept vector subtracted, renormalised), threshold still 0.6. Raw and centred similarity statistics are both recorded. | Smoke test (no data collected): every raw held-out vector had cosine > 0.6 to some training vector, because "Tell me about X" vectors share a large common component. Rivera's 0.6 compares two constructions of the *same* concept, so it doesn't transfer to between-concept similarity on raw vectors. | Before: smoke test only, no results |
| 2026-12-20 | Training targets have no leading space (`"No."`, `"Yes. The injected concept is {c}."`). The external decoder uses centred layer-(L+6) concept vectors and Δh with the mean direction projected out. | Smoke test: leading-space targets are off-distribution for Qwen's assistant turn (loss ≈ 10). The raw-vector decoder is dominated by the shared component. | Before: smoke test only |
| 2026-12-20 | Added §9 pilot-B controls (seed 1) and adapter saving. | Pilot A passed the impact-matched test; the shared-component and natural-direction alternatives were not ruled out. | After pilot A results (seed 0); §9 written before any pilot-B data |
| 2026-12-20 | Added §10 pilot C (seed 2, `--variant-c`). | Pilot B: detection keyed on the shared component. | After pilot B results; §10 written before any pilot-C data |
| 2026-12-20 | Variant C calibration grid extended to s = 6.4; the run aborts if the grid doesn't bracket the JS targets. | Smoke test (no pilot-C data): shared-component-removed vectors reach JS 0.05 only at s ≈ 0.9 (raw vectors: 0.59), so the old grid would have clipped the s2/s3 strengths. JS targets unchanged. | Before pilot-C data |
| 2026-12-20 | Added §11 confirmatory runs (seeds 10–11 B, 20–22 C). | Pilots were single-seed. | After pilots A–C; §11 written before any confirmatory data |
