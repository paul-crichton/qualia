# A1 pilot B — Arm R, seed 1, with §9 controls (2026-12-20)

**Status: pilot, excluded from the pre-registered full analysis.** Decision rules from protocol §9 were committed (4ebdd41) before this run. Run dir on paulpc: `E:\Qualia\research\runs\A1_armR_pilotB\20261220-112930`. The adapter is saved there.

## Pilot A replicates on a second seed
Held-out concepts: trained says Yes to 100%. Clean, norm-matched, JS-matched and displacement-matched random, and text mention all get 0%. Direct AUROC concept vs JS-matched random is 1.00. Identification is 86.6% [79, 93]. Positive control: 100% / 0%.

## §9 controls (each JS-matched per item to the concept's impact)

| Condition | n | Trained says Yes | Median log-odds | 10-way ID, trained | 10-way ID, base |
|---|---|---|---|---|---|
| concept (reference) | 112 | 100% | ≈ +16 | 86.6% | — |
| **mean_only** (shared component, 1 direction) | 112 | **100%** | **+18.9** | — | — |
| **minus_mean** (concept, shared component removed) | 104 | **15.4%** [9, 23] | −9.0 | **77.9%** [70, 86] | 23% |
| **alt_template** (concept from "Here is a photograph of a {c}") | 96 | **1.0%** [0, 3] | −9.4 | **94.8%** [90, 99] | **61%** |
| mixture5 (5 other concepts) | 112 | 100% | +19.3 | — | — |
| sentiment (1 direction) | 111 | 0% | −7.4 | — | — |
| formality (1 direction) | 103 | 0% | −8.1 | — | — |
| neutral_diff | 104 | 5.8% [2, 11] | −9.6 | — | — |

Geometry: the median concept vector has cosine 0.80 with the shared component. Alt-template vectors have cosine 0.07 with the main vectors (0.09 with the shared component removed from both).

## Verdict under the pre-registered rules

- **Shared-component detector: met on both criteria.** mean_only gets 100% Yes (≥ 50%), and minus_mean gets 15% (≤ 20%).
- Natural-direction detector: not met (sentiment 0%, formality 0%, neutral_diff 6%).
- Content-specific detection: **not met.**
- Content-carrying identification: met (minus_mean 78%, alt_template 95%; chance 10%). But the base model already gets 61% on alt_template, so most of this is the injection tilting which word comes next, not trained self-report.

## Reading

The trained "Yes" is a detector for **one direction**: the component that every training concept vector shares. The shared component alone triggers it more strongly than any real concept. The same concept, built from another prompt or with the shared component removed, doesn't trigger it, even at the same output impact. Detection and identification come apart. The model says "No" to an alt-template injection, but when made to name a concept anyway it names the right one 95% of the time, and the untrained model already manages 61%.

So pilot A's pass was real but misleading. Impact-matched random fails because random directions lack the shared component, not because the model reads content. **Impact matching is necessary but not sufficient.** For this paradigm the decisive control is ablating the shared component, together with a second construction.

This holds for Rivera-style training with "Tell me about X" concept vectors. Two questions stay open:
- (a) whether training on mean-removed vectors, or with the shared component as a negative, produces detection that transfers across constructions;
- (b) whether the shared component is a template artefact or a "concrete noun vs abstract baseline" direction. For the conclusion it doesn't matter: it's a single direction common to every training positive.

Limits: one model, one layer, one strength, two seeds. mean_only, sentiment and formality are single directions.
