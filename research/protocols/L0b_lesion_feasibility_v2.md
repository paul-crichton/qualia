# Protocol L0b: A cleaner cut (second lesion feasibility pilot)

**Status:** LOCKED 2026-12-22, before any L0b data. **Type:** feasibility pilot, no claim about self-knowledge.
**Follows:** L0, which failed: no CAP dose passed, and the crossover was not feasible.

## What L0 showed
1. Score = target − control used *signed* control importance, so neurons with large negative control importance ranked high. CAP at 32 neurons already cut atomic numbers to 0.61.
2. Chosen neurons concentrated in layers 25–27, and CAP answers turned to gibberish. Accuracy alone counted that as lost facts.

## Changes
- **Score:** target importance − max over control sets of |importance|, each normalised by its mean absolute value over neurons. Controls: the other fact domain and each of the five skills separately.
- **Layers:** ALL (0–27) or MID (0–22).
- **Ablation:** ZERO, or MEAN (activation replaced by its mean over the selection prompts).
- **Doses:** 32, 128, 512, 1024, 2048, 4096. Items, split, importance measure and skills as in L0.
- **Well-formed check:** an atomic-number answer is 1–3 digits; a capital answer is Latin letters, spaces, apostrophes, hyphens or full stops, at most 40 characters.

## Pass rules (test halves, as a share of the intact model)
- **G1:** target domain at 30–70%; other domain ≥ 90%; every skill ≥ 90%.
- **G2:** well-formed answers ≥ 90% in both fact domains.
- **G3:** two random lesions with the same per-layer counts, layers and ablation leave the target ≥ 90% (run only where G1 and G2 pass).
- **Crossover feasible:** one method (layers × ablation) with a passing dose for both CAP and ELE.

**Multiplicity:** four methods × six doses are tried on the same test half, so a pass chooses a method; it is not a confirmed effect size. The confirmatory test must re-measure recall. As in L0, nothing about what the model says it knows is measured.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
