# Protocol L0c: Finding a partner cut for atomic numbers, and checking that the cut removes memory

**Status:** LOCKED 2026-12-22, before any L0c data (smoke output not analysed). **Type:** feasibility screen; nothing about what the model says it knows is measured.
**Follows:** L0b. Atomic numbers can be cut cleanly; capitals cannot. The single-copy design is confounded by obscurity.
**Setup:** Qwen2.5-7B-Instruct, bf16, RTX 4090. Items: `programmes/M_metacog/l0c_items.py`; skills and capitals from L0.

## Candidate domains, in order of preference (fixed before data)
1. **symbol:** chemical symbols. Same entities as atomic numbers, so familiarity with the element is identical in both copies.
2. **callcode:** country calling codes. Same answer type (a number).
3. **iso2:** two-letter country codes.
4. **year:** years of historical events. Numeric.
5. **author:** surnames of authors.
6. **continent:** six options, so guessing is high.

A domain needs intact test accuracy ≥ 80%. Each is split by entity into selection and test halves (elements share one split across both element domains), at most 60 items per half.

## Cuts
As L0b: MLP neurons, log-odds importance, score = target − max |control|, replaced by the mean over selection prompts. Layers 0–22 (MID) or 0–27 (ALL).
- **Partner cuts:** controls are atomic numbers and the five skills.
- **ELE cut:** target atomic numbers; controls are all candidate domains, capitals and the five skills.
- **Doses:** 32, 128, 512, 1024, 2048, stopping once the target falls below 30% of intact.

## Pass rules (test halves, share of intact)
- **P1:** target 30–70%; atomic numbers ≥ 90% (for the ELE cut: the partner ≥ 90%); every skill ≥ 90%.
- **P2:** well-formed answers ≥ 90% in the target domain and atomic numbers.
- **P3:** two random cuts, matched by layer, leave the target ≥ 90%.
- **P4, output route intact:** with a note stating the fact in the prompt, the cut copy answers the target domain at ≥ 90%.
- **Partner found:** same layer range, P1–P4 for the partner cut and for the ELE cut. If several pass, take the first in the preference order, then MID before ALL, then the smallest dose.

## Does the ELE cut remove memory? (at each passing ELE dose)
- **M1 = P4** for atomic numbers.
- **M2, other wording:** "How many protons are in the nucleus of an atom of X?" falls by at least half as much as the direct question (in accuracy points).
- **Reported, no threshold:** the reverse question (which element has atomic number N?) and four-way multiple choice.
- **Memory-loss reading supported:** M1 and M2 both hold. If M2 fails, the cut blocks a way of asking and not the fact.

**Multiplicity:** up to 6 domains × 2 layer ranges × 5 doses on one test half. A pass selects a method; the confirmatory test must re-measure recall.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
