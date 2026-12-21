# Protocol M1l: Can the self-check learn to ignore upstream perturbation that never reaches the answer, at a held-out site?

**Status:** LOCKED 2026-12-21, before any M1l data. **Hardware:** RTX 4090. **Model:** Qwen2.5-7B-Instruct, bf16, LoRA.
**Follows:** M1j. M1i's contrastively trained self-check responds to a position-matched patched sham at the held-out late site 60% as much as to real damage (J1 failed, 0.597). The alarm is mostly perturbation-sensitive.

## Change from M1j
**Patched mid-site shams become training negatives.** Each training example draws uniformly from {clean, N-mid 0.5c, N-mid 1c, Sham 0.5c, Sham 1c, **PatchMid 0.5c**, **PatchMid 1c**}.
- PatchMid is mid-layer noise on prefix positions, with the clean prefix residual restored at layer 15.
- Its target is computed as always from the same pass's s_tf, which under a patch equals the clean value, so the target says "no change".

Everything else as M1j:
- test conditions, including **PatchLate (held out: never trained)**;
- 600 held-out-family items, collapse rule, bootstrap;
- LoRA **seeds 9, 10, 11**;
- test noise offset 11,500,000 (patch conditions share draws with the matching damage condition).

## Rules (item bootstrap, 2,000)
- **L1 (primary):** trained Δz PatchLate / Δz N-late 1c, upper bound < 0.5 (held-out patched sham).
- **L2:** trained Δz N-late upper bound < 0 and trained − untrained upper bound < 0. The alarm for held-out damage must survive.
- **L4:** PatchMid / N-mid ratio upper bound < 0.5 (in-sample; expected to pass).
- **Secondary:** M1i's I1 and I3.
- **Validity:** max |Δs| < 0.01 for both patch conditions.

## Interpretation
- **L1 and L2 pass:** the report can learn to weight perturbation by whether it reaches the answer, and that generalises to a new site. Consequence monitoring that transfers.
- **L1 fails, L2 passes:** what it learns is site-specific. At the new site it still can't separate upstream perturbation from damage.
- **L2 fails:** suppressing patched shams killed the alarm. The two weren't separable in what the report reads.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
