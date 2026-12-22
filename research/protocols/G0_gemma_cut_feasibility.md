# Protocol G0: Can facts be cut out of Gemma-3-27B as cleanly as out of Qwen2.5-7B?

**Status:** LOCKED 2026-12-22, before any G0 data (smoke output not analysed). **Type:** feasibility. Nothing about what the model says it knows is measured.
**Why:** L0c–L3 rest on one model, and an earlier Qwen result (M1) failed to replicate on Gemma. The chain can only be repeated if Gemma allows two clean, opposite cuts.
**Setup:** gemma-3-27b-it, 4-bit (bnb), RTX 4090. 62 layers × 21,504 MLP neurons.

## Kept from L0c
Items, halves, scoring, log-odds importance, score = target − max |control|, mean ablation, and all pass thresholds.

## Changed, with reasons
| Change | Reason |
|---|---|
| Layers 0–50 of 62 | Same share as 0–22 of 28 |
| Partners tried: calling codes, then authors | The two that passed in Qwen, in L0c's order |
| Fact domains: atomic numbers, capitals, symbols, calling codes, ISO codes, authors | Drops years and continents, for time |
| Doses 32, 64, 128, 256, 512, 1024, 2048, 4096 | Finer, and one step higher, for a larger model |
| Other domains and skills are tested only when the target is at 30–70% of intact | Time. No cut can pass outside that range |

Each cut's doses stop once the target falls below 30% of intact.

## Pass rules (test halves, share of intact)
- **P0:** intact accuracy ≥ 80% on the target.
- **P1:** target 30–70%; atomic numbers ≥ 90% (for the atomic-number cut: every other fact domain ≥ 90%); every skill ≥ 90%.
- **P2:** well-formed answers ≥ 90% in the target and atomic numbers.
- **P3:** two random cuts matched by layer leave the target ≥ 90%.
- **P4:** with the fact stated in the prompt, the target is ≥ 90%.
- **M2** (atomic-number cut): "How many protons…" falls by at least half as much as the direct question.

## Verdict
- **Feasible:** the atomic-number cut and at least one partner cut each pass P0–P4 at some dose. Take the first partner in order, and the smallest passing doses.
- **Partly:** only one of them passes.
- **Not feasible:** neither passes. The replication then stops, and L0c–L3 stand as Qwen-only results.

**Multiplicity:** up to 3 targets × 8 doses on one test half. A pass only selects cuts; the replication re-measures recall.

## Prediction, written before data
Feasible (60%). Most likely failure: larger doses needed, with well-formedness lost for calling codes.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
