# N1w: does "who moved?" need a shared viewpoint to pass?

**Status:** written 2026-12-22 before any run. Mac, numpy, tiny networks from scratch. A calibration of N1's test T4, not a test of E2B.

## The worry
N1 draft 4 corrects the model with examples that show **all three signals and the right answer**. When all three have shifted, B and C are themselves in view of the right answer. A network with three unconnected habits would then be retrained on B and C directly, and would pass.

## Two designs
Signals shift by +90°. In ALL, every sense shifts; in ONE, only A; in NONE, nothing. Afterwards B and C are asked for a heading, each alone.

| | What is taught during correction |
|---|---|
| **Draft design** | all three signals together + the right heading |
| **New design** | **A alone** + the right heading (identical in ALL and ONE), plus matching items A→B and B→C *with no headings*, which show whether A still agrees with B (ALL) or not (ONE) |

In the new design B and C are never shown with a right heading. If one internal frame serves all senses, the answer is forced: in ALL they must move, in ONE they must not.

## Networks
| | Matching | Naming a heading |
|---|---|---|
| **SHARED** | one code per sense | read from the same code |
| **FLAT** | one general network, pairs treated however it likes | the same general network |
| **HEADS** | one code per sense | three separate networks, one per sense. **No shared frame for naming, by construction: a fair test must fail it** |

Headings are first taught on A only, or on all three. HEADS needs all three. Two sizes, 6 seeds each. Correction is read after 10, 30, 100, 300 and 600 steps. Scoring as in `n1_score.py`, with verdicts from groups of 3 seeds.

## Predictions
1. Draft design: HEADS **passes** by step 600 (85%). If so, the draft design is invalid.
2. New design: HEADS does not pass, selectivity below 0.25 (95%).
3. New design: SHARED passes by step 600 (80%).
4. New design: FLAT doesn't pass in most settings (65%).
5. With headings taught on A only, FLAT can't name from B or C before any correction (70%), so it is stopped by the gate.

## What would make the new design usable
HEADS fails, SHARED passes, and no network without a shared frame passes.
