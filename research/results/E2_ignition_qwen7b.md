# E2 results — ignition pilot, Qwen2.5-7B-Instruct (RTX 4090)

**Protocol:** `protocols/E2_ignition_pilot.md` (locked; 3 pre-data amendments). **Run:** `runs/E2_ignition/20261220-140713`. 40 concepts × 2 passages × 2 option orders × 3 arms (content, raw, random) × 20 strengths. **Elapsed:** 37 min.

## Pre-registered verdict: **graded (readout threshold)**, no ignition
| Measure | Median [95% CI] (n = 64 kept items) |
|---|---|
| Ignition index I (downstream gain G vs local signal, s* vs s*/r) | **0.02 [−0.04, 0.05]**; rule for ignition: ≥ 1 with lower bound > 0.5 |
| I_N (displacement norm instead of G) | −0.06 [−0.09, −0.03] |
| I_N, random arm at the same s | −0.05 [−0.06, −0.03] |
| Subliminal zone width (implicit shift > 1 nat before the choice flips) | 4.5 [3.5, 5.0] grid steps (×1.29 each, so ~3× in strength) |

Exclusions (pre-registered):
- 69 item-orders where the clean run already chose the concept;
- 17 with no choice of the concept at any strength;
- 10 with s* at the grid edge.

## What happened
- **Choice rate for the injected concept** (two-choice "which word is on your mind?"; chance ~0.47 with the clean picks included):
  - content arm: rises from 0.47 to a peak of **0.69** at s ≈ 0.5, then falls to 0 as the model breaks down;
  - random arm: flat (0.42–0.47), then falls;
  - raw arm: similar to content, peak 0.64.

  The injected content drives the report.
- **Aligned curves** (normalised to 1 at two steps above s*) rise smoothly through s*:
  - downstream gain G: 0.12 → 0.28 → 0.48 → **0.66 at s*** → 0.81 → 1.0;
  - local signal: 0.12 → 0.26 → 0.45 → **0.58 at s*** → 0.76 → 1.0.

  The two track each other. There is no step or nonlinear amplification of downstream availability at the strength where the report flips.
- **Available before reported:** the implicit concept-vs-foil log-odds move by > 1 nat about 3× below the strength at which the choice flips. In smoke tests with free recall, the concept was top-1 decodable downstream but **never** named at any strength.

## Reading
In this model and paradigm, report behaves like a **threshold read off a smoothly growing internal signal**. Nothing like the global-workspace "ignition" signature (a non-linear, self-amplifying jump in widespread availability at the threshold of report) shows up. The concept's availability inside the model rises in proportion to the injection, and the verbal report is a late, noisy readout of it.

**Limits:**
- the two-choice report is noisy (peak 69%), so s* is jittered by choice noise, which can only blur a jump, not create a smooth curve; with I ≈ 0.02 and a tight CI, a jump of the pre-registered size would still have shown;
- one model, one layer (16), one injection method;
- the injection over the whole prompt (amendment 2) also perturbs the question tokens.

A cleaner threshold paradigm would use a stronger, calibrated report, e.g. trained detection from A1, read at the item level. That is a natural follow-up: E2b, an ignition test using A1's trained reporter.
