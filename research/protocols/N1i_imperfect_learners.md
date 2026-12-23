# N1i: does "who moved?" still work when the links are badly learned?

**Status:** written 2026-12-23 before any run. Mac, numpy, tiny networks. A calibration of N1's test T4, not a test of E2B.

## The worry
The N1w toys learned their links almost perfectly. E2B may not. N1 asks for 85% on taught links and 70% on naming from B and C, but those numbers were guesses. It also doesn't say **when** to read the test during correction.

## Design
As N1w's new design (A alone gets right headings; matching items carry no headings), "big" size, headings taught on all three senses. ALL and ONE only.
- **Base training stops when link accuracy first reaches 0.55, 0.70, 0.85 or 0.95** (chance 0.25; checked every 10 steps on 600 items).
- Correction is read after 0, 3, 10, 30, 100, 300 and 600 steps.
- 6 seeds each, verdicts from groups of 3.

| Network | Shared heading for naming? |
|---|---|
| SHARED | yes |
| **HYBRID** (new) | partly: a shared readout **plus** a private habit for each sense, added together. Probably the most realistic |
| FLAT | not built in |
| HEADS (at 0.70 only, as a control) | none; B and C can't move by construction |

## Two ways to read the test
- **Early:** the first reading where A has moved 90 ± 20° in both ALL and ONE.
- **Late:** after 600 steps.

## Predictions
1. SHARED passes late at 0.85 and 0.95 (85%).
2. SHARED does **not** pass early at 0.55 (60%): a real shared heading would be missed.
3. FLAT and HEADS never pass, at any accuracy or reading (80%).
4. HYBRID's late selectivity at 0.95 is lower than SHARED's (70%). Whether it passes: 50%.
5. For SHARED, early selectivity is lower than late (65%).

## What it will change
The link-accuracy gate G3 and the naming gate become the lowest levels where SHARED passes and FLAT and HEADS don't. The reading rule is whichever of early and late separates them better; if equal, early, because it needs less training.

---
# Part 2: training length and jittery senses
**Written 2026-12-23, after part 1 and before part 2 runs.**

**Why:** part 1's manipulation failed. Networks reached ~1.00 link accuracy within 10 steps, so the accuracy levels never differed. But SHARED, trained that briefly, got only 0.50–0.60 selectivity (N1w, 2,500 steps: 1.04–1.18). ONE was right (B, C ≈ 0°); in ALL the correction faded along the chain (A 90°, B ~60°, C ~35°).

**Design:** base training 10, 100, 600 or 2,500 steps. Signals exact, or each one **jittered by 40° (s.d.)** every time it is shown, in training, correction and testing, so accuracy is truly limited. SHARED and HYBRID with both; FLAT with jitter only. 6 seeds. Everything else as in part 1, read at 600 correction steps.

## Predictions
1. SHARED, exact: selectivity rises with base training, below 0.7 at 10 steps and above 0.9 at 2,500 (85%).
2. SHARED at 2,500 steps: jitter lowers selectivity (60%).
3. FLAT stays within ±0.15 everywhere (85%).
4. HYBRID, exact, stays below 0.6 even at 2,500 steps (60%).
5. In ALL, B moves further than C in every SHARED cell with selectivity below 0.9 (80%).
