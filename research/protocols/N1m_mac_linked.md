# N1m: the loop and "who moved?" on the Mac

**Status:** DRAFT 1, 2026-12-23. **Not locked.** A smaller N1 (`N1_compass_sense.md`, draft 6) that the Mac can do without the 4090. No untaught link has been tested on any E2B copy.

## Questions
1. **Loop (R1):** taught A→B and B→C, does E2B know C→A?
2. **Meaning spreads (R3):** taught direction words on A only, can it name headings from B and C?
3. **Who moved? (R4):** after only A is corrected, do B and C follow when everything shifted, and stay put when only A did?

The impossible triangle is left for the 4090. It needs about 6,000 steps a copy, roughly 12 hours each here.

## Setup
- 4-bit Gemma-4-E2B-it, MLX. Rate 1e-4, 16 matching items and 6 ordinary practice questions a step, as in `research/results/N1_mac_link.md`.
- Copies: LINKED × 3 and UNLINKED × 3 (A→A, B→B, C→C), all new seeds. The pilot copy isn't used.
- **Stage 1:** 400 steps on links. Test C→A (and A→C, B→A, C→B). Then 150 steps with words on A mixed in. Test naming on A, B and C.
- **Stage 2, LINKED only:** the "who moved?" correction, 400 steps each for ALL and ONE. NONE only if ALL or ONE behaves oddly.
- 240 items per test.

## Rules
Gates G3–G5 and verdicts R1, R3 and R4 exactly as in N1 draft 6, including "a failure is reported as *not found*". A copy that misses G3 gets 200 more steps once, then counts as failed.

**Known weakness:** toy networks needed long training before a real shared heading showed fully in "who moved?". 400 steps is short, so *partial* or *not found* is likelier here than on the 4090. Correction may also be read earlier than the 20× rule asks; if so, that is stated beside the verdict.

## Predictions
- **R1 closes 60%**, partial 20%, does not 20%.
- **R3 yes 60%.**
- **R4** moves only when it should 20%, partial 35%, no selective carry-over 35%, other 10%.

## What it can't show
Whether anything is felt. A closed loop shows shared matching; tiny networks do it too.

## Time, from the measured 7 s a step
Stage 1 about 8 hours, with the first loop answer in about an hour. Stage 2 about 6 hours more.
