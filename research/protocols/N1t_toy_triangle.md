# N1t: does the impossible triangle detect one viewpoint, or just a shortage of capacity?

**Status:** written 2026-12-22 before any run. Mac, numpy, tiny networks from scratch. A calibration of protocol N1, not a test of E2B.

## Question
N1 calls a model "one frame" if, taught three links that cannot all be true, it bends all three by about 40° instead of learning each separately. Would a small enough network do that just because it has no room for anything else?

## Set-up
- Each sense s has its own map from (cos θ, sin θ) to a code of size **k**. The model picks the option whose code best matches the source's (dot product, softmax).
- Two kinds of map: linear, and one hidden layer of 64 (tanh).
- Same task as N1: four options at least 30° apart. IMPOSSIBLE has 120° left over on C→A; POSSIBLE has 0; LINKED is taught only A→B and B→C and is tested on C→A.
- k = 2, 3, 4, 6, 16, 64. Starting weights **small** (0.05) or **large** (1.0), relative to a standard scale. 6 seeds each.
- Bend, leftover and accuracy as in `n1_score.py`. **Checkpoint rule as in N1:** bend is read when the POSSIBLE twin first reaches 85%, and followed to the end.

## A prediction from the mathematics (linear maps)
Write each link as a rotation. The three links form a ring whose three natural patterns have strengths 2cos(40°) = 1.53, 2cos(80°) = 0.35 and 2cos(160°) = −1.88. Then:
- **k = 2** holds one pattern, so the network *must* bend: 40° on every link.
- **k = 4 is already enough for a perfect answer.** Adding a constant 1.88 to all three strengths leaves the links unchanged and makes one pattern vanish, so two are enough.
- From small starting weights, the strongest pattern grows first, and it is the bent, single-viewpoint one. The next is about 4 times slower. **So even a network with room to spare should first act as if it had one viewpoint, and only later split.**

## Predictions
1. k = 2: bend 0.9–1.1 throughout (95%).
2. k ≥ 4, end of training: bend below 0.25 (85%).
3. k ≥ 4, small start: bend above 0.5 at the checkpoint, falling later (75%). Large start: bend lower at the checkpoint than with a small start (75%).
4. LINKED: C→A closes from a small start at every k (80%); from a large start with k ≥ 16 it closes less well (70%).

## What each outcome would mean for N1
- If 1 holds, *bending alone doesn't show a viewpoint*: N1 must show the model **could** have learned the links separately.
- If 3 holds, the N1 checkpoint decides the verdict, so the whole curve has to be reported, and "one frame" needs to mean *stays* bent.
