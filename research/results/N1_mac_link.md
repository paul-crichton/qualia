# N1 on the Mac: E2B can learn to match two new senses, but only by wrecking itself (so far)

2026-12-23. Gemma-4-E2B-it, 4-bit, MLX, Mac M4. Feasibility only: one taught link (A→B), one seed. Nothing untaught was computed. No predictions were committed for this run. Code: `n1_mac_link.py` as of c4829df.

## In plain words
We gave E2B two senses it has never had and taught it which signal in one goes with which signal in the other. It went from guessing to about 99% right in 400 steps, including at headings it had never been shown. But it forgot everything else: asked anything at all, it answers "1111…".

## Results
| | Learning rate 3e-4 | Learning rate 1e-3 |
|---|---|---|
| Link A→B before training (chance 0.25) | 0.22 | 0.22 |
| After training, trained headings (192 items) | **0.99** | 0.29 |
| After training, held-out headings (192 items) | **0.99** | 0.28 |
| Same, with the A signal replaced by a random one | 0.26 / 0.28 | 0.29 / 0.28 |
| Always picks one option? | no (18–30% each) | yes, always the first |
| Ordinary questions, before → after (30 items) | **0.77 → 0.00** | 0.77 → 0.00 |
| Steps (16 items each) | 450, stopped at 0.97+ twice | 500 |

- **The answers depend on the signal.** Scrambling sense A returns it to chance.
- **It fills in the gaps.** Held-out headings were 30° wide gaps, so each was within 15° of one it had seen. This is interpolation, not a wider leap.
- **It learned suddenly:** at chance until step 200, then 0.79 by step 250.
- **The collapse is real,** checked by reading the answers. "What is the capital of France?" went from "Paris" to "111111111111".

## What it means
- N1's first worry, that the senses might be too foreign to learn at all, looks unfounded for one link.
- This copy fails gate G4 (ordinary questions ≥ 90% of original), so it can't be used for anything further. This run had none of N1's protection, where the model also practises its own original answers. That version is running next.
- Matching says nothing about whether there is a shared heading, or anything felt.

## Changed as a result
Pilot 1 had 1e-3 in three of its four settings. Now 3e-4, 1e-4, 3e-4 on the first 15 layers only, and 1e-3 once.
