# N1 on the Mac: E2B can learn to match two new senses without harm to its other abilities, if trained gently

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

---
# Second run: practising its own original answers
2026-12-23. Learning rate 3e-4 again, but each step also included 6 ordinary questions answered as the original model did (120 questions from 7 families, none of them test questions). Code as of c119095. No predictions committed.

| | Unprotected | Protected |
|---|---|---|
| Link A→B, trained headings | 0.99 | **0.99** |
| Held-out headings | 0.99 | **0.93** |
| Sense A scrambled | 0.26 / 0.28 | 0.26 / 0.29 |
| Ordinary questions (30; 0.77 before) | 0.00 | **0.40** |
| – families it practised (12; 0.83 before) | | 0.50 |
| – families it didn't (18; 0.72 before) | | 0.33 |
| Steps | 450 | 350 |

- **The collapse is gone, the damage isn't.** It says "Paris" again, and sorts words correctly, but miscounts letters and gets binary wrong.
- **It still fails gate G4,** which needs 0.69 here (90% of 0.77).
- Families it practised fell as well, so the choice of practice questions isn't the whole story. The practice loss jumped to 1.24 at step 200, which suggests the training is unstable at this rate. Next: 1e-4, with 60 test questions.
- With 30 questions, 0.40 could be anything from about 0.23 to 0.59.

---
# Third run: a gentler learning rate works
2026-12-23. Learning rate 1e-4, everything else about the training as in the second run. 60 ordinary questions this time. Code as of c119095. No predictions committed.

| | 3e-4, protected | **1e-4, protected** |
|---|---|---|
| Link A→B, trained headings (192) | 0.99 | **1.00** |
| Held-out headings (192) | 0.93 | **1.00** |
| Sense A scrambled | 0.26 / 0.29 | 0.26 / 0.28 |
| Ordinary questions, before → after | 0.77 → 0.40 (30) | **0.73 → 0.75** (60) |
| – families it didn't practise | 0.72 → 0.33 | 0.66 → 0.69 |
| Steps | 350 | **200** |

- **Passes the gates for this one link:** links learned (G3), no collapse (G4).
- Gentler was also faster: 0.93 at step 100, against 0.61.
- Some single answers did change ("ukulele" backwards is now wrong in a different way), so the model isn't untouched. Overall accuracy is.
- One seed, one link, and the 4-bit Mac model. The 4090 uses the full-precision model, so Pilot 1 still makes its own comparison, which already includes this setting.

---
# Fourth run: two links at once
2026-12-23. A→B and B→C together, the same gentle recipe (1e-4, 6 practice questions a step). This is the training N1's LINKED copies need. **C→A, the untaught link, was not tested.** One seed, no predictions committed. A first launch crashed on a typo before training started.

| | A→B | B→C |
|---|---|---|
| Before training | 0.23 | 0.21 (step 1) |
| After 350 steps, trained headings (96 each) | 0.96 | 0.99 |
| Held-out headings (96 each) | 0.93 | 0.95 |

- Source signal scrambled: 0.29 / 0.26, chance.
- Ordinary questions (60): 0.73 → 0.72, which is 98% of the original score.
- **Passes gates G3 and G4** for this seed.
- Both links reached 0.85 by about step 250, against 100 for one link alone.
- About 7 s a step on the Mac, so 40 minutes to train a copy.
