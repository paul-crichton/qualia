# N1w results: the draft "who moved?" test was invalid; a redesigned one works on toys

2026-12-22, Mac, 60 tiny networks, each corrected in 6 ways. Predictions: `research/protocols/N1w_toy_who_moved.md`, committed before the run (a77f625).

## In plain words
We planned to shift all three senses, correct the model, and see whether the uncorrected ones follow. The draft showed all three senses beside the right answer, so nothing was really uncorrected. **Every toy network passed, including one built from three unconnected habits.** In the new version only sense A ever comes with a right answer. Then only networks with one shared inner heading pass.

## Results
Verdicts from two groups of 3 seeds, after 600 correction steps. The two groups always agreed.

| Network | Shared heading? | Draft design | New design |
|---|---|---|---|
| **SHARED** (4 settings) | yes, built in | passes, 4 of 4 | **passes, 4 of 4** |
| **HEADS** (2 settings) | **no, by construction** | **passes, 2 of 2** | fails, 2 of 2 |
| **FLAT**, headings taught on all (2) | not built in | passes, 2 of 2 | fails, 2 of 2 |
| **FLAT**, headings taught on A only (2) | not built in | passes, 2 of 2 | stopped by the gate |

How far B and C moved in the new design (90° is right for ALL, 0° for ONE):

| Network | ALL: B, C | ONE: B, C | Selectivity |
|---|---|---|---|
| SHARED | 90–108° | −4 to 7° | 1.04–1.18 |
| HEADS | 0° | 0° | 0.00 |
| FLAT, taught on all | 8° | 7–11° | 0.00 |

Sense A moved by exactly 90° in every case, so the correction itself always worked. In the new design the right answers shown are *identical* in ALL and ONE. The only difference is whether A still agrees with B.

## Predictions: 5 of 5 right
1. HEADS passes the draft design. 2. HEADS fails the new one. 3. SHARED passes it. 4. FLAT mostly doesn't. 5. FLAT can't name from B or C when taught on A only (B 0.15–0.17, C 0.30; chance 0.25).

## Also learned
- **The loop test does tell networks apart after all.** FLAT learns both links perfectly and gets C→A at chance (0.24–0.29). My earlier toys (N1t) all had one map per sense, which gave the loop away. But HEADS closes the loop (0.99) without a shared heading for *naming*. So a closed loop shows shared matching, not one viewpoint.
- SHARED overshoots a little in ALL (up to 108°).

## What a pass would now mean for E2B
Its senses run through one inner heading, which it updates as a whole when only one sense is corrected, and only when the senses still agree. It would not show that anything is felt: SHARED is a few thousand numbers, and it passes.

## Limits
**Added 2026-12-23:** these networks were trained for 2,500 steps. After brief training, shared-heading networks often fail this test (`N1i_imperfect_learners.md`), so only a pass is informative.

Three kinds of network. Something without a shared heading that still passes may exist; I didn't find one. The verdict cut-offs were not tuned on these runs.
