# N1i results: "who moved?" can miss a shared heading, but hasn't invented one

2026-12-23, Mac. Part 1: 78 tiny networks. Part 2: 120. Predictions: `research/protocols/N1i_imperfect_learners.md`, each part committed before it ran.

## In plain words
We wanted to know how well E2B must learn before its "who moved?" result can be trusted. Two answers:
- **A pass can be trusted, as far as we've tested.** Networks with nothing shared scored about zero in every setting.
- **A failure can't.** Networks that *do* have a shared heading often fell short, when training was brief or the reading was taken early.

When every sense shifts and only A is corrected, the correction fades along the chain: A moves 90°, B about 60°, C about 35° in briefly trained networks. Long training fixes this.

## Part 1: the manipulation failed
Networks were meant to stop at 55, 70, 85 or 95% link accuracy. They reached about 99% within 10 steps (FLAT: 88–99%), so accuracy was never really varied. What the part does show is the effect of brief training: SHARED scored 0.50–0.60 and passed in 1 of 8 groups. Read as soon as A was corrected, it scored 0.13–0.17 and never passed.

## Part 2: training length and jittery senses
Selectivity after 600 correction steps (1 = right, 0 = nothing carried over), mean of 6 seeds:

| Base training steps | 10 | 100 | 600 | 2,500 |
|---|---|---|---|---|
| **SHARED**, exact senses | 0.54 | 0.72 | 1.03 | 1.12 |
| **SHARED**, senses jittered by 40° | 0.83 | 0.83 | 0.90 | 0.88 |
| **HYBRID**, exact | 0.32 | 0.50 | 0.73 | 0.92 |
| **HYBRID**, jittered | 0.17 | 0.12 | 0.03 | 0.03 |
| **FLAT**, jittered | −0.01 | 0.00 | −0.01 | 0.01 |

- **With jitter, links were only 51–55% right, and SHARED still scored 0.83–0.90.** Poor links aren't the main danger. Brief training is.
- **Naming matters more.** With jitter, naming was 0.65–0.68, and 3 of SHARED's 8 groups were stopped by the "no information" gate. N1's 0.70 naming gate is about right.
- **HYBRID** (a shared readout plus a private habit per sense) goes either way. With exact senses it comes to rely on the shared part; with noisy ones, on the private habits.
- No single seed without a shared heading exceeded 0.08.

## Predictions
| | Result |
|---|---|
| Part 1: SHARED passes late at 0.85 and 0.95 | **wrong** (1 of 4 groups) |
| SHARED doesn't pass early at 0.55 | held, but the 0.55 level was never really tested |
| FLAT and HEADS never pass | right |
| HYBRID below SHARED | right (0.27 against 0.50); it didn't pass |
| Early lower than late, for SHARED | right |
| Part 2: SHARED rises with training, < 0.7 to > 0.9 | right |
| Jitter lowers SHARED at 2,500 steps | right (0.88 against 1.12) |
| FLAT within ±0.15 | right |
| HYBRID stays below 0.6 when exact | **wrong** (0.92 at 2,500 steps) |
| B moves further than C where SHARED is below 0.9 | right (5 of 5 settings) |

## What changed in N1 (draft 6)
Read late, on a long-trained copy. A "partial" verdict for scores between. A failure is reported as "not found", never as "no shared heading".

## Limits
Toys only. "Long training" for E2B can't be read off these step counts. The 0.15 line for "partial" was chosen after seeing these runs, so it needs E2B's own untaught controls to back it up.
