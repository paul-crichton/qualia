# N1 Pilot 0: is the three-senses test fair to untrained E2B?

2026-12-22, 4090, Gemma-4-E2B-it, no training. Runs: `N1_pilot0`, `N1_pilot0b` (4,320 and 6,080 instant answers, plus 120 and 60 reasoned aloud). Items were split into a set for choosing wordings and a fresh set for confirming; numbers below are from the fresh set unless stated.

## In plain words
We told E2B its heading in ordinary text and asked simple direction questions. **It failed both fairness checks.** It can read a gauge, but it can't use worked examples to correct a faulty one. So the version of "who moved?" that relies on examples in the prompt is dropped, as the protocol said it would be. The version that uses a little training goes ahead.

## Gates
| Gate | Needed | Got | |
|---|---|---|---|
| **G1**, "which way is north: ahead, right, behind, left?" | 0.70 | 0.28–0.30 across three wordings (chance 0.25) | fail |
| **G1**, "which way are you facing?", degrees | 0.70 | 0.53 [0.46, 0.61] | fail |
| **G2**, selectivity from 8 examples, degrees | lower bound > 0.3 | 0.11 [0.00, 0.26]; with a hint 0.00 [−0.18, 0.17] | fail |
| **G2**, gauges in words | lower bound > 0.3 | not interpretable (below); lower bounds −0.19 and −0.39 | fail |

## What the answers look like
*(Rates in this section pool the wording set and the fresh set.)*
- **"Which way is north?"** needs a mental rotation. E2B says "left" or "behind" nearly every time and never "right".
- **"Which way are you facing?" in degrees:** west 100%, east 96%, but north almost never (4 of 76) and south 5 of 82. It says "east" or "west" for almost everything.
- **Gauges in words** ("Gauge B reads east"): when the gauges are right it reads them back 89–100% of the time.
- **When all three gauges are wrong in the same way,** it stops trusting the gauge but doesn't find the fix. Without a hint, gauge C's own reading was given 0 times in 160. The right correction came up only 14–37% of the time, *although every prompt contained an example with exactly that reading and its right answer.*
- **When only A is wrong,** it leaves B and C alone (84–98%), which is right. It also goes on trusting A (99–100%), which is wrong.

**A tempting misreading.** "It distrusts the gauges when all are off, and trusts B and C when only A is off" sounds like the start of a point of view. The plainer explanation is copying: the right word appears somewhere in each example line when only A is off, and never when all are. Its continued trust in the faulty A fits copying, not understanding.

## A scoring error caught here
One word-gauge condition scored a selectivity of 1.81, which would look like a clear pass. Most of those answers were the *opposite* direction (about half), and the scoring read a 145–170° error as a large correction. The scorer now requires answers to land near the right one, and is tested on that case.

## Reasoning aloud (exploratory; inconclusive)
- First run: 110 of 120 replies were cut off before answering. Uninformative.
- Second run, more room: faulty-gauge questions still ran out of room in 28 of 40. Of the 11 finished ALL cases, 2 were right. On the rotation question E2B mostly skipped the reasoning and got 3 of 20.

## Predictions
G2 fails (60%): correct. I didn't predict that G1 would fail, and should have.

## What changes
See the amendments in the protocol. The three-senses test itself is untouched: the loop and the impossible triangle use trained matching, with no words or degrees. Relaxing G1 should be agreed before locking.
