# W1 results — attentional blink (Mac, MLX)

**Protocol:** `protocols/W1_attentional_blink.md` (locked; 1 pre-data amendment: semantic targets). **Runs:** `runs_mac/W1_blink_G/`, `runs_mac/W1_blink_O/`. The stream is 30 concrete nouns; the targets are two animal names at lags 1–13; 40 streams per lag; dual-target and single-target prompts.

## Pre-registered verdicts
- **Gemma-E2B: ceiling, uninformative.** T2|T1 ≥ 0.95 at every lag.
- **gpt-oss-20b: no blink.** Late − early T2|T1 = -0.021 [-0.052, +0.000]; single-target same contrast -0.058 [-0.108, -0.008].
- Lag-1 sparing is not applicable: there is no dip to be spared from.

## Per lag: T1 accuracy / T2|T1 / single-target T2 / order errors (of 40)
| Lag | Gemma | gpt-oss |
|---|---|---|
| 1 | 0.88 / 1.00 / 1.00 / 4 | 0.85 / 1.00 / 0.95 / 4 |
| 2 | 0.88 / 1.00 / 0.93 / 5 | 0.93 / 1.00 / 1.00 / 2 |
| 3 | 0.82 / 1.00 / 1.00 / 6 | 0.88 / 1.00 / 1.00 / 5 |
| 4 | 0.82 / 0.97 / 1.00 / 5 | 0.88 / 1.00 / 0.95 / 5 |
| 5 | 0.72 / 1.00 / 0.97 / 11 | 0.75 / 0.93 / 0.82 / 9 |
| 6 | 0.78 / 0.97 / 0.97 / 8 | 0.80 / 1.00 / 0.85 / 6 |
| 8 | 0.75 / 1.00 / 0.97 / 7 | 0.70 / 1.00 / 0.93 / 10 |
| 10 | 0.90 / 0.97 / 1.00 / 2 | 0.88 / 0.97 / 0.90 / 4 |
| 13 | 0.85 / 0.97 / 1.00 / 6 | 0.82 / 0.97 / 0.95 / 5 |

## Reading
Neither model shows the attentional blink. Once T1 is reported, the second target is almost never missed, at any lag. The models' errors are of a different kind: **order errors** (both animals found, reported in the wrong order).
- They make up nearly all T1 "misses".
- They are spread over lags 2–13, peaking around lags 5–8.
- In humans, order errors concentrate at lag 1, which is part of what lag-1 sparing is.

So whatever bottleneck makes humans miss T2 isn't present here. The transformer's weakness is in **binding identity to position**, not in access. That fits the architecture: all tokens are available at once, so there is no capacity-limited serial stage for T1 to occupy.

**Limits:** one paradigm; "lag" is token distance; Gemma at ceiling. A harder version (longer streams, more similar distractors) could still reveal a dip, but there is no hint of one in gpt-oss, which is off ceiling for single targets at lags 5–6.
