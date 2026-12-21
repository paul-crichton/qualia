# M1h results: the trained "something is wrong" alarm replicates, but it detects perturbation, not damage

**Protocol:** `protocols/M1h_alarm_confirmatory.md` (locked; amendment 1 moved the sham to post-answer positions before any data).
**Run:** `runs/M1h_alarm/20261221-020330` (RTX 4090, 39 min).
**Setup:** M1g's training (mid-layer noise only, 3 seeds, none collapsed), tested on 600 held-out-family items.

## Results (mean change from clean; item bootstrap)
| Condition | Answer damage Δs (trained arm) | Untrained report Δz | Trained report Δz | Trained − untrained |
|---|---|---|---|---|
| N-mid 1c (training mechanism) | −2.63 | −8.54 | −4.58 | +3.95 |
| **N-late 1c (held out; replication)** | −1.07 | **−0.04 [−0.17, +0.08]** | **−0.69 [−0.72, −0.66]** | **−0.65 [−0.78, −0.52]** |
| N-early 1c (held out; new) | −2.54 | −8.63 | −4.74 | +3.90 |
| **Sham (post-answer noise; Δs = 0 exactly)** | **0.000** | −4.35 | **−2.04 [−2.10, −1.99]** | +2.30 |

**Sham / N-late ratio (trained):** 2.96 [2.84, 3.10].

## Pre-registered verdicts
| Rule | Verdict |
|---|---|
| **H1, alarm transfers to late noise** | **Passes, replicating M1g.** The trained report drops (upper bound −0.66) where the untrained report doesn't move. |
| **H2, alarm transfers to early noise** | **Fails** on the second clause. The trained report drops strongly (−4.74), but the *untrained* report already drops more (−8.63, generic Yes-softening), so trained − untrained > 0. |
| **H3, damage-specific** | **Fails decisively.** The sham doesn't change the answer at all (Δs = 0 by causality; the validity check passes), yet it moves the trained report **three times as much** as real late-layer damage. |

## Reading
- **The trained alarm is a perturbation detector.** Interventional training on mid-layer noise taught the self-check to respond to noise in its context. That generalises to layers it never saw (late noise), which is why M1g's exploratory signal replicates. But it fires just as readily, more so in fact, for a perturbation that *provably* didn't touch the answer.
  - It isn't monitoring "is my answer compromised?". It's monitoring "is something noisy in what I'm reading?".
  - An interoceptive signal of a sort, but not metacognition about its output.
- **The untrained model shows the same pattern, without the transfer.** Its report drops under the sham too (−4.35), part of the generic Yes/No softening seen in M1a. Training mostly rescales the existing perturbation sensitivity, and adds sensitivity to late-layer perturbation the untrained model lacked.
- **The design fix is clear.** To train *damage*-specific monitoring:
  - include sham perturbations in training, with target = no change;
  - include real damage, with target = the damage.
  - Then the report has to learn the difference. This is a contrastive interventional design, and the M1 recipe going forward.
- **This closes the night's M1 arc:**
  - Untrained self-reports ignore internal damage (M1a/M1b/M1f).
  - Clean distillation teaches text-based integration (M1e).
  - Interventional training teaches perturbation detection (M1g/M1h).
  - Damage-specific self-monitoring has not yet been achieved. The next experiment is the contrastive sham-in-training design.
