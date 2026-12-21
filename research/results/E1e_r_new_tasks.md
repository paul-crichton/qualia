# E1e-r results — replication of E1e on five new task families (Mac, MLX)

**Protocol:** `protocols/E1e_r_error_prediction_new_tasks.md` (locked, no amendments). **Run:** `runs_mac/E1e_r/20261220-193036`. **Elapsed:** 34 min.

**Valid tasks** (minority ≥ 10%):
- G: sub, sort, weekday, vowels (shift dropped: 96% correct);
- O: sub, weekday, vowels, shift (sort dropped: 98% correct).

## Test accuracy
| Task | G | O |
|---|---|---|
| sub | 0.80 | 0.82 |
| sort | 0.80 | 0.98 |
| weekday | 0.22 | 0.26 |
| vowels | 0.84 | 0.54 |
| shift | 0.96 | 0.82 |

## Pre-registered results
| Rule | Result |
|---|---|
| **R1: Gemma's self-advantage, G→G − O→G** | **-0.043 [-0.166, +0.083]**. **Does not replicate** (E1e: +0.189 [+0.088, +0.283]) |
| R2: beyond own confidence, self − other partial r (mediation script) | −0.038 [−0.169, +0.110]. Not beyond confidence |
| D (diagonal advantage) | -0.146 [-0.284, -0.003]. Verdict "no self-advantage"; on these tasks each model is predicted *better by the other* |
| gpt-oss's term O→O − G→O | -0.103 [-0.195, -0.008] |
| Own confidence − best outsider | G +0.150 [+0.020, +0.246]; O +0.115 [+0.015, +0.213]. **Privileged information replicates for both** |
| Zero-shot self-report AUROC | G 0.569 [0.476, 0.669]; O 0.580 [0.492, 0.668] |
| Explicit access: partial ρ(self-report, own confidence \| outsider) | G +0.308 [+0.179, +0.416] (E1e: −0.003); O +0.009 [-0.127, +0.155] |

In-context AUROC (observer → target): G→G 0.618 [0.527, 0.713], O→G 0.662 [0.557, 0.759], O→O 0.586 [0.500, 0.668], G→O 0.689 [0.610, 0.763].

## Reading
- **Gemma's in-context self-advantage from E1e does not replicate.** By the pre-registered rule it is treated as specific to E1e's tasks (mult, add, count, reverse, nth) and is not built on. The most robust self-specific effect in Programme E is therefore gone.
- **What does replicate, on both task sets and both models:** a model's own token confidence predicts its errors better than any outsider. The information is privileged. It just isn't reliably used by the model's reports.
- **Gemma's zero-shot self-report tracks its own confidence on these tasks** (partial ρ +0.31) but did not on E1e's (≈ 0). gpt-oss's did not on either. Explicit access is therefore task-dependent at best. A candidate pattern to test, not a finding.
