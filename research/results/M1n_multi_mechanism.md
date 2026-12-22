# M1n results: training on several damage types transfers to some unseen types, not all. Pre-registered "general monitor" verdict: **fails**

**Protocol:** `protocols/M1n_multi_mechanism.md` (locked; amendment 1 refined the steering grid before data).
**Run:** `runs/M1n_multimech/20261221-085350` (RTX 4090, 4.4 h). Qwen2.5-7B-Instruct, 4 folds × 2 seeds, no collapsed seeds, 600 test items.
**Calibrated strengths:** noise 0.3 (fixed), damp 0.19, ablate 0.8, steer 0.15. Steering overshot in calibration (Δs −4.28; −3.33 on test).

## Pre-registered verdicts (each row: the mechanism that arm never saw)
| Held out | Transfer index T (N1: lower > 0.5) | Patch ratio (N2: upper < 0.5) | Post ratio (N2: upper < 0.5) | N1 | N2 |
|---|---|---|---|---|---|
| noise | 1.196 [1.114, 1.283] | 0.010 [0.001, 0.018] | 0.037 [0.028, 0.046] | Pass | Pass |
| steer | 0.836 [0.771, 0.908] | −0.031 [−0.050, −0.015] | −0.039 [−0.057, −0.023] | Pass | Pass |
| damp | 0.658 [0.612, 0.708] | −0.036 [−0.043, −0.030] | **0.650 [0.623, 0.679]** | Pass | **Fail** |
| ablate | **0.286 [0.253, 0.323]** | 0.224 [0.192, 0.259] | −0.290 [−0.361, −0.223] | **Fail** | Pass |

- **Primary: false.** N1 passes in 3 of 4 folds, but N2 had to pass in each of those and fails for damping.
- **Validity:** max |Δs| = 0 in every patched and post condition.

## Item-level check (exploratory; added because condition means misled us in M1k)
AUROC of Δz for telling real damage from its harmless twin, on the held-out mechanism (two seeds):

| Held out | vs patched: untrained → trained | vs post-answer: untrained → trained |
|---|---|---|
| noise | 0.85 → 1.00 / 0.99 | 0.77 → 1.00 / 0.99 |
| steer | 0.79 → 0.97 / 0.95 | 0.78 → 0.97 / 0.94 |
| damp | 0.98 → 0.98 / 0.99 | 0.55 → 0.62 / 0.80 |
| ablate | 0.68 → 0.69 / 0.73 | 0.50 → 0.90 / 0.75 |

- The separation for noise and steering is real item by item, unlike M1k's.
- **The report does not grade damage.** Within family, mean ρ(Δz, Δs) is 0.00 to 0.14 in every trained arm. It says "disrupted", not "how badly".

## Reading
1. **Diversity helps, between relatives.** Noise and steering both add a vector to the residual stream, and each was in training when the other was held out. Those are the two clean passes. The two unlike mechanisms each fail one rule. This is weaker than mechanism-general monitoring.
2. **M1m's failure recurs at the late site.** Held-out damping at layers 20–24 gives T_late 0.063 and Δz −0.21 despite Δs −2.45. Transfer for damping holds only at the mid site.
3. **What's learned is best described as "the state I read downstream is still disrupted".** The patched twin is clean from the restore layer up, so a detector of propagated disruption passes that test without representing consequences for the answer. The flat within-condition ρ fits this.
4. **This closes the injected-damage line.** It ends with a bounded positive (near-perfect separation on related unseen mechanisms) and a clear limit (unlike mechanisms, late site, no grading).
