# A1 confirmatory runs (§11): seeds 10–11 (pilot B design) and 20–22 (pilot C design)

**Protocol:** `protocols/A1_trained_introspection_impact_matched.md` §11, pre-registered before any confirmatory data.
**Model:** Qwen2.5-7B-Instruct with a LoRA reporter, on the RTX 4090.
**Runs:** `runs/A1_armR_pilotB/20261220-145241` (seed 10), `…-155408` (seed 11), `runs/A1_armR_pilotC/20261220-165542` (seed 20), `…-180721` (21), `…-191937` (22).

**Pooled statistics:**
- computed with the summaries' inclusion rule (main matching converged, and the control converged);
- item bootstrap, 10,000 resamples;
- file: `results/A1_confirmC_pooled.json`.

## Pre-registered outcomes
| § 11 rule | Result | Verdict |
|---|---|---|
| 1. Shared-component finding (both B seeds: mean_only ≥ 50%, minus_mean ≤ 20%) | seed 10: mean_only **100%**, minus_mean **15.4%**; seed 11: **100%**, **8.3%** | **Replicates** |
| 2. Partial transfer with false alarms (pooled alt_template lower bound > 0.30, neutral_diff lower bound > 0.10) | alt_template **55.4% [49.3, 61.1]**; neutral_diff **17.0% [12.7, 21.2]** | **Replicates** (pilot C's mixed verdict stands) |
| 2b. Seed accident? (neutral_diff upper bound < 0.20 with alt ≥ 50%) | upper bound 21.2% | Not met |
| 3. Content discrimination, AUROC alt_template vs neutral_diff | **0.77 [0.73, 0.81]** (pilot C: 0.64) | reported |
| 4. Identification gain on alt_template (trained − base top-1, lower bound > 0.10) | **+0.30 [+0.24, +0.36]** | **Replicates** |

## Per seed (pilot C design)
| Seed | n | alt_template yes | neutral_diff yes | formality yes | minus_mean yes | mean_only yes |
|---|---|---|---|---|---|---|
| 20 | 100 | 79.0% | 3.8% | 0% | 100% | 0% |
| 21 | 94 | **3.2%** | 23.2% | 0% | 97.1% | 0% |
| 22 | 104 | 79.8% | 24.5% | **77.0%** | 100% | 0% |
| (pilot, seed 2) | | 57.7% | 36% | | | |

## Reading
1. **Pilot B's shortcut replicates cleanly.** A Rivera-style reporter detects the shared component of concept vectors (mean_only: 100% "yes") and mostly not the concept itself.
2. **With the shortcut removed (pilot C design), the pooled pre-registered pattern replicates:**
   - partial transfer to a concept built from an unseen template;
   - false alarms on neutral directions;
   - real gains in *naming* the concept (+0.30 top-1).
3. **The pooled numbers hide a seed-fragile result.** Each seed is a different reporter:
   - **seed 20 transfers and doesn't false-alarm.** It would have met the construction-general rule on these two criteria;
   - **seed 21 doesn't transfer at all** (3%);
   - **seed 22 transfers but also says "yes" to a formality direction 77% of the time.**

   Which directions count as "an injected thought" depends on the training seed. The item-level bootstrap pools over that variance; with seed as the unit, alt_template ranges from 3% to 80%.
4. **What holds across all five seeds:** identification (naming *which* concept, given that one is there) generalises to the unseen template, gaining 0.24–0.31 over the base model in every pilot-C seed. **Detection** ("is something there?") is the part that doesn't generalise reliably.

**Bottom line for Programme A.** Trained introspective detection on Qwen-7B learns a seed-dependent boundary, not a stable "something was injected" sense. Content identification does generalise. This matches the 2026 literature (Lederman & Mahowald: access is content-agnostic and fragile; Macar et al.: detection is a distributed nonlinear circuit), and it supports the plan's move to interventional training (M1) and to confound-free tasks such as localisation and strength comparison.
