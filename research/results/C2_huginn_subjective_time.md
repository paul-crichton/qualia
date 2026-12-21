# C2 results: does Huginn's effort self-report track hidden recurrence depth?

**Protocol:** `protocols/C2_huginn_subjective_time.md` (locked; amendment 1, made before any data).
**Run:** `runs/C2_huginn_time/20261220-204146` (RTX 4090, fp32).
**Design:**
- 40 prompts (20 reasoning, 20 control);
- prefix depth K ∈ {4, 8, 16, 32};
- the report question always at 32 steps on the same cache (latest-m4);
- the cache check passed 4/4, with log-odds within 0.02 nats of a full forward.

## Pre-registered results
| Measure | Result |
|---|---|
| **Positive control**: effort score at K = 32, reasoning − control | **+0.18 [+0.08, +0.29]**. The effort question is content-sensitive |
| **Primary**: Δβ = slope(effort) − slope(neutral) on log₂ K | **−0.023 [−0.048, +0.002]** |
| Beyond content quality (scores residualised on final-state cosine) | +0.005 [−0.020, +0.029] |
| Slope of effort / of neutral | +0.036 [+0.022, +0.051] / +0.059 [+0.034, +0.085] |
| Δβ by group | control −0.038 [−0.074, −0.002]; reasoning −0.009 [−0.041, +0.023] |
| **Verdict** | **No depth sensitivity** (the positive control passed, so the probe is not insensitive) |

## Mean scores by depth (log P(Yes) − log P(No))
| K | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| effort | 0.095 | 0.178 | 0.203 | 0.207 |
| neutral | −0.386 | −0.201 | −0.192 | −0.191 |
| effort − neutral | 0.480 | 0.379 | 0.395 | 0.398 |
| prefix final-state cosine to K = 64 | 0.730 | 0.941 | 0.996 | 0.999 |

## Reading
- **The depth manipulation is real but small in the representation.** At K = 4 the prompt's final state is far from converged (cosine 0.73); by K = 16 it is essentially settled.
- **"Did you have to think hard?" responds to content but not to hidden depth.**
  - Reasoning prompts are rated harder than descriptive ones.
  - Processing the *same* prompt with 4 vs 32 recurrence steps moves the effort answer no more than it moves "Is water wet?". Both drift slightly towards "Yes" as K rises: a generic bias shift.
  - The small effort-minus-neutral dip from K = 4 to K = 8 disappears once scores are adjusted for how converged the state is.
  - So whatever tiny K-dependence exists rides on content quality, not on a sense of the process.
- **Interpretation:** depth is not reported, at least through a base model's Yes/No channel, even though C1 showed the trajectory carries depth signatures (a contracting spiral, still moving at step 64 on reasoning prompts). Another instance of Programme E's pattern: information about the model's own processing exists internally and does not reach its report.
- **Consequence for the plan.** M3 (Huginn modal monitor) becomes the question "can a trained monitor read depth that the native report ignores?". The cross-hardware replication on the Mac is not needed for a null.

**Limits:**
- one model, one seed, 40 prompts;
- Yes/No log-odds from a base model are a weak report channel, though the positive control shows they carry content;
- one cache semantics (latest-m4).
