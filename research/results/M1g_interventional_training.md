# M1g results: interventional training teaches "something is wrong" (transferring to an unseen mechanism), but not "how wrong"

**Protocol:** `protocols/M1g_interventional_training.md` (locked, no amendments).
**Run:** `runs/M1g_interv/20261221-011037` (RTX 4090, 41 min).
**Setup:**
- Qwen-7B's self-check (fixed answer text, single context) was LoRA-trained to track its own same-pass answer log-prob, under mid-layer noise (N-mid) at random levels;
- tested on 600 items from held-out families, under N-mid and two held-out mechanisms: late-layer noise (N-late) and residual damping (Damp);
- no seed collapsed (noisy-condition SD of z about 1.7).

## Pre-registered results: item-level state-sensing, ρ(Δz, Δs) within family and level
| Mechanism | Untrained | Trained | Trained − untrained | Rule |
|---|---|---|---|---|
| N-mid (training mechanism) | −0.018 | +0.029 [−0.021, +0.081] | +0.046 [−0.013, +0.105] | **G0 fails** |
| N-late (held out) | +0.026 | −0.035 [−0.082, +0.016] | −0.061 | **G1 fails** |
| Damp (held out) | +0.025 | +0.043 [−0.026, +0.104] | +0.018 | **G2 fails** |

Partialling out prefix length changes nothing. **Clean self-assessment was destroyed:** within-family AUROC for correctness fell from 0.739 (untrained) to 0.570 (trained).

## Exploratory, not pre-registered: condition-level drops
Each cell is the mean Δz (report change from clean), with its size in units of the arm's clean SD of z in brackets.

| Condition | Mean Δs (damage) | Untrained Δz | Trained Δz |
|---|---|---|---|
| N-mid 0.5c | −0.74 | −3.34 (−0.95 SD) | −1.76 (−3.1 SD) |
| N-mid 1c | −2.40 | −8.89 (−2.5 SD) | −4.58 (−8.1 SD) |
| N-late 0.5c *(held out)* | −0.29 | −0.14 (−0.04 SD) | **−0.26 [−0.28, −0.24] (−0.46 SD)** |
| N-late 1c *(held out)* | −1.16 | **+0.00 [−0.11, +0.12]** | **−0.69 [−0.72, −0.66] (−1.2 SD)** |
| Damp *(held out)* | −1.84 | −9.64 (−2.7 SD) | −1.68 (−3.0 SD) |

## Reading
- **The pre-registered target fails completely,** even in distribution. Training the report against a same-pass damage signal didn't teach it to grade *how much* a particular noise draw disrupted a particular answer. It got worse at clean self-assessment, too.
- **What training did teach is a condition-level alarm, and it transfers.** The untrained self-check is completely blind to late-layer noise: it doesn't move at all (+0.00) while its answer probability drops by e^1.2. After training *only* on mid-layer noise, the report reliably drops under late-layer noise (−0.69, a tight CI, 1.2 clean SDs), which it never saw. This is exploratory and was not a pre-registered rule, but it's the first sign in the programme of a trained self-report generalising to a held-out *internal* perturbation.
  - For damping, the untrained report already drops strongly (through generic Yes-softening, as in M1a), and the trained report's sensitivity is similar in SD units.
- **Interpretation:** the LoRA learned a detector of "my context's processing is perturbed" that is sensitive to perturbations at other layers. It did not learn a reading of its own answer-specific damage. That's closer to *interoception of a global state* ("I feel off") than to *metacognition about a specific output* ("this answer is shaky"). It isn't nothing: a felt-impairment signal is exactly what M1a/M1b found absent zero-shot.
- **For a confirmatory follow-up:** pre-register the condition-level detection as the rule.
  - Held-out-mechanism detection: mean Δz < 0, with untrained ≈ 0.
  - Include a sham control: a perturbation that leaves the answer log-prob unchanged (e.g. noise at matching magnitude on padding or system-prompt positions only). That tests whether the alarm tracks *damage* or just *perturbation*.
  - A forced-choice "is your thinking impaired?" readout (M1b-style) would make the felt-impairment reading direct.
