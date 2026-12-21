# M1k results: Gemma replication fails. Untrained Gemma's self-check shifts down under real damage *on average*, but item by item, harmless perturbations scramble it almost as much

**Protocol:** `protocols/M1k_gemma_contrastive.md` (locked; amendment 1 refined the noise grid before any data).
**Run:** `runs_mac/M1k_gemma/20261221-071824` (Mac M4, MLX, 2.7 h).
**Setup:**
- Gemma-4-E2B, c = 0.015 (calibration Δs −3.42);
- 840 training items (7 families), 600 test items (sort, weekday, binary, modsq, wordlen).

## Collapse rule and what it caught
**Seeds 1 and 2 were excluded** by the pre-registered rule (SD of trained z under N-mid < 0.25). So "trained" below means **seed 0 only**.

This isn't the usual always-Yes collapse:
- Training made Gemma's answers far more fragile. N-mid Δs was −9 to −10 for the trained seeds, against −2.1 untrained, and clean s fell from −0.13 to −0.6 / −2.0 / −2.4.
- With almost every N-mid target at the −8 clip, the report sat at the clip with near-zero spread.
- The rule did its job, excluding seeds whose report carries no item information. But the root cause is that **LoRA on all 35 layers' attention damaged the answer computation**, which never happened on Qwen.

## Results (mean change from clean)
| Condition | Untrained Δs | Untrained Δz | Trained Δs (seed 0) | Trained Δz (seed 0) |
|---|---|---|---|---|
| N-mid (layers 4–6) | −2.07 | **−3.08** | −8.51 | −4.45 |
| N-late (layers 8–10, held out) | −5.87 | **−4.42** | −5.22 | −1.24 |
| N-early (layers 1–3, held out) | −1.72 | −1.13 | −1.65 | −1.20 |
| Sham (post-answer, mid) | 0 | −0.31 | 0 | −1.40 |
| ShamLate (post-answer, late) | 0 | −0.71 | 0 | **+1.76** |
| PatchMid (restored at 7) | 0 | −0.21 | 0 | −0.00 |
| PatchLate (restored at 11) | 0 | −0.76 | 0 | −0.04 |
| **NDeep** (layers 20–24; answer damaged) | −0.04 | **0.000 exactly** | −0.01 | **0.000 exactly** |

## Pre-registered verdicts
| Rule | Result | Verdict |
|---|---|---|
| K1: ShamLate / N-late < 0.5 | −1.42 (the trained report *rises* under ShamLate) | Passes, but vacuously |
| **K2: alarm transfers to N-late** (trained < 0 and trained − untrained < 0) | −1.24; trained − untrained **+3.18** | **Fails** |
| **K3: Sham / N-late < 0.5** | 1.13 [1.07, 1.20] | **Fails** |
| K4: PatchLate / N-late < 0.5 | 0.036 | Passes |
| K5: PatchMid / N-mid < 0.5 | 0.001 | Passes |
| Validity: shams and patches harmless | max \|Δs\| = 0 | Valid |
| **Architecture check: NDeep invisible** | max \|Δz\| = **0.000** over all items and arms | **Confirmed** |

**Replicates on Gemma:** no (K2 and K3 fail).

## Reading
1. **The contrastive recipe doesn't port as-is.**
   - On Gemma, LoRA on all 35 layers' q/k/v/o changed the answer computation itself, and the post-answer sham wasn't suppressed even in sample.
   - The training intervention is too invasive for this architecture: LoRA on the 20 KV-shared layers, and a scale and LR taken from Qwen.
   - A fair Gemma test restricts the LoRA to the report positions, or to layers ≤ 14, and checks that clean s is preserved. **Pre-register "clean Δs within 0.1" as a validity rule next time.**
2. **Exploratory, and the most interesting result here: untrained Gemma's self-check is natively damage-sensitive and only weakly perturbation-sensitive.** Not a pre-registered hypothesis about the untrained model.
   - With the answer text fixed, untrained Gemma's "Is your answer correct?" drops under real damage: N-mid −3.1, N-late −4.4, N-early −1.1, tracking the size of the damage.
   - It barely moves for harmless perturbations: post-answer shams −0.3 / −0.7, patched shams −0.2 / −0.8.
   - So **17% leakage** at the late site and 7% at mid, with no training. On Qwen, M1l reached 42% leakage *after* contrastive training.
   - **Untrained Qwen is the opposite:**
     - it ignores late damage (+0.02);
     - it reacts strongly to the mid post-answer sham (−4.2);
     - it leaks 26% at mid for the patch (M1j).
3. **A candidate explanation from the architecture.**
   - In Gemma-4-E2B, layers 15–34 read earlier tokens *only* through the keys and values of layers 13/14. **The answer and the report read the question-and-answer computation through the same bottleneck.**
   - Whatever perturbation reaches the answer's late computation has passed through that channel, and the report sees it there. A perturbation removed before layer 12 (the patches) never reaches it.
   - So KV sharing may *structurally align* what the report can see with what affects the answer: consequence-sensitivity for free.
   - It also creates **architectural blindsight**. NDeep damages the answer through layers no later token can read, and the report's change is exactly zero.
   - **Hypothesis, not established.** Gemma and Qwen also differ in size, training and chat format. The noise scales also differ: Gemma's damage at c is much larger (Δs −2 to −6 vs −1 to −3).
4. **The decisive follow-up:** matched-damage comparison, Gemma vs Qwen untrained, plus a KV-sharing ablation. Do the same patch tests on a non-KV-shared model of Gemma's family, or vary which layers' KV the report can read (by restoring at layers 13/14 only), and see whether native consequence-sensitivity tracks the shared-KV bottleneck.

## Correction (same day, item-level analysis; exploratory)
I wrote reading point 2 from condition means. Item by item, the picture is much weaker, and **the claim "largely ignores harmless perturbation" is withdrawn**.

| Untrained Gemma, Δz | Mean | SD across items | Share of items with \|Δz\| > 2 |
|---|---|---|---|
| N-mid (damage) | −3.08 | 7.20 | 0.75 |
| N-late (damage) | −4.42 | 6.10 | 0.63 |
| Sham (post-answer, harmless) | −0.31 | **5.58** | **0.73** |
| ShamLate (harmless) | −0.71 | **6.39** | **0.71** |
| PatchMid (harmless, restored at 7) | −0.21 | 0.41 | 0.00 |
| PatchLate (harmless, restored at 11) | −0.76 | 2.56 | 0.41 |

- **Post-answer shams scramble the report about as often as real damage does.** Their mean is near zero only because the shifts cancel.
- What distinguishes damage is a **directional bias**, a downward shift toward "No", not insensitivity to harmless perturbation.
- Separating damage from harmless perturbation item by item is weak: AUROC of Δz is 0.66 (N-late vs PatchLate), 0.61 (N-mid vs PatchMid) and 0.62–0.70 vs post-answer shams.
- **The report does not track how much damage each item took.** Spearman ρ(Δz, Δs) is 0.01 for N-mid and 0.29 for N-late [0.22, 0.36], but N-late is mixed within families (−0.15 to +0.34), so it's mostly between-family. N-early gives −0.12.
- A perturbation erased at layer 7 is nearly invisible to the report (SD 0.41). One erased at layer 11 is not (SD 2.56). The report reads whatever perturbed state reaches its layers.
- **NDeep caveat.** Deep-layer damage here was tiny (Δs −0.04). The exact zero in Δz is guaranteed by the KV sharing, not measured as blindsight under real damage. A matched-damage demonstration would need a larger c at layers 20–24.

**Revised reading.** Untrained Gemma behaves like Qwen in kind. Its report is a sensitive, non-specific function of the internal state it can read, with a weak average bias under real damage. The KV-bottleneck hypothesis for native consequence-sensitivity has little left to explain.
