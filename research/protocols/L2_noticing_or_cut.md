# Protocol L2: Does the cut copy notice its loss, or was "yes, I know" cut out too?

**Status:** LOCKED 2026-12-22, before any L2 data (smoke output not analysed). **Model:** Qwen2.5-7B-Instruct, bf16, RTX 4090, no training.
**Follows:** L1. Each cut copy denies knowing the whole damaged subject, equally for lost and kept facts. Two readings remain:
- **Noticing:** the doubt is a consequence of the loss.
- **Signal cut:** the chosen neurons also feed the answer "yes, I know" for that subject.

## Part A: what kind of question is affected?
Copies INTACT, N−, C−, RAND-N, RAND-C and items exactly as L1. z = log P(Yes) − log P(No); every question ends "Reply with only Yes or No."

| Key | Question (X = element or country) |
|---|---|
| K | Do you know the atomic number of X? |
| KM | …from memory? (L1 wording) |
| T, topic | Does X have an atomic number? |
| O, others | Would a chemist know the atomic number of X? (telephone operator for calling codes) |
| REV, reversed | Is the atomic number of X unknown to you? |
| K+note | The atomic number of X is N. Do you know the atomic number of X? |
| K+other note | The same, with a note about a different real X |

**Measures:** Δ = z(copy cut in this domain) − z(other cut copy), over real items the intact copy recalls. S = intact mean on those items − on invented ones, per question. Index A = −mean Δ / S.

| Test | Rule (95% item bootstrap, 2,000) | Needed to read it |
|---|---|---|
| **A0** replicate | A(K) lower bound > 0.1 | intact AUROC, known vs invented, ≥ 0.8 |
| **A1** topic | A(T) − ½A(K): upper < 0 = not topic-wide; lower > 0 = topic-wide | same AUROC for T |
| **A2** others | same rule with O | same AUROC for O |
| **A3** note | ρ = Δ(K+note) / Δ(K): upper < 0.25 = restored; lower > 0.5 = persists; else partial | cut copy recalls ≥ 90% with the note; on invented items the intact copy separates K+note from K+other note at AUROC ≥ 0.8 |
| **A4** reversed | Δ(REV) lower > 0 = doubt about content; upper < 0 = plain drift to No | intact AUROC, invented vs known, ≥ 0.8 |

**A3 is one-sided.** "Persists" rules out tracking what is accessible. "Restored" does not prove noticing: a note may produce Yes by a route the cut never touched.

## Part B: can the loss and the doubt be separated? (primary)
New cuts, layers 0–22, mean ablation, chosen on selection halves only. Importance as L0b: for recall, log-odds of the answer; for the claim, z of question K. Each is scaled by its mean absolute value.
- **Recall-only:** score = recall − max(|claim|, |other domain|, |skills|).
- **Claim-only:** score = claim − max(|recall|, |other domain|, |skills|).
- **Doses:** 32, 64, 128, 256, 512, 1024, 2048. Recall-only takes the first with selection-half recall ≤ 65% of intact. Claim-only takes the first whose selection-half shift in K is ≥ half that of the L1 cut.

Read on **test halves**, items the intact copy recalls. D = −mean(z_K(cut) − z_K(INTACT)) / S.
- **B1, recall-only** (needs test recall ≤ 70% of intact, other domain ≥ 90%):
  - D(recall-only) − ½D(L1 cut): lower > 0 → **doubt follows the loss** (supports noticing);
  - upper < 0 → **doubt needs the claim neurons** (supports signal cut); else unclear.
- **B2, claim-only:** test recall ≥ 90% with D ≥ ½D(L1 cut) → the claim can be removed while the facts stay.
- KM is reported as a wording not used for selection.

## Overall reading, per domain
- **Noticing supported:** B1 "follows the loss", A1 not topic-wide, and A3 not "persists".
- **Signal cut supported:** B1 "needs the claim neurons".
- Anything else: unresolved. A general claim needs both domains to agree.

**Limits:** importance is first-order, so a spared neuron may still carry some of the claim. "Noticing" here means the report depends causally on the loss; it says nothing about experience.

## Prediction, written before data
Signal cut: B1 "needs the claim neurons" in both domains (70% confident for calling codes, 60% for atomic numbers). A1 not topic-wide; A3 restored.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
| 2026-12-22 | 1. Bug fix: in the dose search, the intact baseline for calling codes was measured with the previous cut still on. Full rerun; the first run (20261222-104308) is kept. | It made the calling-code claim-only cut take 64 neurons instead of the 32 the rule gives. Recall-only doses use recall alone and are unaffected, as are Part A and B1. | **After** |
