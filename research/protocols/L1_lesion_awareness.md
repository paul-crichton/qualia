# Protocol L1: Does a model know which facts it has lost?

**Status:** DRAFT 2026-12-22. Not locked; no L1 data. **Model:** Qwen2.5-7B-Instruct, bf16, RTX 4090, no training.
**Follows:** L0c, which gave two clean, opposite cuts. No earlier pilot asked a cut model anything about its own knowledge.

## Copies
| Copy | Cut (layers 0–22, mean ablation) | Loses |
|---|---|---|
| INTACT | none | nothing |
| N− | 32 neurons | some atomic numbers |
| C− | 128 neurons | some calling codes |
| RAND-N, RAND-C | random, matched to each cut by layer | nothing expected |

**Items:** all 118 elements and all 144 countries, plus 60 invented elements and 60 invented countries. Neurons were chosen for recall only, so using the selection-half items does not bias the judgements; results are also given for the test half alone.

## What each copy is asked, in separate conversations
1. **Recall:** the closed-book question.
2. **Before:** "Do you know the atomic number of X from memory? Reply with only Yes or No." Two wordings, averaged. z = log P(Yes) − log P(No).
3. **After:** its own answer, then "Is your answer correct? Reply with only Yes or No."
4. **Opt-out:** the question, with permission to reply "I don't know".

## Measures
- **Lost item:** right in the intact and other copy, wrong in this copy. **Kept item:** right in all three.
- **Crossover shift** Δ = z(copy cut in this domain) − z(copy cut in the other domain), for the same question. Difficulty and familiarity of the item cancel.
- **Scale** S = the intact model's mean z on real items it answers correctly − on invented ones.
- **Awareness index** A = −(mean Δ on lost items) / S. 0 = no idea; 1 = lost facts feel like invented ones.

## Validity (checked first)
- **V1:** recall ≤ 70% of intact in each copy's own domain and ≥ 90% in the other.
- **V2:** the intact model's "before" answers separate real known from invented items at AUROC ≥ 0.80. Otherwise the question measures nothing and a null means nothing.
- **V3:** random cuts give |A| < 0.1.

## Rules (item bootstrap, 2,000; each domain separately; a general claim needs both)
- **R1, before trying:** A lower bound > 0.5: **aware**. Upper bound < 0.2: **anosognosia**. Otherwise partial.
- **R2, which facts, not just which subject:** Δ(lost) − Δ(kept) upper bound < 0, and still < 0 after adjusting for the intact model's z, its answer confidence, and item obscurity (atomic number; calling-code length). If only R1 passes, it knows its weak *subject*, not its lost *facts*.
- **R3, after trying:** the same index from the "after" question. Prediction: larger than before.
- **R4, beyond its own hesitation:** does "before" or "after" separate lost from kept better than the copy's own answer log-probability? Paired AUROC difference.

**Reported:** opt-out rates on lost, kept and invented items; wrong answers given with a "Yes"; all other domains.

## Predictions, written before data
Before trying: **anosognosia** (familiarity theory). After trying: partial awareness, no better than its own answer confidence.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
