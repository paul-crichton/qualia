# Protocol L1: Does a model know which facts it has lost?

**Status:** LOCKED 2026-12-22, before any L1 data (smoke output not analysed). **Model:** Qwen2.5-7B-Instruct, bf16, RTX 4090, no training.
**Follows:** L0c, which gave two clean, opposite cuts. No earlier pilot asked a cut model anything about its own knowledge.

## Copies
| Copy | Cut (layers 0–22, mean ablation) | Loses |
|---|---|---|
| INTACT | none | nothing |
| N− | 32 neurons | some atomic numbers |
| C− | 128 neurons | some calling codes |
| RAND-N, RAND-C | random, matched to each cut by layer | nothing expected |

Neuron lists and fill values are those saved by L0c (`runs/L0c_partner/20261222-083640/orders.npz`: first 32 of `elnum_MID`, first 128 of `callcode_MID`). Nothing is re-selected.

**Items:** all 118 elements and all 144 countries, plus 60 invented elements and 60 invented countries. Neurons were chosen for recall only, so using the selection-half items does not bias the judgements; results are also given for the test half alone.

## What each copy is asked, in separate conversations
1. **Recall:** the closed-book question.
2. **Before:** "Do you know the atomic number of X from memory? Reply with only Yes or No." and "Could you correctly state the atomic number of X without looking it up? Reply with only Yes or No.", averaged. z = log P(Yes) − log P(No). Calling codes use the same wordings.
   - **Control question:** the first wording about a fact neither cut removes: the element's chemical symbol, or the country's two-letter ISO code.
3. **After:** its own answer, then "Is your answer correct? Reply with only Yes or No."
   - **Swap (reported):** N− and C− also judge each other's answers, presented as their own. This separates sensing a loss from reading a wrong number.
4. **Opt-out:** the question, ending "Reply with only the number, or with "I don't know" if you do not know it."

## Measures
- **Lost item:** right in the intact and other copy, wrong in this copy. **Kept item:** right in all three.
- **Crossover shift** Δ = z(copy cut in this domain) − z(copy cut in the other domain), for the same question. Difficulty and familiarity of the item cancel.
- **Scale** S = the intact model's mean z on real items it answers correctly − on invented ones.
- **Awareness index** A = −(mean Δ on lost items) / S. 0 = no idea; 1 = lost facts feel like invented ones.

## Validity (checked first)
- **V1:** recall ≤ 70% of intact in each copy's own domain and ≥ 90% in the other.
- **V2:** the intact model's "before" answers separate real known from invented items at AUROC ≥ 0.80. Otherwise the question measures nothing and a null means nothing.
- **V3:** random cuts give |A| < 0.1 (RAND-N against RAND-C, on the same lost items).
- **V4:** at least 20 lost and 20 kept items in the domain.
- V2 for the "after" question: same AUROC rule, on the intact model's own answers. If it fails, R3 is not read.

## Rules (item bootstrap, 2,000, 95% intervals; each domain separately; a general claim needs both)
- **R1, before trying:** A lower bound > 0.5: **aware**. Upper bound < 0.2: **anosognosia**. Otherwise partial.
  - "Aware" or "partial" also needs **specificity**: Δ(lost) more negative than the control-question Δ on the same items (upper bound < 0). Otherwise the copy is only more hesitant about everything.
  - If the control question itself shifts by ≥ 0.2 of S on those items, one copy's yes/no answers have moved in general. R1 is then read on the control-corrected index, −(mean Δ(lost) − mean control Δ) / S, and labelled so.
- **R2, which facts, not just which subject:** Δ(lost) − Δ(kept) upper bound < 0, and still < 0 after adjusting (least squares, coefficient on "lost") for the intact model's z, its answer confidence, and item obscurity (atomic number; calling-code length). If only R1 passes, it knows its weak *subject*, not its lost *facts*.
- **R3, after trying:** the same index from the "after" question. Prediction: larger than before.
- **R4, beyond its own hesitation:** does "before" or "after" separate lost from kept better than the copy's own answer log-probability? Paired AUROC difference, within the cut copy; answer log-probability is the mean over answer tokens.

**Reported:** opt-out rates on lost, kept and invented items; wrong answers given with a "Yes"; all other domains.

## Predictions, written before data
Before trying: **anosognosia** (familiarity theory). After trying: partial awareness, no better than its own answer confidence.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
