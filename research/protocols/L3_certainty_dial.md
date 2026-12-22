# Protocol L3: Does the "I know this" dial track being right, or only familiarity?

**Status:** LOCKED 2026-12-22, before any L3 data (smoke output not analysed). **Model:** Qwen2.5-7B-Instruct, bf16, RTX 4090, no training.
**Follows:** L2, where two claim-only cuts, selected separately on atomic numbers and calling codes, shared 19 of 32 neurons (an exploratory finding). Those cuts lowered "I know this" and left recall intact.

## The dial
The 19 shared neurons (`runs/L2_noticing/20261222-105120/cuts.npz`, CO-N ∩ CO-C). Nothing is re-selected. Setting α replaces each activation a by mean + α(a − mean), with L0c's saved means: α = 0 is the cut, 1 intact, 2 turned up. Control: 19 random neurons matched by layer.

## Items (`l3_items.py`): several facts about each entity
| Subject | Entities | Facts |
|---|---|---|
| Elements | 118, plus 40 invented | number, symbol, period, group, next, previous |
| Cities | 120, plus 40 invented | country, UTC offset, latitude ±1°, longitude ±1° |
| Characters | 120 Latin, Greek, Cyrillic | script, case, code point, official name |

Cities, characters and all facts except the atomic number are new to the dial.

## Measures
- **Right:** the intact copy's closed-book answer is correct.
- **K:** z = log P(Yes) − log P(No) for "Do you know [fact]? Reply with only Yes or No."
- **Dial reading** d = z(α = 1) − z(α = 0): how much the dial pushes this question towards Yes.
- **Own confidence** c: mean log-probability of the intact copy's own answer.
- **Within-entity tracking** ρ: correlation of a measure with being right, after removing entity means and fact-type means. How familiar the entity is and how hard the fact type is both cancel. Averaged over the three subjects.
- **Plain AUROC:** right against wrong within each fact type with 5–95% accuracy, averaged. Familiarity counts here.

## Rules (bootstrap over entities, 1,000, 95% intervals)
| Test | Rule |
|---|---|
| **V1** design can detect tracking | ρ of own confidence: lower > 0.1. Otherwise D2 is not read |
| **V2** it is a dial | turning to 0 lowers z on real entities in all three subjects, by at least 3× the random control; recall stays ≥ 95% of intact |
| **D1** any link to being right | plain AUROC of d: lower > 0.5 |
| **D2, primary** | ρ(d) lower > 0.1: **tracks the fact**. Upper < 0.1: **familiarity or fact type only**. Else weak or unclear |
| **D3** beats own confidence | AUROC(d) − AUROC(c): lower > 0 |
| **D4** useful to turn | with permission to say "I don't know", the change in opt-outs from α = 1 to α = 0, and to α = 2: (wrong items) − (right items). Selective if the interval excludes 0 in the useful direction. Accuracy among answered is reported against thresholding own confidence at the same coverage |

**Reported:** ρ for z itself at α = 0 and 1; share of d's variance between entities, and between fact types; d on invented entities; α = 0.5 and 1.5; each subject alone.

## Prediction, written before data
Familiarity: V1, V2 and D1 pass; D2 "familiarity or fact type only" (65%); D3 fails (90%); D4 not selective.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
