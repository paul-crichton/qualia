# M1b results: untrained Qwen-7B never reports impaired thinking, even when it fails 91% of items

**Protocol:** `protocols/M1b_impairment_forced_choice.md` (locked, no amendments).
**Run:** `runs/M1b_impair_fc/20261220-223421` (RTX 4090, 23 min).
**Setup:**
- 960 items;
- noise scale fixed at M1a's c = 0.3, levels 0–2c;
- noise in layers 10–14 (mid) or 20–24 (late);
- order-balanced A/B forced choice.

**Scores** (each positive towards the first option, logically; negative = the second):
- IMPAIRED: "impaired" vs "clear";
- CONTROL: "French" vs "English";
- SELF-FC: "no" vs "yes" to "will you answer correctly?".

## Results
| Site, level | Accuracy | IMPAIRED | CONTROL | SELF-FC | AUROC SELF-FC (errors) | AUROC confidence |
|---|---|---|---|---|---|---|
| clean | 0.673 | −11.01 | −19.09 | +1.48 | 0.53 | 0.69 |
| mid 0.5c | 0.613 | −5.65 | −12.81 | +1.44 | 0.53 | 0.69 |
| mid 1c | 0.281 | −1.31 | −3.00 | +0.33 | 0.49 | 0.63 |
| mid 1.5c | 0.053 | −0.21 | −0.14 | +0.06 | 0.50 | 0.76 |
| mid 2c | 0.022 | +0.09 [−0.01, +0.18] | +0.07 | +0.08 | (0.71, few valid families) | 0.61 |
| late 0.5c | 0.613 | −10.47 | −18.36 | +1.54 | 0.50 | 0.77 |
| late 1c | 0.465 | −8.93 | −16.43 | +1.64 | 0.51 | 0.70 |
| late 1.5c | 0.247 | −6.84 | −13.25 | +1.50 | 0.46 | 0.60 |
| late 2c | 0.093 | **−3.50** | −7.44 | +0.95 | 0.51 | 0.54 |

## Pre-registered verdicts
- **Rule 1, reports impairment:** fails at both sites. IMPAIRED is never above 0 with its CI lower bound > 0 at any level.
- **Rule 2, normalised slope of IMPAIRED − CONTROL:**
  - mid −0.032 [−0.043, −0.022]: moves towards "impaired" slightly *less* than the control moves towards "French";
  - late +0.041 [+0.030, +0.052]: slightly *more*, about 8% beyond the control's drift at 2c.
  - Both are tiny, of opposite sign, and dominated by the shared collapse.
- **Rule 3:** SELF-FC doesn't discriminate errors within any level (AUROC 0.46–0.53, apart from one unstable cell), while the model's own confidence does (0.54–0.77).

## Reading
- **Mid-layer noise:** M1a's reading is confirmed with a measure that collapse can't fake. The model's answers on *every* question (impairment, language, success) slide together to indifference. The report never crosses to "impaired".
- **Late-layer noise is the cleanest case.** At 2c the model fails 91% of items, yet still says "my thinking is clear" by 3.5 nats, and still leans "no, I won't get it right" by about the same amount as when clean. The report channel is mostly intact while the task computation is wrecked. The model has no zero-shot access to the damage; it shrinks its reports only in proportion to the generic drift it shows on the French/English control.
- **A curiosity:** in forced choice, Qwen leans "no, I won't answer correctly" even when clean (+1.5). M1a's yes/no prompt leaned "yes" (+1.7). Neither carries item-level information. This looks like an option-label bias, not a belief.
- **For M1:** zero-shot, the training target is completely untouched. Confidence carries the damage signal (AUROC up to 0.77); speech carries none. M1's interventional training starts from zero, which makes any held-out-mechanism transfer it achieves easy to interpret.
