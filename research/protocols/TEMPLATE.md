# Protocol <ID> — <short title>

**Status:** draft | locked (commit `<hash>`) | pilot run | full run | reported
**Owner:** · **Date locked:**

> Lock this file (commit it) **before** the run it governs. Runs record its hash. Changes after
> locking go in the **Amendments** section with a date and reason, never by editing above it.

## 1. Question
One sentence a non-specialist can follow.

## 2. Hypotheses and what each predicts
| Hypothesis | Predicted result on the primary metric | Predicted result on controls |
|---|---|---|
| H1 | | |
| H2 | | |

## 3. Primary metric and decision rule
- Metric, unit, and the exact comparison (e.g. paired bootstrap ΔAUROC, concept − matched control).
- Decision rule fixed in advance (e.g. "H1 supported if the 95% CI lower bound > 0.05").

## 4. Design
- Model(s), revision, precision.
- Data: source, generation, split rule, sizes. **Nothing used for any choice touches the test split.**
- Conditions (including every control).
- n per condition, seeds, and why that n is enough (power or CI width).

## 5. Controls (all mandatory unless marked N/A with a reason)
- [ ] Trivial baselines from `harness.trivial_baselines` (majority, length, category, shuffled)
- [ ] `harness.assert_no_leakage` on everything supplied to the system under test
- [ ] Baselines clear `harness.assert_learns_in_distribution`
- [ ] Matched sham or control for any intervention (norm-matched **and** impact-matched)
- [ ] No hook writes to the output; no detector reads its own injection site as a feature
- [ ] ≥3 seeds; bootstrap CIs; per-item outputs saved via `harness.RunRecorder`

## 6. Exclusions and stopping
What gets excluded and why, decided now. When the run stops.

## 7. Analysis plan
Exact analyses, in order. Anything not listed here is reported as exploratory.

## 8. Threats to validity
Known confounds and what this design does or doesn't rule out.

## Amendments
| Date | Change | Reason | Made before/after seeing results? |
|---|---|---|---|
