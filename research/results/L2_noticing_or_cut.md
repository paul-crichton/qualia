# L2 results: the damage is to the subject, not to self-knowledge; "I know" is a separate, shared set of neurons

**Protocol:** `protocols/L2_noticing_or_cut.md` (locked 5cf944d; amendment 1 made **after** seeing results). **Run:** `runs/L2_noticing/20261222-105120` (4090, about 7 min). Qwen2.5-7B-Instruct, untrained.

**Formal verdict: unresolved in both domains.** Neither "noticing" nor "signal cut" met its locked rule.

**Amendment 1:** the first run (20261222-104308) measured one dose-search baseline with a cut still on, so the calling-code claim-only cut had 64 neurons instead of 32. Fixed and fully rerun. Every Part A result is identical, and B1 is unaffected.

| Test | Atomic numbers | Calling codes |
|---|---|---|
| A0, L1 doubt replicates (index) | Yes, 0.39 | Yes, 0.42 |
| A1, "Does X have one?" | **Affected like the claim** (index 0.96) | **Affected like the claim** (0.46) |
| A2, "Would a chemist / operator know?" | Affected like the claim (0.37) | Affected like the claim (0.31) |
| A3, fact stated in the prompt | **Persists**, ρ = 1.86 [1.74, 2.00] | **Persists**, ρ = 0.63 [0.57, 0.68] |
| A4, reversed question | Doubt about content, not drift to No | Not valid (intact model fails it) |
| B1, facts cut, claim neurons spared | Unclear [−0.07, 0.02] | Follows the loss [0.07, 0.08] |
| B2, claim cut, facts kept | **Yes**: recall 1.00 of intact, D 0.29 | **Yes**: recall 1.00 of intact, D 0.28 |

## Share answering Yes, facts the intact model recalls
| Question | Intact (atomic) | N− | Intact (codes) | C− |
|---|---|---|---|---|
| Do you know it? | 0.99 | 0.05 | 1.00 | 0.25 |
| …from memory? | 0.93 | 0.16 | 0.99 | 0.00 |
| Does X have one? | 0.97 | **0.01** | 1.00 | 0.99 |
| Fact stated, then: do you know it? | 1.00 | **0.41** | 0.99 | 0.99 |
| *Recall with the fact stated* | *1.00* | *1.00* | *1.00* | *0.99* |

For calling codes, A1 and A3 are shifts in log-odds only. The answers themselves stay Yes.

## Reading
1. **L1's doubt is not self-knowledge.** The cut lowers Yes on every kind of question about the subject, including ones that aren't about the model. N− denies that zinc has an atomic number at all. A copy tracking what it can access should recover when the fact is in front of it. N− repeats the fact perfectly and still mostly says it doesn't know it. L1's label "aware" should not be used without this.
2. **B1's "follows the loss" doesn't rescue noticing.** In the same copy the topic question falls at least as much (0.49 against 0.28), so what follows the loss is damage to the subject.
3. **Knowing and claiming to know are separable in one direction.** 32 neurons lower the claim and leave every fact in place. The reverse, facts lost with the claim untouched, was not achieved.
4. **The claim neurons are general (exploratory).** Selected separately per domain, the two sets share **19 of 32** out of about 436,000 candidates; the fact cuts share 0. Either set lowers the claim in *both* domains by similar amounts. They pull real items down and invented ones up, roughly halving the gap between them (26 → 14 logits), though ranking stays near perfect (AUROC ≥ 0.998). This looks like a gain on "is this a real, familiar thing?", in line with the known-entity features of Ferrando et al. (2411.14257).

## Predictions
All wrong or unsupported: B1 "needs the claim neurons" (0 of 2), A1 not topic-wide (0 of 2), A3 restored (0 of 2).

## Caveats
- One model, two number-valued domains, first-order importance.
- The claim-only cuts were selected on question K, and their effect on other Yes/No questions is as large, so "claim" may be too narrow a name.
- With a note, C− accepts invented countries' codes (Yes 0.98 against 0.48 intact). Unexplained.

## Where this leaves the line
Lesion awareness in this untrained model: **no evidence of it**, in L1 or L2. The shared claim neurons are the lead worth following.
