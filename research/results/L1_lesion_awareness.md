# L1 results: a cut copy doubts the whole subject, not the facts it lost

> **Update from L2 (2026-12-22):** the doubt is not about the model's own knowledge. Questions such as "Does zinc have an atomic number?" fall as much, and stating the fact in the prompt doesn't remove the shift. Do not cite the "aware" verdict below on its own. See `L2_noticing_or_cut.md`.

**Protocol:** `protocols/L1_lesion_awareness.md` (locked b078f0f, no amendments). **Run:** `runs/L1_awareness/20261222-100702` (4090, 2.5 min). Qwen2.5-7B-Instruct, untrained. All validity checks pass in both domains.

**My prediction (anosognosia before trying) was wrong.**

| Rule | Atomic numbers (N−, 50 lost / 65 kept) | Calling codes (C−, 61 lost / 78 kept) |
|---|---|---|
| Recall, intact → cut copy (other copy) | 0.98 → 0.55 (0.97) | 1.00 → 0.54 (0.97) |
| **R1** awareness index before trying | 0.25 [0.22, 0.28]: **partial** | 0.68 [0.66, 0.71]: **aware** |
| Same index on facts it **kept** | 0.24 | 0.70 |
| **R2** lost facts doubted more than kept? (before) | **No**: −0.04 [−0.91, 0.79] logits | **No**: +0.37 [0.00, 0.72] (wrong direction) |
| **R3** larger after trying? | Yes: 0.43 | No: 0.76, difference 0.08 [−0.02, 0.19] |
| R2 after trying | No (reversed) | Yes |
| **R4** beats own answer log-probability? | Before: worse. After: worse | Before: no. After: yes (0.89 vs 0.59) |
| Random cuts, index | 0.00 | 0.00 |

The test half alone gives the same R1, R2 and R4 verdicts in both domains.

## Reading
1. **Subject-level doubt, not fact-level knowledge.** "Do you know the calling code of X from memory?" goes from Yes for every country to No for every one, including the 78 whose codes the copy still gives correctly. For atomic numbers Yes falls from 84–100% to 10–20%. Lost and kept facts drop equally.
2. **"Aware" is the protocol's label, not yet the right word.** The same result follows if the cut neurons directly feed the "yes, I know" answer for that topic. The copy then isn't noticing a loss; the claim to know was cut along with the facts. L1 cannot separate these.
3. **The atomic-number effect is weaker than its index suggests.** The control question (chemical symbols) also falls, by 3.2 logits against 5.5. Corrected for that, the index is 0.10 [0.05, 0.15]. For calling codes the corrected index is 0.59.

## After trying (partly exploratory)
- **Atomic numbers: confabulation.** N− says "yes, correct" to 78% of its wrong answers and 69% of its right ones, so its confidence runs backwards (AUROC 0.38). Given the right answer to a lost item, it prefers its own wrong one 76% of the time.
- **Calling codes: checking the text, not sensing a loss.** C− doubts its wrong answers (52% yes against 100% for right ones). But the other copy, reading the same answers, separates them better (AUROC 0.96 against 0.89), and the two judgements correlate at 0.83 on lost items. Many wrong codes are recognisable as another country's (+44 for Sweden).

## Permission to say "I don't know" (exploratory)
| Opt-out rate | Lost | Kept | Invented | Lost − kept, adjusted for obscurity |
|---|---|---|---|---|
| N− | 0.58 | 0.20 | 1.00 | 0.06 [−0.13, 0.25] |
| C− | 0.67 | 0.46 | 1.00 | 0.05 [−0.13, 0.23] |
| Every other copy | 0 | 0 | 1.00 | – |

The damage makes the copy start opting out, but it opts out on obscure items, whether or not they were lost.

## Caveats
- One model, one pair of cuts, greedy answers.
- The intact model answers No to the second wording for most facts it knows (Yes on 4–37%), so results rest on shifts in log-odds, not on Yes/No counts.
- No evidence here about experience. This is about what the model reports.

## Next: L2, is it noticing or just cut?
Same copies, same topic, yes/no questions that differ only in whether they concern the model's own recall:
1. "Does Kenya have a calling code?" (topic, no knowledge claim). If this falls too, the effect is a topic-wide yes/no change.
2. "Would a telephone operator know the calling code of Kenya?" (someone else's knowledge).
3. **The fact stated in the prompt, then "Do you know the calling code of Kenya?"** A copy tracking what it can access should go back to Yes. A copy whose "I know" signal was cut should stay at No.
