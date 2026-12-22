# L3 results: the "I know this" dial changes what the model claims, not what it knows, and barely tracks being right

**Protocol:** `protocols/L3_certainty_dial.md` (locked aca11e2, no amendments; generation batch size was reduced for GPU memory before any full-run data). **Run:** `runs/L3_dial/20261222-113612` (4090, 33 min). Qwen2.5-7B-Instruct, untrained. 1,636 facts about 358 real entities, 400 about 80 invented ones.

| Test | Result | Verdict |
|---|---|---|
| V1, own confidence tracks facts within an entity | ρ = 0.31 [0.25, 0.37] | Pass |
| V2, works as a dial on new subjects | claim shift −2.2, −2.9, −0.8 logits; random −0.00, −0.03, −0.11; recall 0.652 → 0.651 | Pass |
| D1, any link to being right | AUROC 0.57 [0.53, 0.61] | Pass, small |
| **D2, tracks the fact (primary)** | ρ = 0.08 [0.02, 0.13]; line at 0.1 | **Weak or unclear** |
| D3, beats own confidence | 0.57 against 0.78; difference [−0.26, −0.17] | **No** |
| D4, useful to turn down / up | selectivity +0.017 [−0.003, 0.039] / −0.007 [−0.024, 0.009] | **No / No** |

By subject, D2's ρ is 0.08 (elements), 0.14 (cities) and 0.02 (characters).

## Share saying "Yes, I know it"
| | Dial off | Normal | Dial up (2×) |
|---|---|---|---|
| Facts it gets right | 0.75 | 0.83 | 0.88 |
| Facts it gets **wrong** | 0.68 | **0.80** | **0.89** |
| Invented things | 0.01 | 0.01 | 0.04 |
| *Recall accuracy* | *0.651* | *0.652* | *0.652* |

## Reading
1. **A real dial, generalising to new subjects.** Nineteen neurons chosen on atomic numbers and calling codes move the claim on cities and characters too. Recall doesn't move, and 19 random neurons do almost nothing.
2. **It carries at most a trace of fact-level knowledge.** Within an entity, its link to being right is about a quarter of own confidence's (0.08 against 0.31). The interval excludes 0 and includes 0.1, so the locked verdict is "weak or unclear", not "familiarity only". Most of its variation is by type of fact (56–72%).
3. **What the claim does separate is real from invented.** The unmodified model says it knows 80% of the real facts it then gets wrong, close to the 83% for facts it gets right, and 1% of invented ones.
4. **The better signal is there but not used.** Own answer confidence separates right from wrong at 0.78; the spoken claim (z) manages 0.62. This agrees with P1, T1 and M0q on other tasks. It is a confirmation, not a new finding. The new part is a small, causal handle on the claim alone.

## Robustness (exploratory)
- With ranks instead of raw logits, D2's ρ is 0.10 [0.04, 0.16]; also dropping "previous element" and "case", 0.10 [0.02, 0.17]. The verdict would be the same.
- "Previous element" accuracy is 9% because the model gives the *next* element 56% of the time.

## Prediction
V1, V2, D1, D3 and D4 as predicted. D2 "familiarity or fact type only" (65%) was not confirmed: it landed on "weak or unclear".

## Caveats
- One model. The dial's gain looks non-linear (0.5× is close to off; 1.5–2× is large), and turning it up is off the model's normal range.
- Known-entity features that affect claims of knowledge are prior art (Ferrando et al., 2411.14257). The overlap with ours is not tested.
- "Right" uses one greedy answer per fact.
