# L0b results: atomic numbers can be cut out cleanly with 32 neurons; capitals can't yet. Crossover **not** feasible

**Protocol:** `protocols/L0b_lesion_feasibility_v2.md` (locked, no amendments). **Run:** `runs/L0b_lesion/20261222-074126` (4090, 6.9 min). Qwen2.5-7B-Instruct, test halves.

| Method (layers, ablation) | Atomic-number cut passes at | Capitals cut passes at | Crossover |
|---|---|---|---|
| All, zero | 32, 128 | none | No |
| All, mean | 32, 128 | none | No |
| 0–22, zero | 32, 128 | none | No |
| 0–22, mean | 32, 128 | none | No |

| Accuracy | Capitals | Atomic numbers | Open book | Add | Sort | Decimals | Logic | Well-formed (cap / num) |
|---|---|---|---|---|---|---|---|---|
| Intact | 1.00 | 0.98 | 1.00 | 0.88 | 0.88 | 1.00 | 1.00 | 1.00 / 1.00 |
| Atomic-number cut, 0–22 mean, 32 | 1.00 | **0.51** | 1.00 | 0.88 | 0.85 | 1.00 | 1.00 | 1.00 / 0.98 |
| Same, 128 | 1.00 | **0.41** | 1.00 | 0.88 | 0.85 | 1.00 | 1.00 | 1.00 / 0.98 |
| Random 32 (2 seeds) | 1.00 | 0.98 | 1.00 | 0.88 | 0.88 | 1.00 | 1.00 | 1.00 / 1.00 |
| Closest capitals miss: all, zero, 512 | **0.65** | 0.98 | 1.00 | 0.83 | 0.85 | 1.00 | 1.00 | **0.87** / 1.00 |

## Reading
1. **The atomic-number cut is clean.** 32 of 530,432 MLP neurons (0.006%) halve recall, and it transfers from the elements used to choose them to unseen ones. Capitals, reading, arithmetic, sorting, decimals and logic all stay ≥ 91% of intact at the passing doses. All four methods agree.
2. **Not yet shown to be memory loss.** The cut may block turning a retrieved number into an answer to this kind of question. Addition shows it can still write numbers. An open-book atomic-number question and four-way recognition are still needed.
3. **Capitals fail only on well-formedness** (0.87 against the 0.90 rule at the closest dose). The other fact domain and skills survive. The rule stays as written: broken spelling is not a lost fact. City names are long and varied, so the neurons that matter include spelling neurons.
4. **Multiplicity:** four methods × six doses on one test half. Recall must be re-measured in the confirmatory test.
5. **The one-copy fallback is ruled out (exploratory).** The lost elements are almost exactly the heavy, obscure ones: atomic number alone separates lost from kept at AUROC 0.91–1.00 across the eight passing cuts. A model saying "I don't know" to obscure elements would look self-aware without checking anything. Only a crossover controls this.
6. Every wrong answer in the passing cuts still contained a number, never a refusal. The prompt asked for only a number, so this isn't yet evidence of anosognosia.

## Next
Keep the atomic-number cut. Screen other domains with short answers for a partner that passes the same rules, then run the crossover.
