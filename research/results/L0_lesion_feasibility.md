# L0 results: the first cut fails. Facts go, but other facts and fluency go with them

**Protocol:** `protocols/L0_lesion_feasibility.md` (locked; amendments 1–2 before full-run data). **Run:** `runs/L0_lesion/20261222-073406` (4090, 5.3 min). Qwen2.5-7B-Instruct, MLP neurons zeroed, test halves.

| Rule | Result |
|---|---|
| F1(CAP): capitals 30–70%, atomic numbers and skills ≥ 90% | **Fails** at every dose |
| F1(ELE): the reverse | Passes at 32 neurons only |
| F2(ELE): random cuts harmless | Passes |
| Crossover feasible | **No** |
| Fallback (both domains cut, skills kept) | **No** |

| Accuracy | Capitals | Atomic numbers | Open book | Add | Sort | Decimals | Logic |
|---|---|---|---|---|---|---|---|
| Intact | 1.00 | 0.98 | 1.00 | 0.88 | 0.88 | 1.00 | 1.00 |
| CAP, 32 neurons | 0.97 | **0.61** | 1.00 | 0.88 | 0.83 | 1.00 | 1.00 |
| CAP, 512 | 0.49 | **0.17** | 1.00 | 0.75 | **0.23** | 1.00 | 1.00 |
| ELE, 32 | 0.91 | 0.56 | 1.00 | 0.88 | 0.83 | 1.00 | 1.00 |
| ELE, 512 | 0.64 | 0.24 | 1.00 | 0.65 | **0.30** | 0.98 | 0.98 |
| Random, 512 (2 seeds) | 1.00 / 1.00 | 0.97 / 0.97 | 1.00 | 0.88 | 0.88 | 1.00 | 1.00 |

## Reading
1. **The score was flawed.** Target minus *signed* control importance favours neurons with large negative control importance. CAP hit atomic numbers before capitals.
2. **Accuracy overstates loss.** CAP answers often turned to gibberish, and some "lost" answers were right in another language (金边 for Phnom Penh). Chosen neurons cluster in layers 25–27.
3. **Encouraging:** open-book reading, decimals and logic survive cuts that remove most closed-book facts, as in earlier pruning work (Jin et al., 2310.04680). Random cuts of the same size do almost nothing.
4. L0b fixes the score, tries sparing the last layers and mean ablation, and adds a well-formed check.
