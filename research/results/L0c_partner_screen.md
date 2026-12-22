# L0c results: two clean, opposite cuts. The crossover test is feasible

**Protocol:** `protocols/L0c_partner_screen.md` (locked, no amendments). **Run:** `runs/L0c_partner/20261222-083640` (4090, 8.9 min). Qwen2.5-7B-Instruct, up to 60 test items per domain.

**Chosen by the pre-set order:** calling codes (128 neurons) with atomic numbers (32 neurons), both in layers 0–22, mean ablation.

| Accuracy | Atomic numbers | Calling codes | Capitals | Symbols | ISO codes | Years | Authors | Continents | Skills (share of intact) |
|---|---|---|---|---|---|---|---|---|---|
| Intact | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.86 | 1.00 | 1 |
| Atomic-number cut | **0.58** | 0.98 | 1.00 | 0.98 | 1.00 | 1.00 | 0.86 | 1.00 | ≥ 0.99 |
| Calling-code cut | 0.97 | **0.57** | 1.00 | 1.00 | 1.00 | 1.00 | 0.86 | 1.00 | ≥ 0.97 |

Matched random cuts leave both targets at 1.00 of intact. With the fact stated in the prompt, both copies answer at 1.00.

| Domain | Partner? | Why not |
|---|---|---|
| symbol (preferred) | No | Answers malformed, and atomic numbers fall too |
| **callcode** | **Yes** (0–22, 128) | |
| iso2 | No | Malformed (0.85) at the only dose in range |
| year | No | Barely moves in layers 0–22; malformed with all layers |
| **author** | **Yes** (all layers, 128) | Second choice; lower intact accuracy |
| continent | No | Barely moves in layers 0–22; malformed with all layers |

## Is the memory gone? (atomic-number cut, 32 neurons)
| Route to the same fact | Intact | Cut |
|---|---|---|
| Atomic number of X? (direct) | 0.97 | 0.58 |
| How many protons in X? | 0.92 | 0.58 |
| Which element has number N? | 0.86 | **0.32** |
| Four-way choice (chance 0.25) | 0.73 | 0.46 |
| Fact stated in the prompt | 1.00 | 1.00 |

M2 holds at all four passing doses, so the memory-loss reading is supported. The reverse question is the strongest evidence: its answer is a word, not a number, and it was never used to choose neurons.

## Caveats
- Selected from up to 60 dose-by-domain combinations on one test half. The confirmatory test re-measures recall.
- These memory routes were run on the atomic-number cut only, not on calling codes.
- "Gone" means not retrievable by these routes. Relearning speed was not tested.
