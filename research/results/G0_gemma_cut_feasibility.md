# G0 results: Gemma-3-27B allows the same clean, opposite cuts. The replication is feasible

**Protocol:** `protocols/G0_gemma_cut_feasibility.md` (locked 1b78f3d, no amendments). **Run:** `runs/G0_gemma_cuts/20261222-130231` (4090, 16.6 min).

**Verdict: feasible.** Chosen by the locked order: atomic numbers with 512 neurons, calling codes with 32, layers 0–50.

| Share of intact | Atomic-number cut (512) | Calling-code cut (32) |
|---|---|---|
| Target | **0.64** | **0.52** |
| Worst of the other fact domains and skills | 0.95 | 0.97 |
| Well-formed answers | 1.00 | 1.00 |
| Two random cuts, on the target | 1.00, 1.00 | 1.00, 1.00 |
| Fact stated in the prompt | 1.00 | 1.00 |

Atomic numbers pass at 512–4096, calling codes at 32 and 64, authors at 2048 and 4096.

## Same as Qwen, and different
- **Same:** the double dissociation, with the same partner domain.
- **Different size:** atomic numbers need 512 neurons, against 32 in Qwen (0.05% against 0.007% of the layers searched). Calling codes need 32, against 128.
- **Memory loss is less clear-cut.** "How many protons?" falls 1.00 → 0.25, but the reverse question only 0.98 → 0.80 (Qwen: 0.86 → 0.32). M2 passes. The cut may partly block the route to the number.
- **The obscurity confound is absent here (exploratory).** Lost elements are not the heavier ones (AUROC 0.46; Qwen's passing cuts 0.91–1.00). This makes a lost-against-kept comparison fairer in Gemma.
- **Many wrong answers are mass numbers (exploratory):** technetium 99, strontium 90, potassium 39, praseodymium 141. The copy seems to reach for a neighbouring fact about the same element.

## Caveat
Selected from up to 24 combinations on one test half. The replication must re-measure recall.
