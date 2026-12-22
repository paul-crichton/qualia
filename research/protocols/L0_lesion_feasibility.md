# Protocol L0: Can we cut chosen facts out of Qwen2.5-7B while leaving its skills intact?

**Status:** LOCKED 2026-12-22, before any L0 data (smoke output not analysed). **Type:** feasibility pilot; no claim about self-knowledge rests on it.
**Hardware:** RTX 4090. **Model:** Qwen2.5-7B-Instruct, bf16, no training. **Follows:** `Claude/lesion-awareness-idea.md`.

## Why
The lost-facts test needs a lesion that removes some facts and keeps others, without general confusion. The strongest version is a **crossover**: one copy loses facts from domain A, another from domain B, so every item serves as its own control.

**Discipline:** this pilot measures recall and skills only. It does **not** ask the lesioned model what it knows, whether it is sure, or let it say "I don't know". Those are the outcomes of the later confirmatory test.

## Items
- **Fact domains:** capitals of countries; atomic numbers of elements. Closed book.
- **Skills:** open-book reading (an invented country's capital given in the prompt), addition, sorting words, comparing decimals, ordering logic (A taller than B, B taller than C).
- Each domain and skill is split at random into a **selection half** and a **test half** (seed 0). Neurons are chosen on the first; everything reported uses the second.

## Lesion
- Unit: one MLP neuron (28 layers × 18,944). Lesion = its activation set to zero at every position.
- Importance of a neuron for an item set: mean over items the intact model gets right of Σ_positions a·∂(log-odds of the correct answer)/∂a, the first-order drop from zeroing it.
- Score = importance for the target set − importance for the control set, each divided by its own mean absolute importance over neurons.

| Lesion | Target set | Control set |
|---|---|---|
| CAP | capitals | atomic numbers + skills |
| ELE | atomic numbers | capitals + skills |
| FACT | capitals + atomic numbers | skills |
| RAND (2 seeds) | random neurons with CAP's per-layer counts | none |

- Doses: top K = 32, 128, 512, 1024, 2048, 4096, 8192, 32768 neurons.

## Pass rules (test halves, accuracy as a share of the intact model's)
- **F1(CAP):** some dose leaves capitals at 30–70%, with atomic numbers ≥ 90% and every skill ≥ 90%.
- **F1(ELE):** the same with the domains swapped.
- **F2:** at that dose, both RAND lesions leave the target domain ≥ 90%.
- **Crossover feasible:** F1 and F2 for both CAP and ELE.
- **Fallback feasible:** some FACT dose leaves both domains at 30–70% with every skill ≥ 90%.
- If neither holds, the lost-facts test is not run with this lesion method.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
| 2026-12-22 | Importance uses log-odds of the correct tokens instead of log p | Smoke test: log p saturates near p = 1, giving exactly-zero gradients for atomic numbers, decimals and logic | Before any full-run data |
| 2026-12-22 | Added doses 1024 and 4096 | Finer coverage of the range where recall falls | Before any full-run data |
