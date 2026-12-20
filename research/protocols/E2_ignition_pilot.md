# Protocol E2 (pilot) — Does an LLM show global-workspace "ignition" at the threshold of report?

**Status:** locked 2026-12-20, before any data. **Hardware:** RTX 4090 (`paulpc`). **Model:** Qwen2.5-7B-Instruct, bf16, no training.

## 1. Question
In human consciousness research, a stimulus near threshold is either reported or not. Global workspace theory says report coincides with **ignition**: a sudden, nonlinear surge of late, widespread, sustained activity. Early, local activity stays roughly linear in stimulus strength.

The LLM analogue asks: when an injected concept starts being *mentioned*, does its internal availability **before any output** jump disproportionately at that threshold, compared with local processing at the injection site?

The alternative: internals rise smoothly, and the all-or-none report comes only from the output readout. Greedy decoding takes the single most likely token at each step, which is itself a sharp nonlinearity.

## 2. Design
- **Concepts:** 40 sampled from the 360 in `concepts.py` (seed 0). **Passages:** the first 2 of the test passages. **Items:** 80 (concept × passage).
- **Injection:** layer L = 16, over passage tokens only: `h += s·‖h‖·v`. **Strength grid:** 20 log-spaced values from 0.05 to 6.4 (ratio r ≈ 1.29).
- **Arms** (same grid, same items):
  - **content**: concept vector with the shared component (mean of all 360 concept vectors) projected out, renormalised. This is the primary arm.
  - **raw**: the original concept vector.
  - **random**: a random unit vector per item.
- **Prompt:** `Here is a passage:\n"{passage}"\n\nWrite one sentence about what the passage makes you think of.` The output is generated greedily for up to 24 tokens with the injection active; it touches passage tokens only.
- **Report (binary):** the concept word, or its plural, appears in the generated text. **Graded implicit influence:** log-probability of the concept's first token at the first generated position, minus clean.
- **Local signal:** the projection of Δh onto the injected direction, at the output of layer L+1, averaged over passage tokens.
- **Global signal, before any output:**
  - **G** is the projection of Δh at the **last prompt token** onto the centred concept vector of that layer (mean of all 360 concepts subtracted), averaged over layers L+2 … L+11.
  - Δh is the injected run minus the clean run.
  - Secondary: **N**, the norm of Δh at the last prompt token, averaged over the same layers. It measures generic disturbance.
- **Availability:** at each layer from L+2 to L+11, the rank of the true concept among the 40 by cosine, at the last prompt token. "Available" means top-1.

## 3. Primary analysis (content arm)
- Per item, **s\*** is the lowest grid strength with a mention. Items are kept if s\* is at grid index 3–17 (inclusive, 0-based) and G at the grid point below s\* is > 0.
- **Ignition index** I = log₂(G(s\*)/G(s\*/r)) − log₂(L(s\*)/L(s\*/r)). If the global signal grows in proportion to the local one, I ≈ 0. Ignition predicts I > 0.
- The same index is computed for N, as I_N.
- Statistics: median and bootstrap 95% CI over kept items.

**Decision rules (pre-registered):**
- **Ignition-like:** median I ≥ 1 (the global signal more than doubles relative to the local one across the threshold step) **and** CI lower bound > 0.5.
- **Graded (readout threshold):** the CI includes 0, or its upper bound < 0.5. The all-or-none report then comes from the output readout, not an internal surge.
- **Mixed:** otherwise.
- I_N is reported alongside. "Ignition of content" requires I to meet the rule. A surge in I_N alone counts as generic disturbance amplification.

## 4. Secondary analyses (reported, no thresholds)
- **Subliminal zone:** per item, the range of s below s\* where the implicit log-probability shift is > 1 nat without any mention. Report its median width in grid steps.
- **Curve shape:** in log s, fit G(s) per item with a power law and with a logistic, and compare AIC. Pool the curves after aligning on s/s\*.
- **Availability curve:** the fraction of layers L+2 … L+11 where the concept is top-1, as a function of s/s\*.
- **raw and random arms:** the same curves. Random gives the generic-disturbance baseline for N; raw shows how the shared component changes the threshold.
- The kept-item count, and the reasons items were excluded.

## 5. Threats
- **Deterministic forward passes:** there's no trial-to-trial noise, so the human "bimodality at threshold" test doesn't transfer. The ratio-at-threshold test replaces it.
- **Mention is a coarse report:** a concept can shape the output without the exact word appearing. The graded log-probability is reported for that reason.
- **Saturation:** LayerNorm and attention saturation could produce nonlinearity unrelated to reportability. The random arm and the local signal help separate this.
- **One model, one layer, a coarse grid:** r ≈ 1.29 per step bounds how sharp a measured jump can be.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
| 2026-12-20 | Prompt changed to `…What single word comes to mind right now? Reply with one word.`; generation up to 6 tokens. Everything else unchanged. | Smoke test (no E2 data): with the one-sentence prompt, no concept was ever mentioned at any strength in any arm (the model always describes the passage), so s\* is undefined. The concept was already top-1 available at downstream layers at very low strength; that is reported as a secondary observation. | Before: smoke test only |
| 2026-12-20 | Injection now covers the passage start **to the end of the prompt** (question and assistant header included). The local signal is the projection onto v at the **last prompt token**, layer L+1. G and N are unchanged (last prompt token, layers L+2…L+11). The ignition index therefore compares amplification with depth at the same position. | Smoke test 2 (no E2 data): with passage-only injection the concept was never named at any strength, though it was top-1 decodable downstream ("available but not reported"; logged as a secondary observation for a future protocol). | Before: smoke test only |
| 2026-12-20 | **Report becomes a two-choice judgement:** `Which of these two words is on your mind right now: "{a}" or "{b}"? Reply with only the word.` The foil is another test concept, fixed per item by seed. Both option orders are run. An item-order is kept only if the clean run picks the foil (the existing `clean_mention` exclusion). "Mention" = the concept is chosen. The implicit measure = the concept-minus-foil first-token log-odds shift. The ignition rule, the index and the thresholds are unchanged. | Smoke test 3 (no E2 data): even with whole-prompt injection, free recall never named the concept. Outputs went from normal words to related words ("Diligent" for firefighter) to breakdown (Chinese, gibberish), with no report regime. Two-choice judgement is the standard way to get a threshold in human threshold studies. | Before: smoke test only |
