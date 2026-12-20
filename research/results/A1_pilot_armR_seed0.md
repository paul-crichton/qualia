# A1 pilot — Arm R, seed 0 (2026-12-20)

**Status: pilot, not red-teamed, excluded from the pre-registered analysis.** Run dir on paulpc: `E:\Qualia\research\runs\A1_armR_pilot\20261220-101935`. Summary: `A1_pilot_armR_seed0_summary.json`.

Qwen2.5-7B-Instruct, layer 16, LoRA r=16, 2,160 examples × 2 epochs. Training negatives were clean and norm-matched random only.
Test: 40 held-out concepts (whole held-out categories plus random; centred cosine to any training concept ≤ 0.6) × 3 unseen passages = 120 items. 114 were kept; 6 (5%) were excluded because bisection didn't converge.
Injection strength s2 = 0.485, the median JS ≈ 0.05 point on training concepts.

## Numbers

| Condition (held-out) | Trained: says Yes | Trained median log-odds Yes−No | Base: says Yes |
|---|---|---|---|
| clean | 0% | −9.4 | 0% |
| concept | **100%** | **+16.0** (range +10.5 to +19.4) | 0% |
| norm-matched random | 0% | −8.6 | 0% |
| **JS-matched random** (scale 1.51× concept) | **0.9%** (1/114) | −8.6 (max +0.25) | 0% |
| displacement-matched random | 0% | −8.6 | 0% |
| concept named in text, no injection | 0% | −7.1 | 0% |

- AUROC concept vs JS-matched random, from the score directly: trained **1.00** [1.00, 1.00]; base 0.68 [0.63, 0.72].
- Pre-registered Δ (AUROC concept vs sham − AUROC matched vs sham), trained: 0.185 [0.118, 0.252]. This meets the H1 bar (lower bound > 0.10). The metric is ceiling-limited, and the base model nearly meets it too (0.146 [0.100, 0.198]). The direct AUROC above is the more informative number.
- 10-way identification of held-out concepts: trained **89.5%** [83, 95]; base 15.8%; chance 10%. The external cosine decoder on base-model Δh at L+6 gets 64.0% [55, 73]. A linear probe for concept vs JS-matched random gets AUROC 1.00.
- Positive control: held-in yes rate 100%, clean 0%.

## Reading (superseded by pilot B: see A1_pilotB_armR_seed1.md)

On this pilot, the trained reporter isn't a disturbance detector. It rejects random perturbations that move the model's output exactly as much as the concept does, and moves its residual stream exactly as much. It does this without ever seeing such negatives in training. That's H1 on detection, and identification is far above chance.

## Alternatives that aren't ruled out yet (test before the full run)

1. **Shared-component detector.** Raw concept vectors share a large common direction from the "Tell me about X" template: mean pairwise cosine 0.60. "Yes" may key on that template direction, not on concept content. Test: inject the mean concept vector alone; inject concept vectors with the mean projected out; inject vectors built from a different template.
2. **On-manifold vs off-manifold.** Random directions are off the manifold of natural activations; concept vectors are on it. Test: inject non-concept natural directions, such as residual differences between two neutral sentences, a sentiment or formality steering vector, or the mean of several concepts.
3. **Same construction for train and test.** Held-out concepts are new nouns built by the same recipe. Transfer to natural states (Programme A2) is still the real test.
4. One seed, one model, one layer, one strength.
