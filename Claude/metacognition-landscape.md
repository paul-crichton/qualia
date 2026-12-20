# Who has built metacognition probes with LLMs (checked 2026-12-20, quick search)

| Kind | Examples | Status |
|---|---|---|
| **External probes reading self-knowledge** (researchers read it; the model doesn't use it) | Kadavath et al. 2022, P(IK) (arXiv 2207.05221); Azaria & Mitchell 2023 (2304.13734); semantic-entropy probes; "LLMs know more than they show" (2024) | Mature; works. **This is the baseline any built-in monitor must beat.** In our experiments, plain confidence beat geometry (Exp 86, 96). |
| **Model reports and controls its own activations** | [Ji-An et al. 2025, NeurIPS](https://arxiv.org/abs/2505.13763) (neurofeedback; a low-dimensional "metacognitive space") | Contested: [Singh, Linzen & Ravfogel 2026](https://arxiv.org/html/2605.26242v1) find the effect drops to chance when the probe outputs are relabelled, which looks like in-context learning, not access. |
| **Behavioural signs of an internal signal** | [Ackerman, ICLR 2026](https://arxiv.org/abs/2509.21545); [Metacognitive Monitoring Battery 2026](https://arxiv.org/pdf/2604.15702); [self-reports tracking probe-defined states 2026](https://arxiv.org/html/2603.18893v1) | Suggestive; can't rule out knowledge learned in training |
| **Introspection trained in** | Binder et al. 2024, "Looking Inward" (2410.13787); Rivera & Africa 2025 (2511.21399); Lindsey 2025 (Anthropic, untrained) | Our A1 pilot B: the Rivera-style "Yes" keys on the shared component, not on content |
| **Monitor wired back in to steer** | Uncertainty-triggered retrieval, abstention and tools; CALM (Bansal et al. 2024, cross-attention between frozen LLMs); Goyal, Bengio et al. 2021 (shared global workspace in small nets) | Engineering exists; **no consciousness-theory test of a two-LLM workspace with ablations and an outside-observer control that I found** |

## Where this project fits
The field's live dispute is real access vs learned shortcut (Ji-An vs Singh). The controls that exposed the shortcut in A1 are effect-matched random directions, shared-component ablation, and a second construction. They aren't standard yet, so the A1 pilots are a small contribution. A two-model workspace test (see [two-model-workspace-idea.md](two-model-workspace-idea.md)) would go beyond what's been built.

**Caveat:** this was a quick search. Do a full literature check before claiming novelty.
