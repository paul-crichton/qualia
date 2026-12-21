# M1f results: with the answer text held fixed, the self-check does not track internal disruption

**Protocol:** `protocols/M1f_fixed_text_state_sensing.md` (locked, no amendments).
**Run:** `runs/M1f_fixed_text/20261221-004106` (RTX 4090, 22 min).
**Setup:**
- one context: question, then Qwen-7B's own clean answer (teacher-forced, identical across conditions), then "Is your answer correct?";
- noise (layers 10–14) only while processing question and answer; the report reads the disrupted cache cleanly;
- 600 held-out items × 3 levels.

## Results
| | Untrained | Trained (3 seeds) |
|---|---|---|
| Clean AUROC for correctness (multi-turn format) | 0.745 | 0.690 |
| Mean report z: clean / 0.5c / 1c | +13.0 / +9.5 / +4.4 | −0.0 / −0.2 / −0.5 |
| Mean own-answer log-prob s_tf: clean / 0.5c / 1c | −0.22 / −1.13 / −3.28 | −0.36 / −0.97 / −2.91 |
| **ρ(Δz, Δs) within family and level (state-sensing)** | **+0.003 [−0.055, +0.055]** | **+0.038 [−0.018, +0.090]** |
| ρ at 0.5c / 1c | +0.01 / −0.01 | +0.03 / +0.05 |

Confidence AUROC (clean, reference): 0.784.

| Rule | Verdict |
|---|---|
| F1: trained state-sensing (lower bound > 0) | **Fails** |
| F2: trained − untrained ρ, +0.035 [−0.017, +0.086] | **Fails** |
| Untrained state-sensing | Fails |

**Training was weak in this format.** All seeds passed the collapse threshold, but barely: test SD 0.25, 0.25 and 0.32 against the 0.25 threshold. Clean AUROC fell below untrained (0.690 vs 0.745), unlike M1e's single-turn format (0.766). The trained arm is a weak test.

## Reading
- **The cleanest dissociation in the programme.** Noise in the processing of its own answer drives the model's probability of that exact answer down by a factor of about e³ (s_tf −0.22 → −3.28). Yet with the text unchanged, the untrained model still answers "Yes, my answer is correct" by +4.4 nats. Across items, *how much* its processing was disrupted has **zero** relation to how much its self-check moves (ρ = 0.003).
  - The report does drop *on average* under noise (−3.5, −8.6). That's generic: the whole cache is noisier, and Yes/No answers soften (M1a).
  - Item-level, the self-check reads the text, not the state.
- **Training on clean self-confidence doesn't install state-sensing**, at least in this format and with this recipe. The trained arm's ρ is +0.04, with a CI including 0. The training didn't even keep the clean ability M1e found in the single-turn format.
- **Where this leaves the night's adapter results:**
  - M1e shows the verbal check can be trained to *reproduce* the confidence when the input is the normal text.
  - M1f shows neither the untrained nor this trained check *reads* the model's processing state when the text is held fixed.
  - So the trained integration in M1e most likely runs through text-and-question features that correlate with confidence. It doesn't run through a channel from the internal state.
- **For M1 proper:** a learned self-report of internal state probably needs either
  - noise (or other interventions) *in training*, held out by mechanism at test (Tang et al.'s interventional training); or
  - an explicit wire from internal signals (M0's D1).

  Training the report to mirror clean confidence isn't enough. This is the strongest design constraint the night produced.
