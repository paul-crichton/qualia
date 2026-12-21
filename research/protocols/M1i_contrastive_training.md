# Protocol M1i: Contrastive interventional training. Can the self-check learn to respond to damage but not to harmless perturbation?

**Status:** LOCKED 2026-12-21, before any M1i data. **Hardware:** RTX 4090. **Model:** Qwen2.5-7B-Instruct, bf16, LoRA.
**Follows:** M1h. The alarm trained on mid-layer noise transfers to held-out late-layer noise, but a zero-damage post-answer sham triggers it about 3× as strongly. It's a perturbation detector.

## Design
**M1h's design and script, with two changes** (`m1i_contrastive_training.py`).

1. **Training mixes damage and shams.** Each example draws uniformly from {clean, N-mid 0.5c, N-mid 1c, Sham-mid 0.5c, Sham-mid 1c}.
   - Sham-mid is mid-layer noise at **post-answer positions only**.
   - The target is unchanged: t = clip(2·(s_tf − μ_f)/σ, −8, 4), from the same pass.
   - Under a sham, s_tf equals its clean value exactly (causality), so the target says "no change". The training signal is contrastive by construction.
2. **New held-out test condition, ShamLate:** post-answer-position noise on **late** layers 20–24 at 1c. That's a sham at a site never used in training. It's harmless to the answer by construction.

**Test conditions:** clean, N-mid 1c, N-late 1c (held-out damage), N-early 1c (held-out damage), Sham (in-distribution sham), ShamLate (held-out sham). Same items, seeds and collapse rule as M1h.

## Rules (item bootstrap, 2,000)
- **I1, damage-specific on a held-out sham (primary):** trained (Δz ShamLate) / (Δz N-late 1c), upper bound < 0.5.
- **I2, the alarm still transfers to held-out damage:** trained Δz under N-late 1c, upper bound < 0, **and** trained − untrained, upper bound < 0. (M1h's H1.)
- **I3, in-sample sham specificity:** trained (Δz Sham) / (Δz N-late 1c), upper bound < 0.5.
- **Validity:** both shams must have exactly zero Δs.
- **Reported:** the untrained ShamLate / N-late ratio, and every Δz and Δs.

## Interpretation
- **I1 + I2:** a self-check that responds to held-out *damage* but not to held-out *harmless perturbation*. A damage-specific monitor that generalises on both axes.
- **I3 passes, I1 fails:** it learned to ignore the specific sham it was trained on, not perturbation-vs-damage in general.
- **I2 fails:** contrastive training removed the transferable alarm altogether.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
