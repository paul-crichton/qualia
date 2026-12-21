# Protocol M1m: Does the trained self-check transfer to a different kind of damage (multiplicative damping), and ignore that damage's patched sham?

**Status:** LOCKED 2026-12-21, before any M1m data. **Hardware:** RTX 4090. **Model:** Qwen2.5-7B-Instruct, bf16, LoRA.
**Follows:** M1l. Training on damage, post-answer shams and patched shams (all additive Gaussian noise at the mid site) gives a self-check that flags held-out late-site noise. At the held-out site it ignores a patched sham partially (leakage 0.42). Every held-out test so far used the **same mechanism** (additive noise).

## Design
- **Training:** M1l's recipe and mix, unchanged; LoRA **seeds 12, 13, 14**.
- **New held-out mechanism, DampLate:** the late-site prefix residual (outputs of layers 20–24, prefix positions) is **multiplied by λ** at each of those layers, with no noise.
- **PatchDampLate:** the same damping, with the clean prefix residual restored at layer 25, so the answer is exactly unchanged.
- **λ calibration (pre-registered rule):** the first λ in {0.9, 0.8, 0.7, 0.69, 0.68, …, 0.61, 0.6, 0.5, 0.4, 0.3, 0.2} (amendment 1) for which the untrained model's mean Δs on 40 training items is ≤ −1.0. That's about N-late's damage, −1.1 to −1.7 across runs. If none reaches it, λ = 0.2 and this is reported.
- **Test conditions:** M1l's (clean, N-mid, N-late, N-early, Sham, ShamLate, PatchMid, PatchLate), plus DampLate and PatchDampLate.
- Test noise offset 13,500,000. Damping is deterministic.
- 600 held-out-family items; collapse rule and bootstrap as M1l.

## Rules (item bootstrap, 2,000)
- **M1 (primary):** trained Δz DampLate upper bound < 0, **and** trained − untrained upper bound < 0. The alarm transfers to a new damage mechanism at a new site.
- **M2:** PatchDampLate / DampLate ratio (trained), upper bound < 0.5. Consequence-weighting transfers to the new mechanism.
- **Secondary:** M1l's L1 (PatchLate / N-late < 0.5; replication with fresh seeds) and I1/I3.
- **Secondary, item-level grading** (open since M1g): Spearman ρ over items between Δz and Δs under N-late, N-mid and DampLate, trained vs untrained, with bootstrap intervals. No pass/fail threshold; reported.
- **Validity:** max |Δs| < 0.01 for PatchMid, PatchLate and PatchDampLate.

## Interpretation
- **M1 and M2 pass:** the trained self-check flags a damage mechanism it never saw and largely ignores that mechanism's harmless twin. The best evidence yet of a mechanism-general, consequence-weighted monitor.
- **M1 passes, M2 fails:** a general disturbance detector without mechanism-general consequence-weighting.
- **M1 fails:** the alarm is specific to additive noise.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
| 2026-12-21 | Calibration grid refined with 0.01 steps between 0.70 and 0.60 | Smoke test: Δs jumped from −0.75 (λ 0.7) to −13.95 (λ 0.6), a catastrophic level not comparable to N-late | Before any full-run data (smoke output not analysed) |
