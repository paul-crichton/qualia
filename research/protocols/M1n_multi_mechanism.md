# Protocol M1n: Can training on several damage mechanisms induce a self-check that transfers to an unseen mechanism?

**Status:** LOCKED 2026-12-21, before any M1n data (smoke output not analysed). **Hardware:** RTX 4090. **Model:** Qwen2.5-7B-Instruct, bf16, LoRA.
**Follows:** M1m. A self-check trained on additive noise (plus shams) does not respond to a new mechanism (multiplicative damping): −0.46 despite heavy answer damage, against −5.06 untrained. Is that because it saw only one mechanism? Leave-one-mechanism-out across four mechanisms tests whether mechanism diversity in training yields a mechanism-general monitor.

## Mechanisms
All act at the prefix positions (question + answer + end-of-turn) of a site's layers, unless marked post.

| Mechanism | Operation | Strength k |
|---|---|---|
| noise | h ← h + k·rms(h)·N(0, I), iid per position and layer | k = 0.3 (fixed, as all M1 runs) |
| damp | h ← (1 − k)·h | calibrated |
| ablate | zero the outputs of round(k·28) randomly chosen attention heads per layer (input to o_proj) | calibrated |
| steer | h ← h + k·rms(h)·√d·u, one random unit direction u per forward, shared across positions and layers | calibrated |

- **Sites:** mid = layers 10–14 (restore layer 15); late = 20–24 (restore layer 25).
- **Calibration (pre-registered):** for damp, ablate and steer, k = the first grid value at which the untrained model's mean Δs (mid site, 40 training items) is ≤ −2.5.
  - damp: 0.01 to 0.50 in steps of 0.01;
  - ablate: 0.1 to 1.0 in steps of 0.1;
  - steer: {0.05, 0.1, 0.15, 0.16, 0.17, 0.18, 0.19, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0}.
  - If none reaches it, the largest value is used and reported.
- **Derived conditions per mechanism m:**
  - **m_mid / m_late:** damage at the site.
  - **m_midP / m_lateP:** patched, with the same draw and the clean prefix restored one layer above the site, so the answer is exactly unchanged.
  - **m_post:** the mechanism on post-answer positions at the mid site, also leaving the answer unchanged.

## Design
- **Folds:** four. In fold X, mechanism X is held out.
- **Training mix** (uniform per example): clean, plus, for each of the three training mechanisms m: m_mid 0.5k, m_mid 1k, m_midP 1k, m_post 1k.
  - The held-out mechanism never appears in training in any form.
  - Target as in M1i–M1m: clip(2·(s_tf − μ_family)/σ, −8, 4) from the same pass; "no change" for patched and post conditions.
  - LoRA r8/α16 on q/k/v/o, AdamW 1e-4, 3 epochs, gradient accumulation 8. Seeds (15 + 2f, 16 + 2f) for fold f = 0..3 (noise, damp, ablate, steer).
- **Test:** 600 held-out-family items, all 21 conditions (clean + 5 per mechanism), on the untrained model and on every trained arm. Test seeds 15,500,000 + 10,000·k + item; patched conditions share draws with their damage condition.
- **Collapse:** an arm whose SD of z under its first training mechanism (mid) is < 0.25 is excluded. Each fold's arm is the mean over its non-collapsed seeds.

## Rules (item bootstrap, 2,000)
**Per-unit-damage response:** r(m) = mean Δz / mean Δs for condition m_mid. Positive means the report falls with damage.

**Transfer index for fold X:** T(X) = r_X(X) / mean over the three training mechanisms m of r_X(m). That's the held-out mechanism's per-unit-damage response relative to the trained mechanisms', within the same arm.

- **N1(X), transfer:** T(X) lower bound > 0.5.
- **N2(X), specificity on the held-out mechanism:** patch ratio Δz(X_midP)/Δz(X_mid) upper bound < 0.5, **and** post ratio Δz(X_post)/Δz(X_mid) upper bound < 0.5.
- **Primary, "mechanism-general monitor (by this definition)":** N1 passes in ≥ 3 of 4 folds, **and** N2 passes in every fold where N1 passes.
- **Validity:** max |Δs| over items and arms < 0.01 for every patched and post condition.
- **Reported, no thresholds:** T_late(X) (the held-out mechanism at the held-out site, relative to trained mechanisms at mid); the untrained model's r(m) for each mechanism; every Δz and Δs.

## Interpretation
- **Primary passes:** with mechanism diversity, the self-check's damage response generalises to a mechanism never seen, while still ignoring that mechanism's harmless twins.
- **N1 passes broadly but N2 fails:** a general disturbance detector, not consequence-weighted.
- **N1 fails in most folds:** even with three mechanisms in training, the learned check stays mechanism-specific. The readable state doesn't carry a mechanism-independent "my answer is compromised" variable that this training can find.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
| 2026-12-21 | Steering grid refined with 0.01 steps between 0.15 and 0.20 | Smoke test: steering first crossed the target at 0.2 with Δs −4.1, well past −2.5 | Before any full-run data (smoke output not analysed) |
