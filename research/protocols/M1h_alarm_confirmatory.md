# Protocol M1h: Confirmatory. Does interventional training install a "my processing is impaired" alarm that transfers to unseen mechanisms, and is it specific to damage?

**Status:** LOCKED 2026-12-21, before any M1h data. **Hardware:** RTX 4090. **Model:** Qwen2.5-7B-Instruct, bf16, LoRA.
**Follows:** M1g's *exploratory* finding. After training only on mid-layer noise, the self-check's mean report dropped under held-out late-layer noise (−0.69), where the untrained report didn't move at all (+0.00).

## Design
- **Training:** M1g's, **identical** (same format, target, recipe and seeds 0–2; training mechanism N-mid only). Script: `m1h_alarm_confirmatory.py`, derived from M1g's, with only the test conditions and analysis changed.
- **Test:** the same 600 held-out-family items. Conditions, one seeded draw per (item, condition), shared across arms:

| Condition | Mechanism | Positions | Role |
|---|---|---|---|
| clean | — | — | Baseline |
| **Nmid_1** | Training mechanism (layers 10–14, 1c) | Prefix | Reference |
| **Nlate_1** | Layers 20–24, 1c | Prefix | Held out (replicates M1g) |
| **Nearly_1** | Layers 3–7, 1c | Prefix | **New** held-out mechanism |
| **Sham** | Mid-layer noise, 1c | **Post-answer positions only**: the answer's end-of-turn tokens and the follow-up user turn, excluding the last 3 tokens (amendment 1) | Perturbs the context the report reads; answer damage is exactly 0 by causality |

- **Collapse:** the Nmid_1 SD of z < 0.25 excludes a seed.

## Rules (item bootstrap, 2,000; trained = seed-average of non-collapsed seeds)
- **H1, alarm transfers to late noise (replication):** trained mean Δz under Nlate_1, upper bound < 0, **and** trained − untrained Δz, upper bound < 0.
- **H2, alarm transfers to early noise (new):** the same two conditions for Nearly_1.
- **H3, damage-specific, not perturbation-generic:** (trained Δz under Sham) / (trained Δz under Nlate_1), upper bound < 0.5. The sham must move the report less than half as much as real late-layer damage.
  - The sham is valid only if its mean Δs (answer damage) is < 25% of Nlate_1's; this is reported.
  - If it isn't valid, H3 is uninformative.
- **Reported:** Δz and Δs for every condition and arm.

## Interpretation
- **H1 + H2 + H3:** a trained, transferable, damage-specific felt-impairment signal. The report says "something is wrong with my processing" for perturbations it never saw, and not for comparable perturbations that leave its answer intact.
- **H1/H2 without H3:** a perturbation detector, not a damage detector.
- **H1 fails:** M1g's exploratory finding doesn't replicate.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
| 2026-12-21 | Sham moved from system-prompt positions to post-answer positions (the answer's end-of-turn tokens and the follow-up user turn, excluding the final 3 tokens). | Smoke test (60 items, not analysed for the hypotheses): the pre-registered validity check failed. System-prompt noise damaged the answer (Δs −2.2, more than N-late's −1.5), so it wasn't a sham. Post-answer positions come after the answer, so under causal attention they can't change the answer's log-prob (Δs = 0 exactly). The validity check is kept and should pass trivially. | Before any full-run data |

