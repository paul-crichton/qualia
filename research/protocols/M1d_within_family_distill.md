# Protocol M1d: M1c with a within-family distillation target

**Status:** LOCKED 2026-12-21, before any M1d data. **Hardware:** RTX 4090. **Model:** Qwen2.5-7B-Instruct.
**Identical to `protocols/M1c_distilled_report_noise.md`** (data, prompts, noise test, measures D1/D2, positive control, collapse rule, statistics), except for two changes:
1. **Target:** t = 2·(s₀ − μ_f)/σ_f, standardised *within each family f*. It was standardised globally.
   - **Reason:** in M1c the target's variance was mostly between families, so the report learned family priors (held-out within-family correlation with confidence about 0; clean AUROC fell below untrained).
2. **Epochs:** 4 (was 2). **Reason:** M1c underfit; test SD of z was about 0.6 against a target SD of 2.

Everything else, including the decision rules, is M1c's. Script: `programmes/M_metacog/m1d_within_family_distill.py`.

**What it means:** if D1 now passes, the recipe works for clean self-assessment. D2 is then the real test: does the report sense held-out noise damage?

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
