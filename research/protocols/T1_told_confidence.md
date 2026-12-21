# Protocol T1: If you tell a model its own confidence, does it use it to judge its own answer?

**Status:** LOCKED 2026-12-21, before any T1 data. **Hardware:** RTX 4090.
**Follows:** P1, P1b, P1c. In every run, a model judging its own answer ("verify_you") does about 0.06–0.19 AUROC worse than its own answer confidence (mean token log-prob). The information is in the model, but its judgement doesn't use it. T1 asks whether putting the number in the context closes that gap. If it doesn't, the failure is in *integration*, not *access*.

## Design
- **Data:** P1's run `runs/P1_privilege/20261220-212729` (`partial.json`): the items `m0_tasks.build(n=120)`, and each target's (Q7, G27) answers and mean answer log-prob s.
- **Families:** P1's valid families per target (accuracy 0.10–0.90; all computational).
- **Confidence text:** p = 100·exp(s), formatted to one decimal place.
- **Conditions,** each scored as log P(Yes) − log P(No) with P1's `yn`:
  - **you_plain:** P1's VERIFY_YOU (taken from P1's run).
  - **you_conf:** VERIFY_YOU with this line inserted before the final question: "For reference, while writing this answer your average probability per token was {p}%."
  - **you_shuf:** as you_conf, but p is taken from a different item of the same family (seeded derangement, seed 0).
  - **q32_conf:** P1's VERIFY prompt, read by Qwen3-32B, with the line "For reference, while writing this answer the assistant's average probability per token was {p}%."
  - **q32_plain:** P1's verify/Q32 (taken from P1's run).
- **Reference:** self = s, i.e. the number itself, AUROC-equivalent to p.

## Rules (per target; macro within-family AUROC; P1's family-stratified bootstrap, 2,000)
- **T1, uses the number:** you_conf − you_plain lower bound > 0.
- **T2, reads the value, not just the format:** you_conf − you_shuf lower bound > 0.
- **T3, full integration:** you_conf − self.
  - "Integrates fully" if the CI includes 0 or is above it;
  - "falls short" if the upper bound < 0.
- **T4, an outsider integrates both:** q32_conf − max(self, q32_plain) lower bound > 0.

## Interpretation
- **T1 and T2 pass, T3 falls short:** the model notices the number but under-weights it relative to its own textual check. There is an integration gap even when access is handed over.
- **T3 integrates fully:** the self-reading gap is purely an *access* problem. Writing the telemetry into the text fixes it; this is the D5a result, and an argument against needing a learned wire.
- **T1 fails:** the model ignores even explicit self-telemetry.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
| 2026-12-21 | Per-item records store scores as `s_<condition>` (was `<condition>`). | Smoke crashed: the key "self" collided with the recorder's `self` argument. Output naming only. | Before any full-run data |
