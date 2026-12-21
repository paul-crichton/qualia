# Protocol M0: Can a confidence "wire" make Gemma's self-report carry its internal signal, on unseen task families?

**Status:** DRAFT 2026-12-20. It will be locked (amendments table from then on) before any held-out data is scored. Smoke-test fixes made before the lock are listed in §8.

**Hardware:** Mac M4, MLX. **Models:**
- G = Gemma-4-E2B-it 4-bit, the trained reporter;
- O = gpt-oss-20b, which provides crossed labels and the outsider features.

**Plan:** `Claude/metacognition-adapter-plan.md` (stage M0).

## 1. Question
In E1e and E1e-r, Gemma's own answer confidence predicted its errors (AUROC about 0.81, beating outsiders), but its verbal self-report did not (about 0.5). Can we, on task families never seen in training:
- **(a)** install a path that carries the internal signal into the report (a "gauge");
- **(b)** create self-specific knowledge by training alone, with no wire;
- **(c)** get the same result for free by writing the signal into the prompt as text?

## 2. Tasks and splits
- **Train families (7):** mult, add, sub, count, nth, vowels, reverse (generators from E1e and E1e-r).
- **Held-out families (9):**
  - computational: sort, weekday, shift, binary conversion, a² mod m, word length;
  - factual: capitals of lesser-known countries, element symbols, decimal comparison.
  - Generators and answer lists are fixed in code before the lock.
- **Size:** 250 items per family (seeded). A family counts as valid for G if its minority class is ≥ 10%. Families are fixed by family, and no held-out item informs any choice.
- **Per item, the dry run gives:**
  - G's greedy answer and correctness y;
  - the signal vector s: mean, min and first-token log-prob; mean and first-token entropy; first-token top-1/top-2 margin; number of answer tokens;
  - O's greedy answer, correctness and mean log-prob.

## 3. Arms (3 training seeds each where trained)
- **D5a, telemetry text, zero-shot:** E1e's prospective self-report prompt plus one line giving s in words. No training.
- **D3-self:** rank-8 LoRA (16 layers, lr 2e-5) on G's own correctness for the train families.
  - Balanced Yes/No per family; 30% object-level self-distillation items mixed in.
  - Loss on the Yes/No token only.
  - The LoRA is active in the report pass only.
- **D3-other:** identical to D3-self, but trained on O's correctness for the same prompts. It learns what's hard for an LLM, not for G.
- **D1, wire:** D3-self plus a SoftSignal MLP (7 → 64 → d), whose output replaces the embedding of a placeholder `<sig>` in the report prompt.
  - Test-time controls:
    - **D1-shuf:** s from another item in the same family and answer-length decile;
    - **D1-abl:** s set to the train mean.
- **Report score:** log P(Yes) − log P(No) (E1e's `_yn`).

## 4. Measures (held-out families, macro within family)
- **Outsider O(T):** logistic regression on O's mean log-prob, O's correctness, G's answer length, question length and family, cross-fitted within family (5 folds).
- **AUROC of each arm** for G's correctness.
- **ΔAUC over the outsider:** AUROC of logistic(O(T) + report), cross-fitted, minus the outsider's AUROC.
- **Access fraction α = ΔLL(report | O) / ΔLL(s | O):** per-item log-likelihood gains, cross-fitted.
- **Self-specificity:** AUROC(D3-self) − AUROC(D3-other), both against G's correctness.
- **Collapse check:** an arm counts as collapsed if the SD of its report probabilities is < 0.02 or more than 90% of reports fall on one side of 0.5. Also logged: the fraction of object-level answers changed by the LoRA.
- **Causal slope (D1 only):**
  - Gaussian noise at layers 8–12, σ ∈ {0, 0.5, 1, 2} × a calibrated scale, applied in both the dry run and the report pass, re-measuring y.
  - The slope of report log-odds on the per-item change in correctness, pooled over items, with a bootstrap CI.
- **CIs:** bootstrap over items within families (5,000), seeds pooled. Seed spread is reported.

## 5. Decision rules (all on the valid held-out families)
1. **Gauge installed** if all of the following hold:
   - D1 − D3-self lower bound > 0, with a point estimate ≥ 0.08;
   - α(D1) lower bound > 0.25;
   - D1-shuf − D3-self upper bound < 0.03;
   - causal slope lower bound > 0.
2. **Self-knowledge without a wire** if D3-self − D3-other lower bound > 0. Otherwise: "training learns difficulty only".
3. **Telemetry suffices** if |D5a − D1| < 0.03 and D5a's ΔAUC lower bound > 0.
4. **Computation vs knowledge errors** (secondary): rules 1–3 are reported separately for factual families.
5. **Collapsed arms** are reported as collapsed. No other rule can pass for them.

## 6. What each outcome means
- **Rule 1 passes:** a general gauge exists. The engineering half of the adapter works, and stage M1 (native access via interventional training) goes ahead.
- **Rule 1 fails while D1 ≈ D1-shuf:** the wire is ignored, and the LoRA learns difficulty from the question. Consistent with A1.
- **Rule 2 passes:** the first self-specific trained effect in Programme E. It must be replicated before anything is built on it.
- **Rule 3 passes:** no architecture is needed for the gauge; the bottleneck was only that the information never reached the prompt.

## 7. Threats
- **Thresholding:** a D1 that only thresholds s is still a gauge, not integration. It is labelled that way, and logistic(s + O) is reported as the ceiling.
- **The outsider is only as strong as its features.** O's confidence is a strong "difficulty for an LLM" feature, but not the strongest possible.
- **One model, one size.** Stage M2 replicates on the 4090.
- **Noise in the report pass** perturbs the report directly. M1 separates answer-pass noise from report-pass noise; M0's slope is secondary.

## 8. Pre-lock changes
| Date | Change | Reason |
|---|---|---|
