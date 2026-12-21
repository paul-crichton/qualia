# Protocol C3: Is Huginn's hidden recurrence depth decodable from its internal state, including where the self-report is made?

**Status:** LOCKED 2026-12-20, before any C3 data. **Hardware:** RTX 4090. **Model:** Huginn-0125, fp32 (loaded as in C1/C2).
**Follows:** C2, where the effort self-report did not track depth K. If K *is* decodable at the report position, the information was available and the report ignored it.

## 1. Questions
1. **Depth:** can a linear probe recover log₂ K from:
   - (a) the prompt's last-token recurrent state after K steps;
   - (b) the final-layer hidden state at the report position (C2's effort suffix, run at 32 steps on the K-step cache)?
2. **Parity** (`Claude/adapter-mathematics.md` §C2 predicts it from the negative-real eigenmodes): can a probe tell K = 2j from K = 2j + 1 for j ∈ {4, 8, 16, 32}, i.e. K ∈ {8, 9, 16, 17, 32, 33, 64, 65}, from the prompt's last-token recurrent state?

## 2. Design
- **Prompts:** C1's 40 prompts (20 reasoning, 20 control).
- **Depth set:** K ∈ {4, 8, 16, 32}.
  - State (a): `latent_states[0, -1]` of the prefix forward with K steps.
  - State (b): the `ln_f` output at the last suffix token, using C2's first effort suffix, 32 steps, latest-m4 cache, the same seeding as C2.
- **Parity set:** K ∈ {8, 9, 16, 17, 32, 33, 64, 65}; state (a) only.
- **Probes:**
  - leave-one-prompt-out: all of a prompt's states are held out together;
  - PCA to 10 components, fitted on the training fold;
  - **depth:** ridge regression (α = 1.0) on log₂ K;
  - **parity:** logistic regression (L2, C = 1.0) on K mod 2.

## 3. Measures and decision rules
- **Depth:** the within-prompt Spearman ρ between predicted and true log₂ K (4 depths per prompt), averaged over prompts; item (prompt) bootstrap 2,000.
  - **Decodable** if the CI lower bound > 0.3, for (a) and (b) separately.
  - **Permutation null:** K labels shuffled within prompt, 200 permutations; the 95th percentile of the null mean ρ is reported.
- **Parity:** leave-prompt-out accuracy over all 320 states, prompt bootstrap.
  - **Decodable** if the CI lower bound > 0.60.
  - Also reported per j. The maths memo predicts parity fades with depth, so it should be strongest at j = 4.
- **Reported, no rule:** the same depth probe trained on state (b) at matched content quality (C2's cosine covariate added as a regressor), plus reasoning vs control prompts.

## 4. What it means
- **(b) decodable:** the report position carries depth information that the effort answer (C2) didn't use. A clean "known but not said", and the target for M3's trained monitor.
- **(a) decodable but (b) not:** depth information doesn't survive into the report computation. The report *couldn't* have used it, which changes M3's design: the monitor must read the prompt states.
- **Parity decodable:** a direct empirical signature of the period-2 recurrence mode (C1's negative-real eigenvalues), and a depth-related variable that no text correlates with.

## 5. Threats
- **Depth changes content** (C2: cosine 0.73 at K = 4). Probe (a) can decode depth from content differences, which is a weaker claim than reading a clock; the matched-content analysis is reported. Parity pairs differ by one step, and content changes very little between K and K + 1 for K ≥ 16, so parity is the cleaner clock test.
- Small n (40 prompts). One model.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
