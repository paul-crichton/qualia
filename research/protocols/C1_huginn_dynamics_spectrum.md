# Protocol C1 — Does Huginn's latent recurrence rotate or just contract?

**Status:** locked 2026-12-20, before any data. **Hardware:** RTX 4090. **Model:** `tomg-group-umd/huginn-0125`, fp32. Replaces the holonomy analysis of Exp 3, which the review found invalid: conjugate bug, arbitrary mod-4 cycle, uncalibrated gates.

## 1. Question
SheafMind's founding hypothesis is that useful latent recurrence behaves like a **unitary oscillator**, rotating without decaying. Exp 3 claimed Huginn is instead a "contractive fixed-point attractor", but its pipeline couldn't detect rotation at all.

Here we measure the dynamics directly. The recurrence is x_{k+1} = F(x_k), with F(x) = core_block(adapter([x, e])) applied to the whole sequence state. We take the Jacobian J of F at the state reached after K steps and examine:
- its dominant eigenvalues (Arnoldi with finite-difference Jacobian–vector products);
- trajectory statistics.

## 2. Design
- **Prompts:** 20 reasoning (multi-step arithmetic and logic word problems) and 20 control (plain descriptive sentences), length-matched within ±20% tokens. Defined in the code, fixed before data.
- **Recurrence:** seed 0 for the random initial state (`initialize_state`); K = 64 steps, then the Jacobian is taken at x_64. Also at x_8, to see the early regime.
- **Jacobian–vector products:** central differences (F(x+εv) − F(x−εv))/2ε, with ε = 1e-3·‖x‖/‖v‖, in fp32.
- **Arnoldi:** Krylov dimension m = 40, started from a unit random vector (seed 1), with full reorthogonalisation. We report the 10 largest-modulus Ritz values and their residuals.
- **Self-test before any model data:** the same Arnoldi code recovers the top eigenvalues of a synthetic 20,000-dimensional linear map with known complex eigenvalues (moduli 0.95 and 0.8, angles 0.5 and 0 rad) to within 0.02. The run aborts if this fails.
- **Trajectory statistics (no Jacobian):**
  - the empirical contraction rate ρ_emp, the geometric mean of ‖δ_{k+1}‖/‖δ_k‖ over k = 48…63, where δ_k = x_{k+1} − x_k;
  - the mean cosine between successive δ's over the same steps. +1 means monotone approach, −1 a period-2 flip, and intermediate or oscillating values mean rotation.

## 3. Decision rules (on the dominant Ritz value λ₁ at x_64, median over all 40 prompts)
- **Unitary-like oscillator:** |λ₁| ≥ 0.95 **and** |arg λ₁| ≥ 0.2 rad.
- **Contractive with rotation:** |λ₁| < 0.95 and |arg λ₁| ≥ 0.2 rad.
- **Contractive, monotone:** |λ₁| < 0.95 and |arg λ₁| < 0.2 rad.
- **Marginal / non-contractive:** |λ₁| ≥ 0.95 and |arg λ₁| < 0.2 rad. This would mean slow convergence, or no convergence, along a real direction.
- **Consistency check:** ρ_emp should be within 0.1 of |λ₁| for most prompts. If not, the trajectory hasn't reached the linear regime; we report that, and rely on the trajectory statistics.
- **Reasoning vs control:** we report the difference in |λ₁|, |arg λ₁| and ρ_emp, with a permutation p-value over prompts. No threshold; Exp 3's "+33%" claim is revisited descriptively.

## 4. Threats
- **Finite differences in fp32:** ε is checked by comparing the JVP at ε and ε/4 on 3 prompts (relative difference reported).
- **Arnoldi finds the dominant part of the spectrum only.** A rotation hidden in subdominant modes wouldn't be the asymptotic dynamics anyway.
- **Sequence coupling:** attention couples positions, so J is the full-sequence Jacobian. That is the right object for the recurrence as run.
- **One model, one seed, K = 64.** The x_8 analysis shows whether the early transient differs.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
| 2026-12-20 | Model loaded from the local snapshot (revision bb6621b6). `_tied_weights_keys` is patched to the dict form transformers 5.20 requires, the lm_head–embedding tie is asserted, and a next-token sanity check is logged. **Descriptive addition:** the type of λ₁ (real-positive \|arg\| < 0.05; real-negative \|arg\| > π − 0.05, a period-2 flip; or complex), plus the median \|λ₁\| among complex λ₁ only. The decision rule is unchanged. A real-negative λ₁ counts toward "rotation" under §3, so the split shows whether a "rotation" verdict is really oscillation or flipping. | Smoke test (4 prompts, no C1 data): remote code failed to load under transformers 5.x. Some λ₁ were real-negative (0.95∠π). | Before: smoke test only |
