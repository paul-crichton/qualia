# C1 results — Huginn-0125 latent recurrence: Jacobian spectrum (RTX 4090)

**Protocol:** `protocols/C1_huginn_dynamics_spectrum.md` (locked; 1 pre-data amendment). **Run:** `runs/C1_huginn/20261220-145010`. 40 prompts (20 reasoning, 20 control), fp32, K = 64 recurrence steps, Arnoldi m = 40 on finite-difference JVPs. **Elapsed:** 2.5 min.

**Checks passed:**
- Arnoldi self-test on a synthetic 20,000-dim map (recovered 0.950∠±0.500 and 0.800);
- JVP ε vs ε/4 relative difference 0.003;
- median Ritz residual of λ₁ 0.03;
- empirical contraction rate within 0.1 of |λ₁| on 85% of prompts.

## Pre-registered verdict: **contractive with rotation**
| Measure (at x₆₄) | Value |
|---|---|
| median \|λ₁\| | **0.87** (IQR 0.83–0.91); 2 of 40 prompts ≥ 1 |
| median \|arg λ₁\| | 2.27 rad |
| type of λ₁ (amendment 1) | 47.5% complex pair, **37.5% real-negative (period-2 flip)**, 15% real-positive |
| median \|λ₁\| among complex λ₁ | 0.84 |
| fraction of the top-10 Ritz values that are complex | 0.95 |
| empirical contraction ρ_emp (steps 48–63) | 0.90 |
| mean cosine between successive updates | −0.47 (alternating, not monotone) |
| at x₈ | median \|λ₁\| 0.91, \|arg\| 2.64 |

**Reasoning vs control** (descriptive, permutation p):
- \|λ₁\|: 0.94 vs 0.91 (p = 0.53);
- ρ_emp: 0.906 vs 0.907 (p = 0.97);
- \|arg λ₁\|: 1.49 vs 2.33 (p = 0.03). Reasoning prompts lean less toward period-2 flipping.
- Reasoning prompts are still moving more at step 64 (median ‖δ₆₄‖ 0.093 vs 0.007).

## Reading
Huginn's recurrence is neither of the pictures the project started with:
- **Not a unitary oscillator** (SheafMind's hypothesis): the leading modes lose ~10–15% of their amplitude per step, and |λ₁| < 0.95 for almost every prompt.
- **Not a monotone contraction to a fixed point** (Exp 3's claim): the slowest-decaying modes rotate or alternate sign. Almost the whole leading spectrum is complex, and successive updates point in opposing directions (cosine −0.47).

The latent state **spirals or zig-zags into its fixed point**, a damped oscillation. There's no "+33% more rotation for reasoning" (Exp 3). If anything, reasoning prompts sit closer to slow, real-ish convergence, and still haven't settled by step 64. One model, one seed, one depth (K = 64).
