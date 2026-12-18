# SheafMind Design & Engineering Notes

This log tracks architectural refinements, mathematical corrections, and pre-experiment hardening completed on the SheafMind engine before launching the RTX 4090 LLM experiments.

---

## 2026-12-18 — Pre-Experiment Hardening (Addressing Core Weaknesses)

Before moving into Python / PyTorch experiments, four structural weaknesses were identified and resolved:

### 1. Strictly Gauge-Invariant 3D Diffusion Geometry (`src/engine/geometry.ts`)
- **Problem:** The naive diffusion distance formula
  $$d_\tau^2(u, v) = \sum_{k} e^{-2\tau \lambda_k} \left\| \psi_k(u) - \psi_k(v) \right\|^2$$
  is **not** invariant under arbitrary local gauge transformations $g_u \neq g_v \in U(d)$ because eigenvectors transform as $\psi_k(u) \mapsto g_u \psi_k(u)$. Consequently, clicking *Apply Random Gauge Transform* preserved the eigenspectrum $\{\lambda_k\}$ and Dirichlet energy $\mathcal{E}(x)$ but altered the pairwise distances $D_\tau(u, v)$.
- **Fix:** Replaced with the exact **quotient Sheaf Heat-Kernel Metric** minimizing over all relative local gauge alignments $W \in U(d)$:
  $$K_{2\tau}(u, v) = \sum_{k=0}^{N-1} e^{-2\tau \lambda_k} \psi_k(u) \psi_k(v)^\dagger \in \mathbb{C}^{d \times d}$$
  $$d_{\tau,\text{inv}}^2(u, v) = \min_{W \in U(d)} \sum_k e^{-2\tau \lambda_k} \left\| \psi_k(u) - W \psi_k(v) \right\|^2 = \operatorname{Tr}(K_{2\tau}(u, u)) + \operatorname{Tr}(K_{2\tau}(v, v)) - 2 \| K_{2\tau}(u, v) \|_*$$
  where $\|M\|_* = \sum \sigma_i(M)$ is the nuclear norm:
  - For $d = 1$: $\|M\|_* = |M|$ (reduces identically to classical diffusion distance when $U = I$).
  - For $d = 2$: exact closed-form identity $\|M\|_* = \sqrt{\|M\|_F^2 + 2|\det(M)|}$ (zero iteration, machine precision).
- **Verification:** Added **Theorem 6** to [src/engine/__tests__/engine.test.ts](file:///Users/paulcrichton/Qualia/src/engine/__tests__/engine.test.ts). Verified for both $U(1)$ and $U(2)$ dense frustrated graphs that random local gauge transformations leave all pairwise diffusion distances invariant to $< 10^{-10}$ and keep Procrustes-aligned 3D MDS coordinates frozen to $< 10^{-8}$.

### 2. Formalizing the Physical-to-Gauge Dictionary & Non-Unitary Diagnostics (`src/engine/dictionary.ts`)
- **Problem:** Two gaps stood between SheafMind and empirical neural/LLM data:
  1. No explicit mathematical dictionary mapping empirical time-series or hidden states into $(w_e, U_{u \to v})$.
  2. LLM layer-to-layer maps are real, non-unitary, and dissipative (LayerNorm + nonlinearities + residual streams), risking false holonomy artifacts if blindly forced into $U(d)$.
- **Fix:** Implemented [src/engine/dictionary.ts](file:///Users/paulcrichton/Qualia/src/engine/dictionary.ts) with:
  - **`polarDecomposeUnitary(T)`:** Exact Polar Decomposition $T = U P$ via Hermitian eigendecomposition of $T^\dagger T$, returning the closest unitary rotation $U \in U(d)$, singular values, condition number, and scale-invariant **Non-Unitarity Ratio** $\|T / s_{\text{rms}} - U\|_F / \sqrt{d} \in [0, 1]$ (0 for pure unitary transport; large for dissipative stretch / rank collapse).
  - **`inferPhaseLockingSheaf` (Dictionary 1 — Neuroscience / Oscillators):** Computes complex Phase-Locking Values $\text{PLV}_{u \to v} = r_{uv} e^{i\theta_{uv}}$ from multi-channel complex analytic signals, yielding manifestly gauge-covariant $U(1)$ sheaves.
  - **`inferLinearTransportSheaf` (Dictionary 2 — LLM Residual Streams / Recurrent Depth):** Fits complex ridge-regression transition maps $T_{u \to v}$ across empirical trajectories, extracts $U_{u \to v}$ via polar decomposition, weights edges by explained variance $R^2$, and reports `meanNonUnitarity` alongside the inferred sheaf.
- **Verification:** Added unit tests in [src/engine/__tests__/engine.test.ts](file:///Users/paulcrichton/Qualia/src/engine/__tests__/engine.test.ts) confirming exact PLV phase-lag recovery, exact unitary vs. dissipative stretch separation (`nonUnitarityRatio < 1e-12` vs. `> 0.35`, exact condition number recovery), and $U(2)$ trajectory transport recovery ($R^2 > 0.999$).

### 3. Literature Verification & Phased Experiment Gating (`RESEARCH_PLAN.md`)
- **Problem:** Initial literature notes came from a secondary conversation summary without direct arXiv/DOI verification, and all 5 RTX 4090 experiments were listed flatly without a strict MVP gate.
- **Fix:** Verified primary arXiv IDs and DOIs (`arXiv:2410.13787`, `arXiv:2505.13763`, `arXiv:2601.01828`, `arXiv:2603.21396`, `arXiv:2412.06769`, `arXiv:2502.05171`, `DOI:10.1371/journal.pbio.1002400`, `DOI:10.1016/j.tics.2014.01.006`, `DOI:10.1016/j.tics.2020.02.007`), updated Experiment 3 to use the Polar Decomposition non-unitarity diagnostics, and structured the roadmap into **Phase 0 (Complete) -> Phase 1 (Single-Path MVP: Exp. 3 or Exp. 1) -> Phase 2 (Gated)**.

---

## Verification Summary
- **Vitest Suite:** `9/9` mathematical proofs passing (`src/engine/__tests__/engine.test.ts`).
- **Production Build:** `tsc -b && vite build` clean with zero errors.
