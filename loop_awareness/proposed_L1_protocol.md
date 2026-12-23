# Proposed Protocol L1 — Directed-Awareness Loop & Perturbational Complexity

**Status:** Draft protocol (NOT yet run on GPU). Commit and lock before collecting any LLM data.  
**Backbones:** `Qwen/Qwen2.5-7B-Instruct` (bf16) and `Huginn-3.5B` (recurrent latent backbone).

---

## 1. Hypotheses

- **H1 (Time-Aware Stall Disengagement):** Wrapping a frozen LLM in our $(\mathbb{T}^k, S^{M-1}_+)$ controller with active clock-driven habituation ($\kappa > 0$) enables the system to disengage from an unsolvable / high-salience trap sub-task and complete a solvable sibling sub-task within a fixed tick budget, outperforming both an undirected baseline and a frozen-clock lesion ($\kappa = 0$) at matched compute.
- **H2 (Distractor Filtering via Fisher–Rao Inertia):** Positive attentional inertia ($\gamma \in (0.5, 0.9)$) selectively preserves target accuracy under transient high-salience distractor spikes compared to $\gamma = 0$.
- **H3 (Perturbational Complexity / Anesthesia Analogue):** Measuring Lempel–Ziv Perturbational Complexity (PCI) of an activation impulse across recurrent ticks separates an active closed-loop regime from both a contractive/severed-feedback regime and a rigid phase-locked regime.

---

## 2. Mandatory Controls & Ablations

1. **Undirected matched-compute baseline:** Same LLM, same total tick/token budget, no $(\mathbb{T}^k, S^{M-1}_+)$ router.
2. **Frozen-clock / zero-habituation lesion ($\kappa = 0$):** Tests whether the clock-driven dwell fatigue specifically causes stall disengagement.
3. **Zero-inertia lesion ($\gamma = 0$):** Tests whether Fisher–Rao geodesic inertia specifically causes distractor resistance.
4. **Shuffled-salience control:** Randomly permutes salience scores $u_{t,m}$ across streams at each tick (must collapse selectivity to chance/undirected baseline).
5. **Trivial heuristic baseline:** Simple round-robin / fixed-timeout switcher (must be reported honestly alongside the geometric controller — if round-robin matches or beats $(\mathbb{T}^k, S^{M-1}_+)$, report that cleanly!).
6. **Per-item logging & uncertainty:** Minimum $N = 100$ independent paired tasks across $\ge 3$ random seeds, with 95% bootstrap confidence intervals and full per-item outputs saved.

---

## 3. Scope Disclaimer

Passing H1–H3 would establish **functional time-aware attentional control** and a **measurable dynamical complexity signature**. It would **not** establish phenomenal subjective experience.
