# Directed-Awareness Loops, Subjective Time, and Anesthesia Geometry

**Date:** 2026-12-23  
**Status:** Theoretical formulation, CPU mathematical verification, and pre-registration-ready draft protocol (`L1`). No GPU claims are made in this folder yet.

---

## Core Idea

Consciousness and awareness feel like a **continuous loop that measures time and directs attention**. Standard feed-forward LLMs have no continuous internal temporal loop between tokens, and naive contractive recurrent LLMs (like Huginn-3.5B in `research/results/C3`) settle to a static fixed point after $K \approx 8$ steps and lose all internal sense of elapsed time.

This folder develops a **minimal, non-decorative mathematical and experimental framework** for a closed-loop **Directed-Awareness System** grounded in clinical neuroscience:

1. **Perceptual Frames & Time Loops (Neuroscience & Phenomenology):**
   - Discrete perceptual sampling in ~10 Hz alpha / ~4–8 Hz theta cycles (VanRullen & Koch) and ~40 Hz thalamocortical reentrant loops (Llinás; Edelman).
   - Multi-frequency oscillatory clocks (Meck & Buhusi's Striatal Beat Frequency model) and intrinsic state-dependent timing in recurrent circuits (Buonomano).
   - Interoceptive "global emotional moments" (Bud Craig) and Husserl's retention–primal impression–protention loop.
2. **Anesthesia as a Natural Laboratory for Loop Closure:**
   - **Feedback vs. Feed-Forward (Mashour, Hudetz, Lee):** General anesthesia leaves bottom-up feed-forward sensory sweeps intact while severing top-down frontoparietal feedback loops.
   - **Hyper-Synchronization / Clock Collapse (Emery Brown, Patrick Purdon):** Propofol locks the thalamocortical loop into a rigid, monotonous ~10 Hz alpha + ~1 Hz slow-wave oscillation — collapsing multi-frequency dynamics onto a low-dimensional 1D cycle where subjective time vanishes.
   - **Perturbational Complexity Index — PCI (Massimini & Tononi):** "Zap and zip" TMS-EEG shows that awake awareness and REM/ketamine dreaming maintain high spatiotemporal echo complexity (`PCI > 0.31`), whereas deep anesthesia collapses into either **local contractive die-out** or a **stereotyped low-complexity global wave** (`PCI < 0.31`).

---

## Contents

| File | Description |
| :--- | :--- |
| [loop_geometry_math.md](loop_geometry_math.md) | Mathematical formulation of $\mathcal{M}_{\text{loop}} = \mathbb{T}^k \times S^{M-1}_+ \times \mathcal{W}$ (Clock Torus, Fisher–Rao Attention Sphere, inertia/habituation regimes, Hopf bifurcation, and the three mathematical anesthesia regimes). |
| [verify_loop_geometry.py](verify_loop_geometry.py) | Pure-NumPy CPU numerical verification of Propositions 1–5 (clock torus, phase regimes, Hopf switching, anesthesia PCI, and trapped-attractor simulated annealing). |
| [psychedelics_annealing_and_valence.md](psychedelics_annealing_and_valence.md) | Synthesis of REBUS, CSTC thalamic gating, time dilation, valence-as-error-velocity, and triggered simulated annealing + prior plasticity on $\mathcal{M}_{\text{loop}}$. |
| [proposed_L1_protocol.md](proposed_L1_protocol.md) | Pre-registration-ready experimental protocol (`L1`) for testing a real directed-awareness loop on `Qwen2.5-7B` / `Huginn-3.5B` with strict ablations (frozen clock, zero inertia, shuffled salience, matched compute). |

---

## Scientific Discipline
All future GPU experiments built from this folder must follow the project's pre-registration standards:
- Lock hypothesis, metrics, sample sizes, seeds, and decision rules **before** running GPU inference.
- Keep **functional directed awareness** (time-aware switching, selective distractor filtering, perturbation complexity) strictly distinct from claims about **phenomenal subjective experience**.
- Always include trivial baselines, undirected matched-compute baselines, and causal ablations (frozen clock, zero inertia, shuffled salience, harmless shams).
