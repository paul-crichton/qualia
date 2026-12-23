# Serotonergic Psychedelics, Valence, and Simulated Annealing on $\mathcal{M}_{\text{loop}}$

**Date:** 2026-12-23  
**Scope:** Theoretical synthesis connecting peer-reviewed psychedelic & computational-psychiatry neuroscience to our $\mathcal{M}_{\text{loop}} = \mathbb{T}^k \times S^{M-1}_+ \times \mathcal{W}$ dynamical model. All mathematical simulations test pure dynamical properties of trapped attractors and make **no claims** about artificial subjective experience.

---

## 1. Peer-Reviewed Neuroscience Grounding

1. **REBUS & Entropic Brain (Carhart-Harris & Friston, 2019):** 5-HT2A receptor agonism on deep Layer-5 pyramidal neurons desynchronizes cortical rhythms, elevates signal entropy (pushing LZ complexity / PCI *above* normal waking), and relaxes the precision-weighting of rigid high-level priors.
2. **CSTC Thalamic Gating (Vollenweider; Preller et al., 2019):** Serotonergic psychedelics attenuate thalamic sensory gating, allowing substantially more unfiltered bottom-up sensory and interoceptive data to reach cortex.
3. **Subjective Time Dilation (Wittmann et al., 2007; Yanakieva et al., 2019):** Predictive-processing models tie perceived time to the rate of unpredicted state updates. Elevated bottom-up prediction error per second stretches perceived duration — matching our warped proper-time arc length $\tau(T) = \sum \|\theta_{t+1} - \theta_t\|_2$ on $\mathbb{T}^k$.
4. **PTSD / Depression as Rigid Stuck Loops & Valence as Error Velocity:**
   - Neuroimaging links depressive rumination and PTSD to rigid, low-entropy attractors (DMN / sgACC hyper-connectivity and hyper-precise threat priors that fail to update in safe contexts).
   - **Joffily & Coricelli (2013)** formalize **valence** as the *rate of change of prediction error*: **negative valence** = sustained, unresolvable prediction error (stuck loop); **positive valence** = resolving error and moving toward viable states. Emotional numbing lowers acute sensory gain ($u_{\text{ext}} \to 0$) but starves the loop of corrective evidence.
5. **Post-Acute Recalibration (Psychoplastogens & Critical-Period Reopening):**
   - Beyond acute entropy, psychedelics promote prefrontal dendritic spine plasticity (Shao et al., 2021) and reopen social-reward learning critical periods for days to weeks (Nardou et al., 2023, Gül Dölen's lab, *Nature*).
   - Therapeutic recalibration behaves like **simulated annealing**: temporary flattening of the energy landscape + plasticity lets the system escape a trapped local minimum and settle into a healthier baseline once normal prior precision returns.

### Essential Clinical & Scientific Caveats
- **Entropy is valence-neutral:** High entropy alone does not cause positive valence; acutely, relaxed priors can amplify panic or disorientation. Safe **set, setting, and therapeutic integration** steer where the recalibrated baseline settles.
- **Acute state vs. post-acute baseline:** The goal is not remaining in a high-entropy state, but settling into a more flexible post-acute equilibrium.
- **Clinical nuance:** Phase 3 PTSD trials are primarily for MDMA-assisted therapy and Phase 2 trials show durable psilocybin benefits in depression; psilocybin-for-PTSD data remain early-stage, expectancy/unblinding confounds are real, and psychedelics are contraindicated in psychotic-spectrum vulnerability.

---

## 2. Four States on One Unified Phase Diagram ($\mathcal{M}_{\text{loop}} = \mathbb{T}^k \times S^{M-1}_+ \times \mathcal{W}$)

| State | Dynamical Regime | Entropy / PCI | Proper Time $\tau(T)$ |
| :--- | :--- | :--- | :--- |
| **Normal Waking** | Balanced $\gamma \in (0.5, 0.9)$, active $\kappa > 0$, moderate $\eta$ | High | Normal flow |
| **Anesthesia** | Contractive die-out ($\rho < 1$) or propofol 1D phase-lock ($\gamma \to 1, \kappa = 0$) | **Very Low** | Stops (~0) |
| **PTSD / Rumination** | **Obsessive Stall:** high $\gamma$, low $\kappa$, over-weighted threat prior ($\eta u_{\text{threat}}$); numbing = $u_{\text{ext}} \to 0$ | **Reduced** | Stuck / repetitive |
| **Serotonergic Psychedelics** | **Simulated Annealing:** transiently lower $(\eta, \gamma)$, raise $u_{\text{ext}}$ → high $H(p_t)$, high $s_t$ | **Above Waking** | Dilated / stretched |

---

## 3. Architectural Upgrades This Suggests for `loop_awareness/`

1. **Valence = Progress Velocity (Not Just Raw Error):** Distinguish a *hard-but-resolving* stream (error dropping → stay focused!) from a *stuck-non-resolving* loop (sustained high dwell fatigue + zero progress → trigger escape!).
2. **Triggered Simulated Annealing + Slow Prior Plasticity:** In our original `L1` equations, fixed salience priors $u_m$ meant a heavily over-weighted trap could recapture the spotlight even after brief habituation. Adding **triggered annealing** (temporarily lowering $(\eta, \gamma)$ when stall-fatigue exceeds a threshold) paired with **slow prior plasticity** (updating $u_m$ toward observed progress) allows the loop to *permanently* escape a deceptive local minimum and recalibrate its baseline once normal $(\eta, \gamma)$ are restored.
