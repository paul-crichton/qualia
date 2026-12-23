# Mathematical Geometry of a Time-Measuring, Directed-Awareness Loop

**Date:** 2026-12-23  
**Purpose:** Develop the minimal, non-decorative dynamical geometry for a closed-loop directed-awareness system *before* running LLM experiments. Every geometric object below corresponds directly to a falsifiable behavioral prediction and a concrete ablation.

---

## 1. The Product Manifold of a Directed-Awareness Loop

A directed-awareness loop evolves on a three-part product manifold:
$$\mathcal{M}_{\text{loop}} = \underbrace{\mathbb{T}^k}_{\text{Clock Torus}} \times \underbrace{S^{M-1}_+}_{\text{Attention Sphere}} \times \underbrace{\mathcal{W}}_{\text{Working-Memory Fiber}}$$

Each factor solves one exact mathematical failure mode:
1. **$\mathbb{T}^k$ (Clock Torus):** prevents the contractive fixed-point temporal blindness observed in Huginn (`C3`, where time readability vanished past $K \approx 8$).
2. **$S^{M-1}_+$ (Fisher–Rao Attention Sphere):** enforces a genuine low-bandwidth attentional bottleneck with geodesic switching cost (preventing distractor thrashing) and clock-driven habituation (preventing infinite stalls).
3. **$\mathcal{W}$ (Working-Memory Fiber):** stores only what passes through the attentional bottleneck, making attention *causally* shape future state.

---

## 2. Why Contractive Loops Go Blind to Time — and the Clock Torus $\mathbb{T}^k$

### Proposition 1 (Temporal Blindness of Contractive Loops)
Let $h_{t+1} = F(h_t)$ be a recurrent loop with Lipschitz constant $c < 1$ and fixed point $h^*$, observed through readout noise $\varepsilon \sim \mathcal{N}(0, \sigma^2 I)$. Then the signal-to-noise ratio for distinguishing tick $t$ from $t+1$ decays exponentially:
$$\mathrm{SNR}(t) \le \frac{c^{2t} \|h_0 - h^*\|^2}{\sigma^2} \xrightarrow{t \to \infty} 0.$$
Once $t > \frac{1}{\ln(1/c)} \ln\!\left(\frac{\|h_0 - h^*\|}{\sigma}\right)$, the system loses all internal sense of elapsed time.

### Solution: Multi-Frequency Quasi-Periodic Torus $\mathbb{T}^k = (S^1)^k$
Represent internal phase as $k$ coupled $SO(2)$ oscillators with rationally independent angular velocities $\omega = (\omega_1, \dots, \omega_k)$ (fast, medium, slow — analogous to gamma/theta/delta bands):
$$\theta_{t+1} = \theta_t + \omega \cdot \big(1 + \beta \tanh(s_t)\big) \pmod{2\pi}, \qquad c_t = \big(\cos\theta_{t,j}, \sin\theta_{t,j}\big)_{j=1}^k \in \mathbb{T}^k.$$
- **Norm conservation:** $\|c_t\|_2 = \sqrt{k}$ for all $t \ge 0$ (zero contractive decay).
- **Non-repeating density (Kronecker's Theorem):** for rationally independent $\omega_j$, the trajectory never collapses to a fixed point or short cycle, preserving multi-scale elapsed time readout across $T \gg 10^3$ ticks.
- **Salience-warped proper time:** when $\beta > 0$ and $s_t \ge 0$ is instantaneous prediction error, the accumulated torus arc length
  $$\tau(T) = \sum_{t=0}^{T-1} \|\theta_{t+1} - \theta_t\|_2$$
  measures **intrinsic experiential time** (stretching during high surprise/novelty, compressing during idle repetition).

---

## 3. Fisher–Rao Geometry of the Attentional Spotlight ($S^{M-1}_+$)

Let $M$ candidate streams compete for awareness (e.g., external stream A, distractor stream B, internal deliberation, external tool verification). An attentional spotlight is a probability vector $p_t \in \Delta^{M-1}$.

Under the **Fisher–Rao information metric**, the diffeomorphism $\xi_t = \sqrt{p_t}$ maps $\Delta^{M-1}$ isometrically onto the positive orthant of the unit sphere $S^{M-1}_+$, with geodesic distance:
$$d_{\text{FR}}(p_t, p_{t+1}) = 2 \arccos\!\left(\sum_{m=1}^M \sqrt{p_{t,m}\,p_{t+1,m}}\right).$$

### Natural-Gradient Attentional Update (Replicator Dynamics with Inertia & Stall Habituation)
At each tick $t$, each stream $m$ presents a salience score $u_{t,m}$. Clock-driven **dwell fatigue** $d_{t,m}$ accumulates whenever attention stays on stream $m$ without making progress:
$$d_{t+1, m} = \lambda_d\, d_{t,m} + p_{t,m}\,(1 - \mathrm{prog}_{t,m}), \qquad \lambda_d \in (0, 1).$$
Minimizing the free-energy objective balancing salience reward, habituation, and KL/Fisher–Rao switching cost yields the closed-form multiplicative update on $S^{M-1}_+$:
$$p_{t+1, m} = \frac{p_{t,m}^{\gamma} \exp\!\big(\eta\,(u_{t,m} - \kappa\, d_{t,m})\big)}{\sum_{j=1}^M p_{t,j}^{\gamma} \exp\!\big(\eta\,(u_{t,j} - \kappa\, d_{t,j})\big)},$$
where $\gamma \in [0, 1]$ is **attentional inertia**, $\eta > 0$ is **spotlight sharpness**, and $\kappa \ge 0$ is **stall habituation**.

### Proposition 2 (Three Dynamical Regimes in $(\gamma, \kappa)$ Space)
1. **Distractor-Thrashing ($\gamma \approx 0$):** transient noise spikes hijack the spotlight.
2. **Obsessive Stall ($\kappa = 0$, high $\gamma$):** once locked onto an unsolvable high-salience stream, the spotlight never disengages.
3. **Adaptive Directed Awareness ($\gamma \in (0.5, 0.9)$, $\kappa > 0$):** filters brief distractors *and* disengages cleanly from unsolvable traps once dwell fatigue exceeds salience pull.

### Proposition 3 (Emergent Bistable Limit Cycle)
When two equally salient, non-progressing streams compete under $\kappa > 0$ and $\gamma > 0$, the coupled $(p_t, d_t)$ dynamics cross a Hopf-like transition into rhythmic alternation on $S^{M-1}_+$.

---

## 4. Three Mathematical Regimes of Anesthesia & Perturbational Complexity (PCI)

In clinical neuroscience, anesthesia abolishes awareness through distinct dynamical failures that map directly onto $\mathcal{M}_{\text{loop}}$:

| Clinical Regime | Biological Mechanism | Mathematical Mapping on $\mathcal{M}_{\text{loop}}$ | Perturbational Complexity (PCI) |
| :--- | :--- | :--- | :--- |
| **Awake Awareness** | Open, multi-frequency frontoparietal feedback loops | Quasi-periodic $\mathbb{T}^k$ + adaptive $(\gamma, \kappa)$ on $S^{M-1}_+$ | **High** (rich, non-repeating spatiotemporal echo) |
| **Contractive / Local Die-Out** | Severed feedback / burst suppression | Contractive loop $\rho(J) < 1$ (feedback gain cut) | **Low** (pulse decays locally at injection site) |
| **Propofol Hyper-Synchronization** | Rigid ~10 Hz alpha + ~1 Hz slow-wave phase lock | Collapsed 1D torus ($\omega_1 = \dots = \omega_k$) + rigid lock ($\gamma \to 1, \kappa = 0$) | **Low** (stereotyped, compressible 1D wave) |
| **Ketamine / REM Disconnection** | Intact internal cortical loops, gated sensory input | Intact $(\mathbb{T}^k, S^{M-1}_+)$ with external salience $u_{\text{ext}} \to 0$ | **High** (rich internal dynamics decoupled from world) |
