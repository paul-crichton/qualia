# SheafMind Research Program: Literature Review & Metacognitive LLM Experiment Plan

> **Working Document** · Anchored in the *Cellular Sheaf & Discrete Gauge Theory of Quantized Experience* implemented in [src/engine/](file:///Users/paulcrichton/Qualia/src/engine/).
> **Hardware Target:** Single NVIDIA RTX 4090 (24 GB VRAM, 1,008 GB/s memory bandwidth) + CPU/RAM for symbolic/numerical verification.

---

## 0. Theoretical Anchor (Mapping SheafMind to LLM Architecture)

The SheafMind formalism models bound experience and metacognition using five core mathematical objects:

| SheafMind Construct | Formal Definition | LLM / Mechanistic Interpretability Analog |
| --- | --- | --- |
| **Elementary Stalk** | $\mathcal{F}(v) \cong \mathbb{C}^d$ | Local hidden-state subspace / sparse autoencoder (SAE) feature group at layer or module $v$ |
| **Parallel Transport & Holonomy** | $U_{u \to v} \in U(d)$, $H_\gamma = \prod_{e \in \gamma} U_e$ | Representation transport across attention/MLP blocks; closed-loop curvature in recurrent-depth models ($\beta_1 > 0$) |
| **Dirichlet Tension** | $\mathcal{E}(x) = x^\dagger L_{\mathcal{F}} x$, floor $\lambda_0$ | Layer-to-layer logit-lens disagreement, competing SAE feature conflict, unresolved contradiction across reasoning steps |
| **Spectral Isolation** | $\lambda_2(S^*) / \Phi(S^*) > \tau_{\text{iso}}$ | Internal representational coherence of a latent reasoning block vs. external token-bottleneck leakage |
| **Metacognitive Projection & Horizon** | $\mu: \mathcal{K}_{\text{global}} \to \mathcal{K}_{\text{meta}}$, $\ker(\mu) \neq \{0\}$ | Low-dimensional introspective/reportable subspace; uncaptured internal state causing hallucination or apparent unconditioned surprise |

**Core Hypothesis:** Standard autoregressive LLMs suffer from a **token-collapse bottleneck** (purely feed-forward per pass; $\beta_1 = 0$ in latent space) and lack an explicit internal $\mathcal{K}_{\text{meta}}$ observer. Instrumenting and modifying open-weight LLMs along these axes yields **immediate engineering gains** (tension-gated compute, hallucination reduction, calibrated self-correction) while providing a **quantitative empirical testbed** for comparing silicon functional geometry against biological cortical geometry.

---

## Part I: Literature Review

### 1. LLM Introspection & Metacognitive Subspaces (2024–2026)

Empirical evaluation of LLM self-monitoring has shifted from verbal prompting ("Are you sure?") to causal hidden-state interventions:

- **Privileged Self-Prediction (*Looking Inward* — Binder et al., ICLR 2025, [arXiv:2410.13787](https://arxiv.org/abs/2410.13787)):** Demonstrated that LLMs predict properties of their own hypothetical behavior more accurately than an external model trained strictly on their outputs, establishing a behavioral benchmark for privileged access to internal states (strong on simple tasks, weaker on complex OOD tasks).
- **Low-Dimensional Metacognitive Subspace (Ji-An, Xiong, Wilson, Mattar, & Benna, NeurIPS 2025, [arXiv:2505.13763](https://arxiv.org/abs/2505.13763)):** Using an in-context neurofeedback paradigm on Llama 3 and Qwen 2.5, tested whether LLMs can monitor and intentionally steer their own internal activation axes. Found that LLMs possess a **"metacognitively reportable space" of substantially lower dimensionality than their full neural state space**—directly mirroring the $\dim(\mathcal{K}_{\text{meta}}) < \dim(\mathcal{K}_{\text{global}})$ compression bound and non-trivial $\ker(\mu)$ derived in SheafMind.
- **Concept-Injection Introspection (Lindsey, Anthropic, 2025/2026, [arXiv:2601.01828](https://arxiv.org/abs/2601.01828); open-weights follow-up [arXiv:2603.21396](https://arxiv.org/abs/2603.21396)):** Injected linear steering vectors of known concepts directly into residual streams to separate genuine self-monitoring from statistical confabulation. Found real but fragile, unreliable, and highly context-dependent functional introspective awareness.
- **Methodological & Skeptical Controls (Fleming & Lau, 2014; 2026 Critiques):** Applying strict human metacognition standards highlights two confounds that our experiments must explicitly control for:
  1. PCA/linear-axis reporting can be confounded by surface token semantics.
  2. Concept-injection detection may reflect **content-agnostic anomaly detection** (registering out-of-distribution activation norms) rather than content-specific introspective access.

### 2. Continuous Latent Reasoning & Recurrent-Depth Architectures

Escaping the discrete per-token collapse bottleneck is now an active architectural frontier:

- **Coconut — Chain of Continuous Thought (Hao et al., COLM 2025, [arXiv:2412.06769](https://arxiv.org/abs/2412.06769)):** Feeds the final hidden state directly back as a continuous input embedding rather than projecting through the vocabulary softmax, enabling implicit breadth-first search and outperforming discrete Chain-of-Thought on search-heavy logical planning.
- **Recurrent-Depth Transformers / Huginn-3.5B (Geiping et al., NeurIPS 2025 Spotlight, [arXiv:2502.05171](https://arxiv.org/abs/2502.05171), HF: `tomg-group-umd/huginn-0125`):** Pretrains a 3.5B-parameter model (800B tokens) that loops a shared core transformer block arbitrarily many times per token ($K$ iterations). Scaling latent recurrence allows 3.5B parameters to rival ~50B-parameter compute on math/coding, enables zero-shot adaptive per-token compute, and exhibits structured latent-space dynamical trajectories ("orbits" and "sliders").
- **Looped Small Models & Latent Adapters:** Open-weight looped models such as **Ouro (1.4B / 2.6B)** and recursive latent adapters (**TRM-SVFT**) enable recurrent-depth experimentation within single-GPU VRAM budgets.

### 3. Geometric, Gauge-Theoretic & Quantum-Information Models of Experience

- **Neuronal Gauge Theory (Sengupta, Tozzi, Cooray, Douglas, & Friston, 2016, [DOI: 10.1371/journal.pbio.1002400](https://doi.org/10.1371/journal.pbio.1002400)):** Connects variational free-energy inference in cortical hierarchies to local gauge symmetries and covariant transport.
- **Epistemic Gauge Theory (2025):** Models subjective perspectives as sections on principal $G$-bundles equipped with a pullback Fisher information metric, where gauge connections mediate alignment between local agent belief frames. *(Pending DOI lookup before external citation.)*
- **Category Theory of Qualia (Tsuchiya, Taguchi, & Saigo):** Formalizes phenomenal character via relational structure and functorial mappings (Yoneda-lemma perspective on experiential spaces).
- **Quantum-Information & Physical Field Proposals:** Includes macroscopic EM-field integration models (ephaptic coupling) and microscopic quantum-information proposals such as Penrose–Hameroff Orch-OR (microtubules), Vitiello–Freeman dissipative quantum field theory of brain states, and Matthew Fisher's Posner-cluster nuclear-spin model.
- **Key Open Boundary (The Physical-to-Gauge Dictionary):** All PyTorch measurements probe *functional causal-state geometry*. To prevent arbitrary coordinate mappings, we formalized two concrete dictionaries in [src/engine/dictionary.ts](file:///Users/paulcrichton/Qualia/src/engine/dictionary.ts): (1) an oscillatory **Phase-Locking Value (PLV)** dictionary and (2) a **Linear-Transport Polar Decomposition** dictionary ($T = UP$) that explicitly tracks the **non-unitarity / dissipative collapse ratio**. Whether synthetic silicon geometry crosses from functional to phenomenal metacognition remains an open physical question.

### 4. Evolutionary Cognitive Neuroscience of Introspective Metacognition

Why did natural selection build an expensive, lossy introspective system if deterministic physical dynamics require no libertarian free will? Four layered adaptive functions emerge from the literature:

| Layer | Adaptive Problem Solved | Key Frameworks & References | Mapping to SheafMind |
| --- | --- | --- | --- |
| **1. Implicit Uncertainty Monitoring** | Avoiding costly stimulus-bound errors under sensory noise; opting out or seeking more evidence before acting | Metcalfe (2008); Fleming & Daw (2017); primate opt-out paradigms | Local Dirichlet tension $\mathcal{E}(x)$ gating action vs. information-seeking |
| **2. Control-Theory Self-Modeling** | Real-time steering of selective attention requires a fast, simplified internal control sketch rather than neuron-level detail | Graziano et al. (2020, 2022) — *Attention Schema Theory* | Lossy projection $\mu: \mathcal{K}_{\text{global}} \to \mathcal{K}_{\text{meta}}$ optimized for cheap control, leaving $\ker(\mu)$ large |
| **3. Supra-Personal Social Coordination** | Broadcasting calibrated confidence ("90% sure vs. barely glimpsed") lets groups pool evidence and coordinate joint action with zero external feedback | Frith (2012); Shea et al. (2014, [DOI: 10.1016/j.tics.2014.01.006](https://doi.org/10.1016/j.tics.2014.01.006)) | Compressing internal geometric invariants into low-bandwidth inter-brain language |
| **4. Cultural Evolution & Mind-Shaping** | Cultural learning and language refine how raw monitoring hardware is discriminated, interpreted, and shared | Heyes, Bang, Shea, Frith & Fleming (2020, [DOI: 10.1016/j.tics.2020.02.007](https://doi.org/10.1016/j.tics.2020.02.007)) — *Cultural Origins Hypothesis* | Second-order recursive map $\mu \circ \mu$ (theorizing about $\mu$ itself) |

---

## Part II: LLM Experiment Plan (Single RTX 4090 — 24 GB VRAM)

Because 24 GB VRAM trades off raw reasoning capacity against activation-hooking headroom, we split the lab into two complementary rigs on the same GPU:

- **Rig A — Functional Theorist (Speed + External Falsification):** 4-bit MoE or dense reasoner (e.g., `Qwen3.5 35B-A3B`, `Gemma 4 26B-A4B`, or `Qwen3.8 27B`, ~16 GB VRAM) + CPU-side Epistemic Belief Graph + SymPy/SciPy/SheafMind numerical verifier + adversarial critic pass.
- **Rig B — Latent Brain-Surgery Lab (Internal $\mathcal{K}_{\text{meta}}$ & Recurrence):** 3.5B–14B models loaded natively in PyTorch + HuggingFace `transformers` + **`NNsight`** (`nnterp`) + **`Unsloth`** (4-bit QLoRA, ~6–8.5 GB VRAM), leaving 10–15 GB headroom for residual-stream hooks, linear/SAE probes, and recurrent-depth analysis (`Huginn-3.5B` / `Ouro`).

---

### Experiment 1: Activation-Space Tension Monitor ($\mathcal{E}(x)$ Telemetry)
- **Rig:** Rig B (`Qwen 8B/9B` or `Gemma 12B` in 4-bit via PyTorch + `NNsight`)
- **Goal:** Build a real-time internal Dirichlet-tension proxy $\hat{\mathcal{E}}(t)$ from hidden states and test whether it predicts mathematical errors/hallucinations better than surface token probabilities.
- **Method:**
  1. Register `NNsight` forward hooks on middle-to-late transformer blocks (saving only target layer residual streams to conserve VRAM).
  2. Compute per-token internal tension signals:
     - **Logit-lens JS divergence** across layers $\ell \in [L/2, L]$ (measuring internal disagreement before final unembedding).
     - **Residual cosine drift / oscillation** across consecutive layers.
     - **Attention entropy spike** across reasoning-critical tokens.
  3. Evaluate on a benchmark of 200 algebraic, linear-algebra, and discrete-gauge derivations (generated and ground-truth checked by SheafMind's `src/engine/` + SymPy).
- **Success Metric:** AUROC of internal tension $\hat{\mathcal{E}}(t)$ for predicting SymPy-verified step failure exceeds surface token entropy / min-logprob baseline by $\ge +0.10$ AUROC.

---

### Experiment 2: Empirical $\ker(\mu)$ Compression Bound & Anomaly Controls
- **Rig:** Rig B (`8B–14B` base model + lightweight $\mathcal{K}_{\text{meta}}$ probe head)
- **Goal:** Empirically test SheafMind Theorem 5 (ineffability scaling) and control for Fleming & Lau / 2026 content-agnostic anomaly critiques.
- **Method:**
  1. Extract global residual-stream trajectory matrices $Z \in \mathbb{R}^{T \times D_{\text{global}}}$ across multi-step reasoning episodes.
  2. Train bottleneck linear/cross-attention observer probes $\mu_k: \mathbb{R}^{D_{\text{global}}} \to \mathbb{R}^k$ for bottleneck widths $k \in \{4, 8, 16, 32, 64, 128\}$.
  3. Measure:
     - **Empirical $\ker(\mu_k)$ ratio:** Held-out variance unexplained by $\mathcal{K}_{\text{meta}}$.
     - **Apparent Agency / Surprise Residual:** Prediction error of a self-contained transition model $m(t) \to \hat{m}(t+1)$ inside $\mathcal{K}_{\text{meta}}$ vs. actual next-step evolution driven by the full residual stream.
  4. **Control Test (Content-Specificity vs. Anomaly Detection):** Inject norm-matched random orthogonal perturbations vs. targeted semantic/mathematical concept vectors; verify whether $\mathcal{K}_{\text{meta}}$ distinguishes *which* perturbation occurred rather than merely firing a scalar norm-anomaly alarm.
- **Success Metric:** Clean monotonic decay of $\ker(\mu_k)$ with $k$, positive correlation between $\ker(\mu_k)$ and one-step surprise residual, and quantified separation between content-specific decoding and norm-anomaly detection.

---

### Experiment 3: Latent Holonomy & Spectral Isolation in Recurrent-Depth Models
- **Rig:** Rig B (`Huginn-3.5B` looped recurrent-depth model vs. matched-size standard feed-forward baseline)
- **Goal:** Directly test SheafMind's core architectural prediction: do recurrent-depth iterations ($K = 1, 4, 8, 16, 32$) produce measurable non-trivial latent geometry (holonomy, closed orbits, higher spectral isolation) compared to single-pass feed-forward transformers?
- **Method:**
  1. Run identical reasoning prompts through `Huginn-3.5B` at recurrent depths $K \in \{1, 4, 8, 16, 32\}$ and capture the hidden-state trajectory $\{h^{(0)}, h^{(1)}, \dots, h^{(K)}\}$ per token.
  2. Construct a discrete transition graph over clustered latent states / layers and feed it directly into **SheafMind's math engine** (`dictionary.ts` + `sheaf.ts` + `boundaries.ts` + `geometry.ts`):
     - Estimate empirical linear transport maps $T_{t \to t+1}$ via ridge regression and extract $U_{t \to t+1} \in U(d)$ via **Polar Decomposition** ($T = UP$).
     - Explicitly log the **Non-Unitarity / Dissipative Ratio** ($\|T/s - U\|_F / \sqrt{d}$) and condition number so rotational holonomy is never confused with dissipative rank collapse.
     - Compute fundamental-cycle holonomy curvature $\mathcal{C}_\gamma$, Sheaf Laplacian frustration floor $\lambda_0$, gauge-invariant heat-kernel diffusion geometry, and spectral isolation ratio $\lambda_2 / \Phi$.
  3. Correlate latent-orbit convergence ($\|h^{(k+1)} - h^{(k)}\|$ decay and $\lambda_0$ stabilization) with downstream problem-solving accuracy.
- **Success Metric:** Quantitative comparison of $\lambda_0$, $\beta_1$, and $\lambda_2 / \Phi$ trajectories across $K$, testing whether "orbit" convergence correlates with verified mathematical correctness.

---

### Experiment 4: Tension-Gated Neuro-Symbolic Theorist & Epistemic Belief Graph
- **Rig:** Rig A (Fast 4-bit MoE reasoner + CPU Python harness + SheafMind/SymPy verifier)
- **Goal:** Measure the practical engineering gain of replacing a flat chat window with a structured **Epistemic Belief Graph** + automated falsification + tension-gated compute routing.
- **Architecture:**
  1. **Epistemic Graph (SQLite / NetworkX):** Stores typed nodes (`Axiom`, `VerifiedTheorem`, `OpenAnomaly`, `FalsifiedDeadEnd`) and dependency edges.
  2. **Verify-Before-Commit Loop:** Every derived mathematical claim is automatically translated into a SymPy or headless SheafMind (`Vitest`/Node) check before promotion to `VerifiedTheorem`; failures are logged as `FalsifiedDeadEnd` with counterexamples.
  3. **Dual-Pass Adversarial Critic:** Strips persuasive prose and runs a low-temperature falsifier pass hunting for hidden assumptions, gauge violations, or dimensional mismatches.
  4. **Tension-Gated Compute:** Trigger extra critic/verifier loops only when internal tension (from Exp. 1) or graph contradiction score crosses threshold.
- **Success Metric:** Compare multi-step mathematical derivation accuracy, hallucination rate, and tokens-per-verified-theorem against a standard flat-context baseline.

---

### Experiment 5: Epistemic Calibration Fine-Tuning (QLoRA)
- **Rig:** Rig B (`Unsloth` 4-bit QLoRA on an 8B–14B model, ~6–8.5 GB VRAM)
- **Goal:** Replace RLHF fluency bias with calibrated epistemic self-modeling (explicitly mapping $\ker(\mu)$).
- **Method:**
  1. Generate a synthetic + verified dataset of 2,000–5,000 multi-step derivations from Experiment 4, labeled with exact verifier outcomes (pass/fail per step, failure mode, and exact step where rigorous proof turns into speculative analogy).
  2. Fine-tune a QLoRA adapter with a **Brier-score & verifier-prediction objective**:
     - Reward calibrated confidence scores predicting whether SymPy/SheafMind will accept or reject each step.
     - Reward explicitly tagging unverified leaps and naming missing dictionaries/assumptions.
     - Penalize confident hallucinations that fail automated verification.
- **Success Metric:** Reduction in Expected Calibration Error (ECE) and Brier score on held-out physics/math derivations without degrading base reasoning accuracy.

---

## Part III: Implementation Roadmap & Proposed Directory Structure

```text
Qualia/
├── src/                        # SheafMind TS math engine & 3D workbench (complete)
├── RESEARCH_PLAN.md            # This living literature review & experiment plan
└── experiments/                # Upcoming Python / PyTorch / RTX 4090 lab
    ├── pyproject.toml          # torch, transformers, nnsight, unsloth, sympy, networkx
    ├── benchmarks/             # Verifiable gauge-theory & linear-algebra derivation suite
    ├── exp1_tension_probe/     # NNsight residual hooks & logit-lens E(x) telemetry
    ├── exp2_ker_mu_probing/    # Bottleneck probes, surprise residual & anomaly controls
    ├── exp3_huginn_holonomy/   # Recurrent-depth trajectories & sheaf curvature metrics
    ├── exp4_epistemic_graph/   # Belief graph + SymPy/SheafMind verifier + critic loop
    └── exp5_calibration_lora/  # Unsloth 4-bit QLoRA Brier/falsification fine-tuning
```

### Phased Execution Gate (Preventing Scope Creep)
- **Phase 0 (Complete — Pre-Experiment Hardening):**
  - Strictly gauge-invariant 3D diffusion metric (`geometry.ts`, Theorem 6 verified to $< 10^{-10}$).
  - Explicit Physical-to-Gauge Dictionaries + Polar Decomposition non-unitarity diagnostics (`dictionary.ts`).
  - Literature arXiv IDs & DOIs verified (see [DESIGN_NOTES.md](file:///Users/paulcrichton/Qualia/DESIGN_NOTES.md)).
- **Phase 1 (Core MVP — Choose One First):**
  - **Path A (Geometry / Science):** **Experiment 3 (`Huginn-3.5B`)** — pipe real recurrent-depth trajectories into SheafMind's dictionary & holonomy engine.
  - **Path B (Engineering / Truthfulness):** **Experiment 1 (`NNsight` Tension Monitor)** — verify that internal layer tension beats surface logprobs before building larger agentic loops.
- **Phase 2 (Gated on Phase 1 Signal):**
  - Proceed to **Experiment 2** ($\ker(\mu)$ bottleneck scaling + anomaly controls), **Experiment 4** (Epistemic Belief Graph + verifier loop), and **Experiment 5** (`Unsloth` QLoRA calibration) only once Phase 1 confirms a clean, reproducible signal.
