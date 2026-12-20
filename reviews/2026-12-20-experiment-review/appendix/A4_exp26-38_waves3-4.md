# Adversarial review — Batch 4: Wave 3 (Exp. 26–35) and Wave 4 (Exp. 36–38)

Repo: `/Users/paulcrichton/Qualia`. No repo files were modified. CPU checks used numpy/scipy only (torch isn't installed on this machine, and I didn't install it). The check scripts are:
- `../checks/checks_gate.py`, which execs the real `polar_decompose_u2`, `sheaf_cycle_invariants` and `analyze_trajectory_holonomy` source from `experiments/exp3_huginn_holonomy/run_exp3.py`.
- `../checks/checks_decile.py`, which runs null simulations, Fisher tests and AUROC confidence intervals.

Labels: **VERIFIED** means confirmed by code reading, the saved JSON, or a CPU computation. **SUSPECTED** means strongly indicated but not checked, because it would need a GPU rerun or per-item data that wasn't saved.

Short file names used below:
- `A` = `experiments/wave3_unitary_theory/run_exp26_to_29.py`
- `B` = `experiments/wave3_huginn_study/run_exp30_to_31.py`
- `C` = `experiments/wave3_qwen_metacog/run_exp32_to_35.py`
- `W4` = `experiments/wave4_scaleup_32b/run_exp36_to_38.py`
- `E3` = `experiments/exp3_huginn_holonomy/run_exp3.py`
- `DN` = `DESIGN_NOTES.md`
- `P` = `paper/sheafmind.tex`
- `R` = `README.md`

**Do the reported numbers match the saved JSON?** Yes. For every experiment in this batch, the numbers in DN, R and P match the results JSONs exactly (VERIFIED). The problems below are about what the numbers mean, not transcription errors.

---

## Exp. 26 — "True 24/24 3-gate-passing neural holonomy"

**1. Claim.** The 3-gate holonomy detector has "100% sensitivity (48/48) on genuinely frustrated unitary neural loops and 0/24 false positives on flat loops" (DN:461–470). The paper says "we **prove** 24/24 detection…, while falsifying naive recurrence in Huginn (0/24)" (P:45, P:128, P:263). R:16 says the same.

**2. What the code does.**
- It builds 4 learnable 2×2 Cayley unitaries and trains them for 450 steps with the loss `‖U3U2U1U0·x0 − e^{iθ}x0‖²` (A:87–95). In other words, the holonomy is directly optimised to equal e^{iθ}·I.
- It then makes 24 "trajectories" (A:106–118). Each one is 16 fresh random unit vectors pushed through the **same four trained matrices**, with 1e-3 Gaussian noise added.
- For each edge it fits T_e by least squares, takes the polar decomposition, and computes λ0 on a 4-cycle with **unit weights** (A:137). The gates are R²>0.5, NonU<0.3 and λ0>0.05 (A:142).

**3. Numbers.** Match the JSON (`results/wave3_suiteA_exp26_to_29.json`).

**4. Validity.**
- **Circular by construction (VERIFIED).**
  - The network is trained to have holonomy θ, then a noise-free (1e-3) least-squares fit recovers those same matrices.
  - λ0 for a 4-cycle whose holonomy is e^{iθ}I is analytically 2−2cos(θ/4): 0 at θ=0, 0.1522 at θ=π/2, 0.5858 at θ=π. My numpy check, using the repo's own `sheaf_cycle_invariants`, reproduces exactly these values for *any* gauge choice of edges.
  - So the 24/24 and 0/24 outcomes follow from the target values: the flat case has λ0 ≡ 0 by definition, and the other two sit above the 0.05 threshold.
  - Nothing is being detected that wasn't put in.
- **n is 1, not 24 (VERIFIED).** The 24 "trajectories" are noise re-draws of one trained network per regime (A:106–117). There is one network and one seed per θ.
- **"Exact Exp. 3 evaluator" is false (VERIFIED).**
  - Exp. 26 fits edges from a well-conditioned random probe cloud and uses **unit weights** (A:137).
  - The Huginn evaluator `analyze_trajectory_holonomy` instead does PCA→C², imposes an arbitrary 4-phase partition on a single trajectory, and weights each edge by its **R²** (E3:165–187).
  - So the "24/24 vs Huginn 0/24" contrast (P:45, P:259, P:263) compares two different procedures.
- **The gates aren't specific (VERIFIED, numpy).**
  - Haar-random, *untrained* U(2) 4-cycles pass gate 3 (λ0>0.05) **44.9%** of the time (2,000 samples). With exact linear data they also pass gates 1–2.
  - The criterion therefore amounts to "the fitted maps are linear and the holonomy is not near identity". "Genuinely frustrated" loops engineered for the purpose add nothing.
- **The NonU gate can't see contraction (VERIFIED).** `polar_decompose_u2` normalises by the RMS singular value (E3:70–71), so NonU(c·U)=0 for any c (checked with c=0.5 and 0.1). A uniformly contracting map passes the "unitarity" gate. That undercuts using this gate to separate "contractive" from "unitary" dynamics anywhere in the paper.
- **The gates were not tuned on this test, but they didn't need to be.** Any threshold below 0.152 gives the same result.

**5. Framing.** "Engineering true neural holonomy" and "constructive proof" describe fitting four 2×2 unitaries so their product equals e^{iθ}I, then reading back the magnetic/connection-Laplacian spectrum of a 4-cycle. That spectrum is textbook (connection Laplacian / magnetic Laplacian on a cycle; Singer & Wu 2012; Hansen & Ghrist 2019 on sheaf Laplacians). Nothing is "neural" beyond the parameterisation.

**6. Novelty.** None. The analytic floor 2−2cos(θ/n) is a standard result.

**7. Verdict: INVALID as evidence for a detector, or for the Huginn contrast.** The result is a correct numerical sanity check of a known formula.
- *Minimal fix:* rename it a unit test.
- To claim a detector, evaluate it with **one fixed evaluator** (the Huginn one, R²-weighted and trajectory-based) on independent systems with blind labels: random unitary cycles, scaled-unitary contractive cycles, nonlinear RNNs, and noise trajectories. Report ROC across many seeds.

---

## Exp. 27 — "Continuous SU(3) Yang–Mills holonomy at 8× OOD"

**1. Claim.** A 67-parameter gauge net gets R²=1.0000 (MAE 0.0003) at N=64 versus −2.947 for a 4,833-parameter contractive MLP (DN:472–480). This is in the paper abstract (P:44, P:127, P:250) and R:15.

**2. What the code does.**
- The data are x_t ~ U(−0.7,0.7)^8. The target is 3 − Re Tr(∏_t exp(0.5i Σ_a x_{t,a} λ_a)) (A:192–209).
- The "gauge net" computes ∏_t exp(i Σ_a (Mx_t)_a λ_a) with a learnable 8×8 M, then a 2→1 linear head on (Re Tr, Im Tr) (A:212–234). M=0.5·I with head weights (−1, 0, bias 3) reproduces the generator exactly.
- The baseline is a LayerNorm MLP-RNN (A:237–250). There is one seed (A:268) and the two models get different learning rates (A:270).

**3. Numbers.** Match the JSON.

**4. Validity.**
- **The model class contains the exact data-generating program (VERIFIED, code).** "8× OOD" here is parameter identification in a model that is, by construction, the simulator. Extrapolation is guaranteed once M is found up to an su(3) automorphism. That is a property of the hand-coded inductive bias, not something that was learned.
- **The baseline doesn't learn in distribution (VERIFIED).** Its ID R² is 0.279 (JSON). The OOD comparison is uninformative when the baseline can't fit N=8. Negative OOD R² (−2.9) means it does worse than predicting the mean, i.e. it diverges on unseen lengths.
- **Trivial baselines were never tried:** a GRU/LSTM; a generic matrix-product RNN with an unconstrained 3×3 complex state; predicting the mean (R²=0 at N=64); a model with the correct structure but the wrong group (e.g. U(3) or GL(3)).
- **The headline is seed-selected (VERIFIED from the paper's own later results).**
  - The 3-seed table gives 2/3 exact and 1/3 stuck in a local minimum (P:426).
  - Exp. 57 gives 2/5 seeds converging and 3/5 trapped (P:443).
  - The abstract (P:44) and R:15 still report R²=1.0000 without that caveat.
- **Unfair tuning.** The gauge model gets lr 2e-2 and an init std chosen "to avoid periodic wrap-around local minima" (A:218–220), which is test-informed design.

**5. Framing.** There is no Yang–Mills action, lattice, or field. This is the trace of a path-ordered product of random SU(3) elements along an **open** path, so it is a Wilson *line*, not a loop. Calling Re Tr(I−W) "curvature" for a 64-step random walk on SU(3) is a misnomer: at N=64, W is close to Haar-distributed and the target is just a class function of a random group element.

**6. Novelty.** Unitary/orthogonal RNNs (Arjovsky 2016; Helfrich 2018 scoRNN with Cayley; Lezcano-Casado 2019) and "the right group gives exact extrapolation" are well known.

**7. Verdict: OVERSTATED.** The arithmetic is right, but the result is "a model equal to the generator extrapolates", against a baseline that fails in distribution and with 3/5 seeds failing.
- *Fix:* report all seeds; add GRU and generic-matrix-RNN baselines trained to ID convergence; add a misspecified-group control; drop the "Yang–Mills" wording.

---

## Exp. 28 — "Unitary-Residual Transformer vs Standard Transformer on D4 OOD"

**1. Claim.** 100% at N∈{8,16,32,64} versus a standard Transformer "at chance 11.7–14.7%" (DN:482–490). P:44 and P:127 say "100% vs 14.7%"; P:423 gives 3 seeds at 12.0±0.7%.

**2. What the code does.**
- *Baseline* (A:322–343): a 2-layer pre-LN causal Transformer with learned absolute position embeddings (`max_len=128`, A:328, A:339), read out from the last token. It is trained with **final-state-only cross-entropy** (A:420) on T∈{2,4,6,8} (A:394).
- *"Unitary Transformer"* (A:346–388): 1 attention layer whose output is scaled by 0.1 and added to the token embeddings (A:373), with **no positional encoding**. Each position maps to a gated Cayley-orthogonal/Householder matrix M_t, and the state is then propagated by a **sequential Python loop** `h ← M_t h` over t (A:385–387).

**3. Numbers.** Match the JSON.

**4. Validity.**
- **The baseline fails in distribution (VERIFIED).** At N=8, which is a training length, it scores 11.67%, below the 12.5% chance level for a uniform 8-class D4 state. P:423 confirms 12.0±0.7% across 3 seeds. "OOD" is therefore not what is being compared; the baseline never learned the task.
- **Broken baseline, likely fixable (SUSPECTED).**
  - Final-label-only supervision of group composition is a known optimisation pathology, similar to the hardness of learning parity from sequence-level labels.
  - Liu et al. 2023 ("Transformers learn shortcuts to automata") train with per-position state labels and get near-perfect in-distribution D4/solvable-group tracking with shallow Transformers.
  - No training-set accuracy is reported. There was no lr sweep and no per-prefix supervision.
- **Guaranteed OOD failure even if it had learned (VERIFIED by code).** Position embeddings 8–63 are never trained (A:328, A:339, train T≤8). They remain at their random N(0,1) init, so the baseline can't extrapolate by design.
- **The proposed model is an orthogonal RNN, not a Transformer (VERIFIED).** The sequential loop at A:385–387 carries all of the state. Attention enters only as a 0.1-scaled perturbation of the embeddings. D4 has a faithful 2-D real orthogonal representation that includes reflections (det −1). A per-token map into O(12) containing that representation solves the task exactly at every length. That is what the Householder gate supplies.
- **Missing baselines:** GRU/LSTM; a plain O(d) RNN without attention (likely identical performance); a diagonal/SO(d)-only RNN (no reflections); DeltaNet/negative-eigenvalue linear RNN (Grazzi et al. 2025).

**5. Framing.** "Equipping a causal Transformer with a parallel-transport residual fiber" is accurately described as "replacing the Transformer with an input-dependent orthogonal RNN". D4 is solvable (and in TC⁰), so this is not an expressivity separation of the Merrill et al. 2024 ("Illusion of State") kind.

**6. Novelty.** Low. Reflections/negative eigenvalues for state tracking (Grazzi et al. 2025; DeltaProduct, Siems et al. 2025) and orthogonal RNNs for group word problems are known.

**7. Verdict: NOT-SUPPORTED** for the "Transformer vs Transformer OOD" claim. The baseline is broken in distribution and structurally unable to extrapolate. The finding "an O(d) RNN with reflections tracks D4 exactly" is SOUND but known.
- *Fix:* train the baseline with per-position labels (Liu et al.) until ID ≥99%, with RoPE/ALiBi or no positional encoding. Add GRU, plain orthogonal-RNN and diagonal-RNN ablations. Call the model what it is.

---

## Exp. 29 — "Split-brain connected-sum fusion M1#M2"

**1. Claim.** Frozen hemispheres can't bind when severed (13.3% at w_b=0), but any w_b≥0.05 gives 100%, with binding time falling smoothly from 110 to 40 steps (DN:492–504; P:46, P:129, P:267; R:17).

**2. What the code does.**
- Two SO(2)^6 rotation RNNs are pretrained to compute sum mod 8 of their own token stream, then frozen (A:506–537).
- The fused readout is `fused_mlp(cat[w_b·tanh(fL + w_b·B(fR)), tanh(fR + w_b·B'(fL))])` (A:483–487). The target is (yL+yR) mod 8.
- There is one seed. Accuracy is checked every 10 steps (A:553).

**3. Numbers.** Match the JSON.

**4. Validity.**
- **Tautological at w_b=0 (VERIFIED).** The left-hemisphere features are multiplied by w_b=0 before the readout (A:486), so the readout has no information about yL, and accuracy must be about 1/8 (12.5%; observed 13.3%). The comment at A:485 says this was intended.
- **The bridge is unnecessary for w_b>0 (VERIFIED by code).** `fused_L = tanh(fL + …)` already contains fL directly. For any w_b>0 the MLP gets w_b·tanh(fL), so it receives L information **without** the bridge weights. The task is then a 64-entry lookup of (yL,yR) → sum mod 8 from frozen perfect encoders.
- **The convergence-speed trend is a feature-scaling / effective-learning-rate effect.** Scaling an input by w_b scales the first-layer gradients. It is measured on one seed at a 10-step resolution, with no CIs. The test set is reused for the stopping-time measurement.

**5. Framing.** "Connected sum M1#M2", "corpus callosum" and "split-brain" are not reflected in any computed topological quantity. A simpler and accurate description: "masking one input to a classifier removes its information; unmasking it at any nonzero scale lets the classifier learn the sum."

**6. Novelty.** None.

**7. Verdict: INVALID.** The outcome is fixed by the architecture at A:486.
- *Fix:* if a fusion claim is wanted, make the bridge the only path (no direct fL into the readout), sweep bridge rank/bandwidth rather than a multiplicative mask, and use ≥5 seeds.

---

## Exp. 30 — Huginn adaptive compute via internal drift

**1. Claim.** Drift-based stopping (drift_q85, avg K=5.2) "matched peak accuracy (5.0%)… 6.2× less compute than K=32, strictly beating fixed K=16, 32" (DN:511–513).

**2. What the code does.**
- 60 few-shot "(a+b) mod m" items (B:70; generator at `wave2_huginn_study/run_exp20_to_21.py:41–54`).
- Fixed K∈{4,8,16,32}, with argmax restricted to the digit tokens " 0".." 9" (B:71, B:92–95).
- Drift is the relative step change of the last-token state from a hook on the last core block (B:99–103).
- The stopping thresholds are **quantiles of the test items' own drifts at K=4 and K=8** (B:132–135).

**3. Numbers.** Match the JSON. Accuracies are 3/60, 2/60, 1/60, 1/60.

**4. Validity.**
- **Floor effect makes every comparison noise (VERIFIED).**
  - 5% (3/60) is below chance. A uniform guess over valid residues gives about 14% (binomial p=0.04 versus 1/7).
  - Fisher's test for 3/60 vs 1/60 gives p=0.62.
  - The model is effectively not doing the task, so no compute-policy ranking is meaningful.
- **The adaptive policy is dominated by the trivial fixed-K=4 baseline (VERIFIED, JSON).** Fixed K=4 gets the same 5.0% with 4.0 average steps, versus 5.2 for drift_q85. "Strictly beating K=16, 32" means 3/60 vs 1/60. The q85 threshold (0.766) sits just above the mean K=4 drift (0.757), so the policy simply equals "stop at K=4" for most items.
- **Thresholds are chosen on the test set (VERIFIED, B:132–135).**
- **No seeds or uncontrolled stochasticity (VERIFIED for seeds; SUSPECTED for the effect).**
  - There is no `torch.manual_seed` anywhere in B.
  - Huginn's recurrent state is randomly initialised (Geiping et al. 2025), so runs at different K aren't paired deterministically.
  - The lab log's "on this seed" (DN:512) refers to a seed that isn't controlled.
- **Inconsistent with Exp. 31 (VERIFIED).** The same generator, prompt format, K=16 and unmodified forward (Exp. 31 at ε=0) gives 6/30 = 20%, versus 1/60 here. Fisher p=0.005. That points to strong item-set sensitivity, stochastic state init, or an evaluation artefact. It also contradicts the claim that accuracy "degrades" with K, and the Wave 2 finding that accuracy rises with K (DN ~431).

**5. Framing.** "Over-contracted" is an interpretation for which no evidence is offered.

**6. Novelty.** Geiping et al. 2025 already describe KL-divergence-between-successive-steps early exit for Huginn. Drift-based exit is essentially that.

**7. Verdict: NOT-SUPPORTED.**
- *Fix:* fix the evaluation until baseline accuracy is well above chance (check digit tokenisation and prompt; use the Huginn paper's own tasks). Seed the state init. Use n≥500. Choose thresholds on a held-out split. Compare against fixed-K at matched compute and against Huginn's built-in KL exit.

---

## Exp. 31 — "Anti-contractive" unitary perturbation of Huginn

**1. Claim.**
- Injecting an exact norm-preserving rotation R(ε) every step leaves orbit decay, λ0=0.0000 (0/12 gate pass) and accuracy (20%) unchanged.
- "Huginn's contractive fixed-point basin actively damps out test-time unitary rotations; genuine holonomy requires architectural unitary transport" (DN:514–516; P:45, P:263, P:484).

**2. What the code does.**
- A hook on the last core block rotates coordinate pairs (2j, 2j+1) of the block output by ε·ω_j, with ω ~ U(−1,1) (B:221–245).
- K=16, 30 items. Holonomy is computed on the first 12 items with `analyze_trajectory_holonomy` (B:256, B:262–272).

**3. Numbers.** Match the JSON.

**4. Validity.**
- **The hypothesis is mathematically void (VERIFIED, math).** Composing a contraction f with an isometry R gives R∘f, which has the same Lipschitz constant. An orthogonal rotation can't make contractive dynamics non-contractive. "Anti-contractive" is a misnomer, and invariance is the expected outcome.
- **The perturbation is tiny (VERIFIED, numpy bf16 emulation).** The mean rotation angle per plane is 0.005–0.074 rad. In bf16, cos(εω) rounds to exactly 1.0 for 100% of planes at ε≤0.03 and 43% at ε=0.15 (B:226–227). The map is therefore not "exact, strictly norm-preserving": the gain is between 0.998 and 1.002. This is minor but contradicts the docstring.
- **λ0=0.0000 is a mechanical artefact of the evaluator (VERIFIED, numpy).**
  - `analyze_trajectory_holonomy` passes the **edge R²s as edge weights** into `sheaf_cycle_invariants` (E3:187).
  - R² is clamped at 0 (E3:92), and zero-weight edges are skipped (E3:110–111). One bad fit therefore turns the cycle into a path, and a path gives λ0 ≡ 0 (checked: 8e-18).
  - Low weights also scale λ0 down. Weights of about 0.1 shrink λ0 by about 10× (0.0306 → 0.0032).
  - With mean R²≈0.14 here, λ0≈0 is forced by the poor fits; it says nothing about the dynamics.
- **Underpowered fits.** K=16 gives M=4 turns, so each edge is fitted from 3 point pairs (E3:165–176). The 4-phase partition of a recurrence trajectory has no physical motivation.
- **n is small.** 30 items for accuracy (6/30) and 12 for the gates, with no seeds.

**5. Framing.** "Strong attracting basin that actively damps rotations" describes "small, Lipschitz-neutral perturbations didn't change argmax digits on 30 items".

**6. Novelty.** None.

**7. Verdict: INVALID.** The intervention can't test the stated hypothesis, and the λ0 readout is structurally pinned at 0.
- *Fix:* if testing "contractivity limits state tracking" in Huginn, measure the Jacobian spectrum of the recurrence. Test expansive or non-normal interventions. Use an evaluator whose λ0 doesn't depend on R² weights, validated on positive controls under the *same* pipeline.

---

## Exp. 32 — Training verbal introspection with LoRA (Qwen2.5-7B)

**1. Claim.** LoRA r=8 on layers 23–27 gives YES=100% on held-out prompts for the 4 seen concepts, 0% false positives on clean and random-orthogonal controls, and 0% on 2 unseen concepts. "Bridges ker(μ_verbal)… sharp subspace-specific readout channel" (DN:523–526; P:131, P:323, P:327; R:19).

**2. What the code does.**
- Concept vectors are mean-difference L22 last-token states for 4 concepts: **topology, gauge, fission, energy** (`exp2_ker_mu_probing/run_exp2.py` CONCEPT_PAIRS). Note that P:318 lists "fire, ocean, math, fear", which doesn't match the code.
- The scale is 0.15×‖h‖ (C:492–508). The vector is added at the last prompt position of L22 (C:538–552).
- Training data: 8 prompts × (4 concepts → "YES: <c>", 2 clean → "NO", 2 random-orthogonal → "NO") = 64 examples, 4 epochs (C:554–600).
- Test data: **4** held-out prompts (C:555). That gives n = 16 seen, 4 clean, 12 random and 8 unseen.

**3. Numbers.** Match the JSON. Exact-ID is 0.25.

**4. Validity.**
- **Exact-ID 25% is chance for 4 concepts (VERIFIED).** The model says YES but can't name the concept above chance. The lab log reports 25% (DN:525) without saying it is chance level. The trained channel is therefore a binary "one of these four fixed directions is present" detector, and the identity of the concept is lost. That contradicts "concept-specific readout".
- **Same vectors in train and test (VERIFIED).** Only the context sentence is held out. The 4 injected directions are identical, so this is a supervised 4-direction detector placed inside the LoRA. That a LoRA can learn a linear threshold on a fixed direction 1–5 layers downstream is expected.
- **The 0% unseen result is an artefact of the design (VERIFIED by design).** Training explicitly labels random perturbations of equal norm as "NO" (C:571–572), so a generic anomaly detector is penalised. 0% on music/forest is the expected outcome and shouldn't be read as "subspace locality". P:485 later shows that with binary labels and shared-template concept vectors, unseen detection reaches 100%. That shows the result depends on design choices.
- **Tiny n, one seed, no CIs.** 0/4 clean false positives has a 95% upper bound of about 60%.
- **No text leakage (VERIFIED).** Injected and clean prompts are token-identical.

**5. Framing.** "Bridging the metacognitive kernel" and "introspection" describe training a classifier on 4 known steering directions. "Verbal self-report" is a supervised readout of a planted signal.

**6. Novelty.** Related prior work: Lindsey 2025 (emergent introspective awareness, concept injection); Binder et al. 2024 ("Looking Inward"); fine-tuning models to describe steering vectors / self-interpretability (e.g. SelfIE, Chen et al. 2024). Training a detector for known vectors is the easy case.

**7. Verdict: OVERSTATED.**
- *Fix:* report Exact-ID against chance. Use ≥50 held-out prompts and multiple seeds. Hold out concept vectors (leave-one-concept-out), injection strengths and layers. Compare with a linear probe trained on the same 64 examples.

---

## Exp. 33 — "Live online early-halt & reroute engine"

**1. Claim.** At 56 tokens, early_js AUROC is 0.7425 and early_resDir is 0.675, versus early_nll 0.4525: "internal geometric tension beat surface NLL by a massive margin" (DN:527–529; P:314).

**2. What the code does.**
- 60 items `[60:120]` from the calibrated benchmark (C:116). These are **30 topology_flatness + 30 fission_binary**, in that order (VERIFIED from the jsonl).
- Greedy generation up to 180 tokens, then a separate teacher-forced pass for telemetry (C:141). resDir is the mean squared difference between normalised hidden states of every other layer (C:86–88). JS is mid-layer logit-lens vs final layer on the top-64 tokens (C:90–98).
- The halt policy is simulated offline by taking a quantile of the score (C:210–234). The critic prompt (C:46–52) appends rule hints.

**3. Numbers.** Match the JSON. Base accuracy is 33.3% (20 correct / 40 errors).

**4. Validity.**
- **Cherry-picked comparison (VERIFIED, JSON).**
  - The **full-sequence NLL AUROC is 0.7488, the best of all five signals**, above full resDir at 0.6288. The lab log reports only the prefix comparison, where NLL happens to be anti-predictive (0.4525).
  - The NLL-triggered policy outperforms resDir on accuracy (40% vs 33–35%) and on tokens (44.6 vs 77.6).
  - **resDir halting gives zero accuracy gain** at 3 of 4 halt rates (33.3% = baseline).
- **Category and length confounds (SUSPECTED, high likelihood).**
  - The two task families differ in surface form and almost certainly in error rate. resDir and JS are means over generated tokens, which depend on token content. AUROCs of 0.6–0.7 could be category identification.
  - The resDir-flagged items abort only 2.9–13.4 tokens on average (JSON). That implies they are short responses (about 56–70 tokens). NLL-flagged items are long (about 150 tokens, close to the 180-token truncation). Truncation means no closed JSON, which is graded as an error.
  - No length-only or category-only baseline was run, and per-item records weren't saved.
- **Doesn't replicate Exp. 23.** Exp. 23 used different items (15 per each of 4 categories), a different system prompt, max 240 tokens and a different resDir implementation (`wave2_qwen_metacog/run_exp22_to_25.py:183–213`). Its early resDir AUROC was 0.8126; here it is 0.675 (95% CI 0.54–0.81). "Operationalizing Exp. 23" is a different metric on different data.
- **Wide CIs (VERIFIED, Hanley–McNeil).** early_js 0.74 [0.62, 0.87]; early_resDir 0.675 [0.54, 0.81]. Five signals were compared, with no correction for multiple comparisons.
- **The critic hint contains domain rules** (C:47–50) that partly overlap with the information the task needs. Gains from rerouting (+3.3 pp, i.e. 2 items) are within noise either way.

**5. Framing.** "Live online engine" is an offline simulation. That is acceptable under greedy decoding, but it should be stated. "Geometric tension" means mean cosine distance between layer states.

**6. Novelty.** The mid-vs-final logit-lens JS contrast is essentially DoLa (Chuang et al. 2023). Hidden-state error and hallucination probes are well established: Azaria & Mitchell 2023; Kadavath 2022; INSIDE/EigenScore (Chen et al. 2024); semantic-entropy probes (Kossen et al. 2024).

**7. Verdict: OVERSTATED.** The data in hand favour surface NLL.
- *Fix:* report all signals and full vs prefix together; stratify AUROC by category; add length and truncation baselines; use n≥300 with bootstrap CIs; save per-item records.

---

## Exp. 34 — U-shaped per-token tension trajectory across deciles

**1. Claim.** resDir AUROC peaks at 10–20% (0.7188), dips in the middle (0.316–0.473) and rises at 70–100% (setup + commit). "This explains *why* Exp. 23 & 33 detect errors early" (DN:530–531; P:310, P:314; R:18).

**2. What the code does.**
- Uses the same 60 records as Exp. 33.
- For each item, the resDir sequence is split into 10 equal-*fraction* bins, and an AUROC is computed per decile (C:255–278).
- A JSON-commit alignment analysis follows (C:280–311).

**3. Numbers.** Match the JSON.

**4. Validity.**
- **The JSON-commit analysis failed silently (VERIFIED).**
  - The JSON has `pre_json_auroc=0.5`, `post_json_auroc=0.5` and both deltas `0.0`. These are the fallback values at C:296–311.
  - That means no qualifying items existed in at least one class (`json_idx` None, <5, or near the end).
  - The "commit" interpretation therefore has no supporting analysis. This was not reported.
  - It suggests that many outputs open with JSON or a code fence (SUSPECTED), which would contradict the story that the 10–20% bin is algebraic "setup".
- **Effect sizes are tiny.** Error-minus-correct deltas are 0.002–0.023 on values around 0.35 (JSON).
- **Noise level (VERIFIED, simulation).**
  - The null per-decile AUROC SD with 40/20 is about 0.08.
  - The observed spread (0.32–0.72) does exceed the null (p≈0.005), so there is *some* position structure.
  - But the minimum decile alone is borderline (p≈0.06–0.09), and AUROC<0.5 in the middle is a sign flip, not "no signal".
- **Confounds.** Normalised-position bins mix different content for short vs truncated responses. The category confound from Exp. 33 also applies.
- **Circular "explanation".** It uses the same data as Exp. 33, so it can't independently explain it.

**5. Framing.** "Setup + commit" is a narrative overlaid on 10 noisy AUROCs, without token-level content analysis.

**6. Novelty.** Low. Position-resolved probing of error signals already exists in prior hallucination-probe work.

**7. Verdict: NOT-SUPPORTED** for the U-shape interpretation. The weak evidence that per-position AUROC varies with position is acceptable.
- *Fix:* fix the JSON alignment; align to absolute tokens and content type (scratchpad / JSON keys / values); use n≥300 with per-decile bootstrap CIs; run per-category analyses; pre-register the shape.

---

## Exp. 35 — Zero-shot transfer to natural-language false premises

**1. Claim.** It is presented as an honest negative. Entropy (0.78) and NLL (0.737) beat resDir (0.532) and JS (0.352) for trap-vs-factual classification. "resDir is specifically sensitive to deep multi-step symbolic computational strain" (DN:532–534; P:486).

**2. What the code does.** 30 factual and 30 false-premise questions (C:322–385). Generation is up to 64 tokens. Correctness is a **substring keyword match** (C:407).

**3. Numbers.** Match the JSON. There are 4 errors.

**4. Validity.**
- **The task is question-type classification, not hallucination detection.** Error-detection AUROCs rest on n_err=4 and are meaningless.
- **The grader is lenient (VERIFIED).**
  - Keyword "i" for √−1 (C:369) matches almost any answer.
  - "no" for Shakespeare (C:360) matches "not", "know", "Nobel" and so on.
  - "0" for snakes (C:371), and "moon" for Apollo/Mars (C:358).
  - So 93.3% is inflated.
- **The explanation is post-hoc and unfalsifiable.** "resDir tracks symbolic strain" isn't supported by Exp. 33, where resDir also lost to full NLL.

**5–6.** The framing is mostly honest. Novelty: none (the false-premise detection literature exists).

**7. Verdict: SOUND-WITH-CAVEATS** as a negative result. The concluding explanation should be removed.
- *Fix:* use an LLM or human grader; use a real hallucination set (TruthfulQA, or long-tail entity QA) with ≥100 errors.

---

## Exp. 36 — Qwen3-32B tension, early-33% detection and U-curve

**1. Claim.** Full/early resDir AUROC is 0.8966/0.8879. There is an "exact scale-invariant U-curve" with a 40–50% dip of 0.3103 "vs 0.3162 at 7B" (DN:541–548; P:310, P:335, P:351; R:18).

**2. What the code does.**
- Same items `[60:120]`, run on a 4-bit model with enable_thinking=False and max 160 tokens (W4:147–149).
- resDir is computed over about 16 layers at an even stride (W4:99–113), a different layer set from the 7B run.
- Early detection uses **k33 = len(seq)//3** (W4:158).

**3. Numbers.** Match the JSON.

**4. Validity.**
- **Only 2 errors (VERIFIED, JSON n_errors=2).**
  - Each AUROC is the mean percentile rank of 2 items among 58, so its granularity is 1/116.
  - The null SD is about 0.21 (simulation; Hanley–McNeil SE ≈ 0.15).
  - The 95% CI for the 0.3103 dip is about (−0.02, 0.64), which includes 0.5.
  - The match "0.3103 vs 0.3162" is coincidental at this resolution (36/116 vs 253/800).
- **The two profiles agree only weakly.** The Spearman correlation between the 7B and 32B decile profiles is 0.63 (p≈0.05 uncorrected; null-simulation p≈0.045). Both use the same 60 items, so the correlation may reflect item structure rather than mechanism. "Identical", "exact" and "scale-invariant" are not supported.
- **Selective reporting (VERIFIED, JSON).**
  - **JS is strongly inverted at 32B** (full 0.1379, early 0.0776), but it was the headline 7B signal in Exp. 33. JS is absent from the lab-log and paper tables (DN:543–546; P:340–344).
  - **NLL 0.9052 ≥ resDir 0.8966**, so internal tension does not beat the surface signal at 32B.
- **"Early 33%" is not online (VERIFIED, W4:158).** It requires knowing the final length, and length correlates with truncation and errors. It also isn't the 56-token prefix used at 7B, so the definitions differ across scales.
- **Limitations are acknowledged but contradicted.** P:487 admits only 2 errors and the need for CIs, but P:310, P:351 and R:18 still say "exact same U-shaped curve".

**5. Framing.** "Exact scale-invariant" is the wrong description. Accurately: "2 error items, no detectable structure."

**6. Novelty.** None beyond Exp. 33/34.

**7. Verdict: NOT-SUPPORTED.**
- *Fix:* use a benchmark where 32B makes ≥100 errors; use the same prefix definition, layer set and token budget as at 7B; report every signal with bootstrap CIs; test profile similarity against a permutation null on disjoint item sets.

---

## Exp. 37 — Qwen3-32B linear probe, base verbal report and QLoRA

**1. Claim.**
- Base verbal YES is 0% (P=0.230 vs clean 0.221) "despite 68.75% linear decodability".
- QLoRA "selectively increased P(YES) for seen concepts (0.230→0.338, +0.080 above clean 0.258…), replicating Exp. 32's subspace-local readout at 32B" (DN:549–550; P:352–353).

**2. What the code does.**
- Injection at L50, reading at L60 (W4:214–216).
- Probe: 12 prompts × 4 concepts = 48 samples, **with no clean class**. PCA to 16 dimensions is fitted on **all 48 samples before CV** (W4:305–307), followed by 4-fold logistic regression.
- Base verbal: 4 test prompts, giving n=16 seen and 4 clean (W4:316–342).
- QLoRA: layers 59–63, 3 epochs, 64 examples (W4:353–403).

**3. Numbers.** Match the JSON.

**4. Validity.**
- **The QLoRA training failed (VERIFIED, JSON).** After training, seen YES is **0%** and Exact-ID is **0%** (versus 100% at 7B). The lab log and paper present a 0.08 P(YES) difference (n=16 vs 4, single seed) as a "subspace-specific shift" that "replicates Exp. 32". That is a failed training run described as a positive result.
- **The probe and the verbal test measure different things.** The probe asks which of 4 injected concepts is present (all samples are injected). The verbal test asks whether anything was injected. The matched control would be an injected-vs-clean probe. Without it, "decodable but not reportable" isn't established.
- **Mild transductive leakage.** PCA is fitted on the test folds (W4:305–307). That is unsupervised, so the effect is minor, but it should be fixed.
- **The 0% verbal result is a weak null.** It uses one layer, one strength (0.15‖h‖), injection at **one token position**, and one prompt wording. Lindsey 2025 needed strength and layer sweeps and found effects mostly in the strongest models. A "NO" prior from RLHF is a sufficient explanation.

**5. Framing.** "Cross-family persistence of ker(μ_verbal)" turns a weak single-configuration null into a law.

**6. Novelty.** Lindsey 2025 is the direct precedent, with a much stronger protocol.

**7. Verdict: NOT-SUPPORTED** for the QLoRA "replication". The base 0% is SOUND-WITH-CAVEATS as a weak null.
- *Fix:* report the QLoRA run as failed, or debug it (gradient checkpointing + 4-bit + hook, learning rate, epochs). Add an injected-vs-clean probe. Sweep strength, layer and positions. Use ≥50 prompts and seeds.

---

## Exp. 38 — Gemma-3-27B-IT replication

**1. Claim.** Bench accuracy is 100% (40/40, ceiling). Linear probe is 66.7%. Base verbal YES is 0% (P=0.000 vs clean 0.000) (DN:546, DN:549; P:343, P:352).

**2. What the code does.** Same pipeline as Exp. 36–37 with n_items=40 and no QLoRA (W4:518–523). The module docstring says "Qwen3.5-27B (Hybrid Gated-DeltaNet)" (W4:15–16), but the code loads `unsloth/gemma-3-27b-it-bnb-4bit` (W4:519). That is a documentation mismatch.

**3. Numbers.** Match the JSON. The decile AUROCs are all the 0.5 fallback (n_err=0).

**4. Validity.**
- **No tension result is possible** because there are 0 errors. The paper's statement that both models "preserve the U-shaped resDir trajectory" (P:335 caption) is **false for Gemma**, which has no trajectory at all (VERIFIED, JSON).
- **The verbal null carries the same caveats as Exp. 37.** P(YES)=0.000 for both seen and clean means the model never puts mass on "YES". Because the injected and clean conditions are indistinguishable, this is uninformative. It could also reflect a `yes_id` tokenisation mismatch for Gemma (`encode("YES")[0]` may be a sub-token) (SUSPECTED).

**7. Verdict: NOT-SUPPORTED** for the tension claims (no errors). The verbal null is a weak null.
- *Fix:* as for Exp. 36–37. Also check the YES/NO token IDs per tokenizer.

---

## Cross-cutting notes

1. **The "24/24 vs Huginn 0/24" headline compares two different evaluators.**
   - Exp. 26 uses unit-weight cycles fitted from probe clouds (A:137).
   - Huginn uses R²-weighted cycles on a PCA'd trajectory (E3:187). Under the latter, λ0 collapses to 0 whenever any edge has R²=0 (E3:92, E3:110).
   - The NonU gate is scale-invariant, so it can't detect contraction (E3:70–71).
   - Together these remove the basis for "constructive holonomy vs contractive recurrence" (P:45, P:128, P:484; R:16).
2. **Baselines that fail in distribution.** In Exp. 27 (ID R²=0.28) and Exp. 28 (ID 11.7%, below chance), the "OOD" comparisons are really "a hand-built model of the generator vs a model that never learned the task". Learned absolute position embeddings for unseen positions (A:328) guarantee OOD failure regardless.
3. **"Transformer" is an RNN.** The "Unitary-Residual-Transformer" is a sequential orthogonal RNN (A:385–387). The same pattern probably carries through to Exp. 39/S5 (P:44) and should be checked by whoever reviews that batch.
4. **Seeds and n.** Nearly every experiment here has one seed. LLM experiments use 4 held-out prompts (introspection), 60 items with 2 errors (32B), or 60 items at floor (Huginn). No confidence intervals are reported anywhere in the batch. Where later multi-seed runs exist (Exp. 27: 2/5 seeds), they contradict the headline, and the headline wasn't updated (P:44 vs P:426, P:443).
5. **Selective metric reporting.**
   - At 7B, full NLL beats resDir (Exp. 33).
   - At 32B, NLL beats resDir and JS is inverted (Exp. 36).
   - Exact-ID at chance goes unremarked (Exp. 32).
   - A failed QLoRA run is reported as a "shift" (Exp. 37).
   - The JSON-commit analysis returned defaults (Exp. 34).
   - Gemma's ceiling is presented as "preserving the U-curve" (P:335).
6. **Design choices that fix the outcome.** These are cases where the outcome is set by the code itself:
   - Exp. 29: the w_b mask feeds directly into the readout.
   - Exp. 26: the target holonomy is optimised directly.
   - Exp. 31: an isometry composed with a contraction is still a contraction.
   - Exp. 32: random-NO negatives make "0% unseen" the expected result.
7. **Vocabulary inflation.** Yang–Mills, connected sum, corpus callosum, metacognitive kernel, strange loop, "proof". In each case a simpler description (matrix-product RNN, masked input, supervised direction detector, offline AUROC) is accurate. "Prove" (P:45) should not be used for numerical checks.
8. **Undocumented benchmark structure.** Items `[60:120]` are 30 topology + 30 fission, in blocks. All LLM error-detection AUROCs in this batch should be re-reported within category.
9. **Paper/code mismatches.** P:318's concept names (fire/ocean/math/fear) don't match the code (topology/gauge/fission/energy). The W4 docstring names Qwen3.5-27B, but the code loads Gemma-3-27B.

## Verdict table

| Exp | Headline | Verdict | One-line reason | Minimal fix |
|---|---|---|---|---|
| 26 | 24/24 vs 0/24 3-gate holonomy | **INVALID** | Holonomy is optimised directly and the λ0 values are analytic; 24 = noise re-draws of 1 net; a different evaluator from Huginn's; random U(2) cycles pass 45% | One fixed evaluator, blind independent systems, many seeds |
| 27 | SU(3) R²=1.0 at 8× OOD, 67 params | **OVERSTATED** | Model = generator; baseline ID R²=0.28; 3/5 seeds fail (P:443) | All seeds; GRU/matrix-RNN baselines trained to ID; no "Yang–Mills" |
| 28 | Unitary Transformer 100% vs 14.7% on D4 | **NOT-SUPPORTED** | Baseline below chance *in distribution*; untrained position embeddings; the model is an orthogonal RNN | Per-position supervision, RoPE/NoPE baseline, GRU and orthogonal-RNN ablations |
| 29 | Connected-sum fusion, 110→40 steps | **INVALID** | w_b=0 zeroes the L input to the readout (A:486); the bridge is unnecessary | Make the bridge the only path; seeds |
| 30 | Drift exit: 6.2× less compute | **NOT-SUPPORTED** | 3/60 vs 1/60 below chance; fixed K=4 dominates; thresholds set on test; no seed | Fix the evaluation; n≥500; held-out thresholds; compare to Huginn's KL exit |
| 31 | Huginn absorbs unitary rotations | **INVALID** | Isometry∘contraction stays contractive; λ0 pinned at 0 by R²-weighting | Jacobian spectrum; validated evaluator |
| 32 | LoRA introspection 100% seen / 0% unseen | **OVERSTATED** | Exact-ID 25% = chance; same vectors in train and test; 0% unseen by design; n=4 prompts | Leave-one-concept-out, ≥50 prompts, seeds |
| 33 | Early JS/resDir beat NLL | **OVERSTATED** | Full NLL (0.749) is best; NLL policy wins; category/length confounds | Stratify by category, length baseline, CIs |
| 34 | U-shaped setup+commit curve | **NOT-SUPPORTED** | Tiny deltas; JSON-commit analysis returned defaults; noisy | Token-content alignment, n≥300, CIs |
| 35 | Negative: NL false premise | **SOUND-WITH-CAVEATS** | Honest negative; lenient grader; n_err=4; post-hoc explanation | Real hallucination set and grader |
| 36 | Scale-invariant U-curve at 32B | **NOT-SUPPORTED** | 2 errors (SE≈0.15–0.21); JS inverted; NLL ≥ resDir; len//3 isn't online | Harder benchmark, ≥100 errors, same definitions |
| 37 | 0% verbal despite 68.8% probe; QLoRA shift | **NOT-SUPPORTED** (QLoRA) / weak null (base) | QLoRA failed (0% YES); probe ≠ verbal task; single strength/layer/position | Debug QLoRA; injected-vs-clean probe; sweeps |
| 38 | Gemma replication | **NOT-SUPPORTED** (tension) / weak null | 0 errors; "preserves U-curve" is false; P(YES)=0 in both conditions | Harder benchmark; check token IDs |
