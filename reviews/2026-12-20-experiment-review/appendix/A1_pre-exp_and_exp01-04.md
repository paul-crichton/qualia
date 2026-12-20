# Adversarial review — Batch 1: engine hardening, Pre-Exp 1–6, benchmarks, GPU Exp 1–4

Repo: `/Users/paulcrichton/Qualia` (read-only; nothing modified). All CPU checks were run from scratch copies or scratch scripts under `../checks/` (scripts named below).
Labels: **VERIFIED** means I checked it by running code or reading the exact lines. **SUSPECTED** means I inferred it and did not test it.

---

## 0. Engine hardening and the "9/9 mathematical proofs" (`src/engine/*`, `DESIGN_NOTES.md:7–38`)

**Claim.** There are 9 Vitest "mathematical proofs". The heat-kernel quotient metric is gauge-invariant to <1e-10. The dictionaries recover PLV phases and separate unitary from dissipative maps.

**What the code does.** `src/engine/__tests__/engine.test.ts` has 9 numerical unit tests: eigensolver, tree ⇒ λ0=0, a 4-cycle with H=−1 giving λ0 = 2−√2, gauge invariance of spectrum/energy/Wilson loops, a K6–K6 fission check, ker(μ) monotonicity, MDS stability, Theorem 6 invariance, and PLV/polar recovery.

**Checks.**
- VERIFIED: 9/9 tests pass. I ran Vitest on a scratch copy with the cache redirected to the scratchpad.
- The math is correct. The d=2 nuclear-norm identity holds, and the Procrustes form of the quotient distance is the standard orthogonal-Procrustes minimum.
- The TS complex least-squares fit is correct: `dictionary.ts:245–295` computes G = Σ u u†, C = Σ v u†, T = C G⁻¹.
- These are implementation tests of textbook identities, not "proofs". The paper overstates them as "verified by 9 automated unit-test proofs" (`paper/sheafmind.tex:125`).
- **Critical gap.** No GPU experiment in this batch runs the TS engine. They use untested Python ports. The Exp 3 port is labelled "Exact Python Port of SheafMind's Verified … Engine" (`run_exp3.py:54`) and is not exact (see Exp 3).

**Verdict: SOUND-WITH-CAVEATS.** The engine is correct for what it tests, but "verified" does not carry over to the Python code that produced the results.

---

## 1. Pre-Exp 1 — Dissipative holonomy null calibration and the three gates (`scripts/pre_llm_experiments.ts:90–337`, `DESIGN_NOTES.md:47–62`)

**Claim.** Three gates (R²>0.5, NonU<0.3, λ0>0.05) separate genuine holonomy from dissipative or random nulls. The Signal C time-lagged chord recovers λ0 = 0.389, more than 35× the Null B mean.

**What the code does.** It builds synthetic d=2 4-cycle trajectories: 25 trials, T ∈ {32, 128}, each sample an i.i.d. fresh random state on the C² sphere. Edges are fitted with the (correct) TS `inferLinearTransportSheaf` and weighted by R². Gate 3 was set to 0.05, just above the Null B p95 of 0.0488 at T=128, estimated from 25 trials.

**Checks.**
- VERIFIED: the numbers reproduce exactly (`qcopy/pre1.out`).
- VERIFIED: the signal is mislabelled "H = −I" in the log, the code comments and `pre_llm_experiments_part2.ts:134`.
  - The actual holonomy is H = Uback·Ufwd³, with eigenphases ±2.61 rad and C = 3.722. The unit-weight analytic λ0 is 0.410, not 0.586 (`u2check.py`).
  - The recovered C = 3.721 is correct, so the synthetic pipeline does recover what was injected.
- The "methodological discovery" is an algebraic triviality. Regressing the closing edge on the same samples as the forward chain yields the near-inverse of the chain, so holonomy cancels.
- Only one signal angle is tested. There is no power curve over angle, sample count or noise. With a gap from 0.049 to 0.39, any threshold in between works, so 0.05 is not calibrated in any meaningful sense.
- VERIFIED: the null does not transfer to Exp 3's regime of 7 samples per edge. For uncorrelated C² data the null λ0 has p95 = 0.063 at 7 samples per edge (above the 0.05 gate) vs 0.0036 at 128 (`smallT.py`). The Pre-Exp nulls also use i.i.d. samples, while Exp 3 uses one autocorrelated trajectory.

**Verdict: SOUND-WITH-CAVEATS** as a synthetic sanity check. **NOT-SUPPORTED** as the calibration applied in Exp 3.
**Fix:** a power curve over holonomy angle, nulls at the real sample size, and fixing the "H=−I" label.

---

## 2. Pre-Exp 2 — ker(μ) vs "apparent agency" (`pre_llm_experiments.ts:343–390`, `metacognition.ts:280–465`)

**Claim.** ker(μ) decays monotonically to 0 "regardless of coupling". Agency "decomposes cleanly" into a blind-spot term plus a Kerr model-class-mismatch floor.

**What the code does.** It runs a 16-node toy oscillator for 190 RK4 steps and averages the last 30 steps.
- ker(μ) is the in-sample ridge residual of the full state regressed on the meta coordinates.
- Agency is the relative error of a linear one-step predictor on the single latest transition.

**Checks.**
- VERIFIED: the numbers reproduce.
- VERIFIED: the decay is tautological.
  - ker(μ) is hard-coded to 0 when the meta set is the whole network (`metacognition.ts:288`).
  - In-sample R² of nested regressions is monotone in the number of regressors, so "monotone decay to 0" is guaranteed.
- VERIFIED: there is a confound. Sensory drive is applied only to non-meta nodes (`metacognition.ts:109`). Changing |S_meta| therefore changes the dynamics, and at 100% meta there is no drive at all.
- Agency is non-monotone (weak coupling: 0.0535 at 4/16 < 0.0593 at 8/16).
- The "two components" decomposition is asserted, not tested.
- One deterministic run with no seeds.

**Framing.** "ker(μ)" is the variance unexplained by a linear regression on a subset of coordinates. "Apparent agency" is the prediction error of a partially observed system. A partially observed deterministic system is not Markov in its observed coordinates, which is standard.

**Verdict: OVERSTATED.**
**Fix:** fix the dynamics and vary only the observer. Use held-out windows and multiple initial conditions.

---

## 3. Pre-Exp 3 — Split-brain fission (`pre_llm_experiments.ts:396–469`)

**Claim.** β0 transitions sharply from 2 to 1 at w_c ≈ 1.13 while d_inter/d_intra varies smoothly: a "second-order geometric crossover beneath a discrete topological partition".

**Checks.**
- VERIFIED: the numbers reproduce.
- VERIFIED: "β0" is not the graph's Betti number. The graph is connected for every w>0. "β0" is the output of a thresholded bisection rule, which splits iff both sides have λ2/Φ > τ_iso (`boundaries.ts:355`).
- The "sharp transition" is therefore τ=8 being crossed by a continuous quantity.
- λ2/Φ ∝ 1/w (83.9, 42.3, 21.5 at w = 0.1, 0.2, 0.4).
- The ∞ entries are a reporting artefact: a single manifold has no cut.
- The U(1)→U(2) λ0 comparison is specific to one preset. There is no robustness check.

**Verdict: OVERSTATED.**
**Fix:** report the continuous ratio and drop the phase-transition language.

---

## 4. Pre-Exp 4 (v1 benchmark), the calibrated benchmark, and the grader (`experiments/benchmarks/*`)

**Claim.** 120 "unmemorized, machine-verifiable" problems. The grader self-test scores 120/120.

**Checks.**
- VERIFIED: v1 regenerates byte-identically.
- VERIFIED: I independently re-derived all ground truths for v1 and the calibrated set with numpy. There are 0 mismatches (`bench_check.py`).
- The self-test grades ground truth against itself (`evaluate_bench.py:133–134`), so it tests nothing beyond "does not crash".
- v1 was never used by a GPU experiment.
  - The calibrated set was created 2 minutes after the Exp 1 "fix" commit (`e708f89` → `5fa27a9`). Its explicit aim is to make "a 7B model land in the 35–70% sweet spot" (`generate_calibrated_bench.py:4–6`). That is selection after seeing model behaviour, and it is undisclosed.
  - The `run_exp1.py` docstring and defaults still point to v1 with 15 items per category (`run_exp1.py:5, 216–218`), so the logged run is not reproducible from the defaults.
- The calibrated tasks are trivial arithmetic with the formula given in the prompt:
  - add mod 8 (gauge);
  - sum mod 4 lookup (holonomy);
  - |E|−|V|+1 with the formula stated (topology);
  - one rational inequality (fission).

  The "gauge" content is cosmetic.
- Difficulty is set by category (topology 100% vs gauge 23%). Labels are imbalanced: holonomy majority class 13/30; gauge k=−3 in 8/30.

**Verdict: SOUND-WITH-CAVEATS.** The ground truth is correct, but the category structure creates the confound that undermines Exp 1 and Exp 4.

---

## 5. Pre-Exp 5 — R^64→C² PCA holonomy survival (`pre_llm_experiments_part2.ts:129–224`)

**Claim.** PCA preserves holonomy within 0.5% down to SNR 1.38, which "validates the exact projection pipeline for Huginn-3.5B".

**Checks.**
- VERIFIED: the numbers reproduce.
- VERIFIED: arbitrary SO(4) mixing of the four PCA coordinates still recovers C ≈ 3.83 vs a true 3.72 (`preexp5_J.py`), so the complex-pairing concern does not apply.
- The test is the easy case: 96 i.i.d. samples per edge, isotropic white noise, the signal exactly in 4 dimensions, and the correct TS fitter.
- Exp 3 differs on every one of these axes: 7 samples per edge from one transient trajectory, anisotropic residuals, and a buggy Python fitter. "SNR = 1/σ²" understates the total noise, which is 4σ².

**Verdict: SOUND-WITH-CAVEATS** (synthetic). **NOT-SUPPORTED** as validation of Exp 3.

---

## 6. Pre-Exp 6 — Linear vs cubic self-model (`pre_llm_experiments_part2.ts:292–374`)

**Claim.** Nonlinear features give "no improvement" for strict sub-networks, which "confirms" that agency comes from hidden DOF and "validates linear probes for Exp 2".

**Checks.**
- VERIFIED: the numbers reproduce.
- VERIFIED: the cubic model is *worse* than the linear one for every strict subset (e.g. 0.2981 vs 0.2873). The `max(0,·)` clamp (`:369`) prints this as "0.0000", which hides it.
- Linear agency at 16/16 (0.150) is higher than at 8/16 (0.120), which contradicts the claim.
- One trajectory, one split, no seeds. Drawing conclusions about LLM probes from a toy model is a non sequitur.

**Verdict: NOT-SUPPORTED.**

---

## 7. Experiment 1 — Activation-space tension monitor, Qwen2.5-7B (`experiments/exp1_tension_probe/*`, `DESIGN_NOTES.md:140–175`)

**Claim.** The internal 6-feature probe reaches 5-fold CV AUROC 0.8485 vs 0.7195 for surface features (+0.129, "exceeds +0.10 target"). resDir reaches 0.875 within holonomy_exact. The log describes "two failure modes".

**What the code does.**
- Data: 120 calibrated items, greedy generation, then one teacher-forced pass.
- Features (`run_exp1.py:178–187`):
  - "residual_dirichlet" is the mean over layers 14→27 of ‖ĥ_{l+1}−ĥ_l‖² = 2(1−cos) between consecutive normalized hidden states;
  - JS uses the top-256 tokens against the final layer, averaged over 6 layers;
  - flip rate.
- Classifier: numpy L2 logistic regression with 5-fold CV stratified only by the error label (`analyze_exp1.py:50–74`).

**Checks.**
- VERIFIED: all reported numbers reproduce exactly.
- VERIFIED: **category confound** (`exp1_baselines.py`).
  - The one-hot task category alone gives CV AUROC **0.852** (in-sample lookup 0.856), vs internal 0.8485. Category plus surface gives 0.8575.
  - The 6 internal features identify the category with **96.7%** leave-one-out nearest-centroid accuracy; the surface features manage 53%.
  - Errors are 23/38 gauge, 10 holonomy, 5 fission, 0 topology.
  - The "+0.129" therefore says the internal features encode the template being solved, not tension.
- VERIFIED: within-category CV, which removes the confound, is mixed. Internal vs surface:

  | Category | Internal | Surface |
  |---|---|---|
  | fission | 0.44 | 0.33 |
  | gauge | 0.615 | 0.68 |
  | holonomy | 0.725 | 0.435 |

- VERIFIED: the 0.875 (holonomy_exact, n=30, 10 errors) is the best of about 66 post-hoc comparisons (3 categories × 11 metrics × 2 signs).
  - The max-statistic permutation null gives **p ≈ 0.064**; its 95th percentile is 0.882. The bootstrap CI is [0.72, 0.97].
  - resDir correlates **r = 0.72 with the cycle length n** in the prompt, and n alone gives AUROC 0.74 (`exp1_more.py`).
- VERIFIED: pooled JS has AUROC **0.2795**. It is anti-predictive and was sign-flipped post hoc.
  - The log says gauge errors show "low logit-lens disagreement" (`DESIGN_NOTES.md:173`). The summary JSON gives gauge `auroc_logit_lens_js = 0.652`, so errors have higher JS.
  - Within categories, −JS averages 0.44, so the paper's claim that JS "predicts reasoning errors" (`sheafmind.tex:47`) is unsupported.
- "resDir beats every surface baseline" means 0.7224 vs 0.7157, which is noise. gen_tokens alone gives 0.705.
- The pre-registered design (200 derivations, step-level SymPy failure; `RESEARCH_PLAN.md`) was not run.
- Paper mismatches: the paper says top-64 tokens at layer L/2 (`sheafmind.tex:192`); the code uses top-256 averaged over 6 layers.

**Framing.** "Sheaf residual Dirichlet energy" is layerwise cosine drift of the residual stream.

**Novelty.** Internal-state error probes beating logprobs are well established (Kadavath 2022; Azaria & Mitchell 2023; Burns 2022; INSIDE 2024; semantic-entropy probes 2024; Orgad 2024).

**Verdict: OVERSTATED.**
**Fix:** within-category or GroupKFold evaluation; category + length + n baselines; ≥100 errors per category with difficulty varying inside each category; pre-specified sign and metric; CIs.

---

## 8. Experiment 3 — Huginn-3.5B holonomy vs Qwen feed-forward control (`experiments/exp3_huginn_holonomy/run_exp3.py`, `DESIGN_NOTES.md:178–202`)

**Claim.** Huginn is a "contractive fixed-point attractor, not a frustrated unitary oscillator": 30× orbit decay, λ0 = 0.00185, 0/24 pass. Qwen feed-forward "stays below the frustration floor, consistent with Theorem 1". Reasoning gives "+33% λ0".

**What the code does.**
- Trajectory: last-token output of `core_block[-1]` for each of 32 recurrence steps (`:281–287`), or the 28 Qwen layer outputs.
- PCA over those ~30 points to C².
- The cycle is imposed by assigning step k to node k mod 4 (`:169`), leaving 7 (Huginn) or 6 (Qwen) samples per edge regression.
- Edges are weighted by their R² (`:187`), and the gates are applied.

### 8a. The conjugation bug (VERIFIED independently, and confirmed by the coordinator)

- `fit_complex_transport` (`run_exp3.py:86–88`) computes G = xu^H xu and C = xv^H xu on row-stacked [N,2] samples, so it returns **conj(T_LS)**.
- On a noiseless exact complex map it returns conj(A) to 1e-8 and reports **R² = 0.000**; correct least squares gives 1.000 (`exp3_fit_check.py`). The TS engine it claims to port is correct (`dictionary.ts:259–264`).
- Effects of the bug:
  - **R² (Gate 1) is wrong** for every item. It is clipped at 0 (`:92`) whenever conj(T) predicts worse than zero.
  - **λ0 is wrong**, because the edge weights are those R² values (`:187`), and an edge with weight ≤ 0 is dropped (`:110`). Dropping one edge turns the cycle into a path, which forces λ0 = 0.
  - **The polar factor is exactly conj(U_true)**, so Re Tr H (curvature) and NonU (singular values) are unaffected. The eigenphase magnitudes of H are preserved.
- **How much of the saved result does the bug explain?** VERIFIED from `exp3_holonomy_items.jsonl` (`exp3_counterfactual.py`):
  - **Huginn:**
    - λ0 is exactly 0.0 in **19/24** items. mean_R² is exactly 0.0 in 1/24 (ctrl_10: all 4 edges clipped). The range is 0.000–0.568, with mean 0.256.
    - The holonomy is not trivial: C ≈ 2.04 on average, and the minimum unit-weight λ0 is 0.028 > 0. So λ0 = 0 in 19 items requires at least one edge clipped to R² ≈ 0 in each. Only mean R² was saved, so this is inferred, not directly observed.
    - Recomputing λ0 from the saved holonomy traces with correct-scale weights (all = 1) gives **mean λ0 = 0.066, with 15/24 Huginn items above the 0.05 gate**, against the reported 0.00185.
  - **Qwen:** R² is 0.80–0.92, which suggests near-real transports that the bug distorts little. No λ0 is zero. The same unit-weight recomputation gives mean λ0 = 0.037, with 3/24 items above 0.05 (reported 0.0317).
  - **So the headline ordering may flip.** With a correct fitter, Huginn could show *more* λ0 than Qwen. The direction of the claimed falsification is not established either way:
    - the true R² values are unknown;
    - weights below 1 shrink λ0;
    - Gate 1 needs the true R²;
    - the null at 7 samples per edge has p95 = 0.063, comparable to these values.
- Simulation (`exp3_sim.py`): a pure unitary rotation (π/5 per step, no contraction), which is exactly the "unitary oscillator" being looked for, gets R² = 0.000, λ0 = 0 and 0/20 pass with the buggy fitter. Fixed code gives R² = 0.999. **The code cannot detect the signal it was built to find.**
- **The bug propagates.** These experiments import the function from `run_exp3.py`:
  - Exp 16–19 (`wave2_unitary_theory/run_exp16_to_19.py:26, 356`);
  - Exp 26–29 (`wave3_unitary_theory/run_exp26_to_29.py:27`; this file imports `fit_complex_transport`, and Exp 26 is the paper's "24/24 constructive proof");
  - Exp 30–31 (`wave3_huginn_study/run_exp30_to_31.py:30, 267`).

  All need re-audit.

### 8b. Other issues (these would remain even after fixing the bug)

- VERIFIED: the "flat" description contradicts the data. Huginn's mean C = 2.04 equals E[C] for Haar-random U(2), so the fitted transports look like noise, not identity.
- The mod-4 cycle is arbitrary. Neither model has a period-4 structure. For Qwen, grouping layers {0, 4, 8, …} into one node has no meaning, so "consistent with Theorem 1" does not follow: the cycle is imposed by the analysis.
- The gates are not calibrated at 7 samples per edge (see Pre-Exp 1).
- VERIFIED: the effective n is tiny. The 12 reasoning prompts are 3 near-duplicates from each of 4 templates (e.g. cal_gauge_000–002 have identical metrics). Controls are 4–10 tokens long vs 78–127 for reasoning prompts.
  - The Qwen "+33% λ0" has AUROC 0.74, but a template-level permutation gives **p = 0.064**.
  - It is confounded by prompt length and carries the bug-distorted weights.
- Orbit decay (late/early step size) is genuine and unaffected by the bug, but it is expected.
  - Huginn initializes its latent state randomly and is trained toward path-independent convergence (Geiping et al. 2025).
  - The early quarter of steps is dominated by washout of the random initial state.
  - No seed is set (SUSPECTED effect on reproducibility).
  - Calling this a "falsification of the naive recurrence assumption" attacks a strawman.
- Pre-registered K ∈ {1, 4, 8, 16, 32}, λ2/Φ and the accuracy correlation were not run.

**Verdict: INVALID** for all holonomy, λ0 and gate conclusions, and therefore for "Huginn is flat / 0/24". SOUND-WITH-CAVEATS but not novel for "Huginn's per-token state converges over recurrence".
**Fix:**
- Correct the fitter (`G = xu.T @ xu.conj()`, `C = xv.T @ xu.conj()`, or `np.linalg.lstsq`) and add a unit test that recovers a known complex map.
- Use many token positions as samples.
- Drop or justify the mod-4 cycle.
- Calibrate nulls at the real sample size and on shuffled activations.
- Seed the runs.
- Rerun Exp 3 and Exp 16–19, 26–31.

---

## 9. Experiment 2 — ker(μ_k) scaling and concept-injection control (`experiments/exp2_ker_mu_probing/run_exp2.py`)

**Claims.**
- Part A: ker(μ_k) decays monotonically to 0, an "empirical confirmation of Theorem 5".
- Part B: at k=16, concept-vs-random AUROC = 1.0 but 4-way concept ID = 2.1%, a "sharp dimensional threshold" between detecting and identifying content that "resolves the Fleming & Lau critique".

**Part A checks.**
- The test episodes are projected into a 256-D PCA basis fit on the train episodes (`:199–200`). ker(μ_k) is the residual after keeping the first k coordinates (`:211`).
- At k=256 the projection is the identity (or an invertible rotation), so ker = 0 by construction. Monotone decay in k is the definition of PCA.
- The pre-registered correlation between ker(μk) and the surprise residual was not reported, and the data contradict it.
  - At k=4, PCA and random have very different ker (0.776 vs 0.981) but identical agency (0.808 vs 0.808).
  - Agency is non-monotone (0.7296 at k=128 → 0.7708 at k=256).
  - "Agency" is the error of linearly predicting the next token's hidden state, which is expected to be high.

**Part B checks.**
- **VERIFIED artefact.** The design has 12 prompts × (1 clean + 4 concept + 4 random). CV is `StratifiedKFold` with no grouping by prompt (`:349, 358`), and PCA is fit on all samples including validation (`:345–346`).
  - Prompt identity dominates the activations. When a sample is held out, its prompt's *other* labels are in training, so the probe predicts them and lands systematically below chance.
  - The reported 4-way accuracy of 2.1% (chance 25%) and detect-any AUROCs of 0.21 and 0.11 are exactly this signature.
  - A simulation of the exact design with **zero concept-specific signal** gives 4-way accuracy ≈ 0–0.2% and detect-any AUROC 0.24–0.44 (`exp2_cv_artifact.py`).
- All four concept vectors share the *identical* four negative sentences (`:47–94`), so they share a common "technical vs everyday" direction. The random controls are orthogonal to the concept span. Concept-vs-random = 1.0 likely shows only that this shared direction can be read out downstream. SUSPECTED; the cosine similarities were not saved.
- n = 12 prompts, one seed, one scale, one layer pair.

**Verdict: Part A OVERSTATED (tautological); Part B INVALID.**
**Fix:** leave-one-prompt-out CV; X_inj − X_clean features per prompt; concept-specific negatives; ≥50 prompts, several seeds and scales; CIs.

---

## 10. Experiment 4 — Closed-loop tension-gated verifier and Epistemic Belief Graph (`experiments/exp4_epistemic_graph/run_exp4.py`)

**Claim.** Accuracy rises from 68.3% to 90.0%, with 26/38 errors recovered "never leaking ground-truth answers". Internal gating "strictly dominates" (85.0% at a 50% budget).

**Checks.**
- **VERIFIED — ground-truth leakage.**
  - The critic prompt includes `Verifier Flag: {fail_reason}` (`:87`), where `fail_reason` is the grader string, e.g. `"k=4!=gt=0"` or `"cls=UNIFIED!=gt=FISSION"` (`evaluate_bench.py:85, 93, 110`).
  - **35/38 retry prompts contained the correct answer verbatim; 25 of the 26 recoveries came from those.** Of the 3 non-leaked prompts, 1 recovered.
  - The "never leaking" statements (`run_exp4.py:12`, `DESIGN_NOTES.md:234`) are false.
- **VERIFIED — oracle gating.**
  - Retries run only on items already known to be wrong from ground truth (`:124, 155`). Correct items are never retried, so they cannot be broken.
  - The Pareto curve (`:231–235`) is Exp 1's error ranking multiplied by an oracle-plus-leak recovery rate.
- VERIFIED: the Pareto numbers reproduce. **Category-lookup gating gives 74.2 / 79.2 / 86.7%** at 15/30/50%, vs internal 74.2 / 80.8 / 85.0% (`exp4_pareto.py`). The "strict dominance" claim fails.
- Missing baselines: the pre-registered flat-context baseline, blind retry, and self-consistency.
- The "belief graph" is a post-hoc JSON log with no computational role.
- The paper says "60 items" (`sheafmind.tex:295`); the run used 120.
- The script was written, run and logged in about 6 minutes (`f340fe4` → `eb770e4`).

**Verdict: INVALID.**
**Fix:**
- Remove `fail_reason` from the prompt.
- Retry every item inside the gated budget, including correct ones, and score flips in both directions.
- Use a verifier that does not see ground truth.
- Add blind-retry and category-gating baselines.

---

## Cross-cutting issues

1. **The verified engine is not the code that ran.** The GPU experiments use untested Python ports. The Exp 3 conjugation bug zeroes R² for rotational signals and propagates by import into Exp 16–19, 26–29 and 30–31.
2. **Category/template confound.** Benchmark difficulty is set by template, and internal features encode the template (96.7%). A lookup table matches the Exp 1 probe and the Exp 4 gating. Every later experiment that reuses the Exp 1 features or the calibrated benchmark inherits this.
3. **Leakage contradicting documentation.** Exp 4 leaks the answer in 35/38 prompts while claiming "never leaking". Exp 2 uses ungrouped CV in a prompt-structured design.
4. **Tautologies presented as theorems.** ker(μ) is a regression or PCA residual, hard-coded to 0 at full rank. The "β0 transition" is a threshold crossing. "H=−I" is not −I.
5. **Statistics.**
   - No seeds or CIs. Effective n is often 4 templates.
   - Signs and metrics are chosen post hoc. The headline 0.875 is the best of about 66 tests.
   - Red flags were reported as findings instead of being investigated: R² = 0, 2.1% accuracy against 25% chance, AUROC 0.11, and C ≈ 2 described as "flat".
6. **Pre-registration drift.** `RESEARCH_PLAN.md` was not edited after the runs, which is good. But the specified designs were not run, and success was declared against substituted designs.
7. **Framing.**
   - "Dirichlet tension" = layerwise cosine drift.
   - "Holonomy" = the product of four fitted 2×2 maps on the top PCs over an imposed mod-4 cycle.
   - "Apparent agency" = linear one-step prediction error.
   - "K_meta" = top-k PCs.

   The gauge and consciousness vocabulary adds no explanatory power.
8. **Pace.** Exp 1–4 were coded, run and logged in about 70 minutes (16:55–18:05), with no review step.

## Verdict table

| # | Experiment | Headline as reported | Verdict | One-line reason | Minimal fix |
|---|---|---|---|---|---|
| 0 | Engine + 9 tests | "9/9 mathematical proofs" | SOUND-WITH-CAVEATS | Correct tests of textbook identities; not the code that ran on GPU | Test the Python ports |
| P1 | Pre-Exp 1 null calibration | 3 gates; λ0 0.389 vs null 0.011 | SOUND-WITH-CAVEATS (NOT-SUPPORTED as Exp 3 calibration) | One signal angle, i.i.d. samples, T=128; "H=−I" mislabel | Power curve; nulls at 7 samples per edge |
| P2 | Pre-Exp 2 ker(μ)/agency | ker→0 regardless of coupling | OVERSTATED | Nested-regression tautology; 0 hard-coded; drive removed from meta nodes | Fix dynamics; held-out windows |
| P3 | Pre-Exp 3 fission | Sharp β0 transition at 1.13 | OVERSTATED | "β0" is a threshold rule's output | Report the continuous ratio |
| P4 | v1 benchmark + grader | 120 verifiable items; self-test 100% | SOUND-WITH-CAVEATS | GT verified; self-test trivial; unused downstream | — |
| B | Calibrated benchmark | 7B "sweet spot" reasoning set | SOUND-WITH-CAVEATS | GT correct; trivial arithmetic; difficulty set by category | Vary difficulty within category |
| P5 | Pre-Exp 5 PCA survival | <0.5% error; "validates Huginn pipeline" | SOUND-WITH-CAVEATS / NOT-SUPPORTED as validation | Easy regime; correct fitter, unlike Exp 3 | Validate in the Exp 3 regime |
| P6 | Pre-Exp 6 linear vs cubic | Validates linear probes | NOT-SUPPORTED | Cubic worse, hidden by a max(0) clamp; single run | Seeds/splits; signed Δ |
| 1 | Exp 1 tension probe | 0.8485 vs 0.7195 AUROC; 0.875 subset | OVERSTATED | Category one-hot alone = 0.852; features encode category (96.7%); 0.875 has p≈0.06 after selection | Within-category eval; trivial baselines |
| 3 | Exp 3 Huginn holonomy | Huginn flat, 0/24; Qwen below floor | INVALID | conj(T) bug: R²→0 for complex maps; 19/24 Huginn λ0=0 are artefacts; recomputed unit-weight λ0 = 0.066 (15/24 >0.05) | Fix fitter + test; rerun Exp 3, 16–19, 26–31 |
| 2 | Exp 2 ker(μ) + injection | Thm 5 confirmed; AUROC 1.0 vs ID 2.1% | A OVERSTATED; B INVALID | PCA tautology; below-chance artefact of ungrouped CV (reproduced with zero signal) | Leave-one-prompt-out CV |
| 4 | Exp 4 closed loop | 68.3→90.0%; gating dominates | INVALID | GT in 35/38 prompts (25/26 recoveries); oracle-only retries; category gating ≥ internal | Remove the flag; retry all gated items; baselines |

## Scratch scripts (all under `../checks/`)

- `exp1_baselines.py`, `exp1_more.py`: Exp 1 baselines, within-category CV, permutation null.
- `exp3_fit_check.py`, `exp3_sim.py`, `exp3_counterfactual.py`: the Exp 3 bug, a pipeline simulation, and the bug's impact on the saved data.
- `smallT.py`, `u2check.py`, `preexp5_J.py`: the null at small sample sizes, the true signal holonomy, and the PCA mixing test.
- `exp2_cv_artifact.py`: the Exp 2 CV artefact.
- `exp4_pareto.py`: Exp 4 Pareto with trivial gating.
- `bench_check.py`: independent ground-truth check.
- `qcopy/`: scratch copy used to rerun the TS pre-experiments and the Vitest suite.
