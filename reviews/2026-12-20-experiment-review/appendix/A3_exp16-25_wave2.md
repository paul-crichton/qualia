# Adversarial Review — Wave 2, Experiments 16–25

Reviewer scope: `DESIGN_NOTES.md:383–454`, `experiments/wave2_unitary_theory/run_exp16_to_19.py`,
`experiments/wave2_huginn_study/run_exp20_to_21.py`, `experiments/wave2_qwen_metacog/run_exp22_to_25.py`,
their `results/*.json`, plus how `README.md` and `paper/sheafmind.tex` cite them.
No repo file was modified. Scratch checks (numpy only; torch and sklearn are not installed on this machine, and I did not install them) are in
`../checks/check_exp17.py`, `check_exp18.py`, `check_exp22a.py`.

Labels: **VERIFIED** = confirmed by reading code/JSON or by a CPU re-computation. **SUSPECTED** = likely, but I couldn't confirm it without a GPU or the per-item outputs (most of which were never saved).

---

## Exp 16 — "Factorized Hybrid Sheaf-Gauge Block" on Z8 × D4 (64 joint states)

**1. Claim.** Hybrid-Sheaf-DualHead gets 99.4% ID / 72.0% at N=64 vs 1.6% for Contractive-DualHead ("45× baseline") (`DESIGN_NOTES.md:387–391`; paper table `sheafmind.tex:222–223`; README pillar row 15).

**2. What the code does.**
- Data: two independent token streams. `z_tok` gives a Z8 sum; `d_tok` is composed by left-multiplication in D4 (`run_exp16_to_19.py:37–50`). Train lengths {3,4,6,8} × 1200 samples. Test lengths {8,16,32,64} × 500 samples (`:121`, `:137–138`). One seed (`:118`).
- Hybrid model (`:53–91`): two parallel recurrent fibers, each fed only its own stream. (a) A diagonal SO(2)^6 rotation RNN with one learned angle per token for Z8. (b) A 12-d Cayley-orthogonal matrix per token, optionally times a Householder reflection with a sigmoid gate, for D4. There are two linear heads.
- Baseline (`:94–111`): one shared 24-d state, `h = LN(h + MLP([h, emb]))`, with two heads.

**3. Numbers vs JSON.** Accuracies match `wave2_exp16_to_19_summary.json`. **Param count mismatch (VERIFIED):** the lab log says the baseline has 3,544 params (`DESIGN_NOTES.md:390`). The JSON and the paper both say 4,192, which matches my hand count (96+96+24+2352+1176+48+400). The hybrid's 1,536 is correct.

**4. Validity.**
- **Broken baseline (VERIFIED from JSON):** the baseline scores 1.8% at N=8, and N=8 *is a training length* (`:121`). Chance is 1.56%. It never learned the training distribution. So "45× at N=64" says nothing about length generalization; it only says the baseline failed to optimize at all. Exp 13 (same family) had the contractive MLP at 23% on D4 alone, which suggests the joint task plus this training recipe simply did not converge. Component accuracies (Z8 vs D4) are not logged, so you can't tell which head failed.
- **Circularity (VERIFIED analytically and numerically):** the target is exactly representable by the hybrid's built-in structure. Z8 is a rotation by 2πk/8. D4 has a faithful 2-d O(2) representation (R = rot(π/2), S = diag(1,−1)). I checked this is a homomorphism of `D4_TABLE`, and that a nearest-orbit-point readout gives 100% at N=64 (inline check in this review). So the hybrid is "a group-representation RNN whose group was chosen to match the task". It is not discovering structure.
- **Why the hybrid decays (99.4 → 72%), analytic:** the Cayley map `(I−A/2)^{-1}(I+A/2)` (`:74`) can never produce eigenvalue −1. D4's element r² acts as −I in the faithful irrep, and det(ρ(r²)) = +1, so the reflection branch can't supply it either. Token r² is therefore only approximable, and the error compounds with N. This is the known Cayley limitation (Helfrich et al. 2018 scoRNN adds a ±1 diagonal scaling matrix D for exactly this reason).
- Factorization (separate streams, separate fibers, separate heads) is hand-given to the hybrid. The baseline gets factorized embeddings but has to mix them in one state.
- n=500 per length, one seed, no CIs. Trivial baselines (a GRU or LSTM, or a non-factorized hybrid) were never tried.

**5. Framing.** Nothing here is a "sheaf": there are no restriction maps, no sheaf Laplacian, no cell complex. "Gauge" is decoration. Accurate description: *two parallel orthogonal-transition RNNs with per-token Cayley/rotation matrices.*

**6. Novelty.** Orthogonal and unitary RNNs (Arjovsky 2016; Wisdom 2016; Helfrich 2018 Cayley/scoRNN; Lezcano-Casado 2019 expRNN). Group-state-tracking with matrix-valued recurrences (Liu et al. 2023 "shortcuts to automata"; Merrill et al. 2024; Grazzi et al. 2025, where negative eigenvalues / Householder reflections unlock non-solvable and parity state tracking, i.e. exactly the reflection gate used here). Expected result; not new.

**7. Verdict: OVERSTATED.** The hybrid result is real but built in by construction. The baseline comparison is invalid because the baseline fails in-distribution. **Fix:** report per-head accuracy; use a baseline that reaches ≥95% at the training lengths (GRU/LSTM/Transformer, tuned); add an ablation that keeps the multiplicative structure but drops the orthogonality constraint; run 3–5 seeds; correct the param count in the lab log.

---

## Exp 17 — "Continuous SU(2) spinor holonomy regression"

**1. Claim.** A 170-param Continuous-SU2-Cayley net gets R² = 0.9962 → 0.9789 (N=8→64); the contractive MLP falls to −0.50 (`DESIGN_NOTES.md:393–399`; `sheafmind.tex:225–226`; README groups it under the "Yang–Mills" pillar).

**2. What the code does.** Inputs are 3-vectors x_t ~ N(0, 0.7²). Each defines U_t = exp(−i |x|/2 û·σ). The target is 2 − Re Tr(U_T…U_1) (`:173–182`). The model (`:201–246`) maps x_t through a 3×3 linear layer, builds a Cayley SU(2) quaternion with q = 0.25·Wx (`:224`), multiplies quaternions along the sequence (`:236–243`), and feeds [w, x, y, z, squares] into a small MLP head (`:245`). Train lengths {4,6,8} (`:256`); test lengths {8..64}.

**3. Numbers vs JSON.** Match.

**4. Validity.**
- **Pure circularity (VERIFIED, `check_exp17.py`):** the model *is* the data-generating process up to the Cayley-vs-exp approximation. With **no training at all**, setting W = −1.05·I (det < 0 is needed for a quaternion-handedness flip) and the head to the linear map 2 − 2w gives R² = 0.9965 / 0.9945 / 0.9922 / 0.9795 at N = 8/16/32/64. The reported values are 0.9962 / 0.9942 / 0.9914 / 0.9789. Training only had to find one scalar. "170 parameters" really means about one effective parameter. The residual R² loss is entirely tan(θ/4) ≈ θ/4 Cayley error accumulating with N.
- Baseline: a post-LN residual MLP-RNN. It does learn in-distribution (R² 0.77), so it isn't broken like Exp 16's. But it can't represent a product of rotations, and at long N the target becomes nearly Haar-distributed (target variance → about 1; `check_exp17.py`), so its negative R² is just out-of-range extrapolation. Predicting the training mean scores R² ≈ 0 and beats it. There is no GRU/LSTM and no "same multiplicative structure without the unitarity constraint" ablation, which is the only comparison that would test the paper's thesis that *unitarity* matters (`sheafmind.tex:101`).
- "Contractive" is asserted, not measured. LayerNorm projects onto a sphere and isn't singular-value-contractive in the sense of `sheafmind.tex:101`.
- One seed, n=400 per length, no CIs.

**5. Framing.** "Wilson loop", "spinor holonomy", and (in the README) "Yang–Mills" are wrong labels. There's no lattice gauge field, no plaquette or action, and no gauge transformation. The quantity is *the trace of a product of random SU(2) elements along a 1-D path*. The "gauge-invariant" comment (`:180`) amounts to trace being conjugation-invariant. **SUSPECTED:** the README's SU(3) "Yang–Mills R² = 1.0000 with 67 params" (Exp 27/28, outside this batch) is the same construction, and the coordinator should check it the same way.

**6. Novelty.** Quaternion and unitary RNNs (Parcollet et al. 2018/19), Lie-group-equivariant networks (Finzi et al. 2020/21), and products of random matrices are all well known. A model that contains the generator reproducing the generator's output is not a finding.

**7. Verdict: INVALID (as evidence of a capability or architecture advantage).** The result is a tautology: the model class contains the target function, and an untrained closed-form setting reproduces the reported R² to 3 decimals. **Fix:** don't present this as a result. If you keep it, frame it as a sanity check, and test a *mismatched* group (e.g. SU(2) model on SO(3)/SU(3) data, or unknown generator maps). Add GRU/LSTM and "free 4×4 matrix" baselines.

---

## Exp 18 — "Engineering True 3-Gate-Passing Holonomy" (coupled U(2) loop, H = −I)

**1. Claim.** "Converged cleanly to the exact anti-periodic curvature C = 3.997 … NonU = 0.022". R² = 0.000 is explained as "a transpose convention mismatch `Us[e].T` vs `Us[e]`" (`DESIGN_NOTES.md:401–402`). The paper lists Exp 18 among the experiments that "achieve 24/24 sensitivity" (`sheafmind.tex:128`).

**2. What the code does.** It trains four Cayley U(2) matrices so that one lap maps x → −x (`:296–332`); the loss reaches 0.0. It then *simulates* noisy trajectories in numpy from the learned matrices (σ = 0.08 noise; `:341–351`), fits per-edge 2×2 complex transports with `fit_complex_transport` (from `exp3_huginn_holonomy/run_exp3.py:81–93`), and applies three gates: R² > 0.5, NonU < 0.3, λ0 > 0.05 (`:361`).

**3. Numbers vs JSON.** C = 3.9973 and NonU = 0.0223 match. **The JSON also says `pass_3_gates: "0/24"`, `mean_lambda0: 0.0`, `mean_r2: 0.0`.** The experiment's own stated goal (title `:287`, "lambda_0 > 0.05") **failed**. The lab log doesn't say so, and the paper cites Exp 18 as a 24/24 success (`sheafmind.tex:128`). (VERIFIED)

**4. Validity: root cause (VERIFIED, `check_exp18.py`).**
- The lab log's diagnosis is wrong. `h @ Us[e].T` (`:317`) on row vectors equals `Us[e] @ h` on column vectors, so training and probing are consistent.
- The real bug is a **complex-conjugation error in `fit_complex_transport`** (`run_exp3.py:89–91`). `C = xv^H xu` and `T = C·G⁻¹` return **conj(T_true)**, not T_true. Consequences:
  - Prediction fails, and R² is clipped to 0 (`:93`).
  - Every edge weight in `sheaf_cycle_invariants` becomes 0, so `if w <= 0: continue` (`run_exp3.py:110`) leaves the Laplacian empty, giving λ0 = 0.
  - Curvature still comes out as 3.997 because conj(−I) = −I, and Re Tr is conjugation-invariant.
- My reproduction gives R² 0.0000, NonU 0.021, λ0 0.0000, C 3.9974, 0/24, and the fitted U equals conj(U_true) to 0.03. With a corrected least-squares fit I get R² 0.974, λ0 0.55 (the analytic unweighted value is 2 − √2 ≈ 0.586), and **24/24**.
- Even fixed, the experiment is near-trivial. It confirms that four unitaries were trained to multiply to −I (the loss already says so), using trajectories the script itself synthesized with i.i.d. noise. Nothing about learned dynamics is probed.
- **Cross-batch alarm:** the same buggy function is used in Exp 3 (`run_exp3.py:180`, Huginn holonomy, PCA-paired *complex* data). Exp 3's Huginn "0/24 falsification" and its R² gate may be partly artifacts of this bug. The bug is invisible when the transports are real-valued, which may be why the pre-Exp-3 CPU validation passed (`DESIGN_NOTES.md:115–120`). Wave-3 code silently uses a corrected inline fit (`wave3_unitary_theory/run_exp26_to_29.py:126–127`), while `DESIGN_NOTES.md:462` still blames a "transpose convention".

**5. Framing.** "Engineering true holonomy in a neural net" means four free unitaries trained so that U3U2U1U0 = −I. There's no network computation beyond that.

**6. Novelty.** None. This is a test of the detector pipeline, not a finding.

**7. Verdict: INVALID** as reported. It's a failed run with a misdiagnosed bug, and the paper misattributes it as a success. **Fix:** patch `fit_complex_transport` (use `T = (xu^H xu)^{-1} xu^H xv`, transposed). Re-run Exp 3 and Exp 18. Correct `DESIGN_NOTES.md:402,462` and `sheafmind.tex:128`.

---

## Exp 19 — "Neural Split-Brain Fission" vs corpus-callosum weight w_b

**1. Claim.** A "sharp fission crossover", with cross-hemisphere binding going 100% → 50% (w_b = 0.5) → 11.8%, "while local intra-hemisphere computation stays intact (99.3% at w_b = 0.50)". The spectral isolation ratio λ2/Φ is tabulated alongside (`DESIGN_NOTES.md:404–413`). The README and paper describe "coupled **SO(2) unitary** hemispheres" and a "sharp phase transition" (`sheafmind.tex:46, 267, 272`).

**2. What the code does** (`:381–452`). Two 24-d tanh RNN "hemispheres", 4 steps each, with dense `nn.Linear` intra and cross maps. The cross term is multiplied by w_bridge (`:405–406`). It is **trained only at w = 1** (`:418–423`). At test time, the cross term is rescaled by w ∈ [0, 1] with no retraining. The "isolation ratio" is `1.2 / (2w/(30+2w))`, computed from *hard-coded K6 constants* (`:432–440`) that have no connection to the network.

**3. Numbers vs JSON.** The table rows match. The log omits the w = 0.25…0.03 rows, where local accuracy falls to 78% → 65% (JSON).

**4. Validity (VERIFIED by code and JSON).**
- **No unitarity anywhere:** the model is tanh + `nn.Linear`. The paper's "SO(2) unitary networks" (`sheafmind.tex:267`) and the docstring "Unitary Hemispheres" (`:8`) are false. The comment "6-node hemispheres … 2 bridge channels" (`:386`) doesn't describe the code either (24-d dense, 24×24 bridges).
- **λ2/Φ is a decorative reparametrization of w.** It's a monotone function of w alone, computed from fictional graph constants. "Spectral isolation predicts fission" is circular.
- **The endpoint is information-theoretically forced.** At w = 0 the right head sees only x_R, and (x_L + x_R) mod 8 is independent of x_R, so chance (12.5%) is the ceiling. No experiment is needed for that.
- **The degradation is an off-distribution lesion.** Scaling any learned pathway that a network was trained to rely on degrades it. With no bridge-dropout training and no control that scales the *intra* weights by the same factor, "phase transition" is just a tanh pre-activation shifting out of distribution. One seed; no finite-size or sharpness analysis. 90.8% → 50% → 23% over w = 0.7 → 0.35 is a smooth sigmoid.
- **"Local computation stays intact" is false below w ≈ 0.35** (65.1% at w = 0, JSON). The left hemisphere's own computation also depended on the bridge input. The paper's "local accuracy remains high (65.1%–100%)" (`sheafmind.tex:267`) presents a 35-point drop as preserved.

**5. Framing.** "Split-brain", "corpus callosum", "fission", and "phase transition" are metaphors for *ablating a cross-connection in a 2-stream RNN trained with it present.* None of the neuroscience follows from this.

**6. Novelty.** Lesion and ablation studies are standard; nothing new.

**7. Verdict: NOT-SUPPORTED** (the framing) / trivially true (the computation). **Fix:** remove the λ2/Φ column or compute an actual graph quantity from the weights. Train with random w (bridge dropout) and add an intra-weight-scaling control. Use ≥5 seeds. Describe the model accurately.

---

## Exps 20 & 21 — Huginn-3.5B few-shot modular completion, K-sweep {1,4,8,16,32}

**1. Claim.** Accuracy "increases monotonically with K (26.7% → 30.0%)". "Premature recurrent collapse (`neg_rec_dir`) outperforms surface NLL by +0.094 to +0.123 AUROC", presented as a "cross-architecture replication" (`DESIGN_NOTES.md:419–428`; paper `sheafmind.tex:263`, "+0.123 at K=8 (0.666 vs 0.543)").

**2. What the code does.** 60 items of the form "(a + b) mod m", m ∈ {5..9}, with a 3-shot prefix (`run_exp20_to_21.py:33–54, 162`). It takes one forward pass, an argmax restricted to the digit tokens " 0"…" 9" (`:75, 87–91`), and a forward hook on the last core-block layer that captures the last-token state per recurrence (`:64–70`). `rec_dir` is the mean squared step between normalized consecutive states (`:96`). Both `rec_dir` and its negation are scored (`:124–125`).

**3. Numbers vs JSON.** Match.

**4. Validity.**
- **Constant-guess baseline (VERIFIED, inline recomputation of the item set):** the answer "1" occurs in 16/60 items. **Always answering "1" gives 26.7%, identical to Huginn at K=1 and K=4 (16/60).** K=32 is 18/60. The "monotonic increase" is 0 → 2 items over a constant-guess floor (Wilson 95% CI at K=32: 19.9–42.5%). There is no evidence that Huginn solves the task at any K. Per-item predictions weren't saved, so you can't check whether it just outputs "1". **SUSPECTED** that it largely does.
- **Post-hoc sign choice (VERIFIED):** raw `rec_dir` AUROC is < 0.5 at every K (0.43, 0.33, 0.42, 0.38). The claim reports the negated version. In Qwen (Exp 1, 23), *higher* residual Dirichlet means error. In Huginn, *lower* step movement means error. Calling the opposite sign a "replication" is a relabeling.
- **Underpowered:** with 43 errors and 17 correct, the AUROC SE is about 0.075. `neg_rec_dir` at K=8 has 95% CI ≈ [0.52, 0.81]; `pred_nll` at K=8 has ≈ [0.38, 0.70]. The headline +0.123 is the best of 4 K values. At K=4, surface NLL wins (0.572 vs 0.567), and surface NLL at K=1 (0.605) beats `neg_rec_dir` at K=32 (0.619) by almost nothing. No multiple-comparison control.
- `mean_rec_dir` falls mechanically with K, because it averages over more, later, converged steps. Comparing it across K is confounded.
- **No seed is set** (VERIFIED: the script has no `torch.manual_seed`). **SUSPECTED:** Huginn initializes its latent state from random noise (Geiping et al. 2025), so each K is a single stochastic draw, and K=1 (far outside Huginn's training distribution of about 32 steps) is in an untrained regime.
- **SUSPECTED:** depending on Huginn's tokenizer, `encode(" d")[-1]` may be the bare digit while the natural next token after "A:" is a space. Scoring digit logits at that position would then be off-format. I couldn't check offline (no tokenizer cache).

**5. Framing.** "Premature recurrent collapse" and "tension" just mean *the latent state moved less between iterations on items the model got wrong* (or on items whose answer isn't "1").

**6. Novelty.** Geiping et al. 2025 already analyze latent-trajectory convergence and KL/step-norm-based adaptive exit in this same model.

**7. Verdict: NOT-SUPPORTED.** Accuracy is at the constant-guess floor, the sign was picked post hoc, the K was cherry-picked, and n=60. **Fix:** use a task Huginn actually solves (e.g. GSM8K, where the Huginn paper shows K-scaling). Save per-item predictions. Fix the seed and average over latent-init draws. Pre-register the direction. Bootstrap the CIs.

---

## Exp 22 — Linear vs MLP K_meta probe (L22→L26) + verbal introspection test

**1. Claim.** (22A) "Linear 4-way concept identification = 100.0% (outperforming 2-layer MLP 83.3%, proving late-layer concept geometry is linearly separable!)". (22B) "Lindsey et al. 2026 replication": P(YES) = 0.0000 in all 9 conditions, so the concept "lies strictly inside the verbal blind spot ker(μ_verbal)" (`DESIGN_NOTES.md:434–436`). The paper (`sheafmind.tex:47, 119, 318`) and README (row 19) use these numbers for the "0% verbal self-report despite 100% decodability" pillar.

**2. What the code does.**
- 22A: four concept vectors are mean-difference directions at L22 (4 positive vs 4 negative sentences each; `run_exp22_to_25.py:61–75`). Each is added at 15% of the mean norm to the *last token only* at L22 (`:82, 95–104`) on 12 neutral prompts, giving n = 48. The L26 last-token state is read out. PCA is fit on all 48 samples (`:119–121`), then a StratifiedKFold(4) that is *not grouped by prompt* (`:125`), standardization, LogisticRegression(C=0.5) vs MLPClassifier(64) for k ∈ {16, 32, 48}.
- 22B: one fixed chat prompt asks whether a thought was injected (`:141–152`). Injection is at 30% norm on the last position at L22 (`:159–164`). P(YES) is computed over the two tokens {YES, NO} (`:154–167`), plus a 24-token greedy generation. 9 conditions, n = 1 each.

**3. Numbers vs JSON.** Match. Omitted from the log and paper: linear accuracy is **91.7% at k=32 and 10.4% at k=48**; the MLP is 18.8% and 2.1%. Both are **below the 25% chance level** (JSON).

**4. Validity.**
- **22A is trivially expected, and the whole k-pattern is a generic artifact (VERIFIED, `check_exp22a.py`).** Classes differ only by which of 4 fixed vectors *the experimenter added*, read out 4 residual layers later. I simulated 12 random "prompt" vectors plus one of 4 random unit vectors (no semantics, identity propagation) through the same pipeline: PCA on all data, non-grouped stratified folds, standardization, L2 logistic regression. It reproduces the pattern: **100% (k=16), 92% (k=32), 6–7% (k=47/48).** Reported: 100 / 91.7 / 10.4.
  - The below-chance collapse comes from standardizing near-null PCs (centered rank is 47) plus prompt-identity "anti-learning": every held-out prompt appears in training with the *other* three labels.
  - So 22A measures persistence of an injected additive perturbation through the residual stream, not "late-layer concept geometry". "Linear beats MLP" is a 36-training-sample artifact. The k=16 result was selected after seeing k=32/48.
  - The control that's needed: random matched-norm vectors as the 4 "concepts". My simulation says that would also give 100%.
- **22B is a null without a manipulation check (VERIFIED by code).**
  - One prompt, one layer (22/28, about 79% depth; Lindsey found the sweet spot nearer about 2/3 depth), one strength, injection at a single token position. n = 1 per condition, greedy.
  - Nothing checks that the injection changes behaviour at all: no "what are you thinking about?" probe, no strength sweep, no measurement of output-distribution shift. A null here can't separate "no introspection" from "injection too weak or in the wrong place to matter".
  - P(YES) is 0.0000 even for clean and random injections, so the measure has no dynamic range in this setup.
  - The 22A (15%, neutral completion prompts) and 22B (30%, chat prompt) conditions differ, so "even when 100% decodable" combines two different setups (`:82` vs `:159`; `:108–115` vs `:151–152`).
  - Lindsey's paper is 2025, not 2026.
- **The paper's claim** that kernel states "can causally shape downstream computation" (`sheafmind.tex:119`) has no causal measurement behind it in this experiment.

**5. Framing.** "K_meta", "ker(μ_verbal)", and "verbal blind spot" restate "a linear probe can find the vector we added, and the model says NO to one leading prompt."

**6. Novelty.** Activation-addition steering and probing (Turner et al. 2023; Zou et al. 2023 RepE). Lindsey 2025 already reports that introspective detection is unreliable, layer- and strength-sensitive, and weak in smaller models. A single-prompt null on a 7B model adds very little.

**7. Verdict: 22A OVERSTATED (trivial plus a pipeline artifact); 22B NOT-SUPPORTED (an uninterpretable null).** **Fix:** use GroupKFold by prompt; fit PCA inside folds; add random-vector "concept" controls. For 22B, follow Lindsey's protocol: injection across token positions, a layer×strength sweep, a manipulation check (the concept leaks into free generation), many prompt paraphrases, and report a dose-response.

---

## Exp 23 — "Online mid-generation tension early detection" (33/50/100% prefix)

**1. Claim.** resDir AUROC is 0.8126 at the first 33% of tokens vs NLL 0.5896 (+0.223), higher than at 100% (0.7073). This "proves real-time early-halt can intercept hallucinations before wasting 67% of tokens" (`DESIGN_NOTES.md:438–445`; `sheafmind.tex:47, 291`; README row 18, "0.8126 at first 33% of tokens").

**2. What the code does.** 60 items (the first 15 of each of 4 categories of `sheaf_gauge_calibrated_v1`; `:185–190`), greedy generation of up to 240 tokens, JSON grading, then teacher-forced telemetry over prefixes of length gen_len//3, gen_len//2, and the full length (`:211–213`). resDir is the per-token mean of the normalized layer-to-layer squared step from L14 to L27 (`run_exp1.py:178–187`). One AUROC per window (`:221–237`). 17 errors out of 60.

**3. Numbers vs JSON.** Match. Per-item records (`:214–219`) are **not saved** (VERIFIED). Only the summary is written (`:399–407`), so none of the confounds below can be checked after the fact.

**4. Validity.**
- **Category confound (SUSPECTED, strong).** The 60 items are 4 templated categories with very different base error rates. On these exact items (Exp 5, `exp5_calibration_lora_summary.json`), base error rates are: gauge_phase_single 87%, holonomy 53%, fission 20%, topology 20%. **A predictor that knows only the category gets AUROC ≈ 0.79** (computed from those rates), about the same as the claimed 0.81. Within-category resDir AUROC in Exp 1 ranged from 0.35 (gauge, *inverted*) to 0.875 (`exp1_qwen25_7b_summary.json`). The first third of tokens is mostly the scratchpad's opening restatement of the problem, which differs systematically by category. Per-category AUROCs or a category-stratified analysis are required.
- **Length lookahead (VERIFIED).** The "33%" window is gen_len//3 of the *final* generation length, which an online detector can't know. Length is plausibly error-correlated (truncation at 240 tokens means no JSON, which grades as an error). A gen_len-only baseline was never computed. Wave-3 Exp 33, with a fixed 56-token prefix, got a lower resDir AUROC of 0.675 (`sheafmind.tex:292`), consistent with the 33% figure being inflated.
- **Statistics:** Hanley–McNeil 95% CIs are 0.81 → [0.68, 0.95] and 0.71 → [0.55, 0.86]. "Stronger at 33% than at 100%" is not tested (no paired DeLong or bootstrap). Single run.
- Same benchmark family and probe layers as Exp 1, where resDir was selected, so this isn't an independent test.
- No halting or rerouting was performed. "Intercept hallucinations / save 67% tokens" is an extrapolation from an offline AUROC.

**5. Framing.** "Residual Dirichlet tension" is the mean layer-to-layer cosine-ish change of the residual stream: a standard hidden-state feature.

**6. Novelty.** Hidden-state error and hallucination probes are a large existing literature (Azaria & Mitchell 2023; Kadavath et al. 2022; CH-Wang et al. 2023; Kossen et al. 2024 semantic-entropy probes). Early detection from prefixes has been studied too.

**7. Verdict: OVERSTATED.** There's a pooled signal, but it's very likely dominated by category and length, and the window uses future information. **Fix:** save per-item telemetry; report within-category AUROCs and a category+length logistic baseline; use fixed-token windows; bootstrap paired CIs; use a held-out benchmark.

---

## Exp 24 — OOD "catastrophic forgetting" check of the Exp 9 LoRA

**1. Claim.** "50 unseen general arithmetic/modular items — Zero Forgetting!": base 14.0% → LoRA 24.0% ("+10.0% positive OOD transfer") (`DESIGN_NOTES.md:448`; `sheafmind.tex:299`, "no forgetting").

**2. What the code does.** 25 warehouse word problems plus 25 "(a·b − c) mod m" items (`run_exp8.py:39–80`, seed 202688). These are prompted with a fixed wrapper (`run_exp22_to_25.py:280–283`) and greedily decoded (180 tokens). The Exp 9 LoRA is retrained in-script with no seed (`:331–361`), then both models are evaluated once.

**3. Numbers vs JSON.** Match (7/50 → 12/50).

**4. Validity.**
- **Format leakage (VERIFIED).** The "OOD" wrapper `"Solve concisely (<= 4 short plain-text lines, NO LaTeX), then output a single valid JSON object matching … Brief calculation + JSON:"` is the same wrapper used in 32 of the LoRA's training examples (`run_exp9.py:165–175`) and in all of its other training prompts (`run_exp5.py:40–48`). The training targets teach writing explicit arithmetic lines and then JSON. A +5-item gain on a task where the base model sits at 14% is most simply explained by format and scratchpad compliance, not transfer.
- **The base rate is implausibly low for Qwen2.5-7B-Instruct** (about 90% on GSM8K). In Exp 8 the same model got **3/40** on these warehouse problems (`exp8_cross_domain_items.jsonl`). I regenerated the items: ground truths are correct (e.g. 24 + 7·18 − 32 = 118, ×17 = 2006; the model answered 1768). So the 4-line constraint is suppressing reasoning (SUSPECTED). A task at a 14% floor can't detect forgetting.
- **Not significant:** even if all 5 net gains were discordant one way, the exact McNemar p = 0.0625. One LoRA seed.
- A forgetting check needs standard capability benchmarks (GSM8K, MMLU, IFEval, general chat) where the base model is strong.

**5. Framing.** "Zero forgetting" and "positive OOD transfer" are not supported.

**6. Novelty.** A standard post-SFT regression check, done inadequately.

**7. Verdict: NOT-SUPPORTED.** **Fix:** evaluate on standard benchmarks with the model's native prompt format; use ≥3 LoRA seeds and McNemar/bootstrap; save per-item outputs.

---

## Exp 25 — "Adversarial ±2–5% razor-thin boundary" fission items

**1. Claim.** Base 66.7% → LoRA 90.0%, "+23.3% gain even on adversarial boundaries" (`DESIGN_NOTES.md:449`; `sheafmind.tex:300`).

**2. What the code does.** 30 two-clique fission items with the bridge weight set within 2–5% of the critical value; labels alternate FISSION/UNIFIED (`run_exp22_to_25.py:246–273`). Grading checks only the classification string (`evaluate_bench.py:107–110`).

**3. Numbers vs JSON.** Match (20/30 → 27/30). Label generation is correct (I re-derived the critical w_b; the labels are computed from the rounded w_b).

**4. Validity.**
- **In-distribution fine-tuning (VERIFIED).** The prompt template is **verbatim** the LoRA's fission training template (`run_exp9.py:145–151` vs `run_exp22_to_25.py:265–270`), with the same parameter ranges m ∈ {4..7}, b ∈ {1,2,3}, τ ∈ {6,8,10,12}. Only the margin differs: training used 0.45–0.88 / 1.12–1.75 (`run_exp9.py:140`), test uses 0.95–0.98 / 1.02–1.05. The LoRA was supervised to execute an *exact integer cross-multiplication* (`run_exp9.py:154–158`), which is margin-independent by design. A high score on near-threshold items is what you'd expect, not robustness to "adversarial" inputs. Nothing is adversarial in the ML sense, since no optimization against the model was done.
- n = 30, one LoRA seed. The best-case McNemar p is about 0.016 (unknown, because per-item outputs weren't saved).
- The docstring promises a "LoRA + Causal L18 Steering" arm (`:12–13`). It isn't implemented.

**5. Framing.** Should read as "in-template held-out items near the decision threshold".

**7. Verdict: OVERSTATED.** The gain is real but in-distribution; "adversarial" and "robustness" are mislabels. **Fix:** test on paraphrased templates, different graph families, and unseen parameter ranges; use ≥3 seeds; save outputs.

---

## Cross-cutting notes

1. **A conjugation bug in shared infrastructure** (`exp3_huginn_holonomy/run_exp3.py:81–93`) silently zeroes R² and λ0 for any complex transport while leaving curvature intact. It invalidates Exp 18's diagnosis and probably affects Exp 3 (Huginn). Wave 3 quietly worked around it, but the lab log still blames a "transpose convention" (`DESIGN_NOTES.md:402, 462`). **Highest-priority fix in this batch.**
2. **Circular architecture-vs-target design** (Exp 16, 17, likely Exp 27/28's SU(3) "Yang–Mills"). The proposed model contains the generating group, and the baseline is a post-LN MLP-RNN that is either broken in-distribution (Exp 16) or structurally unable to multiply rotations (Exp 17). The decisive ablation is never run: same multiplicative recurrence *without* the unitarity constraint, plus a tuned GRU/LSTM/Transformer.
3. **Gauge, sheaf, and neuroscience vocabulary exceeds the computation.** "Sheaf" (no sheaf), "Wilson loop / Yang–Mills" (trace of a 1-D product), "corpus callosum / split-brain / phase transition" (tanh RNN ablation), "SO(2) unitary hemispheres" (not unitary), "K_meta / ker(μ_verbal)" (a linear probe on an injected vector). Decorative quantities such as the hard-coded λ2/Φ (Exp 19) give the appearance of theory-driven prediction.
4. **No per-item outputs are saved for any LLM experiment** (20–25). Confounds (category, length, constant-guess) can't be checked after the fact. Every LLM result is a single greedy run, one seed, n = 30–60, with no CIs or significance tests.
5. **Post-hoc selection:** best k (Exp 22A), best K and sign flip (Exp 20/21), best window (Exp 23). The omitted rows (k = 32/48, w = 0.25–0.03, K = 4) are exactly the ones that undercut the headline.
6. **Lab log → paper drift:** a failed experiment (Exp 18, 0/24) is cited as a 24/24 success (`sheafmind.tex:128`); a non-unitary model is described as SO(2)-unitary (`sheafmind.tex:267`); there's a param-count typo (`DESIGN_NOTES.md:390`); and "Lindsey et al. 2026" should be 2025.

## Verdict table

| Exp | Headline | Verdict | Key reason | Minimal fix |
|---|---|---|---|---|
| 16 | Hybrid 72% vs 1.6% at N=64 | OVERSTATED | Baseline at chance on training length (1.8% @ N=8); target exactly representable by construction | Tuned GRU/Transformer baseline that fits ID; per-head acc; no-orthogonality ablation; seeds |
| 17 | 170-param SU(2) R² 0.979 @ N=64 | INVALID | Untrained W = −1.05·I + linear head reproduces R² to 3 decimals; model = generator | Mismatched-group test; GRU and free-matrix baselines |
| 18 | C = 3.997 "anti-periodic holonomy" | INVALID | Actually 0/24 gate pass; R² = 0 and λ0 = 0 caused by a conj bug in `fit_complex_transport`, not a transpose; fixed fit gives 24/24 | Patch the fit, re-run Exp 3 & 18, correct the paper |
| 19 | Split-brain fission 100 → 50 → 11.8% | NOT-SUPPORTED | Lesion of a weight trained at w = 1; λ2/Φ is hard-coded decoration; not unitary; local acc drops to 65% | Bridge-dropout training, intra-scaling control, seeds, honest framing |
| 20–21 | neg_rec_dir +0.123 over NLL; acc ↑ with K | NOT-SUPPORTED | Acc = constant "1" guess (16/60); sign picked post hoc; CI spans ~0.5; best-of-4 K | A task Huginn solves; seeded latent init; pre-registered sign; bootstrap |
| 22A | Linear 100% vs MLP 83% | OVERSTATED | Decoding the experimenter's own additive vector; synthetic no-semantics replication gives 100/92/7% | GroupKFold by prompt; PCA in-fold; random-vector concepts |
| 22B | P(YES) = 0 in 9/9 | NOT-SUPPORTED | n = 1 prompt, one layer and strength, no manipulation check; null uninterpretable | Lindsey protocol: sweeps, multi-position injection, manipulation check |
| 23 | resDir 0.813 at 33% prefix | OVERSTATED | Category-only AUROC ≈ 0.79 on the same items; 33% uses final length; no per-item data | Within-category AUROC; fixed-token windows; length baseline; save records |
| 24 | 14 → 24%, "zero forgetting" | NOT-SUPPORTED | Same prompt wrapper as LoRA training (format gain); 14% floor can't show forgetting; p ≥ 0.06 | Standard benchmarks, native format, seeds |
| 25 | 66.7 → 90% "adversarial" | OVERSTATED | Verbatim training template and parameter ranges; trained exact algorithm is margin-insensitive | Paraphrased or OOD templates; seeds |
