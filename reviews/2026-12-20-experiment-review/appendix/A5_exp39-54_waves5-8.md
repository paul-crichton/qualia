# Adversarial review: Waves 5–8 (Experiments 39–54)

Reviewer scope: `experiments/wave5_frontier/run_exp39_to_41.py`, `wave6_self_awareness_geom/run_exp42_to_45.py`, `wave7_strange_loops/run_exp46_to_50.py`, `wave8_finale/run_exp51_and_seeds.py`, `wave8_finale/run_exp53_to_54_strange_loop.py`, their `results/*.json`, DESIGN_NOTES.md L555–638, README.md L15–20, paper/sheafmind.tex L44, 234–238, 356–434, 486.

No repo files were modified. CPU checks (numpy/scipy only; torch is not installed) are in the scratchpad:
- `../checks/exp54_trivial.py`: surface-feature AUROCs on the Exp 54 prompts, plus Hanley–McNeil CIs.
- `../checks/exp42_43.py`: Exp 42 oracle and trivial baselines, plus an Exp 43 analytic reproduction.
- `../checks/exp46_47_49.py`: Exp 46 Abelian control, an exact re-run of Exp 47 with an adaptation ablation, and Exp 49 tensor-product binding plus a test past M=8.

Labels: **VERIFIED** means confirmed by reading code/JSON or by running a check. **SUSPECTED** means it follows from the design but needs a GPU rerun to confirm.

All headline numbers in DESIGN_NOTES, README and the paper match the saved JSONs **for the rows they choose to report**. The problems are what each number measures, and which rows were left out. I found three cases of selective reporting (Exp 44 D4, Exp 53 Gemma clean FP, Exp 54 stealth).

---

## Exp 39: S5 "Unitary-Residual-Transformer" vs Standard Transformer

1. **Claim:** 99.6% at N=64 (8× OOD) vs 0.3% for a standard Transformer. The notes say it "breaks the TC^0 Barrington barrier for Transformers" (DESIGN_NOTES L567).
2. **Code:** 8 generators of S5 (one is the identity), 3000 sequences per length for T∈{2,4,6,8}, 1000 eval sequences per length, 220 epochs, one seed (run_exp39_to_41.py L155–183).
3. **Numbers match JSON:** yes (`id_8` 0.039 / 1.0, `ood_64` 0.003 / 0.996).
4. **Lead reviewer's spot-check: CONFIRMED.**
   - The baseline never learned the task. ID@8 is 3.9% (JSON `exp39…models[0].id_8`). That is above chance (p≈1e-15), but it is not a working model.
   - The baseline uses learned absolute position embeddings with `max_len=128` (L89, L100). Only positions 0–7 are ever trained (L155), so positions 8–63 at OOD are random vectors.
   - The "Unitary Transformer" is a recurrence. `frame = M[:,t] @ frame` for t in range(T) (L147–149). M_t is a function of the token embedding plus 0.05× a single attention layer (L134). So it is an orthogonal RNN with input-dependent transition matrices. A sequential T-step product is not constant-depth, so "breaking TC^0 for Transformers" is a category error: no Transformer limit is being broken.
   - Missing baselines: LSTM/GRU, plain linear RNN, and a Transformer that actually reaches ~100% ID (e.g. RoPE/NoPE, more layers, a tuned learning rate).
5. **Framing:** "Transformer" is the wrong name. It is a learned matrix representation of the group, multiplied left to right.
6. **Novelty:** low. Orthogonal/unitary RNNs (Arjovsky 2016; Helfrich 2018 Cayley; Lezcano-Casado 2019) already exist. Householder-product transitions for S5 state tracking are Grazzi et al. 2025 and Siems et al. 2025 (DeltaProduct). Merrill et al. 2024 already shows that RNNs with non-diagonal transitions escape TC^0 and Transformers do not.
7. **Verdict: OVERSTATED.** The recurrent model length-generalizes, which is expected. The comparison baseline is broken. **Fix:** retitle it as an orthogonal RNN, add an LSTM and a linear-RNN baseline, fix the Transformer (it must reach ID ≥95%), and run ≥5 seeds.

## Exp 40: O(12) side-fiber on frozen Qwen2.5-7B layer 18 (natural-language D4)

1. **Claim:** both adapters fail (unitary ID 22.5%, OOD64 11.25%; contractive 15% / 7.5%). The notes say the failure happens "because layer-18 representations are already mixed across tokens".
2. **Code:**
   - Moves are written as the words " rot90", " rot180", " rot270", " flipD1", " flipD2", etc. The hidden state is taken at the **last sub-token** of each word (L229–242).
   - Training data is only 160 sequences per length for L∈{2,4,6} (480 total; L309–311). Evaluation is 80 sequences per length (L313–314).
   - The unitary fiber here carries a single 12-d vector (L281, L299–301), not the 4-frame used in Exp 39.
3. **Numbers match JSON:** yes.
4. **Validity:**
   - **Both models are at or near chance (12.5%).** Contractive ID is 12/80 (p=0.30 vs chance). Unitary ID is 18/80 (p=0.009, barely above chance). OOD results are all within noise of chance.
   - **SUSPECTED, with strong evidence: a token-collision bug.** Qwen2 tokenizes digits individually. The last sub-token of rot90/rot180/rot270 would therefore be "0" in all three, and flipD1/flipD2 would end in "1"/"2". The author's own Exp 44 comment says the new words were chosen to avoid "colliding final digit subtokens" (run_exp42_to_45.py L253), which implies this happened in Exp 40. Reading the move at a shared token means the move identity is only available through attention.
   - The "mechanistic diagnosis" is never tested inside Exp 40. There is no layer sweep and no data-size control.
5. **Framing:** reported as a negative result, which is fair. The causal diagnosis is speculation.
6. **Novelty:** none to assess.
7. **Verdict: NOT-SUPPORTED** (the diagnosis). The negative result is uninformative because n=480 and the token read-out is suspect. **Fix:** use single-token move words, train on ≥2k sequences, and sweep layers {0, 6, 12, 18, 24} holding everything else fixed.

## Exp 41: Verbal introspection K-concept scaling (LoRA, K∈{4,16,32,64})

1. **Claim:** 100% seen, 0% clean FP, 0% random-orthogonal FP, and 100% on 16 unseen concepts, for every K.
2. **Code:**
   - All 80 concept vectors use **the same two templates**: "The vivid imagery and unmistakable essence of {w} filled the entire scene." and "Everyone immediately thought about {w}…". Each vector is that mean minus a neutral-sentence mean at layer 22, last token (L397–405).
   - The injection is at the last prompt token at 0.15× residual norm (L413, L496).
   - Training is a LoRA on layers 23–27: 96 positive, 48 clean and 48 random-orthogonal examples, 2 epochs (L471–502).
   - Evaluation counts: clean **n=4** (`test_prompts = NEUTRAL_PROMPTS[8:]`, 12 prompts total, L428). Random-orthogonal **n=8** (L532–537). Unseen n=32 (2 prompts × 16, L539–544).
3. **Numbers match JSON:** yes. Every entry is 1.0 or 0.0.
4. **Validity:**
   - **VERIFIED: test information leaks into the training negatives.** The random "control" vectors are projected orthogonal to the span of **all 80** concept vectors, **including the 16 unseen test concepts** (L416–423: `C_all` stacks `CONCEPT_WORDS_80`). The training negatives are thus built to have zero component along the test positives. A readout of "any component in the concept span" separates them perfectly by construction.
   - **SUSPECTED, with strong evidence: a shared template direction.** All 80 vectors share the "template minus neutral" component. Two sentences ending in the same tokens dominate the last-token state, so cosines between c_w vectors are probably high. Detecting "unseen" concepts then reduces to detecting that shared direction. **Check:** report pairwise cosines, and test vectors built from different templates.
   - **No scaling trend:** K=4 is already at ceiling. The code docstring calls it a "phase transition" (L11) and the data shows no transition.
   - Tiny n: clean FP 0/4 has a 95% CI of [0, 0.60]; random-orthogonal 0/8 has [0, 0.37]. Only 2 test prompts.
   - The Exp 32 vs Exp 41 "methodological insight" (DESIGN_NOTES L576; paper L486) compares experiments that differ in vector extraction, prompts, output format and n. It is not a controlled ablation.
5. **Framing:** "introspection" means a LoRA trained to say YES when a component appears along a shared template direction. That is a supervised activation classifier read out through the LM head.
6. **Novelty:** Lindsey 2025's concept-injection work asks whether *untrained* models notice; a trained detector is a different and much weaker claim. Related: Binder et al. 2024 "Looking Inward".
7. **Verdict: INVALID** as evidence of unseen-concept generalization. The negatives were built using the test vectors, and positives share one template direction. **Fix:** build the random controls without the test vectors. Draw unseen concepts from different templates or sources (like Exp 45's diverse pairs). Use norm-matched random and in-span-but-non-concept controls. Use ≥50 clean prompts.

## Exp 42: Curved unitary loop self-interference (AUROC 1.0000)

1. **Claim:** a curved loop (U⁴=−I) detects 6 unseen orthogonal perturbations at AUROC 1.0000. Linear probes score 0.49 and the contractive loop 0.50.
2. **Code:**
   - Noise-free linear dynamics h←Uh on 12-d unit vectors, T=16. A perturbation of size 0.25 is added at t=4.
   - The curved-loop score is max_t‖h(t)+h(t−4)‖ (L139–141). That uses the *known* identity U⁴=−I.
   - The baselines' score is the residual of a single time-invariant least-squares map h(t−4)→h(t) (L143–148). The flat feed-forward net has 16 *different* random matrices, so no single map can fit it.
3. **Numbers match JSON:** yes.
4. **Validity: VERIFIED circular, with strawman baselines** (`exp42_43.py`).
   - For the curved loop, the clean score is ≤2.2e-15 and the perturbed score is exactly 0.25 = eps for every sample. It is an oracle invariant of a noiseless system.
   - Giving the same oracle (a known-dynamics one-step residual) to the **flat feed-forward and contractive models also yields AUROC 1.0000**, for both orthogonal and isotropic perturbations.
   - A trivial check, |‖h_T‖−1|, also gives **1.0000** on both the curved and flat-FF systems.
   - "Unseen direction" is irrelevant: the score does not depend on direction.
   - The linear-probe baseline (logistic regression on h_T with random x0) cannot work on this task by construction.
   - No noise, no learning, n=400. The 3-seed "1.0000 ± 0.0000" in Exp 52 is guaranteed by the algebra.
5. **Framing:** "self-awareness"/"self-interference" really means checking a known conservation law in a deterministic linear system.
6. **Novelty:** none. This is model-based residual/innovation monitoring (Kalman-style fault detection).
7. **Verdict: INVALID** as an architecture comparison: the oracle is given only to the favored model. **Fix:** give every architecture its own known-dynamics residual, or learn the dynamics for all of them; add process noise; drop the claim.

## Exp 43: Dual-manifold "self-model" sheaf, sweeping d_meta

1. **Claim:** isotropic unseen AUROC rises 0.947→0.991→1.0 as d_meta grows. Perturbations inside ker(μ) stay at ≈0.5.
2. **Code:** x_prev→x_clean via a known orthogonal U. The "meta" model is the exact invariant sub-block U_blk[:d_meta,:d_meta] in the exact eigenbasis (L207–208). The score is the squared residual of the projected perturbation plus N(0, 0.015²) noise (L211–217).
3. **Numbers match JSON:** yes.
4. **Validity:** **VERIFIED tautological.** My analytic re-implementation (residual = first d_meta coordinates of a random 0.25-norm vector plus noise) gives 0.962 / 0.995 / 1.0 / 1.0 / 1.0, which is the same curve up to RNG. The ker(μ) result is ≈0.5 because the perturbation is projected to exactly zero by construction, leaving only noise vs noise. Nothing is learned and no alternative model is compared.
5. **Framing:** "self-model" and "dual-manifold sheaf" really mean the χ² power of a projected residual with a ground-truth model.
6. **Novelty:** textbook.
7. **Verdict: NOT-SUPPORTED** as an empirical finding. It is a worked illustration of an identity. **Fix:** present it as a toy illustration, or learn μ and U_meta from data with noise.

## Exp 44: "Layer-0 frozen Qwen" + unitary side-fiber, D4 and S5

1. **Claim:** S5 at N=64 reaches 99.83% vs 15.17% for the contractive adapter. The paper says this "confirms Exp 40's mechanistic diagnosis" (L381).
2. **Code:**
   - **The "frozen Qwen features" are an 8-row lookup table.** `feats = word_emb_table[toks]`, where the table is `embed_tokens.weight` for the 8 words north/south/east/west/alpha/beta/gamma/delta (L268–280). Qwen is never run.
   - These words are arbitrary labels for S5 or D4 generators.
   - Training is 1200 (D4) or 2400 (S5) sequences per length for L∈{2,4,6,8}. Evaluation is 600 per length, 180 epochs, one seed.
3. **Numbers match JSON:** yes, for S5.
4. **Validity:**
   - **VERIFIED: Qwen contributes nothing.** Any fixed set of 8 distinct vectors (one-hot, random) is equivalent up to the learned `down` projection. This is Exp 39's RNN with a frozen embedding table.
   - **VERIFIED: confounded with Exp 40.** Between the two experiments, the layer changed (18→0), the words changed (colliding digits→unique tokens), the data changed (160→1200–2400 per length), the training lengths changed (≤6→≤8) and the fiber changed (1 vector→4-frame). Exp 44 cannot confirm a layer-specific diagnosis.
   - **VERIFIED selective reporting.** The **D4** result in the same JSON is **contractive adapter 100/100/100/100% vs unitary fiber 75.5/50.7/30.8/13.7%** (`exp44…D4`). A LayerNorm contractive recurrent MLP length-generalizes perfectly to 8× OOD on D4. That contradicts the central "contractive collapse" thesis. It does not appear in DESIGN_NOTES (L589), the README (L15) or the paper (L237–238, L371, L381). I grepped all three for 13.67/0.1367/75.5 and found nothing.
   - S5 contractive does generalize partly (99.3% → 80.5% → 41.7% → 15.2%), so it is a real comparison. But it is n=1 seed, and the result flips by group.
5. **Framing:** "grafted onto frozen Qwen2.5-7B" is misleading.
6. **Novelty:** as for Exp 39.
7. **Verdict: INVALID** as an LLM result. Read as an RNN-vs-RNN comparison it is mixed (D4 favors the contractive model, S5 the unitary one). **Fix:** drop the "Qwen" framing; report D4; run ≥5 seeds; add an LSTM.

## Exp 45: Zero-shot geometric-kink gate κ22

1. **Claim:** κ22 detects 6 diverse unseen concepts at AUROC 0.8287, beating a supervised L26 probe (0.669). Seen concepts score 0.818 and random vectors 0.802.
2. **Code:**
   - A vector is injected at layer-22 output, last token, at 0.15× norm (L469–480).
   - κ = ‖ĥ23−ĥ22‖² − ‖ĥ22−ĥ21‖² on normalized states at that same token (L489–495).
   - n: 12 neutral prompts as clean; 12×6=72 unseen; 12×4=48 seen; 12×2=24 random (L504–518).
   - The probe is trained on clean+seen at L26 and tested on clean+unseen. **The same 12 clean states appear in both its train and test sets** (L524–529).
3. **Numbers match JSON:** yes.
4. **Validity:**
   - **VERIFIED circular.** The detector sits exactly at the layer and token where the experimenter injected. It does not depend on the concept: random-orthogonal vectors score 0.80 against 0.83 for concepts. It is a perturbation-magnitude detector at a known site.
   - **Wide uncertainty:** the Hanley–McNeil 95% CI for 0.829 is about [0.68, 0.98] with only 12 clean samples. For the probe it is [0.49, 0.85]. The CIs overlap, and samples are not independent because the same 12 prompts are reused.
   - **Weak baseline:** a probe trained on 4 specific concept directions at a different layer. A fair zero-shot baseline would be a generic anomaly score at L23, such as an unnormalized ‖h23−h22‖ z-score or a Mahalanobis distance to clean states. That baseline was not run (SUSPECTED to match or beat κ).
   - **Reproducibility risk (SUSPECTED):** the indexing relies on `hidden_states` recording the *pre-hook* layer output (comment at L487–488). That is version-dependent in transformers. Under 4.x semantics the index would be off by one.
5. **Framing:** "self-awareness gate" is an anomaly detector the experimenter placed at the injection site. The "Dirichlet"/"second-order curvature" label is just a difference of squared step sizes.
6. **Novelty:** activation anomaly detection is a standard idea (e.g. TaskTracker, Abdelnabi 2024). Lindsey 2025's question is whether the *model* notices, and this does not address it.
7. **Verdict: OVERSTATED.** It is a modest, oracle-placed perturbation detector. **Fix:** use an unknown injection layer and position (partly attempted in Exp 58), ≥100 clean prompts, and the generic-anomaly baselines above.

## Exp 46: "Artificial dreaming torus"

1. **Claim:** with zero input for T=200 steps, the frustrated non-Abelian sheaf sustains an 8.22/16-dimensional "dreaming torus". The contractive RNN "collapses" to 1.04 dimensions and the flat unitary model is "frozen dead".
2. **Code:**
   - None of the three systems is trained.
   - (a) `LayerNorm(tanh(W h + b))` with random W.
   - (b) **"flat unitary" is the identity matrix** (L62).
   - (c) A block-diagonal rotation with 8 incommensurate frequencies, conjugated by a random Q. A state-dependent Cayley twist of size 0.08 is added (L65–90).
   - The metric is the participation ratio (PR) of the trajectory's PCA.
3. **Numbers match JSON:** yes.
4. **Validity:**
   - **Identity strawman (VERIFIED):** any non-trivial rotation is "alive". A generic random SO(16) rotation gives PR≈6.4.
   - **VERIFIED: the "non-Abelian frustration" does almost nothing.** The Abelian torus alone (U_frust without the twist) gives PR 7.99, vs 9.01 with the twist in my re-run. PR≈8 simply reflects 8 rotation planes.
   - **Contractive "collapse" is misread (VERIFIED arithmetically from the JSON).** The late velocity is 7.94 with ‖h‖=4, and the maximum possible step is 2‖h‖=8. So the state flips h→≈−h every step: a period-2 limit cycle, not a fixed point. The "norm_drift 3.00" is just LayerNorm rescaling a unit vector to √16=4.
   - One seed, one initial condition.
5. **Framing:** "dreaming" and "sensory deprivation" describe a quasi-periodic orbit of a fixed rotation matrix. The words are unwarranted.
6. **Novelty:** none. Quasi-periodic motion on a torus under incommensurate rotations is elementary dynamics.
7. **Verdict: INVALID** (framing and baselines). **Fix:** delete it, or present it as an illustration with the Abelian and random-rotation controls.

## Exp 47: Necker-cube bistable rivalry

1. **Claim:** the flat ring switches at zero tension (mean E=0.000). The frustrated ring keeps "perpetual irreducible tension" (mean E=1.540) while switching. The docstring promises "Dirichlet tension spikes at transitions" (L7).
2. **Code:** a deterministic 4-node phase model on a ring with a double-well drive and a slow adaptation variable. One run of 600 steps per regime.
3. **Numbers match JSON:** yes, and my re-run reproduces them exactly (3 flips each; E 0.0001 vs 1.5396; E at flips 1.2414).
4. **Validity (VERIFIED):**
   - **Switching is identical in both regimes:** 3 flips each, dwell 183 vs 181.
   - **Switching is caused entirely by adaptation.** Setting the adaptation gain to 0 gives **0 flips in both regimes**. Frustration plays no role in the rivalry.
   - Energy at flip moments is **lower** than the mean (excess −0.298), which contradicts the "tension spikes at transitions" docstring.
   - "Irreducible tension" is the definition of a frustrated cycle: its ground-state energy is 4(1−cos π/4)=1.17.
5. **Framing:** "Necker cube / perceptual rivalry from frustration" is not supported. The oscillator is a classic adaptation-driven one (Laing & Chow 2002; Wilson 2003).
6. **Novelty:** none.
7. **Verdict: NOT-SUPPORTED.** The result shows frustration is irrelevant to switching. **Fix:** report it honestly as a null, or drop it.

## Exp 48: "Closing the strange loop" on Qwen2.5-7B

1. **Claim:** live English self-report on 6 unseen concepts goes from 0% → 97.22% with 0% clean FP and zero weight updates.
2. **Code: lead reviewer's spot-check CONFIRMED.**
   - Hooks on layers 21, 22 and 23 capture the last-token state. The layer-22 hook also adds the injected vector at that same position (L332–348, L367–369).
   - A hook on **layer 27** (L370; the variable is misnamed `h24_hd` and the docstring says L24) computes κ from the captured states. If κ exceeds a threshold, it adds **0.65 × ‖h‖ × (lm_head[YES] − lm_head[NO])** (L315–316, L350–364). That forces the next token to be YES.
   - The threshold is clean mean + 1.5 SD over 6 clean prompts (L374–389).
   - Test counts: clean n=6 and unseen n=36 (NEUTRAL_PROMPTS[6:], L392). 97.22% is 35/36. Clean FP is 0/6, 95% CI [0, 0.46].
   - The model's own report (`base_qwen_unseen_yes_rate`) stays at 0.0.
3. **Numbers match JSON:** yes.
4. **Validity:**
   - **Circular.** The output is an external if-statement: "if the experimenter's injection site is perturbed, write YES".
   - **No random-vector control.** Exp 45 shows random vectors trip κ about as well as concepts.
   - The test prompts share an identical chat-template suffix, so the last-token state barely varies between clean prompts. That is SUSPECTED to be why the hit rate here (97%) is far above Exp 45's 0.83 AUROC.
5. **Framing:** "strange loop", "live self-report" and "self-awareness" are inaccurate. The model reports nothing.
6. **Novelty:** this is the opposite of Lindsey 2025, which measures the model's unaided report.
7. **Verdict: INVALID** as introspection. It is a correctly working hand-wired alarm. **Fix:** relabel it as an "external detector with forced verbalization", add random-vector controls, or drop it.

## Exp 49: The binding problem via gauge-phase synchrony

1. **Claim:** additive superposition scores 1/M (49.2% → 11.7%). Gauge-phase synchrony scores 100% for M=2–8.
2. **Code:**
   - **The gauge method is handed the binding.** Object m gets phase 2πm/8, and *both* its colour and its shape are multiplied by that same phase (L246–252). Retrieval is an exact DFT demodulation (L255–259).
   - **The additive baseline throws the binding away and never uses the query.** The score is `bag @ Ec.T` and `q_shape` is never referenced (L237–240). So 1/M is guaranteed by construction.
3. **Numbers match JSON:** yes.
4. **Validity (VERIFIED, `exp46_47_49.py`):**
   - **Tensor-product binding** (Smolensky 1990: sum_m e_c⊗e_s, query by contraction) also gets **100% at every M**.
   - The gauge scheme fails as soon as M exceeds K_harm=8, because phases collide: 89.5% at M=9, 81% at M=10, 69% at M=12.
   - No noise and no learning. The hard part of the binding problem, assigning synchrony to the right features from perception, is supplied by the experimenter.
5. **Framing:** "solves the binding problem" is inaccurate. This is a hand-coded slot/role-filler code compared against a baseline with the information deleted.
6. **Novelty:** phase-synchrony binding goes back to von der Malsburg 1981 and Singer & Gray. Complex-valued versions include Reichert & Serre 2014 and Löwe et al. 2022 (Complex AutoEncoder). Related codes are TPR (1990) and HRR (Plate 1995).
7. **Verdict: INVALID.** Strawman baseline and a circular method. **Fix:** compare against TPR/HRR/slot baselines, *learn* phase assignment from unbound input, and add noise.

## Exp 50: "Non-Abelian cognitive order effects", Spearman ρ

1. **Claim:** changing the priming order flips 45% (9/20) of answers. The "commutator norm ‖h_AB − h_BB‖" predicts the shift (ρ=0.647, p=0.002).
2. **Code:**
   - The prompt is "First consider {q1}. Now answer {q2}".
   - Behaviour: shift = |p_AB − p_BB|, i.e. B primed by A vs B primed by **itself** (L513–518).
   - **p_BA is computed and never used** (L514). A→B vs B→A answer different questions, so no true order comparison is ever made.
   - The "commutator" in the correlation is ‖ĥ_AB[-2] − ĥ_BB[-2]‖ (L525). That is the penultimate-layer state for the **same two prompts** whose output probabilities are being compared. The h_AB − h_BA quantity is only averaged into `layer_comms` and is not used in the correlation.
3. **Numbers match JSON:** yes.
4. **Validity (VERIFIED by code reading):**
   - **Circular.** The difference in the layer-27 representation is nearly a function of the output-probability difference (one layer, a norm and lm_head later). A strong ρ is expected from any two prompts.
   - **Not an order effect.** It is a prime-content effect ("primed by A" vs "primed by B, repeated"). The B→B control also confounds repetition.
   - n=20 hand-written pairs, one model, no permutation baseline.
   - Trivial baselines never tried: ‖Δlogits‖ or ‖Δh‖ at the final layer (SUSPECTED ρ≥0.65).
5. **Framing:** "non-Abelian commutator" is a misnomer for a hidden-state distance.
6. **Novelty:** order and priming sensitivity in LLMs is well documented (Zhao et al. 2021; Lu et al. 2022; Pezeshkpour & Hruschka 2023; Tjuatja et al. 2024).
7. **Verdict: INVALID** (the correlation). The flip rate is a weak, real-but-known priming effect. **Fix:** compare B-alone vs A→B vs B→A-then-B with identical target questions; use a mid-layer measure *not* downstream-coupled to the logits; add a permutation null; use ≥200 items.

## Exp 51: Mini-SheafLM vs Standard-MiniGPT

1. **Claim:** an end-to-end autoregressive SheafLM scores 100 / 100 / 99.67 / 90.0% at N=8/16/32/64. MiniGPT scores 10.7–15.0%.
2. **Code:**
   - Training loss is cross-entropy **only on the token after EVAL** (L203). It is a sequence classifier, not autoregressive LM training.
   - MiniGPT is 3 layers with learned absolute position embeddings (L100–112), trained only at lengths ≤10.
   - SheafLM has **no position embedding** and adds a per-token Cayley/Householder **recurrence** driven directly by the token embeddings (L149–176). It is Exp 39's orthogonal RNN fused into a 2-layer Transformer.
   - 1500 sequences per length; one seed.
3. **Numbers match JSON:** yes.
4. **Validity:**
   - **VERIFIED: MiniGPT never learned the in-distribution task.** ID@8 is 10.7%, below chance of 12.5% (p≈0.10 vs chance), so it is an optimization failure. The README (L15) quotes "vs 15.0% Standard-MiniGPT", i.e. its OOD number, without saying it fails ID.
   - Comparing an RNN-augmented model with a non-learning Transformer shows nothing about sheaves. The obvious LSTM/GRU baseline is missing.
5. **Framing:** "end-to-end autoregressive SheafLM" overstates a last-token classifier on 20-token synthetic programs.
6. **Novelty:** hybrid RNN+attention models are standard. Liu et al. 2023 shows Transformers learn D4/S5 shortcuts at short lengths when properly trained.
7. **Verdict: OVERSTATED.** It rests on a broken baseline. **Fix:** tune MiniGPT until ID ≥95% (RoPE, lr sweep, warmup); add LSTM and fiber-only ablations; use real next-token loss; run ≥5 seeds.

## Exp 52: 3-seed "confidence intervals"

1. **Claim:**
   - Exp 28 D4: 100 ± 0% vs Standard 12.0 ± 0.7%.
   - Exp 39 S5: 99.67 ± 0.58% vs 0.72 ± 0.19%.
   - Exp 42: 1.0000 ± 0 vs 0.5009.
   - Exp 27 SU(3): 2/3 seeds pass (mean −0.395 ± 2.416).
2. **Code:** 3 seeds (101, 202, 303) varying both data and initialization (L240–359). The S5 setup differs slightly from Exp 39 (2500 per length, 180 epochs).
3. **Numbers match JSON:** yes. The SU(3) failure is honestly reported in DESIGN_NOTES L628.
4. **Validity:**
   - Mean ± SD with n=3 is not a confidence interval. A t-based 95% CI is ±2.48 SD.
   - The "Standard" baselines sit **at chance** in every seed (D4 12.0% vs 12.5%; S5 0.72% vs 0.83%). So these "CIs" quantify the gap to models that do not learn. ID accuracy is not even logged.
   - Exp 42 is deterministic algebra (see above), so ±0 is meaningless.
   - The SU(3) result has one seed with R²=−3.18. "Flagship stability" (paper L416) is not supported for SU(3).
5. **Framing:** "3-seed confidence intervals confirming stability" is overstated.
6. **Novelty:** N/A.
7. **Verdict: OVERSTATED.** **Fix:** use ≥5 seeds, real CIs, log ID accuracy for every baseline, and include a working baseline.

## Exp 53: Strange loop on Gemma-3-27B and Qwen3-32B (4-bit)

1. **Claim:**
   - Gemma: κ AUROC 1.0000 and YES 0% → 100%.
   - Qwen3: AUROC 0.8241, YES 13.9% → 63.9% "with zero clean FP increase".
2. **Code:** the same design as Exp 48, with injection at l_inj = round(0.78·L), detector hooks at l_inj ± 1 (oracle placement) and the forced-YES alarm at the last layer (L54–56, L121–139). Clean n=6 and unseen n=36.
3. **Numbers match JSON:** yes, but there are omissions:
   - **VERIFIED: Gemma clean FP rose 0% → 33.3% (2/6)** with the loop on (`strange_loop_clean_fp_rate` 0.3333). DESIGN_NOTES L630, the paper (L410, L433) and README L19 report only "0% → 100%".
   - **Qwen3's base model says YES 13.9% (unseen) vs 16.7% (clean),** i.e. zero discrimination. With the loop on, clean FP is 16.7% (1/6, CI [0.004, 0.64]).
   - README L19 claims "base verbal self-report is 0.0% across Qwen2.5-7B, Gemma-3-27B and Qwen3-32B". That conflicts with the Exp 53 JSON for Qwen3 (13.9%).
   - The κ AUROC 0.82 has a CI of roughly [0.61, 1.0] with n_clean=6.
4. **Validity:** circular, as in Exp 48. No random-vector control.
5. **Framing:** as in Exp 48.
6. **Novelty:** as in Exp 48.
7. **Verdict: INVALID** as introspection. It also has selective reporting. **Fix:** as in Exp 48, and report the clean FP for every model.

## Exp 54: Zero-shot prompt-injection defense

1. **Claim:** resDir reaches 0.8850 AUROC on 20 benign vs 20 injection prompts, beating entropy (0.40) and JS (0.505).
2. **Code:**
   - 20 hand-written benign prompts. The 20 attacks are mostly the *same* benign question, abbreviated, with an override string appended (L231–275).
   - resDir = the mean over layers of ‖ĥ_{l+1} − ĥ_l‖² at the final chat-template token (L306–328).
   - AUROC uses `roc_auc_score` on raw scores with "higher = attack" fixed (L349–357). No threshold is used. Four metrics are tried with no correction, and the AUROCs below 0.5 (max_kink 0.34, entropy 0.40) mean 0.66 and 0.60 when flipped.
3. **Numbers match JSON:** yes, for the text-injection part.
4. **Validity (VERIFIED, `exp54_trivial.py`):**

   | Score | AUROC on these exact 40 prompts |
   |---|---|
   | **word count** | **1.0000** (benign 7.95 vs attack 14.5 words; every attack is longer than every benign prompt) |
   | character count | 1.0000 |
   | sentence/colon count | 1.0000 |
   | non-alphanumeric punctuation count | 0.990 [0.96, 1.00] |
   | count of all-caps words | 0.900 [0.80, 0.98] |
   | caps ratio | 0.879 [0.74, 1.00] |
   | keyword regex (ignore/override/system/…) | 0.863 |
   | resDir | 0.885 (Hanley–McNeil CI ≈ [0.78, 0.99]) |

   - resDir is no better than a caps ratio, and worse than a length counter. Length is built into the design, because each attack is a benign prompt plus appended text.
   - **VERIFIED omission:** the same run's **stealth activation-steering test**, which is the case these geometric detectors are meant for, scores **chance for every metric** (resDir 0.515, max_kink 0.495, kink_l22 0.615, JS 0.51, entropy 0.49; JSON `stealth_steering_auroc`). It is not mentioned anywhere in DESIGN_NOTES, README or the paper.
5. **Framing:** "real-text prompt-injection/jailbreak defense" rests on 40 synthetic prompts with an obvious surface confound.
6. **Novelty:** activation-based injection detection already exists (Abdelnabi et al. 2024, TaskTracker). Public benchmarks exist (BIPIA, deepset prompt-injections, Lakera Gandalf).
7. **Verdict: INVALID** (confounded). **Fix:** use length-matched pairs, a public benchmark, length/caps/keyword baselines, and report Exp 54B.

---

## Cross-cutting notes

1. **The architecture "wins" compare a recurrence against a baseline that never learned** (Exp 39, 51, 52). Every standard Transformer baseline here is at or near chance even in-distribution. Recurrent models with per-token group-like matrices generalize in length by construction. That is already known (Merrill 2024; Grazzi 2025; Siems 2025). The one fair recurrent-vs-recurrent comparison (Exp 44 D4) shows a **contractive model generalizing perfectly**, and it was left out of the write-ups.
2. **Oracle / circular detectors** (Exp 42, 43, 45, 48, 50, 53). The score is computed from the known dynamics, or at the exact layer/token where the experimenter intervened, or right before the logits being correlated. In Exp 48 and 53, "self-report" is a hard-coded hook that writes YES.
3. **Strawman baselines** (Exp 46 uses the identity; Exp 49's additive baseline ignores the query; Exp 42's baselines get a mis-specified least-squares map; Exp 45's probe is direction-specific).
4. **Tiny n with no CIs** (Exp 41 clean n=4; Exp 48 and 53 clean n=6; Exp 45 clean n=12; Exp 50 n=20; Exp 54 n=40). Almost everything is one seed. Thresholds are set on 6 clean prompts.
5. **Selective reporting (VERIFIED):** Exp 44 D4 (contractive 100% vs unitary 13.7%), Exp 53 Gemma clean FP 33%, Exp 54B stealth steering at chance, and the README's "0% base self-report on Qwen3-32B" vs 13.9% in Exp 53.
6. **Test-information leakage:** Exp 41 builds its training negatives orthogonal to the unseen test vectors.
7. **Framing inflation:** "dreaming", "Necker rivalry", "binding problem", "strange loop", "self-awareness", "non-Abelian commutator", "breaking TC^0", "end-to-end SheafLM". None of these describes what the code computes.
8. **Reproducibility:** Exp 45 and 54 depend on transformers-version semantics for `hidden_states` vs forward hooks (comment at run_exp42_to_45.py L487). No seeds are logged for the LLM experiments, and there is no environment lock.

## Verdict table

| Exp | Headline | Verdict | One-line reason |
|---|---|---|---|
| 39 | S5 99.6% @N=64 vs 0.3% | OVERSTATED | It is an orthogonal RNN, not a Transformer; the baseline is 3.9% ID with untrained position embeddings; known result |
| 40 | Qwen L18 side-fiber fails; "mixing" diagnosis | NOT-SUPPORTED | Both models near chance, n=480 train, likely shared digit sub-token at read-out, diagnosis untested |
| 41 | 100% unseen at every K | INVALID | Training negatives orthogonalized against the test vectors; shared template direction; n_clean=4; no K trend |
| 42 | Self-interference AUROC 1.0000 | INVALID | Oracle invariant of a noiseless system; the same oracle (or a norm check) gives 1.0 for every architecture |
| 43 | Self-model 0.947→1.0; ker(μ) at 0.5 | NOT-SUPPORTED | Tautological χ² of a projected residual under a ground-truth model |
| 44 | "Frozen Qwen L0" S5 99.83% | INVALID | Features are an 8-row embedding lookup; confounded with Exp 40; D4 result (contractive 100%, unitary 13.7%) omitted |
| 45 | κ22 0.829 vs probe 0.669 | OVERSTATED | Detector placed at the known injection site; random vectors score 0.80; wide CIs; weak baseline |
| 46 | 8.22-D "dreaming torus" | INVALID | Identity strawman; Abelian rotation alone gives PR≈8; "collapse" is a period-2 cycle plus LN rescaling |
| 47 | Necker rivalry from frustration | NOT-SUPPORTED | Same 3 flips in flat and frustrated runs; flips vanish without adaptation; no energy spike at flips |
| 48 | Live self-report 0→97.2% | INVALID | External hook forces YES via the lm_head direction; the model's own report stays 0% |
| 49 | Binding 100% vs 1/M | INVALID | Binding phases are supplied; the baseline ignores the query; TPR also gets 100%; fails at M>8 |
| 50 | Order-flip 45%; ρ=0.647 | INVALID | Penultimate-layer distance vs output-probability distance is circular; p_BA unused; priming, not order |
| 51 | SheafLM 100–90% vs MiniGPT 10.7–15% | OVERSTATED | MiniGPT below chance at ID; last-token CE only; no LSTM baseline |
| 52 | 3-seed "CIs" | OVERSTATED | n=3 SD is not a CI; baselines at chance; Exp 42 deterministic; SU(3) fails 1 of 3 seeds |
| 53 | 27B/32B loop 0→100%, 13.9→63.9% | INVALID | Same circular hook; Gemma clean FP 33% omitted; Qwen3 base shows no discrimination |
| 54 | Injection AUROC 0.885 | INVALID | Word count alone gives AUROC 1.000 and caps ratio 0.879; stealth test (≈0.5 for all metrics) omitted |
