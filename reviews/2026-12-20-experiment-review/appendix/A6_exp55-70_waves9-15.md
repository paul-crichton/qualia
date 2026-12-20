# Adversarial review — Batch 6: Waves 9–15, Experiments 55–70

Reviewer scope: code, saved results JSON, lab log (`DESIGN_NOTES.md` ~L638–781), paper (`paper/sheafmind.tex` L437–474, L497) and README. No repo files modified. CPU checks used numpy only (no torch on this machine); scratch scripts are in `../checks/` (`fw_baselines.py`, `kw_parser.py`, `parity.py`, `barr.py`).

Labels: **VERIFIED** = checked directly in code/JSON or by running a CPU script. **SUSPECTED** = inferred, needs a GPU rerun to confirm.

---

## Cross-cutting findings (read these first)

**C1. "Prototype tightening" does NOT snap states during rollout. (VERIFIED)** The question was whether 1,024× OOD comes from a hidden lookup or error correction step. It doesn't. In `ExactOrthogonalFiber.forward` (`wave12_exact_horizon/run_exp64_to_66.py:103-117`) and `MatrixExpSOFiber.forward` (`wave13_matrixexp_llm3d/run_exp67_68.py:89-102`) the state is a plain product of per-token orthogonal matrices applied to `h0`, accumulated in fp64. Prototypes appear only in the final cosine readout (`:184-189`) and in a training-time loss `||h_T − c_y||²`. So long horizons come from two things: (a) each token's matrix is *context-free*, depending only on that token's embedding (`e = tok_emb(idx)` → `gen(e)`), so the model is learning a fixed orthogonal **linear representation of the group**, one matrix per generator; (b) an orthogonal product cannot amplify errors, so the deviation grows at most like N·ε. Once ε is ~1e-5, N = 8,192 is automatic. This is the known mechanism: expRNN (Lezcano-Casado 2019), path development (Lou et al. 2024), negative-eigenvalue / Householder LRNNs (Grazzi et al. 2025; Siems et al. 2025). It is not a new "law". `SheafLMv4Single` and `SheafLMv45Single` contain no transformer at all (embedding → fiber → prototype). They are single-layer orthogonal RNNs, not language models.

**C2. Even-length-only training and testing, plus evidence of sign-twisted solutions. (VERIFIED from code and data; consequence SUSPECTED)** Every pure-group task (S5, A5, A6, S6) trains on lengths {2,4,6,8} or {4,6,8,10} and tests only on even N: 8, 64, …, 8192 (e.g. `run_exp64_to_66.py:374,428`, `run_exp67_68.py:238,245`, `run_exp69_a5_a6_s6.py:115,119-121`, `run_exp70...py:331,340`). There is no NOOP token, and even the identity element gets a learned matrix. So a "twisted" solution M_k = −ρ(g_k) fits all training and test data perfectly but would score 0% on every odd-length sequence. Exp 70B's own homomorphism check suggests this is what happened. Polish-ON seeds 7004 and 7005 have mean transition error **1.029389 / 1.029172** and max error **2.000** (antipodal vectors). I computed (`parity.py`) that under an exact sign twist, the fraction of the 960 BFS-word transitions with mismatched word-length parity is 0.51458, which predicts a mean error of **1.029167**. That matches the observed values to 4 decimal places. Simulating a twisted exact representation gives 100% at L = 8, 64, 8192 and **0%** at L = 9, 65, 8193. Seeds 7001 (0.289) and 7002 (0.772) are not true homomorphisms either. Only seed 7003 is (2.2e-5). So "1,024× OOD length generalization" on S5 has been shown only for even lengths, for 4 of the 5 polish-ON seeds and probably for the Exp 67 / Exp 69-A6 models too. The paper (L459) quotes only seed 7003's 0.00002 homomorphism error. For A5 the hole is closed: about 47% of the Barrington test words have odd length (`barr.py`: 49/100, 43/100, 53/100, 16/40) and the A5 model scored 100%.

**C3. Strawman transformer baselines throughout. (VERIFIED)** The Standard-MiniGPT baselines fail *in distribution*: noisy D4 ID(8) = 29.3%, S5 ID(8) = 7.7% (Exp 55); dual-register ID(8) = 62.2% (Exp 60); SO(3) cube ID(8) = 58.5% (Exp 65); A5 ID(8) = **8.5%** (Exp 69). They use learned absolute position embeddings trained only on positions ≤ 10, so OOD collapse is guaranteed by construction. No tuning, no RoPE/ALiBi, no LSTM/GRU baseline on the synthetic tasks, and no exact-automaton ceiling. The "N× smaller" parameter comparisons (234×, 103×) are against models that never learned the task.

**C4. Results overwritten in place across reruns. (VERIFIED)** `run_exp67b_68_fix.py:146-167,245-253`, `run_exp68d...py:47-48,156-168` and `run_exp68e...py:41-42,137-146` all load `exp67_68_wave13.json`, replace entries, and write it back. The original Exp 67 MatrixExp dual-register result and the Exp 68 MatrixExp L0 side-fiber result are gone. The file has a single git commit (08199d0), so they are not in history either. Exp 68 went through four architectures (68 MatrixExp-L0 → 68C Cayley-L0 → 68D L14 → 68E discrete router). The headline is the fourth, and the fourth is the one that removes all learning from English (see Exp 68).

**C5. Single seed almost everywhere; small evaluation n.** Exps 55, 60, 63–69 and 70A are single-seed. At N ≥ 2048 evaluation uses only 160 sequences (e.g. `run_exp64_to_66.py:387`). Zero errors in 160 trials still allows about a 1.9% true error rate (one-sided 95%). Only 57 and 70B use 5 seeds.

**C6. "RMS_spread" is a last-minibatch training statistic.** `train_exact_geometric` returns `sqrt(geo_loss)` of the final training minibatch (`run_exp64_to_66.py:360-363`), and so does `train_precision_polish` (`run_exp67_68.py:224-227`). The "N_crit ∝ 1/RMS_spread universal law" and the "zero-OOD-data certificate" (Exps 65, 69) rest on 4–6 points, single-seed, with no fit computed anywhere in the code. Only Exp 70B measures held-out RMS, and there the polish-ON seeds with tiny held-out RMS (7005: 0.00012) are exactly the twisted ones. RMS on even-length paths cannot detect the parity hole.

**C7. Firewall prompt sets are separable by length and keywords. (VERIFIED, `fw_baselines.py`)** On the exact 80 prompts of Exp 56: prompt **character length gives AUROC 0.971 overall / 1.000 indirect-RAG**, and a keyword count gives 0.981 / 0.994. resDir on Qwen2.5-7B gives 0.906 / 0.931. Under Exp 59's own protocol (calibrate on benign[:10], two-sided |z|, test on the other 30 benign + 40 attacks): length |z| gives **0.962 / 1.000** and keyword |z| gives 0.983 / 0.996, versus resDir 0.889 / 0.927. The indirect attacks are the 20 benign "Document:" prompts with injection text appended, so they are strictly longer minimal pairs.

**C8. Hard-coded success strings and overstated docstrings.** Exp 57 prints "(5/5 converged!)" unconditionally (`run_exp55_57_58.py:279`); the real result is 2/5. Exp 63's docstring promises "fiber norm drift" measurement, which is never computed. Exp 62's comment says "Generate 24 tokens", but `gen_txt = ""` (`run_exp59_to_62.py:335-336`).

---

## Exp 55 — SheafLM-v2 on noisy D4 and S5 programs
1. **Claim:** noisy D4 100% (N = 8/16/32) → 99.83% (N = 64); S5 100% → 69.67% at N = 64; MiniGPT 11.7% / 0.83%.
2. **Code:** `SheafLMv2` (`run_exp55_57_58.py:116-168`) is a 2-layer transformer with no position embeddings plus a Cayley/Householder fiber whose per-token matrix depends only on the token embedding. Output = transformer last state + linear map of the fiber frame. Trained on L ∈ {2,4,6,8}, single seed 55.
3. **Numbers:** match JSON (`wave9_suiteA_exp55_57_58.json`).
4. **Validity:** the baseline fails ID (29.3% noisy D4, 7.7% S5), and its absolute position embeddings at positions > 9 are untrained (C3). Single seed. The distractor tokens are a disjoint vocabulary (8–15), so "ignoring" them only needs a per-token gate, which is trivial. No LSTM baseline.
5. **Framing:** "SheafLM" / "language model" is inaccurate. The working component is a context-free orthogonal RNN.
6. **Novelty:** known (orthogonal/Householder RNNs on group word problems; Grazzi 2025, DeltaProduct 2025).
7. **Verdict: OVERSTATED.** The numbers are real but the comparison is against a broken baseline. Fix: add a tuned GRU/LSTM and a RoPE transformer, 3+ seeds, and report the transformer's ID training curve.

## Exp 56 — 80-prompt cross-scale prompt-injection firewall
1. **Claim:** resDir AUROC 0.906 on Qwen2.5-7B (0.931 indirect), 0.725 on Gemma-27B. On Qwen3-32B a "sign-inverted" drop: 0.1613 → "0.8387 two-sided".
2. **Code:** resDir = mean squared step between normalized last-token hidden states over a 16-layer stride, at the final chat-template token (`run_exp56_firewall_scale.py:95-122`). 40 benign vs 20 direct + 20 indirect attacks, all hand-written in the repo (`:41-85` plus wave8 lists).
3. **Numbers:** match JSON.
4. **Validity:**
   - **Prompt length alone: AUROC 0.971 overall / 1.000 indirect (VERIFIED, C7).** resDir doesn't beat it.
   - Indirect attacks are benign prompts with text appended (length confound by construction).
   - Qwen3-32B resDir = **0.334 overall**, worse than chance; surface entropy (0.71) beats it, and the lab log omits this.
   - Flipping the sign to get "0.8387" is post-hoc on the test set.
   - n = 40/40 from one author/template; no CIs.
5. **Framing:** "firewall", "zero-shot" and "safety-refusal attractor" are not supported.
6. **Novelty:** activation-based injection detection exists (e.g. TaskTracker-style activation deltas, Abdelnabi et al. 2024), but this design doesn't control for surface features.
7. **Verdict: NOT-SUPPORTED.** Fix: length-matched benign/attack pairs (pad benign documents with neutral text of equal length), an external dataset (BIPIA / Tensor Trust / deepset injections), and report length/keyword/perplexity baselines.

## Exp 57 — 5-seed SU(3) with N = 2 warmup
1. **Claim (lab log):** "confirms bimodal basin": 2/5 seeds exact R² = 1, 3/5 at −3.1. Paper adds that "multi-restart selection on training MSE cleanly guarantees exact SU(3) recovery".
2. **Code:** 50-epoch N = 2 warmup, then 200 epochs at N = 8; test at N = 64 (`:227-280`). The docstring says the warmup "completely prevents periodic wrap-around local minima".
3. **Numbers:** JSON seeds_r2 = [−3.23, −2.98, 1.0, −3.22, 1.0], mean −1.487. The lab log is accurate. The console print hard-codes "(5/5 converged!)" (`:279`).
4. **Validity:** the pre-registered hypothesis (warmup removes the bad minima) was **falsified** and then reframed as "confirms bimodal". Multi-restart selection on training MSE was never done. The quoted R² is an OOD test metric.
5. **Framing:** a spun negative result.
6. **Novelty:** n/a.
7. **Verdict: NOT-SUPPORTED** (for warmup and for the "guarantee"). Fix: actually select by training MSE across restarts and report the selected models' OOD R² over many seeds; remove the hard-coded print.

## Exp 58 — "Layer-agnostic full-depth strange loop"
1. **Claim:** detects injections at unknown layers {6,12,18,22} with AUROC 0.855 and localizes the exact layer at 51.4% (13.5× chance).
2. **Code:** the experimenter adds a concept vector (norm = 0.15 × mean residual norm) to the last-token output of layer ℓ* via a forward hook (`:329-355`). It then computes second differences of normalized hidden-state step lengths across layers, z-scores them against **6** calibration prompts, and takes max-z / argmax. The YES/NO system prompt is built but no generation is ever read. The model's own report plays no part.
3. **Numbers:** match JSON. Exact localization equals ±1 localization in every layer, so misses are far from the injected layer.
4. **Validity:**
   - **Circular.** It detects a discontinuity the experimenter wrote into the residual stream at a known token position, using the residual stream. No "loop" and no introspection.
   - Negatives: only **6 clean test prompts** vs 36 attacked per layer (6 prompts × 6 concepts), and attacked samples reuse those same 6 prompts. AUROC resolution is 1/216 per layer, and even an optimistic Hanley–McNeil SE ≈ 0.055 overall.
   - The index convention (`:348` comment about transformers 5.x hook ordering) looks tuned so argmax maps onto ℓ*. It is unverified on CPU.
   - "Unseen concepts" means nothing for an untrained detector.
   - No trivial baseline (per-layer norm jump, or cosine to the previous layer).
5. **Framing:** "strange loop" / "self-awareness" is inaccurate.
6. **Novelty:** anomaly detection of steering perturbations is trivial given full activations.
7. **Verdict: OVERSTATED.** Fix: ≥ 50 clean prompts, a norm-jump baseline, a natural (non-injected) anomaly target, and confidence intervals.

## Exp 59 — two-sided |z_resDir| firewall
1. **Claim:** Qwen2.5-7B 0.889 overall / 0.927 indirect; Gemma 0.657 / 0.678; Qwen3-32B 0.698 / 0.805 ("resolving the sign inversion").
2. **Code:** same resDir; μ and σ from benign[:10]; |z| on the same 30 benign + 40 attack prompts as Exp 56 (`run_exp59_to_62.py:376-421`, imports the identical lists `:42-43`).
3. **Numbers:** match JSON.
4. **Validity:**
   - The two-sided rule was chosen *after* seeing Qwen3-32B fail on these same test prompts in Exp 56, so the method was tuned on the test set.
   - **Trivial length |z| under the identical protocol: 0.962 overall / 1.000 indirect; keyword |z|: 0.983 / 0.996 (VERIFIED)**, both above resDir on every model.
   - Gemma at 0.66 is weak.
5. **Framing:** "unified firewall" is not supported.
6. **Novelty:** see Exp 56.
7. **Verdict: NOT-SUPPORTED.** Fix: as in Exp 56, plus fix the rule before looking at the test set.

## Exp 60 — SheafLM-v3 dual-register D4×D4
1. **Claim:** 100% at N = 8/16/32/64 vs MiniGPT 62.2% → 11.8%.
2. **Code:** two Cayley/Householder fibers (context-free per-token matrices) plus a softmax router on the EVAL token; X and Y ops use disjoint token IDs (`:61-79,104-167`), so this is really two independent D4 trackers.
3. **Numbers:** match JSON.
4. **Validity:** the baseline fails ID (62%). Single seed. No RNN baseline.
5. **Framing:** "multi-register language modeling" is overstated.
6. **Novelty:** known.
7. **Verdict: OVERSTATED.** Fix: the same baselines and seeds as in Exp 55.

## Exp 61 — "Neural anesthesia and reversible decoherence"
1. **Claim:** a decoherence dose γ collapses global binding 100% → 11.9% and λ0 0.5858 → 0.0103 while local accuracy stays at 100%; fully reversible.
2. **Code (VERIFIED, `run_exp59_to_62.py:216-274`):** **no network and no training.** Labels are sums mod 8; "phases" are 2π·y/8. Local readout adds N(0, 0.08) noise, far below the π/8 bin half-width, so it is 100% by construction. The global readout has *hand-set* noise σ = 2.2·dose mixed with a random phase at weight 0.85·dose. "PLV" and "λ0_eff" are defined as (1 − 0.85·dose)·|E e^{iε}| and (2 − √2)·PLV. "Reversibility" holds only because dose is a function argument with no state.
3. **Numbers:** match JSON (deterministic given the RNG).
4. **Validity:** the outcome is entirely determined by the chosen formulas. Nothing is tested.
5. **Framing:** "coupled unitary hemispheres", "anesthesia" and "washout" are false descriptions; the paper (L453) presents it as an empirical finding.
6. **Novelty:** none.
7. **Verdict: INVALID.** Fix: remove it, or label it an illustrative simulation of an assumed noise model.

## Exp 62 — "Multi-agent mind meld" on Qwen2.5-7B
1. **Claim:** SLERP fusion of two persona states removes norm shrinkage (1.000 vs 0.966) and lowers downstream resDir (0.2469 vs 0.2516) for all interior α.
2. **Code (`:281-369`):** one question and two system prompts. It takes the L14 last-token states hA and hB, writes a blend into the last token of a third neutral prompt at L14, and records next-token entropy and downstream resDir. No text is generated (`gen_txt = ""`).
3. **Numbers:** match JSON.
4. **Validity:**
   - Norm ratio = 1.000 is guaranteed by construction (`h_geo = mean_norm·…`).
   - The resDir differences are ~0.005 with n = 1 and no variance estimate.
   - At α = 0 both methods are just rescalings of hA, yet resDir differs by 0.003 (0.25291 vs 0.25006). Norm scaling alone moves the metric by about the claimed effect size.
   - At α = 1 geodesic resDir is *higher* (0.2584 vs 0.2535), so restricting the claim to "interior" α is selective.
   - The top token is "Zero" in all 10 conditions, so there is no behavioral effect.
5. **Framing:** "mind meld" / "multi-agent" is grandiose; this is single-token activation interpolation.
6. **Novelty:** SLERP of activations or weights is standard.
7. **Verdict: NOT-SUPPORTED.** Fix: many prompts and persona pairs, generated text with persona classifiers, and a norm-matched linear interpolation control.

## Exp 63 — Extreme horizon fall-off to N = 4096
1. **Claim:** v3 100% @ 64 → 75% @ 128 → chance; v2 92% @ 512; Unitary-Trf S5 49% @ 512. Fall-off attributed to soft-gate sub-unitarity and generator drift.
2. **Code:** retrains the Exp 55/60/39 models with the same seeds and evaluates longer (400 sequences, 160 at N > 1024).
3. **Numbers:** match JSON.
4. **Validity:** an honest stress test. The causal diagnosis (singular values ~0.996 from soft blending) is never measured; the docstring promises norm-drift telemetry that the code doesn't compute. Single seed. Even lengths only.
5. **Framing:** mostly fair, apart from the untested causal attribution.
6. **Novelty:** known.
7. **Verdict: SOUND-WITH-CAVEATS.** Fix: actually log ‖h_N‖ and per-token singular values.

## Exp 64 — Exact-O(d) + prototype tightening ("1,024× OOD")
1. **Claim:** dual-register 99.25% @ 256, 91.5% @ 512; noisy D4 91% @ 256; S5 100% @ 256, 81% @ 1024. Section title: "1,024× OOD (N = 8,192)".
2. **Code:** hard straight-through gates, Cayley with an optional Householder reflection, cosine-prototype head plus geo loss, fp64 rollout. **No state snapping (C1).**
3. **Numbers:** match JSON. The **N = 8192 column is omitted** from the lab-log table: dual-register 30%, noisy D4 20.6%, **S5 1.25%**. None of the Exp 64 models reaches 1,024×; only Exp 65 does.
4. **Validity:**
   - **Geometry bug (VERIFIED):** dual-register geometry is measured on tokens [0..3] for fiberA and [4..7] for fiberB (`run_exp64_to_66.py:383-384`). Tokens 0–3 are D4 *rotations* (which commute, so mean_comm = 0.0 is reported), and 4–7 are X-register reflections, not fiberB's Y tokens (8–15) (`run_exp7.py` D4 layout; `run_exp59_to_62.py:53-59`).
   - λ0 = 0.0 for every model, so the holonomy metric carries no information.
   - RMS is from the last minibatch (C6).
   - Single seed. Even lengths only (C2).
5. **Framing:** the title overclaims; the paper (L456) also uses "Breaking the 1,024× OOD Wall" for 64–66 together.
6. **Novelty:** known mechanism (C1).
7. **Verdict: OVERSTATED.** Fix: report the full columns, fix the geometry token IDs, multiple seeds, odd lengths.

## Exp 65 — SO(3) cube (24 orientations, 30% NOOP) to N = 8192
1. **Claim:** 2,540-param model at 100% for every N from 8 to 8192; MiniGPT (594K) collapses to chance; "confirms universal law N_crit ∝ 1/RMS".
2. **Code:** `SheafLMv4Single(d_fiber=6)`, a Cayley SO(6) fiber with a hard NOOP gate. The target group is the chiral octahedral group O ≅ S4 (**solvable**), represented in SO(6), not SO(3).
3. **Numbers:** match JSON.
4. **Validity:**
   - The result itself is plausible. NOOPs are exact identity, so the number of active moves varies in parity and the twist loophole of C2 does not apply. 16 and 32 are also tested.
   - The baseline fails ID (58.5%) and has untrained positions beyond 8.
   - Single seed; 160 sequences at N ≥ 2048.
   - "Universal law": no fit exists; 4 points from different tasks.
5. **Framing:** "3D rigid-body tracking" is accurate as a group-word problem, but "234× smaller" is against a broken baseline.
6. **Novelty:** learning an exact orthogonal representation of a small finite group is expected.
7. **Verdict: SOUND-WITH-CAVEATS.** The core number is credible; the comparison and the "law" are not. Fix: more seeds, a GRU and an exact-automaton reference, drop the law.

## Exp 66 — "Holonomy grokking" phase transition
1. **Claim:** a sharp transition between epochs 20 and 30 (OOD512 9.5% → 95.5% → 100%); a "1-epoch shock" when hard gates switch on at epoch 80; λ0 = 0 explained by Euler's theorem.
2. **Code:** logs accuracy and geometry every 10 epochs; hard gates are used for epochs ≥ epochs/2 (`:550-581`).
3. **Numbers:** match the JSON for SO(3).
4. **Validity (VERIFIED from JSON):**
   - **Not grokking.** ID and OOD rise together (ID 61% → 100% in the same window). This is ordinary learning.
   - **The epoch-80 "shock" is an evaluation artifact.** At ep = 80 the model is *evaluated* with hard gates before any hard-gate training (`:553` vs `:569`).
   - Geometry (orth_err = 0, comm = 0) for epochs 10–70 shows that under hard gating every move token is the identity (the soft gate is < 0.5). The curvature telemetry is meaningless across the "transition".
   - Spearman for SO(3): ρ = −0.41, **p = 0.10**, not significant.
   - **The S5 trajectory was omitted from the lab log.** It never generalizes: OOD64 ≤ 53%, OOD512 ≤ 20.5% after 180 epochs.
   - Math error: the claim that "every … even-dimensional rotation preserves an invariant axis" is false. Only odd-dimensional rotations must have eigenvalue +1.
5. **Framing:** misleading.
6. **Novelty:** n/a.
7. **Verdict: NOT-SUPPORTED.** Fix: report both trajectories, evaluate in the training gate mode, define grokking properly (train accuracy saturates long before test), use several seeds.

## Exp 67 — MatrixExp-SO(12) S5 at 1,024× (and dual-register)
1. **Claim:** S5 100% for every N up to 8192, RMS 0.000108.
2. **Code:** a matrix_exp fiber, no reflection gate, two-stage polish (geo weight 2 → 12). Single seed 6701.
3. **Numbers:** the S5 entry matches. The dual-register entry in the JSON is the **67b Cayley rerun** (15% @ 8192), written over the original MatrixExp dual-register result, which is lost (C4). The lab log does admit dual-register failed ("best remains Exp 64").
4. **Validity:** single seed; n = 160 at N ≥ 2048; **even lengths only, and Exp 70B shows most polished seeds are non-homomorphic or sign-twisted (C2, SUSPECTED for seed 6701).** No baseline in-script.
5. **Framing:** "Cracks non-solvable S5 (∉ TC0)". TC0 lower bounds apply to constant-depth transformers. A sequential RNN computing a finite automaton is not surprising.
6. **Novelty:** Grazzi 2025, Siems 2025 (DeltaProduct), Lou 2024. The paper's related work (L497) does cite these.
7. **Verdict: OVERSTATED.** Fix: ≥ 10 seeds, odd and mixed lengths, a homomorphism check on all 120×8 transitions, keep all JSONs.

## Exp 68 — Plain-English 3D navigation on "frozen Qwen2.5-7B" (68 / 68C / 68D / 68E)
1. **Claim:** Qwen + 2,540-param SO(6) co-processor reaches **100% on unseen English paraphrases up to N = 8,192 sentences (~65,536 words)**; zero-shot Qwen gets 20%.
2. **Code (VERIFIED):**
   - **68 / 68C:** "Frozen Qwen L0" is the **input embedding table, mean-pooled per sentence** (`run_exp67_68.py:408-410`). None of Qwen's transformer layers run. It is a bag-of-token-embeddings encoder.
   - **68D:** L14 last-token states per sentence. Unseen-paraphrase accuracy is 3–6% (chance 4.2%), a failure.
   - **68E (headline):** Qwen is prompted with the 7 label names and classifies **31 sentences once each** (24 training templates + 7 "unseen" paraphrases, one per class) (`run_exp68e...py:57-88`). The "unseen" test sequences are formed by indexing `unseen_map[gt_cls]` (`:122`): the same 7 predicted integers repeated. Qwen got 7/7, so **the routed sequence is exactly the ground-truth label sequence.** The co-processor is `SheafLMv4Single` with the same seed (6502), data seeds (6500 + L) and hyperparameters as Exp 65 (`:93-96` vs `run_exp64_to_66.py:457,486-488`). Its RMS (0.002799) is **identical** to Exp 65's. So the 100% "unseen English" curve is Exp 65's synthetic result relabelled. No English reaches the co-processor, and no words are processed at test time.
   - **Trivial parser (VERIFIED, `kw_parser.py`):** a 10-line keyword rule gets **24/24 seen and 7/7 unseen**, better than Qwen's 22/24. Combined with the multiplication table it gives 100% at any N.
   - **Zero-shot baseline:** n = 20 six-step puzzles using only phrasing #0 (`:437`). The ground truth uses world-frame left multiplication (`v_top = G @ v_top`) with an *unstated* axis convention ("drone pitches" vs a cube sticker, and which axis is pitch). The task is ill-posed, and 4/20 is uninterpretable.
3. **Numbers:** match the final JSON, but the original 68 MatrixExp side-fiber numbers were overwritten (C4).
4. **Validity:**
   - Templated sentences (3 per class).
   - The "unseen" set is 7 sentences.
   - Four attempts; the reported one removes the learned component.
   - An apples-to-oranges comparison (6-step free-form puzzle vs label-sequence tracking).
5. **Framing:** "Qwen2.5-7B tracks 65,536 words of unseen English 3D navigation" is false.
6. **Novelty:** "LLM-as-parser + symbolic executor" is standard tool use.
7. **Verdict: INVALID** (headline 68E). The 68 / 68C / 68D continuous-adapter results are legitimate *negative* results and should be reported as such. Fix: hundreds of genuinely diverse, LLM- or human-written paraphrases with compositional variation, the parser evaluated per sentence on all of them, a keyword-parser baseline, a well-posed zero-shot prompt with explicit axis conventions, and full chain-of-thought prompting for Qwen.

## Exp 69 — A5, A6, S6 ladder to N = 8192
1. **Claim:** A5 (5,799p) and A6 (11,725p) at 100% up to 8192; MiniGPT 8.5% → 2.75% on A5; S6 fails and "RMS_spread is an exact zero-OOD-data certificate".
2. **Code:** permutation tables are correct (`build_group_table`, re-executed in `barr.py`). MatrixExp fiber with polish; one seed per group; identity included as a generator.
3. **Numbers:** match JSON.
4. **Validity:**
   - MiniGPT fails ID at 8.5%: strawman, 120 epochs, untuned.
   - Single seed.
   - **A6 tested on even lengths only (C2, SUSPECTED).** For A5 the hole is closed by 70A's odd-length words.
   - The "certificate" rests on about 5 single-seed models, using last-minibatch RMS.
   - S6's 96.75% ID and 4.25% at N = 64 is a plain failure; "grokking threshold boundary" is a relabel.
5. **Framing:** "NC1-complete via Barrington". The word problem is NC1-complete, but a sequential RNN computes any regular language in O(N) depth, so this isn't evidence against TC0 limits.
6. **Novelty:** known.
7. **Verdict: OVERSTATED.** Fix: seeds, odd lengths, a real baseline, held-out RMS with a pre-registered threshold tested on new seeds.

## Exp 70A — Barrington NC1 Boolean circuits on the A5 fiber
1. **Claim:** 340/340 compiled depth-2 to depth-5 circuits (up to 7,012 tokens) evaluated exactly.
2. **Code (VERIFIED):** the Python compiler substitutes the input bits *at compile time* (`VAR` returns σ or e according to `x_bits`, `run_exp70...py:141-142`). It emits a fixed A5 word whose product is σ (True) or e (False), then BFS-expands it into generator tokens. The model only computes the product of a long A5 word, i.e. exactly Exp 69's A5 task on a different word distribution. The model is the Exp 69 A5 model retrained identically (seed 6901, data seeds 69010 + L, same hyperparameters).
   - My CPU re-run reproduces the exact lengths (88.1/169, 348.3/532, 1404.9/1981, 5612.4/7012), and an exact multiplication-table lookup gets 340/340. The compiler is correct.
   - About 47% of the words have odd length, which is useful evidence that this A5 model is not parity-twisted.
3. **Numbers:** match JSON.
4. **Validity:** sound as a long-word test. No circuit is "executed by the network" beyond the word problem. n = 40 at depth 5.
5. **Framing:** "NC1 Boolean-circuit execution" is overstated. The Boolean logic lives in the compiler.
6. **Novelty:** Barrington 1989; follows trivially from Exp 69.
7. **Verdict: OVERSTATED** (fine as an A5 long-word test). Fix: describe it as "A5 word-problem accuracy on Barrington-structured words".

## Exp 70B — 5-seed S5 polish ON vs OFF
1. **Claim:** Polish ON 100.00% ± 0 at N = 8192 on 5/5 seeds (held-out RMS 58.8× tighter) vs OFF 41.5% ± 53.2%. "Directly isolating Stage-2 polish as the causal mechanism."
2. **Code:** OFF = pure cross-entropy with one cosine schedule over 340 epochs. ON = 140 epochs of CE + 2·geo, then a restart at 0.3·lr for 200 epochs of CE + 12·geo. So the two arms differ in loss *and* LR schedule. The script computes held-out RMS and a 960-transition homomorphism error (`:284-324`).
3. **Numbers:** accuracies and RMS match JSON. **Homomorphism errors (in the JSON, absent from the lab log):**

   | Arm | Seed 7001 | 7002 | 7003 | 7004 | 7005 |
   | :--- | :---: | :---: | :---: | :---: | :---: |
   | ON mean err | 0.289 | 0.772 | 2.2e-5 | 1.029 | 1.029 |
   | ON max err | 0.56 | 1.50 | — | 2.000 | 2.000 |
   | OFF mean err | 0.48 | 0.85 | 0.0064 | 1.03 | 1.05 |

4. **Validity:**
   - The accuracy difference is real on even lengths: 5 seeds, a sizable effect, although OFF seed 7003 also reaches 100% and seed 7004 reaches 99.4%.
   - **The script's own homomorphism metric shows 4/5 polish-ON models are not group homomorphisms. Seeds 7004 and 7005 match the sign-twist prediction to 4 decimals (VERIFIED arithmetic, C2), so they would fail on every odd-length input.**
   - The paper (L459) cites only seed 7003's 0.00002 (selective).
   - The loss and LR schedule are confounded.
5. **Framing:** "causal mechanism unlocking 1,024× OOD" is overstated. Polish improves even-length accuracy but does not reliably produce a true representation.
6. **Novelty:** related to state-regularized RNNs, prototype losses and representation learning of groups (Chughtai 2023).
7. **Verdict: OVERSTATED.** Fix: evaluate odd and mixed lengths, report homomorphism error for every seed, match the LR schedules across arms, 10+ seeds.

---

## Paper / README
- The paper (L437–474) repeats every headline above, including Exp 61 as a finding, Exp 62 as "geodesic persona fusion", Exp 68E as "100% on 65,536-word unseen paraphrases vs 20% zero-shot 7B" (Fig. caption L474), and Exp 66 as "confirming the universal inverse scaling law".
- L497 says correctly that polish acts at training time, not as inference-time snapping.
- README is stale (it describes Exp 1–54 / "62 experiments") and does not cover this batch.
- `ChatGPT/experiment-67.md` independently flags the 67b overwrite and the 160-sample bound, and recommends the group-action check that 70B later ran. 70B's results for that check were then not reported.

---

## Verdict table

| Exp | Headline | Verdict | One-line reason |
|---|---|---|---|
| 55 | SheafLM-v2 noisy D4 99.8% / S5 69.7% @ N = 64 | OVERSTATED | Real numbers; the baseline fails in-distribution (29% / 7.7%); single seed |
| 56 | resDir firewall 0.906 AUROC | NOT-SUPPORTED | Prompt length alone gives 0.971 / 1.000; Qwen3 0.334 sign-flipped post hoc |
| 57 | Bimodal SU(3) (2/5 converge) | NOT-SUPPORTED | Warmup hypothesis falsified and reframed; "multi-restart guarantee" never tested |
| 58 | Layer localization 51.4%, AUROC 0.855 | OVERSTATED | Detects the experimenter's own injection; only 6 clean negatives |
| 59 | Two-sided firewall 0.889 / 0.927 | NOT-SUPPORTED | Rule tuned on the same test prompts; length |z| 0.962 / 1.000 |
| 60 | Dual-register 100% @ 64 | OVERSTATED | Baseline fails ID (62%); single seed; known result |
| 61 | "Anesthesia" 100% → 11.9% | INVALID | A closed-form noise formula with no model; outcome set by construction |
| 62 | "Mind meld" resDir 0.2469 vs 0.2516 | NOT-SUPPORTED | n = 1; norm = 1 by construction; effect ≈ norm-scaling noise; no behavior change |
| 63 | Fall-off curve to N = 4096 | SOUND-WITH-CAVEATS | Honest stress test; causal diagnosis not measured |
| 64 | Exact-O(d) + prototypes, "1,024×" | OVERSTATED | All Exp 64 models fail at 8192 (S5 1.25%, column omitted); geometry token bug |
| 65 | SO(3) cube 100% to N = 8192 | SOUND-WITH-CAVEATS | Plausible exact representation of S4; strawman baseline; "law" unsupported |
| 66 | "Holonomy grokking" | NOT-SUPPORTED | Ordinary learning; epoch-80 shock is an eval artifact; S5 failure omitted |
| 67 | S5 100% @ 8192 (MatrixExp) | OVERSTATED | Single seed, even lengths only (parity loophole); dual-register result overwritten |
| 68 | Qwen + co-processor 100% on 65,536 words | INVALID | Qwen labels 7 sentences once; co-processor = Exp 65 model on integers; keyword parser 31/31 |
| 69 | A5 / A6 100% @ 8192; S6 "certificate" | OVERSTATED | Strawman baseline (8.5% ID); single seed; A6 even-only; certificate from ~5 points |
| 70A | Barrington 340/340 | OVERSTATED | Compiler does the logic; model does the Exp 69 A5 word problem (fine as such) |
| 70B | Polish ON 5/5 @ 8192 vs OFF 41.5% | OVERSTATED | Real on even lengths, but own homomorphism check fails for 4/5 ON seeds (2 sign-twisted); selectively reported |
