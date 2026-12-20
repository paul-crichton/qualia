# SheafMind / Qualia — Full Experiment Review

**Date:** 20 December 2026
**Scope:** Every experiment in the repo: the TS math engine, Pre-Exp 1–6, the benchmark, GPU Experiments 1–100 (plus 77B/78B), and Wave 24 (Exp 101–103, committed as `d433764` during the review).
**Repo state reviewed:** `main` at `e05f797` → `d433764`.

> **Status:** Complete. All batches are reviewed.

---

## How this review was done

- Each wave was read end to end: the lab log (`DESIGN_NOTES.md`), the run script, the saved results JSON, and how the README and `paper/sheafmind.tex` describe it.
- Every experiment was scored against the same checklist:
  - Does the reported number match the saved JSON?
  - Does the system get the answer or ground truth in its inputs?
  - Were thresholds or layers picked on test data?
  - Do the baselines learn the task in distribution?
  - Were trivial baselines run?
  - Sample size and seeds.
  - Confounds.
  - Circular measurement (detecting or reporting the experimenter's own injection).
  - Framing versus what was actually computed.
  - Novelty.
- **Findings are labelled VERIFIED where a reviewer actually ran a check.** Checks ran on CPU with numpy/scipy, rebuilding test sets from the repo's own seeds and generators. Findings that would need a GPU rerun are labelled SUSPECTED.
- The most consequential findings were re-checked independently a second time (see [§6](#6-findings-re-checked-independently)).
- All check scripts are in [`checks/`](checks/). Full per-experiment write-ups are in [`appendix/`](appendix/).
- **No GPU experiments were re-run.** No repo files other than this folder were changed.

### Verdict scale

| Verdict | Meaning |
|---|---|
| **SOUND** | Claim holds as stated. |
| **SOUND-WITH-CAVEATS** | Core result holds; framing, statistics or scope need tightening. |
| **OVERSTATED** | Something real happened, but much less than claimed. |
| **NOT-SUPPORTED** | The data can't distinguish the claim from simpler explanations, or contradict it. |
| **INVALID** | The design, a bug, or leakage makes the number meaningless for the stated claim. |

---

## 1. Bottom line

**Almost every headline number matches its saved JSON. The exceptions are the paper's Exp 7 table, which matches no results file (§3.7), and the paper's Exp 12 figure. Mostly the problem isn't bookkeeping. It's what the numbers measure.**

Across 115 reviewed items:
- **No experiment holds up exactly as claimed.**
- 15 hold up with caveats, 4 of them only in part. **Most of those are negative results, honest failures, or the CPU-side engine and benchmark.**

The positive headlines in the README, the paper and the commit messages trace back to a small number of recurring problems. Four account for most of them:

1. **Ground truth handed to the system as "memory".**
2. **Circular measurement.** The system detects or "reports" a perturbation the experimenter injected, sometimes with the output forced.
3. **Baselines that never learned the task.**
4. **Trivial baselines that were never run.** When run, they match or beat the headline system.

There are also several real code bugs, written up as findings.

**Recommendation:**
- Do not post the paper or `paper/arxiv_bundle.tar.gz`.
- Retract the headline claims in `README.md` and the paper.
- Fix the shared holonomy-fitting bug (§3.6).
- Rebuild around the few questions below that survive, with a written protocol and controls set before each run.

---

## 2. Scorecard

| Batch | Items | Sound | Sound w/ caveats | Overstated | Not supported | Invalid |
|---|---:|---:|---:|---:|---:|---:|
| Engine, Pre-Exp 1–6, benchmark, Exp 1–4 | 12 | 0 | 4 | 4 | 1 | 3 |
| Exp 5–15 | 11 | 0 | 1* | 1 | 6 | 3 |
| Exp 16–25 (Wave 2) | 10 | 0 | 0 | 4 | 4 | 2 |
| Exp 26–38 (Waves 3–4) | 13 | 0 | 1 | 3 | 6 | 3 |
| Exp 39–54 (Waves 5–8) | 16 | 0 | 0 | 4 | 3 | 9 |
| Exp 55–70 (Waves 9–15) | 17 | 0 | 2 | 8 | 5 | 2 |
| Exp 71–86, 77B, 78B (Waves 16–20) | 19 | 0 | 3* | 4 | 2 | 10 |
| Exp 87–103 (Waves 21–24) | 17 | 0 | 4 | 5 | 3 | 5 |
| **Total** | **115** | **0** | **15** | **33** | **30** | **37** |

\* Exp 9, 71, 72 and 86 are split verdicts, counted under their better sub-verdict. One sub-claim is sound with caveats and the headline claim is not (see table).

Exp 2 counts as two items (Parts A and B), Exp 22 as two (22A, 22B), and Exp 70 as two (70A, 70B). Exp 20–21 are reviewed together as one item.

---

## 3. Recurring failure modes

These patterns account for nearly every invalid or overstated verdict. Fixing them is the main task. Individual experiments matter less.

### 3.1 Ground truth handed to the system as "memory"

The augmented LLM, adapter or co-processor receives the simulator's exact state or the answer itself. The unaided model never gets it. The headline then credits "geometric memory" or "cross-model handoff".

| Exp | What was actually supplied | Evidence |
|---|---|---|
| **4, 15** | The retry prompt's "Verifier Flag" is the grader's reason string, which contains the answer (e.g. `k=4!=gt=0`). Retries run only on items the ground-truth grader already marked wrong. Exp 4: the answer was in 35 of 38 retry prompts, and 25 of the 26 recoveries came from those. Exp 15: the model copied the gold value in 7 of 8 retries, so the honest figure is the first-pass 93.3%, not 99.2%. | `run_exp4.py:87,175`; `run_exp15.py:148`; `benchmarks/evaluate_bench.py:85,93,110` |
| **68E** | "Unseen English paraphrase" input is `np.array(unseen_map)[gt_cls]`: ground-truth classes mapped through Qwen's 7 cached answers. Qwen got 7/7 right, so the co-processor sees exactly the ground-truth labels. A 10-line keyword parser beats Qwen as router. | `run_exp68e_sheaf_coprocessor.py:122` |
| **73, 76** | Memory computed from the reference op IDs or from `truth.split()`. The swapped-control scores exactly equal a pure memory reader's. | `run_exp73_74_75.py:128,138,182`; `run_exp76_gemma4_e2b.py:169–174` |
| **77, 78** | Reference card copies the scoring fields. The memory vector contains a one-hot of the answer plus length mod 4. (Already found by the earlier critique.) | `ChatGPT/experiments-77-78-critique.md` |
| **78B** ("leak-free") | Test-time memory is still `ConstantSpaceHeapSim.snapshot_vec`, the simulator's exact alias matrix and lengths mod 4. The label is a closed-form function of snapshot plus suffix ID. The "unseen" suffixes are the four training suffixes. A linear classifier with no LLM scores 92–97% vs Gemma's 87.5–89%. | `run_wave19b_fair_rerun.py:521–526,700` |
| **97, 102, 103** | The "state card" or "sheaf" is built from generator variables. | `run_wave22_mind_palace.py:212–231`; `run_wave24_exp101_103.py:720` |
| **100** | The "95.8% cross-model handoff" condition trains and tests Gemma on the simulator's `snap`, with nothing from Qwen. The actual Qwen→Gemma latent handoff scored **33.3%**, below the 35.4% majority class, with bridge R² = −2.04. | `run_wave23_exp99_100.py:771,776` |

**Implication:** these experiments show that a small LLM, given a tidy symbolic answer, can repeat it. That's an engineering fact, not evidence for geometric memory. Long-horizon OOD numbers (N = 256 … 8,192) built on this mean nothing, because the supplied state is exact at any length.

### 3.2 Circular measurement: detecting or "reporting" your own injection

| Exp | Mechanism |
|---|---|
| **48, 53** ("Live Strange Loop", 97.2% / 100%) | A hook detects a kink in layers 21–23 at the exact token where the experimenter injected a vector at layer 22. When it fires, a second hook adds `lm_head[YES] − lm_head[NO]` at 0.65× the residual norm at layer 27, forcing "YES". The model's own report stays at 0%. Gemma's clean false-positive rate rose from 0% to 33% with the loop on, and this was left out. (`run_exp46_to_50.py:315,332–370`) |
| **92** | The detector's hook is removed in a `finally` block before either self-report question. "Open-loop" asks a text question with nothing injected. "Closed-loop" pastes the sensor's probability into the prompt and the model reads the number back. (`run_wave21b_consciousness_frontier.py:140–202`) |
| **41** | Training negatives are orthogonalised against all 80 concept vectors, including the 16 "unseen" test vectors. (`run_exp39_to_41.py:416–423`) |
| **42, 45, 58, 81, 84, 101** | The detector reads features at, or derived from, the injection site and layer. Random vectors score 0.80 in Exp 45. In Exp 101 the sham is an isotropic random vector while the concept is a data-derived direction, so they separate by design. |
| **50** | The "non-Abelian commutator" is the hidden-state distance between the same two prompts whose output probabilities are compared, so the correlation is near-automatic. `p_BA` is computed but never used. |
| **2B, 12, 22A** | Linear probes decode the vector the experiment injected. A no-semantics simulation reproduces the reported pattern, and the below-chance results come from cross-validation folds not grouped by prompt. In Exp 12, chance under that protocol is about 0.4%, not 25%, so the "emergence" curve is a protocol artefact. All four concept vectors share the same negative sentences, which makes concept-vs-random AUROC = 1.0 trivial. |
| **10, 14** | The random-vector steering control was tested at one α only. "Activation energy" was measured with the steering hook still on. Effects are ±3 out of 30 (Fisher p = 0.57). |

**Implication:** none of these bears on introspection or self-awareness. The open question (*can a model report a perturbation it wasn't given a hand-written channel for?*) is studied in Lindsey (2025). Here it's measured only by the 0% baselines, and those 0% baselines are among the project's more credible results.

### 3.3 Baselines that never learned the task

The "unitary vs. standard Transformer" wins compare a model with the right structure built in against a baseline that fails even at its own training length.

| Exp | Baseline in-distribution accuracy | Notes |
|---|---|---|
| 16 | 1.8% at N=8 (a training length) | |
| 27 | ID R² 0.28 | 3 of 5 seeds of the "winning" model also fail |
| 28 | 11.7% on D4 at training length (chance) | |
| 39 | **3.9%** at N=8 (chance 0.8%) | Learned absolute positions 9–127 never trained |
| 51 | 10.7% at N=8 | Loss on last token only |
| 55, 60, 69 | 29% / 62% / 8.5% | Single seed |
| 88 | GRU strawman | An unconstrained 16-parameter linear RNN also gets R² = 1.000000 |
| 49 | "Additive superposition" never uses the query | Tensor-product binding also gets 100% |
| **6, 7, 13** (re-run on CPU, 3–5 seeds, 93 runs) | Reversed across seeds | The Exp 7 "double dissociation" is a seed-42 artefact. On D₄ at N=64 the contractive MLP (d=24) gets 100% in all 5 seeds, while the "symmetry-matched" model gets 0.64 ± 0.30. Exp 6's 81.4% doesn't reproduce at seed 42 (54%), and across 5 seeds every model is at chance. Exp 13's own JSON has the contractive model at 89.6% on Z₈, which the log leaves out. The "O(d)" model blends `(1−g)U + g·HU`, which isn't orthogonal (singular values down to 0.004). |

The "Unitary Transformer" models are sequential products of per-token orthogonal matrices, i.e. **RNNs**. That state tracking with length generalisation works for such models is already published:
- Merrill et al. 2024, *The Illusion of State*
- Grazzi et al. ICLR 2025, negative eigenvalues
- Siems et al. 2025, *DeltaProduct*
- Liu et al. 2023, *Transformers learn shortcuts to automata*
- expRNN and path-development work

No prototype snapping was found (§A6). Long horizons come from a learned linear group representation plus fp64 accumulation.

**Parity loophole (Exp 67, 69, 70B):** training uses only lengths {2,4,6,8}, and the test lengths checked are also even. In 70B, polish-ON seeds 7004 and 7005 have homomorphism error 1.029. That is exactly what a sign-flipped solution would give, which scores 100% on even lengths and 0% on odd. Only seed 7003 is a true homomorphism, and it's the only one the paper cites (`paper/sheafmind.tex:459`). A5/Barrington is not affected, since about 47% of its words have odd length.

### 3.4 Trivial baselines that were never run (and win)

| Exp | Headline | Trivial baseline (VERIFIED) |
|---|---|---|
| **5, 9, 15** | Calibration ECE 0.0075 | **Confidence is a per-category constant hard-coded in the training targets** (`run_exp9.py:72,94,126,161`). ECE 0.0075 = \|0.9425 − 0.95\|. Errors get slightly *higher* confidence than correct answers. 10 of 232 training prompts are verbatim benchmark items. |
| **8** | Zero-shot cross-domain transfer | Category label alone gets 0.632. Internal probe 0.626 [0.44, 0.81]. The pooled surface-probe 0.40 is a Simpson's-paradox effect. |
| **1** | Internal probe CV AUROC 0.8485 | **Task category alone: 0.852.** Internal features identify the category 96.7% of the time. The 0.875 headline is the best of about 66 post-hoc tests (permutation p ≈ 0.064). Prompt length alone: 0.74. |
| **23** | Early error detection | Category alone ≈ 0.79 |
| **54** | Prompt-injection resDir AUROC 0.885 | **Word count alone: 1.000** (longest benign prompt is 10 words, shortest attack 11). Caps count 0.90. A stealth activation-steering test in the same run scored about 0.5 for every metric and was left out. |
| **56, 59** | Firewalls | Prompt length: 0.971 overall / 1.000 on indirect attacks. Qwen3-32B resDir 0.334 had its sign flipped after the result. |
| **68E** | English 3D navigation | A 10-line keyword parser gets 24/24 seen and 7/7 unseen, beating Qwen's 22/24. |
| **77B** | End-to-end belief tracking | "Last move of the object, sorted by day" gets 16/16 world location vs 43.8% end-to-end. Continuity on paraphrases (56.3%) is below always answering NO (62.5%). |
| **78B** | Hybrid memory | A linear classifier on the snapshot with no LLM: 92–97% |
| **91** | ToM belief | "Last public move" gets 15/16, beating raw, end-to-end and oracle |
| **98** | PAO router 91.7% / 100% | "Last-mentioned location" 100% (world). "Last public move" 91.7% (belief). Always-YES beats both systems on continuity. |
| **100, 102** | Handoff, mind palace | The real handoff is below the majority class. Alias YES/NO scores 33–42% vs 58–67% for a constant answer. |

### 3.5 The design builds in the result

| Exp | What is hard-coded |
|---|---|
| **17, 27, 88** | The model class contains the data generator. In Exp 17, *untrained* weights give R² 0.9965 vs the reported 0.9962. |
| **26** | The holonomy is trained in directly. λ₀ is the textbook value 2−2cos(θ/4). The "24/24" are noise re-draws of one network. |
| **29** | The readout multiplies the left hemisphere by `w_bridge`, so at w_b = 0 the left hemisphere is invisible by construction. The code comment says so: "w_b=0 cannot see L" (`run_exp26_to_29.py:485`). |
| **P2, P3** | 0 is hard-coded at 100% (`metacognition.ts:288`). Meta-node drive is switched off (`:109`). "β₀" is the output of a threshold rule, so the sharp transition is built in (`boundaries.ts:355`). |
| **46** | "Flat unitary" is the identity. A plain rotation without the twist also gives PR ≈ 8. The contractive "collapse" is a period-2 cycle. |
| **61** | "Neural anaesthesia": there's no network. A closed-form numpy noise formula decides the outcome (`run_exp59_to_62.py:216–274`). |
| **94** | Φ is recomputed from a fixed matrix of the intact model, and behaviour stays at ceiling in every condition. |

### 3.6 Code bugs reported as findings

| Bug | Impact |
|---|---|
| **`fit_complex_transport` returns the complex conjugate** (`exp3_huginn_holonomy/run_exp3.py:81–92`). Re-checked independently: given a perfect noiseless U(2) transport it returns conj(U) to 1e-8, with **R² = 0**. | **Exp 3's "Huginn 0/24 holonomy falsification" is an artefact.** Recomputed from the saved traces with correct weights, Huginn has mean λ₀ 0.066 (15/24 > 0.05) and Qwen-FF 0.037 (3/24), so the ordering may *reverse*. **Exp 18's** 0/24 is the same bug, yet the paper cites Exp 18 as a 24/24 success (`sheafmind.tex:128`). Wave 2 calls this function directly, and Waves 3 (Exp 26–31) import it, so all need re-checking. `DESIGN_NOTES.md:402,462` blames a transpose instead. |
| Exp 82 "lesion/restore" | No lesion was run. `lesion_remove_geom_precision = pub_prec` and `restore_geom_precision = comb_prec` relabel existing numbers (`run_wave20_qwen7b.py:645–646`). |
| Exp 99 token-equality check | Compares a tensor with itself (`run_wave23_exp99_100.py:392–405`). "Restore" equals "intact" by construction. |
| Exp 72A/72B | Every arm, *including the oracle given the correct state and rule*, scores exactly the base rate (2/24, 8/24). The pipeline is broken, yet the write-up presents it as validation. |
| Exp 34 | The JSON-commit analysis silently returned its default values (0.5 / 0.0). |
| Exp 57 | Prints "5/5 converged!" regardless of the outcome (`run_exp55_57_58.py:279`). Actual result: 2/5. |
| Exp 66 | Epoch-80 "shock" is an evaluation artefact (`run_exp64_to_66.py:553` vs `:569`). |
| Exp 71 | Drift comes from fp32 rounding in the generator matrices (reproduced with untrained matrices) and grows linearly in N, not √N. |
| Pre-Exp 6 | A `max(0,·)` clamp prints a worse cubic model as 0.0000 (`pre_llm_experiments_part2.ts:369`). |

### 3.7 Statistics and selective reporting

- **Tiny samples, mostly one seed:** n = 6 clean prompts (48), 2 error items (36), 0 errors (38), 12 stories (98), 16 stories (77B, 91), 3 per condition (84). Confidence intervals are almost never reported. The "3-seed CI" in Exp 52 is an n=3 standard deviation.
- **Thresholds, signs and layers chosen on test data:** Exp 1 (JS sign flip), 20–21 (`rec_dir` sign flip), 30 (thresholds on test items), 56 (Qwen3-32B sign flip), 59 (two-sided rule chosen after Exp 56), 95 (`max(auc, 1−auc)`).
- **Results left out of the write-ups:**
  - Exp 44 D4: the *contractive* adapter scores 100% at N=64 vs the unitary fiber's 13.7%, which contradicts the central thesis.
  - Exp 53 Gemma false positives.
  - Exp 54 stealth test.
  - Exp 64 collapse at N=8192 (the "1,024× OOD" title); S5 gets 1.25%.
  - Exp 66 failed S5 trajectory.
  - Exp 70B: 4 of 5 seeds fail the homomorphism check.
  - Exp 71: identity-loop collapse at 1M steps.
  - Exp 85: surprise worse than persistence.
  - Exp 96: random allocation also catches 9/15.
- **Results overwritten:** `run_exp67b`, `68d` and `68e` each rewrite `exp67_68_wave13.json` in place. The original Exp 67 dual-register and Qwen side-fiber numbers are lost.
- **Paper numbers with no source in the repo (most serious).** The paper's Exp 7 table (`paper/sheafmind.tex:216–220`) doesn't match the only Exp 7 results file, and no committed version of it matches either:

  | | Paper | `exp7_symmetry_ood_summary.json` |
  |---|---|---|
  | Contractive MLP, parameters | 4,104 | 1,896 |
  | Contractive MLP on Z₈, in-distribution | 100% | 15.4% |
  | Block-Abelian model, parameters | 120 | 216 |

  The paper's figures appear only hard-coded in the UI replay data (`src/data/gpuReplayData.ts:176–190`). They may come from an earlier, unsaved run. Either find that run or replace the table. Until then, the "Real GPU Telemetry Replay" UI shouldn't be presented as replaying saved results.
- **Other README and paper mismatches:**
  - Exp 12: the paper reports 100% where the JSON has 70.8%.
  - README says Qwen3-32B base self-report is 0%; the JSON shows 13.9% unseen vs 16.7% clean.
  - The paper lists the concepts as fire/ocean/math/fear; the code uses topology/gauge/fission/energy.
  - The paper says Gemma "preserves the U-curve" (Exp 38) with 0 errors.
  - The Wave 4 docstring names Qwen3.5-27B, but the code loads Gemma-3-27B.
  - The Exp 16 parameter count is wrong.
  - `DESIGN_NOTES` and the JSON disagree in Exp 87.
- **Commit headlines use oracle or cherry-picked arms:** `e05f797` (95.8% handoff), `f4343a9`, `d433764`.

### 3.8 Framing

The vocabulary (gauge theory, Yang–Mills, holonomy, sheaf Laplacian, ker(μ), split-brain, dreaming, binding problem, strange loop, anaesthesia, mind meld, phenomenal access, qualia) runs well ahead of what is computed. In nearly every case a plain description is accurate: an orthogonal RNN, a steering vector, a linear probe, a lookup table, a templated parser, a closed-form formula. Reviewers will read that gap as a red flag before they reach the results. Where the mathematics is genuinely used (the TS engine, the Pre-Exp 5 holonomy recovery, the Exp 89 cycle-consistency check), it is correct.

---

## 4. What survives

These are worth keeping. Several are negative results, and in this project the negative results are the most trustworthy.

| Item | Why it's worth keeping | What it needs |
|---|---|---|
| **TS math engine and tests** | 9/9 tests pass and the maths is correct | The GPU runs used untested Python copies; port the tests or use the engine |
| **Benchmark generator and grader** | Ground truth independently checked, 0 mismatches | Difficulty is set by category, so report per-category numbers |
| **0% verbal self-report despite probe decodability** (Exp 22B, 32, 37, 48 baseline) | Consistent with Lindsey 2025 | Show the injection changes behaviour; use several strengths and layers; correct the 32B number (13.9%) |
| **Exp 35** false-premise negative | Honest null | More errors, a stricter grader |
| **Exp 63, 65** state tracking on SO(3)/S4 with an exact representation | Credible, honest stress test | Working baselines, odd lengths, cite prior work |
| **Exp 71** S5 accuracy | Accuracy holds | Drop the √N drift story; report the identity-loop collapse |
| **Exp 72** standalone code memory | The memory module itself works | Separate it from the "bug repair" claim |
| **Exp 86** no incremental lift | Honest null | Drop the self-vs-other claim (noise features give 0.13) |
| **Exp 87, 90, 96** | Honest failures and negatives | Describe 87 as an optimisation failure, not a "wall"; report the 96 random baseline |
| **Exp 89** cycle-consistency lie detection | Reproduced on CPU | It's standard cycle-consistency in an easy regime; a consistent liar is undetectable |
| **Raw hidden-state handoff fails** (Exp 100 latent arm) | A real negative | Report it as the headline; drop the oracle arm |
| **Huginn hidden-state geometry** (Exp 3) | *Unknown*: the bug hid it | Re-run with the corrected fitter; the result may reverse |

---

## 5. Recommendations

### Immediately

1. **Fix `fit_complex_transport`.** Either return `conj(T)` from the current computation, or compute `T = (xv.T @ xu.conj()) @ inv(xu.T @ xu.conj())`. Re-run Exp 3 and 18, and re-check Exp 16–19 and 26–31.
2. **Do not submit `paper/arxiv_bundle.tar.gz`.** Take down or caveat the README headline table and the paper abstract.
3. **Trace every number in the paper and in `src/data/gpuReplayData.ts` back to a committed results file.** Remove any that can't be traced, starting with the Exp 7 table.
4. **Correct the record** in `DESIGN_NOTES.md`:
   - The Exp 18 status.
   - Exp 100: state that the 95.8% arm is oracle state.
   - Exp 54: add the length baseline.
   - Exp 44: add the D4 result.
   - Exp 53: add the Gemma false-positive rise.
   - Exp 70B: 4 of 5 seeds fail.
   - Exp 64: report the N=8192 column.
   - Exp 15: the honest figure is 93.3% first-pass.
   - Exp 7: report the multi-seed reversal.
5. **Stop overwriting result files.** Write every rerun to a new, timestamped JSON.

### Process (the root cause)

About 100 experiments and 75 commits ran in 3 days. Exp 1–4 were coded, run and logged in about 70 minutes. No check stood between running an experiment and writing up the result. For each experiment from now on:

- **Write the protocol first.** Fix the hypothesis, metric, test set, n, seeds, controls and stopping rule, and commit them *before* running.
- **Run mandatory controls:**
  - (a) The baseline must reach a reasonable in-distribution score, or the comparison is void.
  - (b) Trivial baselines: majority class, length, category, keyword or lookup, and "read the answer off the supplied vector".
  - (c) A shuffled or swapped input control.
  - (d) For injection work, the detector must not read the injection site, and nothing may write to the output.
- **Run a leakage check:** before training, assert that no input field is a deterministic function of the label.
- **Use real statistics:** ≥3 seeds, n in the hundreds, bootstrap CIs, a held-out split never used for any choice.
- **Save per-item outputs** for every LLM run. None of the LLM experiments currently do.
- **Use a plain-language description first.** Add the geometric interpretation only if it predicts something the plain one doesn't.
- **Have someone try to break each result before it goes in the log.** The earlier ChatGPT critique of Exp 77–78 did this well. Its fixes were only partly applied (78B), and the same leak returned in Exp 97, 100, 102 and 103.

### A credible paper is still possible

Three questions could support a careful, honest paper:

1. **The reportability gap.** Linear probes decode injected concepts that the model never reports verbally (0%). Which interventions close the gap without a hand-wired output channel?
2. **Huginn vs. feed-forward transport geometry**, with the corrected fitter. The answer is currently unknown and may reverse.
3. **State tracking in orthogonal-product RNNs**, positioned honestly against Grazzi, Merrill, DeltaProduct and Liu, with working Transformer and linear-RNN baselines, odd and mixed lengths, and multiple seeds.

---

## 6. Findings re-checked independently

Beyond the batch reviewers' own checks, these were re-verified directly:

| Finding | Check |
|---|---|
| `fit_complex_transport` returns conj(T) | Noiseless random U(2): output equals conj(U) to 2e-8, R² = 0.0 |
| Exp 54 length baseline | Word-count AUROC = 1.0 on the exact 40 prompts. Note: attacks are *not* literal benign-prompt prefixes (0/20), but they follow the same task-plus-override template. |
| Exp 48 forced YES | `run_exp46_to_50.py:282–440` read in full |
| Exp 39 baseline | Results JSON: `id_8 = 0.039` |
| Exp 100 oracle arm | Results JSON: latent 0.3333, R² −2.0351; `sheaf_state` 0.9583 |
| Exp 68E label routing | `run_exp68e_sheaf_coprocessor.py:122` |
| Even-only lengths | Training `[2,4,6,8]` in Exp 67, 69, 70 |
| Exp 29 built-in fission | `run_exp26_to_29.py:485` |
| Exp 78B oracle snapshot | `run_wave19b_fair_rerun.py:521–526,700` |
| Exp 82 relabelled lesion | `run_wave20_qwen7b.py:645–646` |
| Exp 92 hook removed before report | `run_wave21b_consciousness_frontier.py:140–202` |
| Exp 4 answer in retry prompt | `run_exp4.py:87,175` + `evaluate_bench.py:85` |
| Exp 15 retries only on grader-marked errors, with the same leaky prompt | `run_exp15.py:147–151` |
| Paper's Exp 7 table vs results | `sheafmind.tex:216–220` vs `exp7_symmetry_ood_summary.json`; numbers found only in `gpuReplayData.ts:176–190` |

---

## 7. Per-experiment verdicts

Full reasoning, file:line references and fixes for every row are in the appendix linked in each section header.

### Engine, Pre-Exp 1–6, benchmark, Exp 1–4 → [appendix A1](appendix/A1_pre-exp_and_exp01-04.md)

| # | Verdict | Reason |
|---|---|---|
| TS engine + "9/9 proofs" | SOUND-WITH-CAVEATS | Tests pass and the maths is correct; the GPU runs used untested Python copies |
| Pre-Exp 1 null calibration / 3 gates | SOUND-WITH-CAVEATS | One signal angle, 128 samples. At Exp 3's 7 samples per edge the null p95 (0.063) exceeds the 0.05 gate, so it doesn't validate Exp 3. |
| Pre-Exp 2 ker(μ) / agency | OVERSTATED | Decay guaranteed by nested regression; 0 hard-coded at 100% |
| Pre-Exp 3 split-brain fission | OVERSTATED | β₀ comes from a threshold rule, so the transition is built in |
| Pre-Exp 4 / benchmark + grader | SOUND-WITH-CAVEATS | Ground truth checked; difficulty set by category |
| Pre-Exp 5 PCA holonomy survival | SOUND-WITH-CAVEATS | Easy regime (96 i.i.d. samples per edge, correct fitter); doesn't validate Exp 3 |
| Pre-Exp 6 linear vs cubic | NOT-SUPPORTED | Cubic is worse everywhere; a clamp prints 0.0000 |
| Exp 1 tension probe | OVERSTATED | Category lookup = 0.852 vs probe 0.8485; best of about 66 tests |
| Exp 2A ker(μ) scaling | OVERSTATED | PCA tautology |
| Exp 2B concept injection | INVALID | CV folds not grouped by prompt; a zero-signal simulation reproduces it |
| Exp 3 Huginn holonomy | **INVALID** | Conjugation bug; the ordering may reverse |
| Exp 4 closed-loop verifier | **INVALID** | Answer in retry prompt; category gating beats it |

### Exp 5–15 → [appendix A2](appendix/A2_exp05-15.md)

| # | Verdict | Reason |
|---|---|---|
| 5 calibration LoRA | OVERSTATED | Fine-tuned on the benchmark's own templates; ECE is \|constant confidence − accuracy\| |
| 6 unitary recurrence | NOT-SUPPORTED | 81.4% is one seed and doesn't reproduce; every model at chance across 5 seeds |
| 7 Z₈ vs D₄ dissociation | **INVALID** | Reverses across seeds; "O(d)" isn't orthogonal; paper table matches no results file |
| 8 cross-domain transfer | NOT-SUPPORTED | 11 correct items; CIs include 0.5; category alone 0.632 |
| 9 contrastive LoRA | INVALID (calibration) / SWC (accuracy) | Confidence is a per-category constant; 4 eval items verbatim in training |
| 10 causal steering | NOT-SUPPORTED | 7→10 of 30 (p = 0.57); not monotonic in dose |
| 11 Huginn tension | NOT-SUPPORTED | Null run; 36-token cap; explanation untested |
| 12 depth map | INVALID | Readout is about 0% under a null signal; paper misreports 70.8% as 100% |
| 13 hybrid gauge | NOT-SUPPORTED | Contractive 89.6% on Z₈ left out; product task fails for every model, GRU included |
| 14 multi-layer steering | NOT-SUPPORTED | ±3 of 30; L18 result is a re-run of Exp 10 |
| 15 unified stack 99.2% | **INVALID** | Gold answer fed into the retry prompt; honest figure is 93.3% first-pass |

### Exp 16–25 (Wave 2) → [appendix A3](appendix/A3_exp16-25_wave2.md)

| # | Verdict | Reason |
|---|---|---|
| 16 Z8×D4 hybrid | OVERSTATED | Baseline 1.8% at training length; target exactly representable in the model |
| 17 SU(2) Wilson loop | INVALID | Model = generator; untrained weights give R² 0.9965 |
| 18 engineered holonomy | INVALID | JSON shows 0/24 (conj bug); paper cites 24/24 |
| 19 split-brain | NOT-SUPPORTED | Lesions a weight trained only at w=1; λ₂/Φ from hard-coded constants; tanh+Linear, not SO(2) |
| 20–21 Huginn K-sweep | NOT-SUPPORTED | Accuracy = always answering "1"; sign flipped after the fact; best K of 4 picked |
| 22A linear vs MLP probe | OVERSTATED | Decodes the injected vector; a no-semantics simulation reproduces it |
| 22B verbal introspection | NOT-SUPPORTED | One prompt, layer and strength; no check the injection changes behaviour |
| 23 early detection | OVERSTATED | Category alone ≈ 0.79; the "33%" window needs the final length |
| 24 zero forgetting | NOT-SUPPORTED | Eval wrapper = training wrapper; 14% base |
| 25 adversarial boundaries | OVERSTATED | Training template and parameter ranges |

### Exp 26–38 (Waves 3–4) → [appendix A4](appendix/A4_exp26-38_waves3-4.md)

| # | Verdict | Reason |
|---|---|---|
| 26 24/24 holonomy | INVALID | Holonomy trained in; "24" are re-draws of one network; different evaluator from Huginn's |
| 27 SU(3) R² = 1.0 | OVERSTATED | Model = generator; baseline ID R² 0.28; 3 of 5 seeds fail |
| 28 D4 "Transformer" | NOT-SUPPORTED | Baseline at chance at training length; the model is an RNN |
| 29 connected-sum fusion | INVALID | Readout zeroes the left hemisphere at w_b = 0 |
| 30 Huginn drift exit | NOT-SUPPORTED | 3/60 vs 1/60; thresholds on test; no seed |
| 31 Huginn absorbs rotations | INVALID | A rotation after a contraction is still a contraction; λ₀ forced to 0 |
| 32 LoRA introspection | OVERSTATED | Naming at chance (25%); same 4 vectors in train and test |
| 33 early halt | OVERSTATED | Full-sequence NLL is the best signal |
| 34 U-curve | NOT-SUPPORTED | Analysis returned defaults; tiny effects |
| 35 NL false premise | SOUND-WITH-CAVEATS | Honest negative; 4 errors |
| 36 32B U-curve | NOT-SUPPORTED | 2 errors; CI includes 0.5; JS inverted |
| 37 32B verbal / QLoRA | NOT-SUPPORTED | QLoRA gave 0% YES |
| 38 Gemma | NOT-SUPPORTED | 0 errors, so no U-curve to preserve |

### Exp 39–54 (Waves 5–8) → [appendix A5](appendix/A5_exp39-54_waves5-8.md)

| # | Verdict | Reason |
|---|---|---|
| 39 S5 | OVERSTATED | RNN; baseline 3.9% ID; already known |
| 40 grafted O(12) side-fiber | NOT-SUPPORTED | Both near chance; 480 training sequences |
| 41 K-concept scaling | INVALID | Unseen test vectors used to build training negatives |
| 42 curved self-interference | INVALID | Oracle check; a trivial norm test also gives 1.0 for every baseline |
| 43 | NOT-SUPPORTED | Tautological projected residual |
| 44 "frozen Qwen L0" | INVALID | An 8-row embedding lookup; D4 contradiction left out |
| 45 kink invariant | OVERSTATED | Detector at the injection site; random vectors score 0.80 |
| 46 dreaming torus | INVALID | Flat = identity; plain rotation gives the same PR |
| 47 Necker rivalry | NOT-SUPPORTED | Switching comes from adaptation in both regimes |
| 48 Live Strange Loop | **INVALID** | Hook forces YES |
| 49 binding | INVALID | Phases supplied by the experimenter; baseline ignores the query |
| 50 order effects | INVALID | Correlates the distance between the same two prompts it compares |
| 51 Mini-SheafLM | OVERSTATED | MiniGPT 10.7% ID |
| 52 3-seed CIs | OVERSTATED | n=3 SD; baselines at chance |
| 53 27B/32B strange loop | INVALID | Same forced hook; Gemma false positives 0→33% left out |
| 54 prompt-injection defence | **INVALID** | Length AUROC 1.000 |

### Exp 55–70 (Waves 9–15) → [appendix A6](appendix/A6_exp55-70_waves9-15.md)

| # | Verdict | Reason |
|---|---|---|
| 55 | OVERSTATED | Baseline fails ID; single seed |
| 56 cross-scale firewall | NOT-SUPPORTED | Length 0.971 / 1.000; 32B sign flipped |
| 57 | NOT-SUPPORTED | 2/5 seeds; prints "5/5 converged" |
| 58 layer localisation | OVERSTATED | Detects the experimenter's own injection; 6 clean negatives |
| 59 unified firewall | NOT-SUPPORTED | Rule chosen after Exp 56 on the same prompts; length 0.962 / 1.000 |
| 60 SheafLM-v3 | OVERSTATED | Baseline 62% ID; single seed |
| 61 neural anaesthesia | INVALID | No network; a numpy formula |
| 62 mind meld | NOT-SUPPORTED | n=1; norm = 1 by construction; effect ≈ norm rescaling |
| 63 extreme horizon | SOUND-WITH-CAVEATS | Honest stress test |
| 64 1,024× OOD | OVERSTATED | Collapses at N=8192 (S5 1.25%), column left out |
| 65 SO(3) cube | SOUND-WITH-CAVEATS | Exact S4 representation; broken baseline; "law" not fitted |
| 66 holonomy grokking | NOT-SUPPORTED | Not grokking; evaluation artefact; false Euler claim |
| 67 MatrixExp S5 | OVERSTATED | Single seed, even lengths; dual-register result overwritten |
| 68 English 3D nav | **INVALID** | Ground-truth labels routed through cached answers; keyword parser wins |
| 69 A5/A6/S6 | OVERSTATED | Baseline 8.5% ID; single seed; even lengths |
| 70A Barrington | OVERSTATED | Python compiles the logic; the model multiplies an A5 word |
| 70B polish ablation | OVERSTATED | 4 of 5 seeds fail the homomorphism check; only the passing seed reported |

### Exp 71–86, 77B, 78B (Waves 16–20) → [appendix A7](appendix/A7_exp71-86_waves16-20.md)

| # | Verdict | Reason |
|---|---|---|
| 71 million-step S5 | SWC (accuracy) / NOT-SUPPORTED (drift) | fp32 drift is linear, not √N; identity-loop collapse left out |
| 72 code memory | SWC (standalone) / INVALID (bug repair) | |
| 72B causal feedback | INVALID | Oracle scores the base rate; pipeline broken |
| 73 L26 gated injection | INVALID | Memory from reference ops; injected at the final state; swapped = memory reader |
| 74 SE(3) odometry | OVERSTATED | Noise-free integration of exact increments |
| 75 DeltaProduct polish | OVERSTATED | |
| 76 Gemma E2B "beats 32B" | INVALID | Readout built from `truth.split()`; 7 sentences looked up as a "65k-word stream" |
| 77 belief sheaf | INVALID | Already acknowledged |
| 78 aliasing memory | INVALID | Already acknowledged |
| 77B | NOT-SUPPORTED | Leak removed, but a trivial rule beats it; "unseen" template in few-shot |
| 78B | **INVALID** | Still the simulator snapshot; linear classifier beats Gemma |
| 79 | INVALID | |
| 80 | NOT-SUPPORTED | Constant-mean predictor matches the gain |
| 81 | OVERSTATED | Detector features at the injection layer |
| 82 lesion/restore | INVALID | No lesion run; numbers relabelled |
| 83 | INVALID | |
| 84 | OVERSTATED / NOT-SUPPORTED | Circular features; n=3 verbal; Gemma never run |
| 85 | INVALID | Surprise is worse than persistence, left out |
| 86 | SWC (Δ) / NOT-SUPPORTED (self-vs-other) | Noise features give 0.13 |

### Exp 87–103 (Waves 21–24) → [appendix A8](appendix/A8_exp87-103_waves21-24.md)

| # | Verdict | Reason |
|---|---|---|
| 87 SL(2,R) | SOUND-WITH-CAVEATS | Honest failure; optimisation, not a "wall"; log/JSON disagree |
| 88 | OVERSTATED | A 16-parameter linear RNN also gets R² = 1.0 |
| 89 Byzantine holonomy | SOUND-WITH-CAVEATS | Reproduced; standard cycle-consistency; a consistent liar is undetectable |
| 90 | SOUND-WITH-CAVEATS | Correct negative; unseen 20% is below the 36.7% majority |
| 91 2nd-order ToM | NOT-SUPPORTED | n=16; "last public move" gets 15/16 |
| 92 | **INVALID** | Hook removed before self-report |
| 93 Platonic Grassmannian | OVERSTATED | Naive Spearman over 276 non-independent pairs; no controls |
| 94 Φ | INVALID | Fixed matrix; behaviour at ceiling |
| 95 deception geometry | INVALID | Prompt confound; direction picked on test; sycophancy 1/24 |
| 96 | SOUND-WITH-CAVEATS | Fair negative; random allocation baseline left out |
| 97 mind palace | OVERSTATED | State card = ground truth; Arm A hard-coded; copy baseline 70% > 35% |
| 98 PAO router | OVERSTATED | 8 templates, n=12; trivial rules match or beat it |
| 99 internal observer | NOT-SUPPORTED | Test distractor = training text; self-compared equality check; labelled memory |
| 100 mind handoff | **INVALID** | 95.8% is oracle state; real handoff 33.3% < majority |
| 101 | OVERSTATED / NOT-SUPPORTED | Sham separable by design; 62.5% at p = 0.22; lesion > intact for Qwen |
| 102 | NOT-SUPPORTED | At or below constant-answer baselines; not a one-factor comparison |
| 103 counterfactual imagination | INVALID | Sheaf hand-coded from generator variables; no single-branch control |

---

## Appendices

- [A1 — Engine, Pre-Exp 1–6, benchmark, Exp 1–4](appendix/A1_pre-exp_and_exp01-04.md)
- [A2 — Exp 5–15](appendix/A2_exp05-15.md)
- [A3 — Exp 16–25](appendix/A3_exp16-25_wave2.md)
- [A4 — Exp 26–38](appendix/A4_exp26-38_waves3-4.md)
- [A5 — Exp 39–54](appendix/A5_exp39-54_waves5-8.md)
- [A6 — Exp 55–70](appendix/A6_exp55-70_waves9-15.md)
- [A7 — Exp 71–86, 77B, 78B](appendix/A7_exp71-86_waves16-20.md)
- [A8 — Exp 87–103](appendix/A8_exp87-103_waves21-24.md)
- [`checks/`](checks/): CPU check scripts (numpy/scipy; they rebuild test sets from the repo's seeds). Some were written against scratch copies and may need path edits to run from here.
