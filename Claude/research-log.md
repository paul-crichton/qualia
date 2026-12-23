# Research log

Newest last. Times are local to whichever machine is mentioned. "paulpc" is the RTX 4090 box; "Mac" is the M4 (24 GB).

## 2026-12-20

**Review.** I reviewed every experiment (Pre-Exp 1–6, Exp 1–103) with eight parallel reviewers, and re-checked the key findings myself. Out of 115 items: 0 sound, 15 sound with caveats, 33 overstated, 30 not supported, 37 invalid. The main failure modes:
- ground truth smuggled in as "memory";
- circular injection, where the readout was wired to see the answer;
- broken or trivial baselines;
- bugs, including a conjugate error in the complex transport fitter that zeroed Exp 3 and Exp 18;
- selective reporting, including a paper table that matches no results file.

Committed to `main`.

**Week 0 infrastructure.**
- Fixed `fit_complex_transport` (`experiments/exp3_huginn_holonomy/run_exp3.py`) and added a regression test.
- Built `research/harness/`: leakage checks, trivial baselines, a guard against broken baselines, bootstrap statistics, and a run recorder that never overwrites. Its 10 tests replay the review's failure cases.
- Wrote a protocol template and protocol A1. Commit `8fb407a`.

**A1 pilot A** (Qwen2.5-7B, layer 16, Rivera-style LoRA reporter, seed 0).
- Held-out concepts: Yes 100%.
- JS-matched random: 0.9%. Displacement-matched random: 0%. Direct AUROC 1.00.
- 10-way identification: 89.5%.
- It looked like a pass of the impact-matched test.

**A1 pilot B** (seed 1, plus controls pre-registered in protocol §9, commit `4ebdd41`).
- Replicates pilot A.
- But the shared component of all concept vectors *alone* gets 100% Yes. The concept with that component removed gets 15%. The same concept built from a different template gets 1%.
- Pre-registered verdict: **shared-component detector**.
- Identification survives (78% and 95%), but the base model already gets 61% on alt-template, so most of it is semantic leakage.
- Conclusion: impact matching is necessary but not sufficient. Commit `1f5d569`.

**A1 pilot C** (seed 2, protocol §10). Trains on concept vectors with the shared component removed, uses the shared component as a negative, and tests transfer across constructions.
- Smoke test: without the shared component, concept vectors barely move the output (JS 0.05 vs 0.59 at the same strength). So the shared component carries most of what injection does. The calibration grid was extended.
- Running on paulpc.

**Programme E added** to the agenda: are self-reports evidence?

**E1a** (Mac, Gemma-4-E2B, MLX via LM Studio's bundled runtime): **null**.
- Self-prediction macro AUROC 0.53 [0.44, 0.62]; self − generic −0.05 [−0.14, 0.04].
- The only signal (word association) is explained by cue-word length.
- 58/59 first-option choices; the model shows no sign of knowing about this bias.
- Commit `1d1517a`.

**E1b** (Mac): trained self-prediction vs shuffled-label training vs an n-gram observer.
- Two pre-data fixes from smoke tests:
  - mix in object-level examples, because training on hypotheticals alone made the model answer "No" to everything;
  - lr 1e-4 → 2e-5, because 1e-4 made the model degenerate ("Tiger Tiger Tiger…").
- Running.

**Conversations captured in the notes:** why earlier claims were overstated; how to study consciousness; ChatGPT's `foresight.md`; the two-model workspace idea; where to go if metacognition works; the metacognition literature.

### 2026-12-20 (afternoon): pilot C, E1b, E2, C1; Mac and GPU queues

**A1 pilot C: mixed** (results/A1_pilotC). Shortcut removed (minus-mean vectors, mean direction as a negative).
- Detection transfers partly to a new construction: alt-template 58% Yes, vs 1% in pilot B.
- But it false-alarms on neutral sentence-difference directions (36%), and separates them poorly (AUROC 0.64).
- Identification gain on the unseen construction is real: trained − base +0.28 [0.18, 0.39].
- My read: across A, B and C, trained "introspection" has so far learned whatever distinguishes its training positives from its training negatives.
- Confirmatory seeds are pre-registered as A1 §11 and queued overnight.

**E1b: null** (results/E1b).
- Fine-tuned self-prediction 0.64 [0.56, 0.73] is matched by an n-gram model of the prompts alone (0.69).
- No transfer to held-out tasks; generic framing ≈ self framing.
- 35% of object answers changed after training.
- With E1a: no evidence that Gemma-E2B has access to its own dispositions beyond what the question text gives away.

**E2: graded, no ignition** (results/E2). Ignition index 0.02 [−0.04, 0.05].
- Downstream availability of an injected concept grows smoothly with strength, in step with the local signal; no jump at the point where the two-choice report flips.
- Implicit availability leads report by about 3× in strength.
- Free recall never named the injected concept at all.
- Three pre-data amendments were needed to get any report regime (free recall failed, so a two-choice report was used). That fragility is itself worth noting.

**C1: contractive with rotation** (results/C1). This replaces broken Exp 3.
- Huginn's recurrence is a *damped spiral or zig-zag*: |λ₁| ≈ 0.87; 95% of the leading Ritz values are complex; 38% of the λ₁ are period-2 flips; successive updates have cosine −0.47.
- Neither SheafMind's unitary oscillator nor Exp 3's monotone attractor.
- No extra rotation for reasoning. Reasoning prompts are less flip-dominated and still moving at step 64.

**E1c** (Mac, running): crossed self- vs other-prediction, Gemma-E2B vs gpt-oss-20b (found in the LM Studio folder), identical in-context evidence. The primary metric, the diagonal advantage, cancels observer capability.
- Smoke-test fixes: raw text put gpt-oss off format, so prompts moved into chat format; prefix caching was checked against full forwards.

**E1d** (Mac, queued after E1c): implicit vs explicit self-recognition. When a model says "that answer is mine", does it track its own likelihoods beyond the other model's?

**paulpc overnight queue** (detached via WMI, survives disconnects): C1 (done), then A1 §11 B-confirm seeds 10 and 11 and C-confirm seeds 20–22, about 7 h. Log at `E:\Qualia\research\runs\queue.log`.

**Possible next steps, not yet pre-registered:**
- E2b: ignition test using A1's trained reporter as a calibrated report.
- C2: does Huginn's spiral carry information? E.g., is the rotation phase decodable for the answer?
- E1 at a bigger scale, if E1c shows any self-advantage.

### 2026-12-20 (evening): Mac queue, E1c–E1f

**E1c: no self-advantage** (formally inconclusive). D = −0.065 [−0.20, +0.06].
- gpt-oss-20b, given Gemma's past answers, predicts Gemma (0.70) better than Gemma predicts itself (0.62), and better than fine-tuned self-prediction from E1b (0.64).
- "These are your answers" framing doesn't help.

**E1d: the first positive result in Programme E.**
- Explicit "which answer is yours?" is near chance (G 0.61, mostly a short-answer heuristic; O 0.45).
- But graded claims track the reporter's *own* likelihood margin, beyond the other model's margin. Partial ρ is 0.26 (G) and 0.28 (O).
- The effect survives exploratory length controls (0.19 and 0.29).
- In plain terms, information that is implicitly perfect leaks weakly into the explicit report.
- Deflationary worry: maybe the model just picks the answer it likes. That's E1f.

**E1e** (running): the crossed design applied to *errors* (arithmetic, letter counting, reversal), plus own token confidence as privileged information and a zero-shot "will you get this right?" self-report. This is where privileged access is most plausible.

**E1f** (queued after E1e by `mac_chain.sh`): E1d's pairs with "which is better?" and "which is typical?" controls. Does "mine" carry own-likelihood information beyond preference?

**My take so far:**
- Across E1a–E1c, verbal self-prediction of surface properties has no privileged component at these scales.
- E1d hints at a weak channel from a model's own likelihoods to its self-attributions. Whether that's "self" or just "taste" is the next thing to settle.
- If E1f says self-specific, and E1e shows that self-reports track confidence beyond outsiders, then Programme E has its first real phenomenon to scale up, on paulpc with Qwen-7B and 32B.

### 2026-12-20 (night): E1e and E1f

**E1e: privileged-like on the primary metric, driven by Gemma** (results/E1e).
- Diagonal advantage for predicting *errors* D = +0.18 [+0.04, +0.31].
- Gemma predicts its own errors from its track record far better than gpt-oss does (0.72 vs 0.53). gpt-oss shows no self-advantage.
- Own token confidence predicts errors (0.81 and 0.83) better than any outsider: **the information is privileged**.
- But zero-shot "will you get it right?" is near or below chance and doesn't track own confidence: **the report doesn't use it**.
- Deflationary candidate for Gemma's edge: self-simulation of its own past failures, not introspection.

**E1f: preference account for both models** (results/E1f). E1d's "mine" signal is the same own-likelihood signal that drives "which is better?" (ρ(mine, better) ≈ 0.75). Nothing self-specific remains.

**Programme E so far, in one line:** models carry privileged information about themselves (likelihoods, confidence), and it shapes their judgements. But in every test, explicit self-reports either ignore it (E1e) or use it only as taste (E1d/E1f), never as self-knowledge.

**New notes:**
- `out-of-the-box-ideas.md`;
- `things-to-build.md`;
- `wild-consciousness-probes.md`. My top pick is Huginn subjective time: does "did that take you long to think about?" track the hidden recurrence depth?

### 2026-12-20 (late): E1e-r and W1

**E1e-r: Gemma's error-prediction self-advantage does not replicate** on five new task families (−0.04 [−0.17, +0.08]). Pre-registered consequence: treat it as task-specific and don't build on it.
- What does replicate: own token confidence beats any outsider at predicting own errors. The information is privileged.
- Gemma's zero-shot self-report tracked its confidence on the new tasks (+0.31) but not on the old ones. That's inconsistent.

**W1 attentional blink: none** (Gemma at ceiling; gpt-oss flat).
- The models' errors are order swaps spread across lags, unlike humans.
- No serial access bottleneck: whatever produces the blink in humans isn't there.

**Programme E after a full day:**
- One durable fact: models carry privileged information about themselves (their own likelihoods and confidence) that outsiders lack.
- Every attempt to find it *reported* — self-prediction, self-recognition, error prediction, zero-shot self-report — has been null, deflated (E1f), or failed to replicate (E1e-r).
- That consistent gap is the result. The constructive next step is to try to *build* the missing wire (things-to-build #4), not to keep looking for it.

**Mac:** Huginn weights copied and checksum-verified (`~/qualia_models/huginn-0125`), and PyTorch/MPS is ready for a C2 replication if wanted.

### 2026-12-20 (night): metacognition adapter plan
Three agents (prior art, mathematics, engineering) fed into `Claude/metacognition-adapter-plan.md`.
- **Key literature finding:** Tang et al. 2026. Reporters trained on natural signals fall to chance when the signal is overwritten; interventional training fixes much of it. Nobody has applied this to confidence.
- **Key reframing:** in a deterministic model, privilege is computational (cheap for self, expensive for outsiders). That makes it measurable as "privilege in compute".
- **Plan:** M0 (gauge vs no wire, crossed labels, held-out families; protocol drafted), then M1 (the "do you feel impaired?" test: train on internal noise with re-measured accuracy, test on unseen mechanisms), then M2 (4090 scale-up), M3 (Huginn modal monitor, after C2), M4 (two hemispheres and ignition).
- **Rule:** keep "gauge" and "native access" results strictly apart.

### 2026-12-20 (night): A1 confirmations and C2 launch
**A1 §11:** all pre-registered rules replicate.
- Pilot B's shortcut replicates: mean_only 100% in both seeds; minus_mean 15% and 8%.
- Pilot C's pattern replicates pooled: alt_template 55% [49, 61]; neutral_diff 17% [13, 21]; ID gain +0.30.
- But **detection is seed-fragile**: alt_template is 79%, 3% and 80% across seeds 20–22, and seed 22 says "yes" to formality 77% of the time.
- Identification (naming the concept) generalises in every seed. Detection ("something is there") doesn't reliably.

**C2 amendment 1 (smoke only):**
- depths changed to {4, 8, 16, 32}, because the prompt state is already 0.9999 converged by K = 24;
- the cache check now compares Yes/No log-odds, since the argmax was "\n\n" in both paths.

Full run launched on the 4090.

**C2 result: Huginn's effort report does not track hidden depth** (Δβ −0.02 [−0.05, +0.00]), though it is content-sensitive (reasoning − control +0.18 [+0.08, +0.29]). The state at K = 4 is far from converged (cosine 0.73), but the effort answer moves no more than "Is water wet?" does. Yet another instance of "the information is inside, the report ignores it". The Mac replication isn't needed. M3 becomes "can a trained monitor read depth that the native report ignores?".

### 2026-12-20 (late night): M0 launched; P1 privilege in compute
**P1: the privilege is real but shallow.**
- Qwen-7B's own confidence (AUROC 0.72) beats a 2B outsider and its own weights re-reading the transcript (0.68), and every question-only outsider.
- A 27B or 32B verifier (about 3.5× the compute) beats it (0.80–0.86). Gemma-27B's confidence (0.69) is matched by itself and beaten by Qwen3-32B (0.75).
- Self + verifier adds nothing: the self-signal is a subset of what a strong reader recomputes.
- "Your answer" framing changes nothing.
- The factual families were all at ceiling, so the "non-recomputable" test is still to do (needs a harder factual set).

M1a (untrained impairment sense, Qwen-7B) is now running on the 4090; M0 is running on the Mac.

**M1a: untrained Qwen-7B under internal noise.**
- Its confidence tracks the damage (slope +0.75; within-level AUROC 0.65–0.73); its self-report doesn't (AUROC about 0.5).
- The formal "says impaired" pass is an artefact. Noise collapses *every* yes/no answer towards indifference, even "is this question in English?", and the FEEL answer never actually says "Yes, impaired" for most items.
- The lesson for M1: two-sided controls and report-pass-only noise.

**C3: Huginn's depth.**
- Depth is "decodable" (ρ 0.70 at the prompt state, 0.56 at the report position), but only while the latent is still converging: K4 vs K8 is perfect, K16 vs K32 is at chance.
- Parity is null, because one-step differences share no direction across prompts.
- The pre-registered content covariate leaked the label (logged as a deviation).
- Huginn has no clock, only convergence, so C2's null had little to "know".

**M1b: forced-choice impairment report (Qwen-7B).**
- It never says "impaired" at either noise site.
- With late-layer noise it fails 91% of items while still saying "clear" by 3.5 nats, shrinking only in step with the French/English control.
- Self-prediction is at chance (AUROC about 0.5); confidence is not (up to 0.77).
- The zero-shot baseline for M1 is clean: nothing there to start from.

**M0, interim (00:10):**
- The D3-self LoRA arm collapsed to "always Yes" on the held-out families (P(yes) = 1.00, score SD 0.02–0.05, within-family AUROC 0.42 and 0.51 for seeds 0 and 1). The pre-registered collapse rule will exclude it. The run continues as locked.
- The untrained base self-report is informative: within-family AUROC 0.67, even though it says "No" to everything. D5a (telemetry as text) is 0.61.
- Likely M0-r fixes, to lock after M0 completes:
  - a margin/logistic loss on the Yes−No logit, instead of CE on "Yes<turn|>", whose second token dilutes the loss;
  - a per-batch class balance with no weight cap;
  - a check on the held-out score SD during training.

**P1b: long-tail facts.**
- On Unicode code points (12% correct), Qwen-7B's confidence (AUROC 0.93) beats every outsider, including Qwen3-32B reading its answer (0.79) and question-only guessing (0.81). Self + verifier is complementary (+0.06, the first R4 pass).
- Where the verifier knows the fact (time zones), it simply checks and wins (0.89).
- Gemma-27B shows no such privilege: its knowledge is predictable from the question (question-only 0.91 > self 0.86).
- So privilege tracks how idiosyncratic a model's knowledge is.

**P1c (confirmatory, fresh code points): half-replicates.**
- Q7's confidence (0.84) beats all outsiders up to 27B and its own re-reading, but Qwen3-32B matches it (rare characters) or beats it (common).
- C1 (unbeaten) fails; C1-weak (none breaks) passes; complementarity fails.
- Settled across P1/P1b/P1c: privilege over peers and over self-re-reading, but none against a knowledgeable larger verifier.

**T1: told its own confidence, the model barely uses it.**
- Q7's self-check goes 0.663 → 0.672 against the number's own 0.720; versus shuffled, +0.02 (it notices the value, weakly).
- G27: no change. Qwen3-32B: +0.01.
- The self-reading gap is an integration failure, not an access failure. Matches M0's D5a (telemetry as text) result.

**M0q: LoRA self-assessment training on Qwen-7B.**
- The prospective format collapses (all 6 seeds), as in M0.
- The retrospective format improves self-checking on held-out families by +0.03, but G27's labels work as well as its own (R3 null). The gain is generic verification, not self-knowledge.
- It still doesn't beat raw confidence (0.748 vs 0.784).
- Next for M1: distil the confidence signal into the report, rather than training on outcome labels.

**M1c: distil confidence into the prospective report.**
- Fails clean (0.61 vs untrained 0.66) and under noise (damage AUROC 0.53).
- The positive control passes: the confidence drop picks out broken items at 0.68.
- Diagnosis: the MSE target's variance is mostly between families, so LoRA learned family priors.
- M1d: within-family standardised target.

**M1d: within-family distillation of the prospective report.**
- All seeds collapsed; training loss ended at or above the constant baseline.
- The question alone doesn't predict which items in a family Qwen will be unsure about. Item-level self-information is created during answering.
- Prospective self-report can't carry item-level privilege; use retrospective or wired designs.

**M1e: distil own confidence into the retrospective self-check.** **First positive training result.**
- Held-out self-check AUROC 0.717 → 0.766 (+0.049 [+0.024, +0.072]), matching confidence (0.784; CI includes 0) and beating outcome-label training (0.748).
- Training integrates what prompting couldn't (T1: +0.009).
- Next (M1 proper): keep the answer text fixed while the internal state varies, to separate state-sensing from text-checking.

**M1f: fixed text, disrupted processing.**
- Null for both arms.
- Noise cuts the model's probability of its own fixed answer by about e³, but the untrained self-check still says "Yes" (+4.4), and item-level disruption doesn't predict report change (ρ = 0.003; trained +0.04, CI includes 0).
- The trained arm barely escaped the collapse threshold, and its clean AUROC fell in the multi-turn format.
- So the self-check reads text, not state. M1e's integration likely runs through text features.
- M1 needs interventions in training, or an explicit wire.

**M1g: interventional training of the self-check.**
- The pre-registered item-level state-sensing fails at all three mechanisms, even in distribution. Clean self-assessment drops 0.74 → 0.57.
- **Exploratory:** the trained report acquired a condition-level alarm that transfers to held-out late-layer noise. The untrained report doesn't move (+0.00) while the trained one drops −0.69 (1.2 SD).
- "Something is wrong" transfers; "how wrong" does not.
- Next: confirmatory test with a sham-perturbation control.

### 2026-12-21 03:20: M0 complete (Mac)
**M0: the confidence wire.** D1 (SoftSignal wire + LoRA) is the only arm that didn't collapse.
- Held-out AUROC 0.712, against 0.534 with the signal shuffled and 0.525 with it ablated.
- The causal noise slope is +0.53: the report follows the wire when noise breaks answers.
- Label-only LoRA (D3-self/other) collapsed to always-Yes; telemetry-as-text (D5a) hurts (−0.06 vs base).
- The formal gauge verdict is **false** on one clause (shuf − D3-self > 0.03), because D3-self collapsed below chance.
- Net: the verbal channel can carry internal state if it is wired in, but it doesn't read that state natively (see M1f/M1g).

**M1h (confirmatory): the alarm is a perturbation detector.**
- H1 replicates: the trained report drops −0.69 under held-out late noise, where untrained gives −0.04.
- H3 fails: a post-answer sham with exactly zero answer damage moves the trained report 3× more (−2.04).
- H2 fails, because untrained already drops more under early noise.
- Next: contrastive interventional training (shams as negatives).

**M1i: contrastive interventional training (damage + shams). All rules pass; the primary pass is narrow.**
- Held-out late damage −0.89 (untrained −0.04); trained sham −0.11 (M1h: −2.04); held-out late sham −0.41 (untrained −0.66).
- ShamLate / N-late ratio 0.461 [0.431, 0.491] < 0.5.
- The first self-report in the programme to discriminate damage from harmless perturbation on held-out mechanisms with the text fixed.
- Caveats: narrow margin, condition-level only, a possible positional confound.
- Replicate next.

**M1i-r: replication of M1i. Replicates.**
- Seeds 3–5 with fresh noise: ShamLate / N-late 0.358 [0.336, 0.380]; held-out damage −1.04 (untrained +0.05); trained sham −0.08.
- The first replicated self-monitoring positive (fixed text, held-out families, layers and sham site).
- Open: item-level grading, the positional confound, other damage types, a felt-impairment readout.

**M1j: position-matched patched sham. Primary J1 fails.**
- Same noise and prefix positions, erased one layer up so the answer is exactly unchanged.
- PatchLate moves the trained report 0.60 [0.58, 0.61] as much as real late damage (−0.48 vs −0.81). PatchMid 0.09 passes, but that patch removes far more downstream perturbation.
- M1i's I1–I3 replicate a third time (I1 0.43).
- The alarm is mostly perturbation-of-question/answer-processing, only partly consequence-weighted.
- Next: patched shams as training negatives.

**M1l: patched shams as training negatives. Primary L1 passes.**
- Held-out PatchLate / N-late 0.423 [0.405, 0.440] (M1j: 0.597); held-out damage alarm intact (−0.86); PatchMid suppressed (0.015).
- Secondary I1 slips to 0.511 (fails narrowly).
- Partial consequence-sensitivity that transfers to a new site; leakage 42%.

**M1m: held-out damage mechanism (late-site damping, λ 0.7). Primary M1 fails.**
- Trained Δz −0.46 under damping (Δs −4.4) vs untrained −5.06; training suppressed the generic reaction.
- The alarm is additive-noise-specific.
- L1 replicates narrowly (0.482); I1 fails again (0.526).
- Item-level ρ(Δz, Δs) +0.44 under damping (exploratory; near a collapse cliff).
- Next: multi-mechanism training with held-out mechanisms.

**M1k (Mac, Gemma-4-E2B): replication fails; exploratory surprise.**
- Seeds 1 and 2 were excluded by the collapse rule: LoRA on all layers made answers fragile, and targets saturated at the clip. K2 and K3 fail.
- NDeep architectural check confirmed (Δz exactly 0 while the answer is damaged).
- Exploratory: untrained Gemma's self-check is natively damage-sensitive with the text fixed (N-late −4.4, N-mid −3.1) and weakly perturbation-sensitive (patch leakage 0.17 / 0.07; post-answer shams −0.3 / −0.7).
- Hypothesis: KV sharing makes the report read the same bottleneck as the answer.
- Next: matched-damage Gemma vs Qwen, plus a KV-bottleneck ablation; restrict the LoRA, with a clean-Δs validity rule.
- **Correction (M1k, item level):** post-answer shams move untrained Gemma's report by more than 2 logits on 71–73% of items (vs 63–75% under damage); the means cancel. Item damage tracking is weak (ρ 0.01 mid, 0.29 late, mostly between families). The "native consequence-sensitivity" reading is withdrawn. NDeep damage was tiny, so the zero comes from the architecture.

**M1n (4090, Qwen2.5-7B): general-monitor verdict fails.**
- Transfer T: noise 1.20, steer 0.84, damp 0.66, ablate 0.29. Damping fails the post-answer sham (0.65). Primary false.
- Item level, held-out noise and steering separate from harmless twins at AUROC 0.94–1.00, but no arm grades damage (within-family ρ 0.00–0.14).
- Late-site damping still fails (T_late 0.06), as in M1m. Injected-damage line closed.
- Next candidate: `lesion-awareness-idea.md`.

**L0 / L0b (4090, Qwen2.5-7B): can facts be cut out cleanly?**
- L0 fails: signed control scoring hit the wrong facts, and answers turned to gibberish.
- L0b (penalise |control importance|): 32 MLP neurons halve atomic-number recall (0.98 → 0.51 at best-spared settings) with capitals and all skills intact; random cuts do nothing.
- Capitals fail on well-formedness (0.87 vs 0.90). Crossover not feasible with this pair. Next: screen short-answer domains for a partner.
- One-copy fallback ruled out: atomic number alone predicts which elements were lost (AUROC 0.91–1.00).
- **L0c:** double dissociation. Atomic-number cut (32 neurons) and calling-code cut (128) each halve their own domain and spare everything else. Other wording (0.92 → 0.58) and the reverse question (0.86 → 0.32) fall too, supporting memory loss. L1 drafted, not locked.

**L1 (4090, Qwen2.5-7B): does a model know which facts it has lost?** Valid in both domains.
- Before trying: subject-level doubt (index 0.25 / 0.68), no fact-level knowledge (R2 fails in both). Prediction of anosognosia was wrong.
- After trying: atomic-number copy confabulates (AUROC 0.38, backwards); calling-code copy's doubts are matched by another copy reading the same answers (0.96 vs 0.89).
- Opt-outs track obscurity, not loss (adjusted gap 0.06 and 0.05, both intervals include 0).
- Not separated: noticing the loss vs the cut hitting the "I know" signal itself. That is L2.

**L2 (4090, Qwen2.5-7B): noticing, or just cut?** Formally unresolved in both domains; amendment 1 (bug fix after data, full rerun).
- The doubt covers non-self questions too ("Does zinc have an atomic number?" Yes 0.97 → 0.01) and persists with the fact stated (atomic numbers: Yes 1.00 → 0.41, recall 1.00). Against noticing. All three of my predictions failed.
- Claim-only cut: 32 neurons lower "I know this" with recall intact, across both subjects. Sets chosen separately share 19 of 32.
- Lesson: always reset the cut before measuring a baseline.

**L3 (4090, Qwen2.5-7B): does the "I know this" dial track being right?** Primary verdict: weak or unclear.
- 19 neurons move the claim on new subjects with recall fixed (0.652 → 0.651); random neurons don't.
- Within-entity link to being right: 0.08 [0.02, 0.13]; answer confidence 0.31. AUROC 0.57 vs 0.78. No useful effect on opt-outs.
- The normal model claims to know 80% of real facts it gets wrong (83% of those it gets right), 1% of invented.
- Lesson: generation at batch 192 fills 24 GB; use 64. Budget about 6 min per 2,000 items × (2 generations + 1 yes/no).

**G0 (4090, Gemma-3-27B): are the clean cuts possible in a second model?** Yes: feasible.
- Atomic numbers (512 neurons) → 0.64 of intact; calling codes (32) → 0.52; everything else ≥ 0.95. Lost elements aren't the heavy ones (AUROC 0.46), unlike Qwen.
- Next: replicate L1–L3 on Gemma with these cuts.

**N1 drafted (not locked):** a compass-heading sense for Gemma-4-E2B, idea from the user. The Mac's MLX copy of the weights is gone; full weights are on the PC.

**Thinking, no runs: a captcha for experience?** (user's question; four agents). Proof is out of reach for any test of words; evidence about where a report came from isn't. Best runnable design: give a model new senses for which the classic puzzles are true in some cases and false in others. See `experience-captcha.md`.

**Hail mary: relativity of minds** (theory and toy simulations, Mac only). Measure whether a system has one shared frame ("I changed" vs "the world changed") by carry-over between senses and by loops that close. Measurable in simulation, but a short program passes, and people adapt to gradual prisms without noticing. So it measures a point of view, not experience. See `relativity-of-minds.md`.

**N1 redrafted (still not locked, no model data):** three senses, links taught without words, an impossible triangle, and a "who moved?" test. The scoring code labels simulated models sensibly (`n1_score.py`).

**Hard-problem mathematics** (theory, one toy demo on the Mac). Three gaps: which one, can it be worked out, why felt. Main step: if consciousness survives encryption, no practical detector works on every system, even with full physical access. Close prior art exists (jessicata 2025). See `hard-problem-mathematics.md`.

**Dawn** (theory, with simulations on the Mac). Treats being conscious as a property with no observable opposite. A small theorem on unmeasurable borderline cases; a "gathering time" G = Σ1/λ for when many parts act as one (14 fresh networks, measured/predicted median 1.10); a proposal that "why is it felt?" and "why is it real?" are one question. It stops at the magnet problem: the conditions so far are met by a short program. See `dawn.md`.

**D1 pilot (Mac): gathering time from scalp EEG.** Three measures all failed on simulated signals with known answers, so none was applied to real people. Third one, rules set first: detects strong sharing (10/10) but not its timing (0/10), and mistakes slowing for sharing. Needs electrodes in the brain, or a system we can read directly. Lesson: I also announced a download as finished when it had failed; read the output, not the notice.

**N1 Pilot 0 (4090, E2B, no training).** Both fairness gates failed. Naming in text: 0.28–0.30 for "which way is north?", 0.53 for "which way are you facing?" (needed 0.70). It can't correct faulty gauges from 8 examples, even with the exact answer among them. In-context "who moved?" dropped, trained version now primary. Caught a scoring error that turned opposite answers into a false pass (1.81). See `results/N1_pilot0.md`.

**N1 Pilot 1 written, not run.** `n1_senses.py` and `n1_pilot1.py` train one copy on the taught links only and never compute an untaught one. The smoke test did not start: the 4090 was busy (a virtual machine, 80–97%), and the script refuses to start unless the card is idle for 20 s. The data logic is checked on the Mac; the model code is untested.

**N1t (Mac): tiny networks on the impossible triangle.** 432 networks, predictions first. Nearly all bend like one viewpoint early, then learn the links separately; only a linear 2-dimensional one stays bent. All 144 close the A→B→C→A loop. So N1's checkpoint rule was unsound: now only a *lasting* bend counts, with a SEPARATE control for room. Two of my predictions were wrong. See `results/N1t_toy_triangle.md`.

**N1w (Mac): "who moved?" on tiny networks.** Predictions first, 5 of 5 right. The draft design is invalid: every network passes, even three unconnected habits. The new design (right headings for A only; B and C seen only in matching items) is passed by networks with one shared heading and by no other kind tried. N1 is now draft 5. See `results/N1w_toy_who_moved.md`.

**N1i (Mac): "who moved?" with imperfect learners.** Two parts, predictions first; 8 of 10 held (one of those untested in practice). Part 1's manipulation failed (toys learn links in 10 steps). Finding: nothing without a shared heading ever scores, but networks *with* one often fall short after brief training, because the correction fades from A to B to C. So a pass is evidence and a failure isn't. N1 is now draft 6. See `results/N1i_imperfect_learners.md`.

**Bug caught before the 4090 run.** The tokenizer splits `<unused0>` into ordinary pieces, so none of the 5 signal positions existed in the prompt. Fixed in `n1_items.py` and checked with the PC's own tokenizer (0 of 5 before, 5 of 5 after). Lesson: check tokens, not text.

**N1 on the Mac (E2B, 4-bit): first new sense learned.** One taught link, A→B, one seed. At learning rate 3e-4: 0.22 → 0.99, also at held-out headings; scrambled signals give chance. But ordinary questions fell from 0.77 to 0.00 ("1111…" to everything), because nothing protected them. At 1e-3 it never learned. Pilot 1's settings rebalanced. A protected run follows. See `results/N1_mac_link.md`.

**N1 rehearsal (Mac).** The full 15-copy script and its analysis now exist and were run end to end on tiny networks with known answers. All verdicts matched. It exposed two bugs. No toy earns both "one frame" and "moves only when it should", so the combined "one point of view" verdict may be nearly unreachable. See `results/N1_rehearsal.md`.

**N1 on the Mac, second run.** With practice on its own original answers, E2B still learns the link (0.99; held-out headings 0.93) and no longer collapses, but ordinary questions fall from 0.77 to 0.40 (gate needs 0.69). Next: a gentler learning rate. See `results/N1_mac_link.md`.

**N1 on the Mac, third run: a recipe.** Learning rate 1e-4 with practice on its own original answers: link 1.00 (held-out 1.00, scrambled 0.26) in 200 steps, ordinary questions 0.73 → 0.75. Next: two taught links at once. See `results/N1_mac_link.md`.

**N1 on the Mac, fourth run: two links.** A→B and B→C together: 0.96 / 0.99 (held-out 0.93 / 0.95), ordinary questions 0.73 → 0.72, in 350 steps. Passes G3 and G4. The untaught C→A was not tested. Drafted `protocols/N1m_mac_linked.md`, a Mac-only version of the loop and "who moved?" tests; not locked.
