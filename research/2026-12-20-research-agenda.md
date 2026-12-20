# Where the breakthroughs are likely to be

**Date:** 20 December 2026
**Builds on:** [the full experiment review](../reviews/2026-12-20-experiment-review/README.md) and `ChatGPT/qualia/foresight.md`.
**Hardware:** one RTX 4090 (24 GB) on `paulpc`. Already cached there: Qwen2.5-7B-Instruct, Huginn-3.5B (`huginn-0125`), Gemma-3-27B (4-bit), Qwen3-32B (4-bit), Gemma-4-E2B. 248 GB free on E:.

---

## The short version

The project's best question is the one `foresight.md` ends on: **what can a system learn about its own activity that another system, given the same words, cannot?**

Since this project began, the field has moved fast on that question. Three results now define the frontier:

1. **Untrained open models barely introspect.** Ferrara (Aug 2026) matched each concept injection to a random direction with the same impact on the model. In 14 of 16 model/wording tests, models detected the real concept less than 0.05 AUROC better than the control, yet linear probes still separate the two at up to 0.97. This is the "reportability gap" the project found (0% verbal report, high probe decodability). It is now published.
2. **Trained introspection works on held-out concepts.** Rivera (Nov 2025, v2 2026) fine-tuned 7B-class models to 85–95% detection of injections of held-out concepts, with no false positives on clean trials. But the controls were norm-matched noise, **not impact-matched**. Introspection Fine-Tuning (Jul 2026) reports similar results.
3. **Detection may be content-agnostic.** Lederman & Mahowald argue models detect *that* something was perturbed, not *what*. Macar et al. (Mar 2026) find the ability emerges from preference training (DPO), not supervised fine-tuning, and is carried by identifiable "evidence carrier" features.

So the open problem has sharpened. **Is trained introspection genuine access to internal content, or a learned anomaly detector?** Does it transfer to internal states nobody injected? Nobody has cleanly answered either, and both can be tested on one 4090 with a 7B model.

The second opening is **recurrent depth**, which is the project's founding hypothesis. The original SheafMind thesis says feed-forward models lack the loops (β₁ > 0) that metacognition needs. Huginn and Ouro let you vary latent recurrence **within the same model**. Nobody has asked whether more recurrence improves self-access. Separately, the literature now explicitly asks whether Huginn's latent orbits do computational work or are a slowly decaying mode (2610.18174). The geometric tools here are well suited to answering that once the transport-fitting bug is fixed.

**Ranked bets:**

| Rank | Programme | Breakthrough if it works | Cost on one 4090 | Chance of a clean result |
|---|---|---|---|---|
| **A** | Is trained introspection real? (impact-matched controls + transfer to natural states) | First clean separation of content-specific introspection from anomaly detection | ~1–2 weeks; 7B LoRA | High: informative either way |
| **B** | Does latent recurrence buy self-access? (Huginn/Ouro, within-model) | Direct test of the project's founding thesis | ~1–2 weeks; inference + light LoRA | Medium–high |
| **C** | Do recurrent-depth orbits compute? (Jacobian rotation spectrum + causal phase intervention) | Mechanistic answer to an open question; the "clock in the loop" | ~1 week; mostly analysis | Medium |
| D | Sheaf frustration over belief graphs as an error detector | Geometry beating semantic entropy | Defer | Low–medium; prior work exists |

**Drop or freeze:** the unitary/orthogonal state-tracking architectures (known results, crowded field), "geometric memory" fed by simulator state, cross-model hidden-state handoff (model-stitching literature, and our own result was negative), question-order "non-Abelian" effects (the QQ-equality audit for LLMs was published in Jul 2026), and anything that writes to the output from a detector.

---

## Week 0: make results trustworthy before running anything

Nothing below is worth running until the following are in place. Each is small.

1. **Shared evaluation harness** (`research/harness/`). Every experiment calls it. It:
   - always runs trivial baselines: majority class, prompt length, category, shuffled/swapped inputs, "read the label off the supplied features";
   - asserts no input field can be used to work out the label;
   - asserts baselines learn in-distribution;
   - runs ≥3 seeds with bootstrap CIs;
   - saves per-item outputs;
   - writes each run to a new timestamped file and never overwrites;
   - records the git commit and protocol hash in every results file.
2. **Protocol before run.** One page per experiment in `research/protocols/`: hypothesis, predictions for each outcome, metric, n, seeds, controls, exclusion rules, stopping rule. Commit it, then run it.
3. **Red-team before logging.** A separate reviewer pass (a subagent with no stake in the result) tries to break each result before it enters `DESIGN_NOTES.md`.
4. **Fix `fit_complex_transport`** and recompute Exp 3 from the saved traces (CPU, minutes). The review's recomputation already suggests Huginn shows *more* transport frustration than Qwen-FF (mean λ₀ 0.066 vs 0.037). That's a lead for programme C, not a result.
5. **Read before building:** 2608.20569 (Ferrara), 2511.21399 (Rivera), 2603.21396 (Macar et al.), 2611.15267, the Huginn Jacobian-lens paper (2609.01924), 2610.18174, 2507.02199.

---

## Programme A: Is trained introspection real?

### Question

Rivera-style training produces a 7B model that says "yes, something was injected, and it's *X*" on held-out concepts. Is that:

- (H1) **content-specific self-access**: the model reads the injected content and can report it; or
- (H2) **a trained anomaly detector**: it reports any perturbation of a given size, and "identification" is the model guessing from whatever drifted into the context?

H1 and H2 make different predictions. The key experiments are controls the published work doesn't yet combine.

### A1 — Impact-matched controls on a trained introspector

- **Model:** Qwen2.5-7B-Instruct (bf16, LoRA r=16, layers ~⅔ depth). Replicate on Gemma-3-27B 4-bit for inference only if A1 is positive.
- **Concepts:** ~500 training concepts and ~120 held-out concepts, disjoint by WordNet synset so related concepts can't cross the split. Concept vectors are mean-difference directions from many prompts per concept. Held-out vectors never touch training, including negatives (the review found this leak in Exp 41).
- **Conditions at test:**
  - clean;
  - held-out concept;
  - **impact-matched random direction**: same KL change in the next-token distribution *and* the same downstream residual displacement as the concept, per item;
  - **impact-matched "foreign concept" direction**: a real concept direction from a *different* model family mapped in, so it has semantic structure but isn't one of this model's concepts;
  - concept mentioned in text only;
  - mismatch trials.
- **Strength sweep:** 5 levels. Report the whole curve, not the best point.
- **Readouts:**
  - detection AUROC, concept vs impact-matched control;
  - **identification accuracy** on held-out concepts out of 10 candidates, under impact matching;
  - false positives on clean and text-mention trials.
- **External ceiling:** a linear probe on the same activations, trained on the same data, for both detection and identification. The interesting number is how close the model's own report gets to the probe.
- **Predictions:**
  - H2 predicts concept ≈ impact-matched control for detection, and near-chance identification on held-out concepts.
  - H1 predicts above-chance identification under impact matching that tracks the probe ceiling.
- **n:** ≥200 trials per condition × 3 seeds of LoRA training.
- **Novelty:** Ferrara's impact-matched control applied to a *trained* introspector, plus the foreign-concept condition. As far as I can find, nobody has combined them.

### A2 — Transfer to states nobody injected

This is the decisive test. A model trained only on artificial injections is evaluated on internal states it was never trained on:

1. **Prefill detection** (Lindsey's paradigm). Insert words into the model's own previous turn: "Did you intend to say that?" Compare the trained model, the untrained model, and a second model reading the same transcript.
2. **Own-error prediction.** On held-out factual QA, ask before answering: "Will you get this right?" Compare against a probe on the same model's activations, a **peer model's** activations, and a text-only predictor. "Masked by Consensus" (ACL 2026) found self beats peer on factual tasks but not maths. Does introspection training widen that gap?
3. **Steering-type detection.** Inject style or sentiment directions instead of concepts.

- **Prediction:** a pure anomaly detector transfers to (1) and (3) only as "something is off", and not at all to (2). Content-specific access should improve (2) beyond the peer-model baseline.
- **Why it matters:** positive transfer to (2) would be evidence that training an injection-reporting channel creates usable self-knowledge about natural states. That would be a significant result. A clean negative is also publishable, because it bounds what current introspection training buys.

### Watch-outs carried over from the review

- No hook may write to the output.
- The detector must not read the injection site and layer as a feature.
- Shams must match the concepts in distribution as well as norm.
- Save every generated answer.
- Identification is scored by exact match against a held-out candidate list. No lenient grading.

---

## Programme B: Does latent recurrence buy self-access?

### Question

Hold the model fixed and vary only the number of latent recurrence steps K. Does the model's ability to report its own state improve faster than its task accuracy does? This tests the founding SheafMind hypothesis (loops enable metacognition) without the confounds of comparing different models.

### Design

- **Models:** Huginn-3.5B (K ∈ {1,2,4,8,16,32,64}; cached). Ouro-1.4B/2.6B (loop count 1–4; small download) as a second architecture.
- **Measures at each K:**
  1. **Correctness self-prediction:** probe on the model's own activations vs a probe on a peer model (Qwen2.5-7B) on the same items vs text-only.
  2. **Behavioural self-prediction** (Binder et al.): predict a property of its own next answer vs a peer predicting it.
  3. **Injection detection** with a LoRA trained at a fixed K and tested across K, with the impact-matched control from A1.
- **Key analysis:** accuracy itself changes with K, so condition on it. Use matched items (same correct/incorrect status across K) and report the *self-minus-peer* advantage as a function of K.
- **Predictions:**
  - Thesis-positive: the self-minus-peer advantage grows with K, even on items whose correctness doesn't change.
  - Thesis-negative: the advantage is flat or tracks accuracy only.
  - A January 2026 report (2601.10242) says looped transformers don't yet link internal representations to language. That's a prior toward the negative.
- **Pitfalls:**
  - Huginn's state initialisation is random. Seed it; the earlier waves didn't.
  - Huginn's accuracy on these tasks is low (the review found Exp 20–21 matched always answering "1"). Pick tasks where it is competent, and check that first.

---

## Programme C: Do recurrent-depth orbits compute?

### Question

Huginn's latent state oscillates and orbits across recurrence steps. The open question (2610.18174) is whether that motion does work or is a slowly decaying mode. A Jacobian-lens study (2609.01924) reports Huginn recomputes the answer from the re-injected input at each step instead of carrying it in the state. That's a strong prior that orbits are not computing. A direct causal test can settle it.

### Design

1. **C0 (CPU, today):** rerun the Exp 3 holonomy analysis with the corrected fitter on the saved traces. Pre-register what counts as Huginn having non-trivial transport.
2. **C1 rotation spectrum:** at the late-iteration state, compute the recurrent block's Jacobian with Jacobian-vector products (no full matrix needed). Extract the leading complex eigenpairs, i.e. the rotation planes and frequencies. This is the honest version of "holonomy": phase accumulated per recurrence step.
3. **C2 phase coding:** for tasks with cyclic structure (weekday arithmetic, month arithmetic, clock time, small modular sums), test whether the *phase* within the leading rotation planes decodes the answer better than amplitude does, and better than a probe on the input embedding.
4. **C3 causal phase intervention:** rotate the state within a plane by Δφ and check whether the output shifts as predicted (e.g. weekday +1). Controls: a rotation in a random plane of matched energy, and amplitude scaling.

- **Predictions:**
  - Orbits compute (a "clock in the loop", analogous to the clock algorithm found in grokked modular arithmetic): C2 phase beats amplitude and the input baseline, and C3 shifts outputs in the predicted direction.
  - Decaying mode: no phase coding, and interventions wash out within a few steps.
- **Why it's worth it:** cheap, mostly analysis, uses the project's geometric tooling for something it's good at, and either outcome answers a question the literature has posed.

---

## Programme D (deferred): Sheaf frustration as an error detector

Build a graph of related queries (paraphrases, entailments, contrapositives). Use probe-decoded beliefs at each node as local sections, and take the sheaf Laplacian's frustration as an inconsistency score. Test it against semantic entropy (Kuhn et al. 2023), SelfCheckGPT and plain truth probes for predicting errors.

Prior work exists: Huntsman et al. 2024 (2401.16713), "Gluing Local Contexts into Global Meaning" (2610.17117), and the EICS sheaf-inconsistency score. It's only worth doing if A–C leave time, and only if a read of those papers leaves a real gap.

---

## Programme E: Are self-reports evidence? (added 2026-12-20)

### Question
No experiment can establish phenomenal consciousness. What research can establish is narrower: whether a model's reports about its own states deserve any evidential weight, and which functional signatures that the leading theories require are actually present. Programme E is the evidential foundation for any further claim. Programme A asks whether trained introspection reads content; Programme E asks whether self-knowledge is *privileged*, meaning better than an outside observer could manage from the same inputs.

### Ladder
1. **E1 — privileged self-prediction.** Does a model predict properties of its own answers better than a generic observer can? First run behaviourally (E1a: Gemma-4-E2B on the Mac with MLX, self framing vs "a typical AI assistant" framing). Later with a real other-model observer, and with fine-tuning (following Binder et al. 2024).
2. **E2 — contrastive analysis.** Find information that shapes behaviour but can't be reported (the counterpart of subliminal perception), matched against information that can. Test for global-workspace "ignition": a sudden, all-or-nothing transition in which content is broadcast widely and persists, versus graded, local processing. Either outcome is informative.
3. **E3 — architecture contrast.** Run E1 and E2 on Huginn at several recurrence depths (links to Programme B), since recurrent processing theory predicts that recurrence matters.
4. **E4 — valence and preference consistency.** Do stated preferences survive reframing, and are the internal states behind them causally upstream of the reports?

### Limits, stated up front
Positive results would show *access*: information that is globally available and reportable. They would not show phenomenal experience. Results should be written as updates conditional on a theory, never as detection.

## Proposed sequence

| When | What | Where |
|---|---|---|
| Week 0 | Harness, protocol template, fitter fix + C0, reading | Mac (CPU) |
| Week 1 | A1 protocol → pilot (n=50) → full run | paulpc |
| Week 1–2 | C1–C2 analysis alongside A1 | paulpc (inference), Mac (analysis) |
| Week 2 | A2 transfer tests | paulpc |
| Week 2–3 | B (Huginn K sweep, then Ouro) | paulpc |
| Week 3 | C3 causal interventions; write-up of whatever survived red-team | paulpc |

Every step ends with a red-team pass and a plain-language summary before anything enters the lab log, README or paper.

---

## What I need from you

- **The GPU.** Wave 25 (Exp 104–106) is running on `paulpc` now (started 9:20 AM). I won't start GPU jobs while your runs are active. Tell me whether to pause new waves or interleave with them.
- **Dependencies.** `peft`, `bitsandbytes`, `accelerate` and `sklearn` are already in `E:\Qualia\.venv`. The only new download would be Ouro-1.4B/2.6B (~3–6 GB).
- **Where results live.** I'd suggest a new top-level `research/` tree (protocols, harness, runs). That keeps the new work separate from the waves until it has passed review.

---

## Sources

- Ferrara, *Open-Weight Masked Introspection* (2026): https://arxiv.org/abs/2608.20569
- Rivera, *Training Introspective Behavior* (2025/26): https://arxiv.org/abs/2511.21399
- *Introspection Fine-Tuning (IFT): Training Small LLMs to Introspect* (2026): https://arxiv.org/pdf/2607.14111
- Macar et al., *Mechanisms of Introspective Awareness* (2026): https://arxiv.org/abs/2603.21396
- *Latent Introspection: Models Can Detect Prior Concept Injections* (2026): https://arxiv.org/abs/2602.20031
- *A Closer Look at Language Model Introspection: Probing Information and Reporting* (2026): https://arxiv.org/abs/2611.15267
- *Can LLMs Introspect? A Reality Check* (2026): https://arxiv.org/pdf/2605.26242
- Song & Hu, *Language Models Fail to Introspect* (2025): https://arxiv.org/abs/2503.07513
- *Masked by Consensus: Disentangling Privileged Knowledge in LLM Correctness* (ACL 2026): https://arxiv.org/abs/2604.12373
- *Evaluating and Explaining LLM Introspection* (2026): https://arxiv.org/abs/2603.20276
- *Privileged Self-Access Matters for Introspection in AI* (2025): https://arxiv.org/abs/2508.14802
- Binder et al., *Looking Inward* (ICLR 2025): https://arxiv.org/abs/2410.13787
- *Latent Chain-of-Thought? Decoding the Depth-Recurrent Transformer* (2025): https://arxiv.org/abs/2507.02199
- *Looped Reasoning Finishes Earlier Than You Think* (2026): https://arxiv.org/abs/2610.18174
- *Looped Transformers under the Jacobian Lens* (2026): https://arxiv.org/abs/2609.01924
- *Two-Scale Latent Dynamics for Recurrent-Depth Transformers* (2025): https://arxiv.org/abs/2509.23314
- Looped-transformer introspection report (Jan 2026): https://arxiv.org/abs/2601.10242
- Ouro looped LMs: https://arxiv.org/abs/2510.25741
- *Auditing Question-Order Effects in LLMs with the QQ Equality* (2026): https://arxiv.org/pdf/2607.17219
- Huntsman et al., *Prospects for inconsistency detection using LLMs and sheaves* (2024): https://arxiv.org/abs/2401.16713
- *Gluing Local Contexts into Global Meaning* (2026): https://arxiv.org/pdf/2610.17117

Papers were identified through search; several were seen only as abstracts or snippets. Programme designs should be revised after reading them in full (Week 0).
