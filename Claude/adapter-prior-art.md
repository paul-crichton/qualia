# Prior art for the metacognition adapter

*Literature review by a subagent, 2026-12-20, for `Claude/metacognition-adapter-plan.md`. Lightly edited.*

**Verification:** [V] = read this session (abstract or full text); [M] = from memory, details not re-checked. **Check every arXiv id on arxiv.org before citing anything in a paper**, especially the 2026 preprints.

## (a) What worked

**Calibration and verbalised confidence**
- **Lin, Hilton & Evans 2022** (2205.14334) [M]: GPT-3 fine-tuned to state verbal probabilities stays reasonably calibrated under moderate shift. The targets were empirical accuracy, not an internal signal.
- **Kadavath et al. 2022, P(IK)** (2207.05221) [V]:
  - discrimination partly transfers across tasks;
  - calibration doesn't transfer;
  - it may learn question difficulty rather than self-knowledge.
- **Tian et al. 2023** (2305.14975) [M]: for RLHF models, stated confidence is often better calibrated than token probabilities.
- **RLCR, Damani … Andreas 2025** (2507.16806) [V]: reward = correctness + Brier. Improves out-of-domain calibration; correctness-only RL collapses confidence to about 1.0.
- **Probe-SD, Xi et al. 2026** (2609.33290) [V]: the closest working "distil the internal signal into the verbal report".
  - The pre-answer linear probe beats stated confidence by a wide margin (Qwen3-14B TriviaQA AUROC 0.948 vs 0.825).
  - Overwriting stated confidence in traces with the probe score, then SFT: out-of-domain ECE 0.542 → 0.113, AUROC 0.715 → 0.783.
  - The probe target beats self-consistency and empirical-accuracy targets.
  - Ranking transfers; the probability scale doesn't.
- **Kapoor et al. 2024** (2406.08391) [M]: about 1k graded fine-tuning examples beat frozen probes.

**Introspection**
- **Binder et al. 2024, Looking Inward** (2410.13787) [M]: self-prediction beats cross-prediction on simple properties only.
- **Plunkett et al. 2025** (2505.17120) [V]: GPT-4o reports fine-tuned-in attribute weights, and explanation training generalises. This may be cached self-knowledge rather than a live readout.
- **Ji-An et al. 2025** (2505.13763) [V]: in-context neurofeedback. Models can report and steer only a low-dimensional "metacognitive space" (high-variance, interpretable directions).
- **Introspection Adapters, Shenoy … Lindsey, Marks, Wang 2026** (2604.16812) [V]: one LoRA trained across hundreds of fine-tuned Llama-70B variants.
  - Held-out AuditBench: 59% vs 53% (black-box) vs 44% (activation oracles).
  - Diversity is key: 1 → 7 categories took verbalisation from 20.5% to 64.4%.
  - Scales with size (0.6B 37.7% → 14B 77.3%); rank-1 single layer keeps 69%; DPO after SFT helps out of distribution.
  - Failures: false positives, and base-model behaviours verbalised only 8–10% of the time.
- **Macar … Lindsey 2026, Mechanisms of Introspective Awareness** (2603.21396) [V]:
  - injection detection in Gemma3-27B is a distributed two-stage circuit, not a single direction (R² 0.62 vs 0.31 for the mean-difference direction);
  - DPO drives false positives to about 0%, SFT doesn't;
  - a learned bias vector gave +75% on held-out concepts; ablating refusal took detection from 10.8% to 63.8%.
- **Hahami et al. 2026, IFT** (2607.14111) [V]: confound-free tasks (localise the injected sentence; compare strengths). Llama-1B localisation 9.6% → 60.6%; untrained strength comparison improves; random-layer injection is key.
- **Tang, Mueller … Atkinson 2026, Interventional Training Reduces Causal Bypass** (2610.38911) [V]: **the key paper**.
  - SFT reporters track natural signals but drop to chance when the signal is overwritten at run time (they read correlates).
  - A joint loss on natural plus overwritten values, with a KL anchor, fixes much of this, especially out of distribution.
  - No transfer to held-out layers or neuron indices.

**Probes vs outputs**
- SAPLMA (Azaria & Mitchell 2304.13734) [M].
- Semantic-entropy probes generalise better than accuracy probes (Kossen 2406.15927) [M].
- Early exit from hidden-state probes (Zhang 2504.05419) [M].
- Forecasters' probes beat their stated forecasts and predict 84% of shift direction even when the CoT hides it (Sarfati 2607.08046) [V, abstract].

## (b) What failed

- **Probes don't transfer across datasets** (Orgad et al. 2410.02707) [V].
- **CCS finds salient features, not knowledge** (Burns 2212.03827; Farquhar 2312.10029) [M].
- **"Language Models Fail to Introspect"** (Song, Hu & Mahowald 2503.07513) [V]: no privileged self-access zero-shot across 21 models.
- **Concept-injection yes/no is confounded:**
  - the Yes-shift correlates r = 0.999 with a factual-No control (Hahami 2512.12411) [V];
  - typos and caps trigger the same affirmations, and removing one prompt line dropped them from 39% to 2% (Eleos review) [V];
  - access is content-agnostic, and much apparent detection is inference from the prompt (Lederman & Mahowald 2603.05414) [V];
  - an open Qwen ≤7B replication found about zero (not peer-reviewed).
- **Calibration training collapses:**
  - pre-registered Gemma 3 4B study: confidence SFT collapsed to a constant 95% (AUROC 0.554 → 0.509); the rescue gave a two-bin classifier (Cacioli 2604.24070) [V];
  - calibration-only RL hacks the reward unless answer tokens are masked; Brier is more robust than log-score (2607.04332) [V];
  - bolted-on monitors collapse to constants and get ignored (Xie 2604.11914) [V].
- **Reporters fail on unseen layers and indices** (Tang) [V].
- **Unfaithful CoT:**
  - Turpin 2305.04388 [M];
  - Lanham 2307.13702 [M];
  - Chen 2505.05410 [M]: hints mentioned about 25–39% of the time.
- **Sycophancy:** "Are you sure?" flips answers (Laban 2311.08596) [V].
- **Activation oracles can win by reconstructing the text** (2606.02609) [V]. 2607.23379 was **withdrawn**; don't cite it.

## (c) Closest prior art to "feed the signal back and train the report"

1. **Probe-SD** and Cacioli's probe-targeted LoRA (Zenodo 10.5281/zenodo.20436841, unread). Training-time distillation only; neither tests causal dependence afterwards.
2. **Tang et al.** interventional training. Low-level signals only, not metacognitive variables.
3. **Activation readback:**
   - SelfIE (2403.10949) [M];
   - Patchscopes (2401.06102) [M];
   - LatentQA (2412.08686) [M];
   - Activation Oracles (Karvonen 2512.15674) [V]. The text-inversion confound is open.
4. **Introspection Adapters:** learned behaviours, not run-time state.
5. **Inference-time feedback:**
   - Theron 2026 (2611.31228, verify the id) [V, abstract]: a low-confidence tag raises error correction up to 38.5% but costs 22.8 points on correct work;
   - SeaKR (2406.19215) [M];
   - Self-RAG (2310.11511) [M].
6. **Ji-An neurofeedback.**

**Architecture:** shared workspace (Goyal 2103.01197) and global workspace (VanRullen & Kanai 2012.10390) [M] don't target self-report. **Monitors help only on the decision pathway** (Xie) [V].

**Safety counterpoint:** models given feedback learn to evade latent monitors; a rank-1 LoRA drove the monitors' true-positive rate to 4% (Keenan 2609.36490) [V].

## (d) Gaps we can fill

1. **No interventional test of confidence reporting.** Steer the confidence features and see whether the verbal report follows.
2. **No transfer across signal types** (confidence → injection → effort/depth).
3. **Small models (2–20B)** are the open, mostly failing regime.
4. **Outsider-model baselines are rare;** ours are strong.
5. **Reports on the decision pathway**, with the cost to correct work measured.

## (e) Design lessons

1. **Train on overwritten signals as well as natural ones** (plus a KL anchor). Make tracking of overwritten values the headline metric.
2. **Continuous target, Brier score, the full label range** (never filter out low-confidence examples), and mask answer tokens. Always report output spread, a shuffled-target control and a base-rate baseline.
3. **Diverse signal categories with whole categories held out;** a DPO/contrastive stage with null directions as negatives; random injection layers.
4. **Confound-free tasks:** localisation, strength comparison, numeric reports; factual-No and textual-aberration controls; third-person and priming controls.
5. **A small adapter (rank 1–16) on accessible, mid-layer, high-variance directions,** with the report on the decision pathway. Evaluate with an **independent frozen probe**, since the adapter could learn to steer the signal it reports.
