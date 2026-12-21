# Building the metacognition adapter: plan

*2026-12-20. Combines three subagent memos with my own judgement:*
- *[adapter-prior-art.md](adapter-prior-art.md): what has worked and failed;*
- *[adapter-mathematics.md](adapter-mathematics.md): definitions, objectives, dynamics, the big picture;*
- *[adapter-designs.md](adapter-designs.md): concrete architectures for our code and hardware.*

## 1. Where we start

**From our experiments:** a model's own confidence predicts its errors better than any outsider (E1e and E1e-r: AUROC about 0.81, beating outsiders by 0.12–0.22, replicated). Its *words* about itself don't carry that information (self-report about 0.5; partial ρ with confidence about 0). Training a reporter naively learns shortcuts (A1).

**From the literature:**
- The same gap appears everywhere: Orgad 2024, Song et al. 2025 "Language Models Fail to Introspect", Probe-SD 2026.
- Three things have worked:
  1. **distilling a probe into the verbal report** (Probe-SD: out-of-domain ECE 0.54 → 0.11);
  2. **training across many diverse cases and holding out whole categories** (Introspection Adapters: 59% on a held-out audit benchmark);
  3. **interventional training** (Tang et al. 2026). Reporters trained only on natural signals fall to chance when the signal is overwritten, because they read correlates. Training on overwritten values fixes much of that.
- Nobody has yet tested whether a confidence report *causally follows* the internal signal. That is our opening.

**The reframing that matters most** (maths memo §A1): in a deterministic model nothing is privileged in Shannon terms. An outsider with the weights could compute everything. "Privileged" therefore means *cheap for the model, expensive for anyone else*. That makes privilege measurable in compute (§6), and it is the version of the idea that could connect to physics.

## 2. Two goals, kept apart

| | **Gauge** (engineering) | **Native access** (science) |
|---|---|---|
| What | an external path carries the internal signal into the report: soft token, telemetry text, probe readback | the model's own report becomes causally dependent on its internal state, with no external wire |
| Success means | calibrated, deployable self-report | a faithful channel from state to speech, i.e. a higher-order state that is *about* the first-order one |
| Test | held-out families vs outsider; shuffled and ablated signal | **Faithfulness Index** on a *held-out intervention mechanism* |
| Expected | likely to work (Probe-SD, D5) | open; nobody has shown it for confidence |

Most of the literature blurs the two. The gauge is useful but not introspection: a thermometer wired to a speaker is not self-knowledge. Every result here will be labelled as one or the other.

## 3. The measures (computed for every arm)

All on **held-out task families**, cross-fitted, with item bootstrap within families.

- **Outsider score O(T):** a strong frozen difficulty model that reads only public information. It includes gpt-oss's own confidence and correctness on the item, answer length, question length and family. It answers "what is hard for an LLM".
- **Privileged Access Index:** ΔAUC and Δlog-loss from adding a signal to O. Training uses **residual boosting on O**, so the adapter can only gain from what O can't explain (maths B1).
- **Access fraction α = ΔLL(report) / ΔLL(internal signal):** the share of the privileged information that reaches speech. Today, α ≈ 0.
- **Self-specificity:** the same training on *gpt-oss's* labels (D3-other). Self minus other must be > 0.
- **Faithfulness Index FI = min(κ, 1/κ) · s:**
  - κ = interventional slope / observational slope;
  - s = specificity against nuisance interventions of matched size;
  - measured on an intervention mechanism *never used in training*.
  - Shortcut reporter → FI ≈ 0; confabulator → FI ≈ 0.
- **Collapse checks:** the spread of report probabilities (collapse if SD < 0.02), a constant base-rate baseline, and the fraction of object-level answers changed.
- **Beyond-z, PAI(c | z):** does the adapter carry anything beyond mean log-prob? If not, say so plainly.

## 4. Build stages

### M0: Wire vs no wire, crossed labels (Mac, Gemma E2B, about one overnight run). Protocol: `research/protocols/M0_confidence_wire.md`.
- **Arms:**
  - D5a: telemetry as text, zero-shot;
  - D3-self: LoRA on own labels;
  - D3-other: LoRA on gpt-oss's labels;
  - D1: a soft signal token plus LoRA.
- **D1's test-time controls:** shuffled signal and ablated signal.
- 3 seeds each; trained on 7 families, tested on 9 held-out ones, including 4 factual families that can't be recomputed.
- **What it decides:**
  1. Is the gauge installable and general?
  2. Does plain training create any self-specific knowledge (D3-self > D3-other)?
  3. Is free telemetry text already enough?

### M1: "Do you feel impaired?" Interventional training for native access (Mac). *My favourite new idea.*

**Paradigm.** Degrade the model *internally* and see whether it can tell:
- Gaussian noise of strength σ in the residual stream at mid layers, during both the answer and the report.
- Accuracy falls with σ, and the question text is identical.
- An outsider who reads the question is blind to σ by construction, as in C2.
- The ground truth is **re-measured** under each intervention: each item's correctness at that σ (maths B3).

**Training.** LoRA only, no wire. The target is the natural and noisy-condition correctness, with a Brier loss. Nuisance interventions of matched norm that don't hurt accuracy (late layers, or noise in directions orthogonal to the answer) must *not* move the report. This penalty is what kills the A1-style shortcut.

**Test on unseen families *and* unseen mechanisms:**
- attention-head ablation;
- low-bit weight quantisation;
- activation patching from an unrelated prompt;
- the real thing: items the model naturally gets wrong.

**Success:**
- FI ≥ 0.5 on held-out mechanisms;
- report-vs-accuracy slope > 0 at matched question;
- nuisance specificity ≥ 0.8;
- α > 0.25 on *natural* errors (does impairment training transfer to ordinary self-knowledge?).

**Why it matters.** A model that learns to sense its own impairment through mechanisms it was never trained on would show a general self-monitoring channel, not task-specific calibration.

**The control that keeps it honest.** Noise in the *report pass only* versus the *answer pass only*. The report must track the answer pass's damage, not merely be disturbed itself.

### M2: Scale and the crossed design (4090)
1. Replicate the M0/M1 winners on Qwen2.5-7B (PEFT; soft tokens via `inputs_embeds`).
2. **A trained diagonal advantage:** Qwen-7B and Gemma-3-27B (4-bit) each trained on its own and the other's labels.
3. **D2 probe-readback with a white-box outsider:** a probe on Gemma's states trained on another model's labels.
4. A size trend with Qwen3-32B.

### M3: Huginn's modal monitor (4090; depends on C2)
- If C2 shows depth-sensitive effort reports: decode hidden depth K from the modal coordinates of the recurrence (maths C2).
  - The clock: mode log-ratios.
  - Parity: the negative-real modes; test K = 8, 9, 64, 65.
  - Unfinishedness: the update-norm slope.
- Train a monitor and verbaliser on them, and an adaptive halting policy, so the report sits on the decision pathway (good regulator, maths B5).
- If C2 is null, M3 asks *why* the information doesn't reach the report when it's decodable.

### M4: Two hemispheres and ignition (later)
- gpt-oss actor → bridge → Gemma monitor.
- E2b: does broadcasting a self-signal through a nonlinear loop produce ignition, i.e. hysteresis? Only after M0–M1 show a wire carries information.

## 5. Rules carried over from what failed
- **Never filter out low-confidence examples**, which guarantees collapse (Cacioli 2026). Use Brier rather than log-score, and put the loss on report tokens only.
- **A DPO or contrastive stage with null interventions as negatives** to keep false alarms down (Macar 2026; Introspection Adapters).
- **Confound controls:** a factual-"No" control question; decoys with textual oddities; random injection layers.
- **Evaluate with an independent frozen probe.** Adapter training can teach a model to steer the signal it reports (Keenan 2026).
- Pre-register each stage, and write any positive result as "meets indicator X under theory Y", never as a consciousness claim.

## 6. The mathematics and the physics (speculative, but each item gives a number)

1. **Privilege in compute.** For outsiders of increasing size reading only the transcript (Qwen 0.5B → 1.5B → 7B → 32B), plot outsider AUROC against FLOPs. Find where it reaches the model's own signal.
   - This turns "privileged access" into a physical quantity: the extra computation an external system must spend to know what the system knows about itself cheaply.
   - **Conjecture:** consciousness-relevant access is exactly this kind of locally cheap, externally expensive self-information.
   - Runs on the 4090 with cached models.
2. **Faithfulness as a functor.** A faithful report preserves the *distinctions* between internal states (Yoneda-style: a state is fixed by its relations). Measure it as the fraction of probe-distinguishable state pairs that the reports also distinguish, plus the Gromov–Wasserstein distance between state and report similarity structures.
3. **Self-reference limits.** Lawvere's fixed-point theorem rules out exact deterministic self-prediction about behaviour that depends on the prediction. Probabilistic reports escape this through fixed points r* = P(correct | r*). Measurable: feed the report back into the answer and compute the reflective consistency gap |r − P(y | x, r)|.
4. **What the theories predict about the adapter:**
   - **Higher-order and global-workspace theories:** a faithful self-report channel is exactly what they care about. FI is the higher-order criterion, and broadcast plus hysteresis is the workspace criterion.
   - **IIT:** nothing changes; Φ belongs to the hardware.
   - **The unfolding argument:** our measures are identical for Huginn and its unrolled twin. So we are testing functionalist theories, and we should say so.
   - **Sheaf view:** a unified self-estimate is a global section. Do layerwise confidence probes "glue" (low sheaf-Laplacian energy), and does gluing predict FI? A fresh prediction; the old SheafMind evidence was invalid.
5. **A monitor as a slow mode.** In Huginn's damped spiral (|λ| ≈ 0.87), a self-model could live as a slow coordinate that tracks the fast dynamics; precision weighting makes confidence a variable the dynamics *use*. M3 tests the first half.

## 7. What success would mean, and what to do then
- If M1 passes on held-out mechanisms, it would be, to our knowledge, the first demonstration of a **faithful, general self-monitoring channel** that training text could not have taught.
- That is significant for safety (trustworthy "I'm not sure") and for the science, because it is an indicator property under higher-order theories.
- It also changes the ethics a little: such a model's self-reports start to be evidence. If M1 or M3 succeed, pause and write down what we'd want to know before scaling the self-report channel further (`Claude/if-metacognition-works.md`).

## 8. Order and timing
1. **M0 build:** about one day of code, one overnight run on the Mac.
2. **M1:** 2–3 days.
3. **M2:** on the 4090 after C2.
4. **M3:** after C2's result.
5. **The privilege-in-compute curve:** on the 4090 whenever it's idle; cheap, it reuses E1e items.
