# Overnight 2026-12-20 → 21: what ran, what we learned

Every experiment below was pre-registered (protocol committed before data), analysed and committed with a results note in `research/results/`. Nothing was pushed.

## The one-paragraph version
A model's own answer confidence is the best self-information it has. It beats equal-sized outsiders and its own re-reading of the transcript, but a larger model that knows the domain matches it (P1/P1b/P1c). The model's *verbal* self-assessment doesn't use that confidence:
- not zero-shot, and not when told the number (T1);
- not when its internals are visibly damaged (M1a/M1b);
- not when the answer text is held fixed while its processing is disrupted (M1f).

Training can teach the verbal check to *reproduce* the confidence on new task families (M1e). That integration seems to run through the text, not through reading internal state (M1f). Training *with* interventions taught a coarse "something is wrong" alarm that transfers to an unseen kind of noise (M1g, replicated in M1h). But a sham perturbation that provably leaves the answer untouched triggers it three times as strongly: it is a **perturbation detector, not a damage detector** (M1h). **Contrastive training with shams fixes most of that (M1i):** the trained self-check now responds to unseen damage (−0.89) much more than to an unseen harmless perturbation (−0.41). That's a narrow pass of the pre-registered rule (ratio 0.46, upper bound 0.491 < 0.5), and the first self-report in the programme that discriminates damage from perturbation on held-out mechanisms with the answer text fixed. **It replicated (M1i-r)** with fresh seeds and draws: held-out damage −1.04, held-out sham −0.37, ratio 0.36 [0.34, 0.38]. **The position-matched sham (M1j) partly deflates it:** the same noise at the same prefix positions and layers, erased before it reaches the answer, still moves the self-check 60% as much as real damage at the held-out site (pre-registered J1 fails). It's mostly a detector of disturbance to the question-and-answer processing, only partly weighted by whether the answer changes. **Training on those erased decoys (M1l) cuts the held-out leakage from 60% to 42%** (primary passes), with the damage alarm intact. Partial consequence-sensitivity that transfers; not clean. **But it doesn't transfer to a new kind of damage (M1m):** under multiplicative damping, which hurts the answer more than noise does, the trained self-check barely moves (−0.46), less than the untrained model (−5.06). It learned the signature of additive noise, not damage. An engineered wire carrying the telemetry into the model works (M0 D1). Label-only training collapses, three times over (M0 D3, M0q prospective, M1d).

## Results, in order
| Run | Question | Answer |
|---|---|---|
| **P1** | How much outside compute matches a model's error-knowledge? | Self beats ≤ same-size outsiders; a ~3.5× larger verifier matches or beats it; no complementarity |
| **M1a** | Does untrained Qwen notice internal noise? | Confidence tracks the damage; speech doesn't. The "says impaired" pass was an artefact (all Yes/No answers collapse) |
| **C3** | Is Huginn's recurrence depth readable? | Only while the latent is still converging (K ≤ 8). No clock, no parity |
| **M1b** | Forced choice "clear vs impaired" | Never says impaired. Fails 91% under late noise and still says "clear" |
| **P1b** | Long-tail facts | Qwen's confidence on Unicode code points beat every outsider (0.93, exploratory) |
| **P1c** | Confirmatory, fresh code points | Half-replicates: beats every outsider up to 27B; Qwen3-32B matches |
| **T1** | Tell the model its confidence | Barely used (+0.009). An integration failure, not an access failure |
| **M0q** | LoRA on own vs other model's labels (Qwen) | Prospective collapses; retrospective +0.03, equally with other labels (generic) |
| **M1c** | Distil confidence into the prospective report | Fails: learned family priors |
| **M1d** | Same, within-family target | Collapses: the question alone doesn't predict item-level confidence |
| **M1e** | Distil confidence into the retrospective check | **Works:** 0.717 → 0.766 (confidence 0.784), beats label training |
| **M1f** | Answer text fixed, processing disrupted | Self-check ignores disruption (ρ = 0.003); text, not state |
| **M1g** | Interventional training, held-out mechanisms | Item-level fails; **exploratory: the alarm transfers to unseen late-layer noise** |
| **M0** (Mac) | Confidence wire into Gemma | D1 works (0.712; 0.53 shuffled/ablated; causal +0.53). Formal verdict false on a control clause; D3 collapsed |
| **M1i** | Contrastive training (damage + shams) | **All three rules pass:** held-out damage −0.89, trained sham −0.11, held-out sham −0.41 (ratio 0.46, narrow). The first damage-vs-perturbation discrimination |
| **M1i-r** | Replication of M1i (seeds 3–5, fresh draws) | **Replicates, wider margin:** ratio 0.36 [0.34, 0.38]; held-out damage −1.04 vs untrained +0.05 |
| **M1j** | Position-matched patched sham (answer provably unchanged) | **J1 fails:** patched sham 0.60 of real damage at the held-out site; passes at the trained site (0.09). M1i rules replicate a third time. Mostly perturbation, partly damage |
| **M1l** | Patched shams as training negatives | **L1 passes:** held-out patched sham 0.42 of damage (M1j: 0.60); alarm intact (−0.86). Post-answer held-out sham slips to 0.51 (secondary fails narrowly) |
| **M1m** | Held-out damage mechanism (damping) | **M1 fails:** trained −0.46 vs untrained −5.06 despite more answer damage. Mechanism-specific. Item-level grading appears for damping (ρ +0.44, exploratory) |
| **M1k** (Mac) | Gemma replication of M1i/M1j | **Fails** (2 of 3 seeds excluded; training damaged Gemma's answers). Untrained Gemma's report shifts down under damage on average, but item by item harmless shams scramble it nearly as often (correction added; the 'native consequence-sensitivity' reading is withdrawn) |
| **M1n** | Four damage types, leave one out | **Primary fails** (3 of 4 transfer; damping fails specificity, ablation fails transfer). Clean transfer between noise and steering, which are related; no grading of damage |
| **M1h** | Confirmatory alarm + sham | Late-noise alarm **replicates** (−0.69 vs untrained 0). A **zero-damage sham triggers it 3× more**: perturbation detector, not damage detector |

## Process notes
- **Pre-data amendments, each caught by a smoke test and logged:**
  - M1a: calibration grid extended (Qwen is far more robust than Gemma);
  - T1: output key collision;
  - M1h: the first sham (system-prompt noise) damaged the answer, so it moved to post-answer positions, which by causality can't touch it.
- **Post-hoc catches, logged as deviations or labelled exploratory:**
  - C3: the pre-registered "content covariate" leaked the label;
  - M1a: the formal R2 pass was an artefact;
  - M0: the formal collapse rule also excludes "always-No but informative" arms.
- **Recipe lessons for M1:**
  1. Outcome labels are mostly generic, because two models agree 69% of the time.
  2. Prospective reports can't learn item-level confidence; the information arises during answering.
  3. Within-family targets are needed.
  4. A trained report must be tested with the text fixed (M1f's design), or it may just be reading text.

## What I'd do next
1. **Train with patched shams as negatives (after M1j):** damage vs same-site patched shams in training, with held-out-site damage vs patch at test. Also a second held-out damage mechanism (attention-head ablation); then re-test item-level grading under contrastive training, add a forced-choice "is your thinking impaired?" readout, and replicate on Gemma.
2. **Fair re-test of M0's gauge:** a no-wire baseline that doesn't collapse (M1e's recipe ported to MLX), against D1.
3. **Combine D1 (wire) with M1f's fixed-text test:** does a wired report track item-level disruption when the text is fixed? That's the gauge vs native-access contrast in its cleanest form.
4. **P1 on idiosyncratic knowledge:** Qwen's code-point result suggests privilege tracks how idiosyncratic a model's knowledge is. Fine-tune a model on private facts, then test outsiders.
