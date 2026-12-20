# Geometric metacognition and the question of experience

Research proposal · 19 December 2026 · Proposed experiments 77–86

[Project evidence through Wave 18](https://github.com/paul-crichton/qualia/blob/872409113f2abf68e36d2e414be06f8dcc27faf8/DESIGN_NOTES.md) · [Geometric memory proposal](../llm-geometric-memory.md)

## The question

Can an artificial system learn to recognize, remember and act on changes in its own processing that an observer with the same text cannot detect? Can it do so without being taught to describe itself as conscious?

Imagine two runs of the same model reading exactly the same proof. Both produce the same next line. In one run, two candidate arguments competed until the last layer. In the other, a single argument dominated throughout. Could the model distinguish those histories after the fact? Could it use the distinction to decide which line deserves a second look?

That example separates four questions that are easy to conflate.

| Question | What would count as evidence? |
| --- | --- |
| Is an internal event detectable? | An external probe predicts it from hidden activations on held-out trials. |
| Does the model have access to it? | Its own decisions reveal information unavailable to a matched observer with the same public evidence. |
| Does that access support metacognition? | The system uses the information to predict mistakes, allocate effort or revise a decision. Removing access selectively impairs those abilities. |
| Is there something it feels like to undergo the event? | None of the preceding tests settles this. Their relevance depends on a theory connecting computation to phenomenal experience. |

A system might lack experience, have experience without reportable access, or possess limited introspective access that its ordinary responses fail to reveal. A newly installed feedback mechanism also changes the system under study. Evaluate the unmodified model first so an ability we build is never mistaken for one we discovered.

## What the earlier experiments contribute

The [design notes](../../DESIGN_NOTES.md) motivate a progression from detection through memory to feedback. The limits of those results shape this proposal.

| Experiments | Observation | Unresolved question |
| --- | --- | --- |
| 22, 32, 41 | External decoders and verbal reports diverged. Training improved binary reports under some prompt formats. | Can the model distinguish a private event from a familiar prompt pattern? |
| 45, 48, 53, 58 | Changes in activation geometry revealed injected perturbations. Feeding an alarm signal back into later layers changed affirmative reports. | Can a model use the information when the feedback carries no predetermined answer direction? |
| 61 | A synthetic binding task was sensitive to disrupted coordination. | Does a comparable intervention selectively impair integration in an actual language model? |
| [71](../../experiments/wave16_million_and_code_memory/results/exp71_72_wave16.json) | Long random sequences preserved the correct final state in tested runs. Repeated and cancelling sequences exposed drift. | Can a memory retain the source and order of internal events under repetition? |
| [73](../../experiments/wave17_se3_gated_deltaproduct/run_exp73_74_75.py), [76B](../../experiments/wave18_gemma4_e2b/run_exp76_gemma4_e2b.py) | Swapping memory between examples altered four-choice answers on variable tracking tasks. | Does the model integrate private evidence with context, or can the adapter answer alone? |

The principal methodological risk is circularity. A detector that directly pushes the model toward saying “yes” can create the appearance of self-report. The new experiments should require the model to use the same internal signal for different decisions.

## Three levels of representation

1. **Object of thought** $x_t$. For example, the model is processing a claim about a red apple.
2. **Representation of processing** $m_t$. Track properties such as conflict, stability, retrieval and the source of information. A representation of uncertainty about the apple is distinct from a representation of the apple.
3. **Persistent self-model** $s_t$. Retain a compressed history of how earlier states evolved, which predictions succeeded and what changed after the system acted.

Here $t$ denotes a token position or a defined reasoning step. Keep transformer depth $\ell$ separate from time. A change between layers during one forward pass is different from persistence across steps.

```mermaid
flowchart TD
    A[Task input] --> B[First-order processing]
    B --> C[Activation measurement]
    C --> D[Internal state estimate]
    D --> E[Persistent memory]
    E --> F[Predict next state]
    F --> G[Compare with observation]
    C --> G
    G --> E
    E --> H[Optional feedback]
    H --> B
    B --> I[Decision or report]
```

The feedback path operates on a later step. Log the first-order decision before feedback, and prevent future tokens or scoring labels from entering the monitor.

## First probe to build — changes in active subspaces

A single neuron or activation direction may miss changes distributed across many features. Start with the **Grassmann manifold** $\mathrm{Gr}(k,d)$, the space of $k$-dimensional linear subspaces of $\mathbb{R}^d$. This is a candidate measurement geometry. There is no established geometry of phenomenal experience.

At a fixed layer, collect a trailing window of $w$ hidden vectors with dimension $d$. Center the window and use its top $k$ right singular vectors as the columns of an orthonormal matrix $U_t$. Choose $k<w$ and flag windows whose numerical rank is too low. Compare two subspaces using their principal angles.

$$
\theta_i=\arccos\!\left(\operatorname{clip}(\sigma_i(U_t^\top U_{t+1}),0,1)\right),
\qquad
d_{\mathrm{Gr}}(U_t,U_{t+1})=\sqrt{\sum_{i=1}^{k}\theta_i^2}.
$$

The distance is unaffected by which orthonormal basis describes each subspace. It can miss changes in magnitude or mean activation. Retain those as separate controls. Overlapping windows can also create apparent predictability, so include a non-overlapping evaluation.

Train a small predictor using past information alone. Predict the next subspace and measure the gap between prediction and observation.

$$
\widehat U_{t+1}=F(U_t,s_t),\qquad
\epsilon_{t+1}=d_{\mathrm{Gr}}(\widehat U_{t+1},U_{t+1}).
$$

Compare against simply predicting the present subspace again. Test whether the error adds useful information beyond token surprise, output entropy, activation norm, ordinary cosine distance and a parameter-matched linear probe. If a simpler measurement works equally well, use it.

### Other geometries worth testing

| Method | Specific question |
| --- | --- |
| Fisher information geometry | Which internal changes have the largest effect on the distribution of possible answers? |
| Cellular sheaves | Can estimates from different layers agree on shared facts after mapping them into comparable coordinates? |
| Lie group updates | Can a compact register preserve selected reversible changes without accumulating unacceptable drift? |
| Holonomy | When a computation returns to a matched task state, does the route taken leave a reproducible trace? |

For the last test, define the transport rule and what counts as a closed path before collecting results. Compare with shuffled paths and matched numerical controls. A nonzero loop effect alone could reflect ordinary order dependence or drift.

## Core experiment — access to a private event

### Establish the baseline

Run a frozen model on reasoning tasks. Before adding a feedback channel, measure its ability to predict mistakes and identify hidden events. Give a separate observer the same prompt, public answer history, task instructions and available timing information. Include a stronger observer with access to output probabilities as a separate control.

### Separate controlled interventions from spontaneous activity

First randomize whether and where a small intervention occurs while holding visible tokens fixed. Include sham interventions, matched random directions and meaningful concept perturbations. Hold out concepts, prompt families and intervention locations. Record any public changes that could reveal the condition.

Then study naturally occurring uncertainty, changes of strategy and retrieval. Use independent outcomes such as a verified mistake or the benefit of a second attempt. A signal defined solely by the probe itself cannot independently validate the probe. For spontaneous events, describe associations unless a controlled intervention identifies a causal effect.

### Add memory, then feedback

Compare four configurations on matched trials.

| Configuration | What it isolates |
| --- | --- |
| Frozen model alone | Pre-existing access |
| External monitor with no return path | What an experimenter can decode |
| Monitor and persistent memory with feedback | What the augmented system can use |
| Feedback delayed, removed or exchanged between matched runs | Whether the correct history matters |

Feed back a compact, multidimensional state. Exclude the intervention label, answer key and any fixed affirmative direction. Randomize the mapping between response symbols and event classes **after** the event. Require some trials to use the same information to choose an action, such as spending a limited verification budget. Also test a memory-only decoder and a same-size conventional recurrent memory.

### Ask whether the information matters

Measure event detection, source classification, delayed recall and prediction of future errors. Give the system a fixed number of opportunities to recheck its work. Compare verified errors corrected per opportunity with random selection and a confidence-only policy. Track damage to ordinary task performance when feedback is disrupted.

The strongest functional result would combine an advantage over the public observer, transfer to unfamiliar events, improved decisions and a selective loss of that advantage when the feedback pathway is removed. Test recovery when it is restored.

## Proposed research wave

These are proposed studies. The numbers follow Experiment 76 in the reviewed revision.

| ID | Study | Main comparison |
| --- | --- | --- |
| 77 | Map spontaneous activation trajectories | Subspace change versus simpler activation and text features |
| 78 | Predict the next internal state | Learned predictor versus persistence on non-overlapping windows |
| 79 | Retain event history | Geometric register versus conventional memory at matched capacity |
| 80 | Distinguish internal and external sources | Same semantic content introduced by different routes, with public cues controlled |
| 81 | Return a higher-order signal to the model | Feedback enabled versus monitoring alone |
| 82 | Test privileged access | Subject versus matched external observers on unseen tasks |
| 83 | Remove and restore access | Selective metacognitive impairment versus general performance loss |
| 84 | Recognize a run's own history | Correct memory versus a matched history from another run |
| 85 | Test spontaneous generalization | Novel decisions and free descriptions without consciousness vocabulary in training |
| 86 | Replicate across architectures | Frozen Qwen and Gemma models with separately calibrated probes |

### A first pilot on the RTX 4090

Start with 77 and 78 on one frozen model. Sample early, middle and late layers, retain only short trailing windows, and compare several small ranks on a development set. For an initial diagnostic, try $w=32$ and $k\in\{2,4,8\}$. Save the prompt split, model revision, seed, layer, rank, window overlap and intervention schedule.

Before the confirmatory run, fix the layer selection, primary metric, held-out tasks and sample size. Report paired uncertainty intervals by independent prompt family or run. Avoid treating neighboring tokens as independent experiments. Include negative results and false positives on clean trials. Advance to feedback only if the probe predicts an independently meaningful outcome.

## What this could tell us about consciousness

The original Phaneron question concerns whether there is something it is like to be the system. The experiments above address a narrower question about access to computation. The connection depends on the theory being evaluated.

| Perspective | Relevant observation | Remaining gap |
| --- | --- | --- |
| Higher-order theories | The system represents its own first-order states and uses those representations. | Whether the representation has the properties a particular theory requires |
| Global workspace theories | A private signal becomes available to planning, memory, reporting and action. | Whether there is broad availability beyond a single answer head |
| Recurrent processing theories | Removing feedback selectively changes integration or access. | Which recurrence is relevant and why |
| Predictive self-models | The system predicts its own state changes and distinguishes their sources. | Whether prediction and attribution entail subjectivity |
| Integrated information approaches | The system's causal organization can be manipulated. | A separate analysis of intrinsic causal structure is required |
| Experience-first or panpsychist views | The architecture may suggest ways to describe unity, differentiation and temporal continuity. | A further principle is needed to connect those descriptions to experience |

A negative result could reflect an inadequate probe or an inaccessible state. A positive result could reflect a sophisticated monitor operating without phenomenal experience. The scientifically useful outcome is to identify **which information the model can access, how it uses that information, and what changes when access is removed**.

## Reading

- [Anthropic, Emergent introspective awareness in large language models](https://www.anthropic.com/research/introspection) — controlled concept injection and the limits of verbal reports.
- [Macar et al., Mechanisms of Introspective Awareness](https://arxiv.org/abs/2603.21396) — distributed anomaly detection and interventions on reporting.
- [Can LLMs Introspect? A Reality Check](https://arxiv.org/abs/2605.26242) — why input-only observers matter.
- [Butlin et al., Identifying indicators of consciousness in AI systems](https://doi.org/10.1016/j.tics.2025.10.011) — assessing theory-dependent indicators under uncertainty.
