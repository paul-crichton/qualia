# What else could emerge from teaching an AI to observe itself?

*Qualia research foresight · 20 December 2026*

The Qualia project began with a question about consciousness. If something changes inside a language model, can the model recognize that change and tell us about it? In trying to measure what happens inside a model, we found ourselves working on a different problem. How much of the past does a system need to keep?

Imagine following five cups as someone shuffles them. To say where each cup ended up, you can either replay the entire shuffle or keep an accurate record of the current arrangement. The second approach uses the same amount of working memory after a million moves as it did after eight. The catch is that the record must survive every update.

In [Experiment 71](../../experiments/wave16_million_and_code_memory/results/exp71_72_wave16.json), two trained models each identified the final arrangement in all 32 random million-step trials. At the same length, both failed when the moves followed certain repetitive patterns. The contrast revealed something a perfect score on random sequences would have hidden. **A memory can be remarkably durable on one kind of history and unreliable on another.**

This is how a question about introspection led to an idea for saving context. It also suggests a way to look for the next useful discovery. Take an instrument built to observe a model, give the model access to what the instrument measures, and test whether that information helps it do something new.

## Three capabilities worth separating

**Cognition** solves the problem in front of the model. **Memory** carries selected consequences of past events forward. **Metacognition** monitors the computation and can influence what the system does next.

Consider a coding assistant changing a database field. It has to understand the requested change, remember which files have already been updated, and decide whether its assumptions about the remaining files still hold. Those are three different jobs. A good answer to the first question gives no guarantee about the other two.

```mermaid
flowchart TD
    A[Task] --> B[Reasoning]
    B --> C[Working memory]
    C --> B
    B --> D[Internal observer]
    C --> D
    D --> E[Predict what happens next]
    E --> F[Choose whether to check or revise]
    F --> B
    B --> G[Action]
```

The diagram describes a proposed system. The experiments have tested individual connections. The complete loop remains an engineering and scientific question.

## 1. Could one model pick up where another left off?

This is the experiment I would run alongside [Experiment 97 — The Internal Observer](experiment-97-internal-observer.md).

In [Experiment 93](../../experiments/wave21_frontier_ten/results/wave21b_consciousness_frontier.json), Qwen and Gemma processed the same 24 prompts. We compared which prompts each model treated as internally similar. Agreement between their rankings rose from 0.43 in early layers to 0.49 in the middle and 0.58 in later layers.

Think of two people drawing maps of the same city. One puts north at the top. The other follows the river. They can still agree that the station is closer to the library than to the airport. That agreement gives us a reason to try translating between the maps. It doesn't yet tell us how to find the library on the second map using coordinates from the first.

The practical test is a handoff. Let Qwen follow the first half of a program. Pass a small translated state to Gemma, which sees only the remaining instructions. Ask a question chosen after the handoff. Compare the result with a plain-language summary of the same size, an explicit table of variables, no handoff and a memory from the wrong run.

If the translation works on unfamiliar programs, a user might eventually carry working memory through a model upgrade. A large research model could also pass selected intermediate results to a smaller specialist. The decisive measurement is how much useful work survives the transfer per byte and per second spent translating.

## 2. Could prediction save computation?

In [Experiments 80, 85 and 86](../../experiments/wave20_geometric_metacognition/results), a learned observer predicted the next pattern of internal activity more accurately than a baseline that assumed the current pattern would persist. Prediction error fell by roughly 52%, 41% and 37% on the respective tests.

An obvious temptation is to skip layers whose output seems predictable. There is an important gap here. The experiments forecast how a summary of activity changes over **time**. Skipping computation requires predicting enough of the signal **across layers** for the rest of the model to continue correctly. A summary can look right while omitting the one detail that changes an answer.

A first test would run a proposed shortcut beside the full model without changing its output. Record when the two disagree, especially on rare words, numerical signs and negations. Enable the shortcut only after a separate reliability check predicts when it is safe to use. Count the time spent predicting, checking and falling back. A shortcut earns its place only if the whole system gets faster at matched quality.

## 3. Could a model learn when to stop and check?

A formulator might suspect that a cream will separate before identifying the incompatibility. The useful part of that intuition is the decision to investigate. An AI analogue might be a signal that prompts the system to look up an ingredient specification, verify a calculation or revisit a disputed assumption.

The strongest warning comes from [Experiment 96](../../experiments/wave21_frontier_ten/results/wave21b_consciousness_frontier.json). A combined monitor selected 15 arithmetic answers for review, ten of which were wrong. The second attempt fixed one error and spoiled three correct answers. In Experiment 86, ordinary confidence measures also ranked errors more reliably than geometry alone.

Those findings point toward a different design. Give the model a limited verification budget and a choice of tools. Let it send arithmetic to a calculator, code to a test suite and factual claims to a source. Compare the decisions with a simple policy that checks the least confident answers first. Score the final answers, including any correct ones lost along the way.

This gives “machine intuition” a testable meaning. **Does an internal signal identify a worthwhile check that ordinary confidence missed?**

## 4. Could several agents find the source of a disagreement?

In [Experiment 89](../../experiments/wave21_frontier_ten/results/wave21a_geometric_frontier.json), ten simulated agents exchanged information about orientation. A trip around a closed loop should return to the starting orientation. When it didn't, comparing several loops helped locate the faulty connection. The method identified the single corrupted connection in all 50 trials. With three corrupted connections, exact identification fell to 62%.

The natural application is a network of sensors. A more ambitious one is a team of scientific assistants. Suppose one estimates water solubility, another reports a partition coefficient and a third predicts what happens in an emulsion. Before treating their conclusions as contradictory, the system needs to establish whether they refer to the same chemical species, pH, temperature and units.

Start with quantities connected by explicit equations. Introduce one known error, such as a unit conversion, and ask the system to locate it. Compare with a straightforward constraint checker. Only then move to claims expressed in prose. Several agents can share the same mistaken assumption and remain perfectly consistent with one another.

## 5. Could memory support imagination?

A record of the present can become the starting point for several possible futures. Copy the state, change one decision in each copy and compare the consequences. The difficult part is keeping observed events, predictions and other people's beliefs separate.

[Experiment 77B](../../experiments/wave19_belief_sheaf_and_aliasing/results/wave19b_fair_rerun_e2b.json) began to address this distinction. On 16 paraphrased stories, the system with an extracted belief record answered nine character-belief questions correctly, compared with four for the model reading the text alone. In Experiment 91, asking what Alice believed Bob believed reduced the advantage to one additional correct answer in 16 stories.

A useful next test would give a novelist's assistant two alternate endings. In one, Alice tells Bob where a key is hidden. In the other, she keeps quiet. Ask the assistant to write the next scene from Bob's perspective in each version, then return to the original story. Measure whether information escapes from one branch into another. The same test could be adapted to planning software changes or comparing production schedules.

## 6. Could a frozen model acquire a lasting skill?

A personal assistant might remember a manufacturer's preferred formulation conventions or the reason a particular packaging combination was rejected. A stronger achievement would be applying the principle behind a correction to a new product.

The [coding rerun in Experiment 78B](../../experiments/wave19_belief_sheaf_and_aliasing/results/wave19b_fair_rerun_e2b.json) reached 87.5% after a 256-operation history when the system combined a compact record with familiar final instructions. [Experiment 90](../../experiments/wave21_frontier_ten/results/wave21a_geometric_frontier.json) exposed the boundary. Accuracy reached 95% on familiar endings and fell to 20% on unfamiliar combinations.

To test lasting learning, freeze the base model, give it corrections on one set of examples, and evaluate a different set after clearing the conversation. Compare searchable notes, a structured record and a trainable adapter. Track which old skills deteriorate as new ones arrive. Record precisely what changed so that recall, adapter training and generalization can be distinguished.

## 7. Could we build a diagnostic instrument for AI?

A practical offshoot of the project could be **SheafScope**, a proposed toolkit that records what changes inside a model while it works. It could help researchers locate the first point where a correct and incorrect run diverge, determine whether an assistant used its memory, or compare behaviour before and after fine-tuning.

| Signal | Diagnostic question | Essential control |
| --- | --- | --- |
| Change in active subspace | Where did two runs begin to diverge? | Match token positions and prompt length. |
| Prediction error | Was the next state unexpected? | Compare with ordinary token surprise. |
| Accumulated drift | Does the representation return after moves that cancel? | Test repeated and randomly mixed moves separately. |
| Memory sensitivity | Did the stored state affect the answer? | Compare correct, missing and exchanged memories. |
| Conflict across records | Which accounts disagree about a shared fact? | Verify time, scope and source before flagging an error. |

[Experiment 95](../../experiments/wave21_frontier_ten/results/wave21b_consciousness_frontier.json) illustrates why the labels on such a dashboard matter. An internal measurement separated prompts requesting truthful answers from prompts instructing the model to lie. The detector may have recognized the instruction itself. Calling that signal a lie detector would go beyond the evidence.

## 8. Could an idle model learn from replay?

The most speculative idea is a computational analogue of dreaming. During an offline period, a system could revisit earlier decisions, reconstruct conflicting memories, simulate alternatives and consolidate what helped. It could then return to the same task with an updated memory while the language model's weights remain frozen.

Compare replay with ordinary review, shuffled replay and an equal amount of additional practice. Reserve genuinely new problems for the following session. Count false memories and forgotten information alongside improvements. If replay helps, identify which part did the work. Rehearsal, error correction and discovering a reusable rule have different implications.

This is a proposal about offline learning. The metaphor of dreaming makes no claim about subjective experience.

## A proposed research programme

The numbering below reserves 97–106 for the internal-observer studies. These are proposals, not completed experiments.

| ID | Question | What would count as progress? |
| --- | --- | --- |
| 107 | Can prediction reduce transformer computation? | Lower end-to-end latency at matched accuracy, including fallback costs |
| 108 | Can Qwen transfer a useful state to Gemma? | Better performance than equal-size text and shuffled-state controls on new tasks |
| 109 | Can memory survive a model upgrade? | Preserved performance without replaying the original conversation |
| 110 | Can geometry expose overlooked errors? | More net corrections than confidence-based review at equal cost |
| 111 | Can agents localize inconsistent claims? | Accurate fault identification beyond a conventional constraint checker |
| 112 | Can an assistant keep alternate futures separate? | Correct branch-specific decisions without contaminating the original record |
| 113 | Can a frozen model acquire a transferable skill? | Better performance on new examples after context reset, with previous skills retained |
| 114 | Can diagnostics identify dispensable layers? | Predicted layer importance agrees with measured effects of removing layers |
| 115 | Does offline replay improve later reasoning? | Gains over equal-compute review without more false memories |
| 116 | Can a model discover its own useful memory representation? | Transfer to new tasks without hand-designed state labels or direct answer fields |

## Where I would start

I would start with **Experiment 108 alongside Experiment 97**. They ask complementary questions about access to information.

In Experiment 108, one model must recover something another model computed. In Experiment 97, a model must recover something that happened inside its own earlier computation. Both require a clear account of what information was available, who could access it and how it changed a decision.

The most revealing comparison may be a failure. If a second model can read a trace that the original model cannot use, we have learned something about the difference between storing information and having access to it. If the original model has an advantage, we can begin to identify what gives it that advantage.

That brings the project back to its starting point. We still do not know whether there is something it feels like to be a language model. We now have a more precise question to put to an experiment. **What can a system learn about its own activity that another system, given the same words, cannot?**
