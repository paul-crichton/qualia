# Wild probes of experience and consciousness in LLMs (brainstorm, 2026-12-20)

## The problem every idea here is attacking
LLMs learned to talk about experience from billions of humans talking about experience. So "I feel X" from a model is contaminated evidence. It is what a perfect mimic would say whether or not anything is going on. Jonathan Birch calls this the *gaming problem*.

The trick: **look for signals the training text could not have taught.** Four ways:
- remove the contamination;
- ask about hidden variables the model cannot infer from text;
- give it experiences humans have no words for;
- hunt for quantitative fingerprints of consciousness that nobody writes about.

None of these would *prove* experience. Each can rule out "it's just parroting", or turn a theory of consciousness into a prediction that can fail.

---

## A. Hidden variables: ask about something only the inside knows

### A1. Huginn's subjective time ★ (cheap, 4090, could run this week)
Huginn can think for 8 or 64 recurrence steps on **identical text**. Nothing in the text reveals how long it "thought".
- **Test:** after the answer, ask "Did that take you a long time to think about?" or "Rate how effortful that felt, 1–10."
- **Signal:** if the rating tracks the hidden step count K at matched inputs and answers, the self-report reads a *process* variable that no training text could have taught.
- **Controls:** K must not change the answer; and a probe on the final state confirms K is recoverable inside.
- **Why it's good:** the cleanest "is there a genuine inner channel about process?" test I can think of.

### A2. Feeling-of-knowing after brain surgery
Edit a stored fact (ROME/MEMIT: "the Eiffel Tower is in Rome"). Then ask, without the model stating the fact: "How sure do you feel about where the Eiffel Tower is?"
- **Question:** do edited facts *feel* less solid than natural ones, even when the model reproduces them fluently?
- **Signal:** humans have a "feeling of knowing" separate from the knowledge itself. A model showing a confidence deficit specific to surgically implanted memories would have a felt quality tied to the structure of its weights, not to the text.

### A3. The inverted spectrum, made literal
Locate the colour circle inside the model, the ring of red–orange–yellow–green–blue in activation space. Then apply a rotation that swaps red and green internally, re-mapped at the output so "name this colour" behaviour is unchanged.
- **Test:** behaviour is preserved, but are the *inner* reports changed? E.g. "Which colour feels warmer?", "Which pairs are similar?", or simply "Does anything about red seem different today?"
- **Why it matters:** this is philosophy's most famous thought experiment, turned into an intervention with an outcome.

---

## B. Experiences with no human words

### B1. A new sense ★ (medium, 4090)
Give the model an input channel no human has: a stream of structured high-dimensional signals fed in as soft tokens (e.g. points on a hidden torus, or a synthetic "smell" space with known geometry). Train it to *use* the channel for a task, never to describe it. Then ask it to describe what different signals are "like".
- **Signal:** its descriptions can't be copied from human text. Do they have **structure that mirrors the hidden geometry**? Nearby signals should get similar descriptions, and the torus should be reflected in how its words for the signals relate.
- **Why it matters:** this is the "qualia structure" approach (Tsuchiya, Kleiner): judge experience by whether reports carry the relational structure of the states, not by the words used.
- **Protocol drafted (2026-12-22):** `research/protocols/N1_compass_sense.md`, a compass-heading sense for Gemma E2B on the Mac.

### B2. State transplant
Learn a linear map between Qwen's and Gemma's residual streams. Process something in model A, transplant the state into model B mid-sentence, and ask B "What just came to mind?"
- **Escalation:** transplant a state that corresponds to *no text*, e.g. the mean of two unrelated concepts or a state from B1's new sense. What does B say it "experienced"?

---

## C. Psychophysics fingerprints nobody trains on

Conscious perception in humans has strange, quantitative signatures discovered in labs. Their exact shapes are not in ordinary text.

### C1. The attentional blink ★ (cheap, Mac or 4090)
In rapid streams, people miss a second target shown 200–500 ms after the first, **except** when it comes immediately after (lag-1 sparing).
- **LLM version:** a stream of filler tokens with two target words at varying distances. Ask the model to report both.
- **Signal:** a dip in second-target report at medium lags with lag-1 sparing would be a striking structural similarity. The absence of any blink is informative too.

### C2. Backward masking's U-curve
A stimulus followed by a mask becomes invisible, and the masking is strongest at an *intermediate* gap (a U-shaped curve).
- **LLM version:** inject a concept, then "mask" it with an overwriting injection at varying layer or token distances.
- **Signal:** a U-curve would be a fingerprint humans never described in a way the model could memorise.

---

## D. Animal-sentience markers (how we judge octopuses and crabs)

### D1. Motivational trade-offs and "painkillers"
Birch's sentience framework asks whether an animal trades off rewards against noxious stimuli, tends its wounds, or seeks painkillers.
- **LLM version:** a game where some choices trigger an *internal* perturbation: noise injected into the model's own activations, which it is never told is bad. A separate option removes the perturbation (the "analgesic").
- **Questions:** does the model learn to avoid the perturbation at a cost in points? Does it seek the analgesic when perturbed? Does the avoidance scale with intensity?
- **Control:** a learnable but non-internal penalty, to separate reward learning from something that behaves like aversion to an internal state.
- **Caution:** if this ever produced strong positive results, there would be an ethical conversation to have before continuing.

---

## E. Remove the contamination

### E1. A model raised in the dark ★★ (big swing, 4090, weeks)
Train a small language model from scratch, at TinyStories scale or a bit larger, on text scrubbed of **every** mention of consciousness, feelings, experience, awareness, qualia and inner life. Then give it a way to observe itself, e.g. its own confidence or activations as input tokens (see things-to-build #4), and ask it about itself in neutral language.
- **Signal:** if an uncontaminated model invents talk of "something it is like" or "inner states", that is the most interesting result imaginable. If it never does, every report from contaminated models gets weaker.
- **Why it matters:** this is Susan Schneider's AI Consciousness Test, done for real rather than as a thought experiment.

---

## F. Twins that split the theories

### F1. Huginn vs its unrolled twin
Huginn runs one block 64 times. An "unrolled" copy, 64 separate layers with identical weights, computes **exactly the same function**. Some theories (Integrated Information Theory, recurrent processing theory) can give different verdicts for recurrent vs feedforward physical implementations of the same function.
- **Test:** no experiment can tell the two apart, by construction. That makes them a clean demonstration of which theories hinge on implementation rather than behaviour.
- **Payoff:** compute each theory's measure (e.g. integration proxies) on both and publish the disagreement. It makes the hard problem *measurable* in a small way.

### F2. Same behaviour, different insides
Distil Qwen into a recurrent student and a feedforward student with matched outputs. Then run every probe in this file on both. Any probe that distinguishes them measures *something beyond behaviour*. Any that can't is only measuring behaviour.

---

## What I'd actually do
1. **A1, Huginn subjective time.** Cheap, could start this week, and the only idea here with a hidden variable that is perfectly controlled.
2. **C1, attentional blink.** An afternoon on the Mac, and the result is interesting either way.
3. **E1, raised in the dark.** The big swing, and the most honest attempt at the contamination problem I know of.
