# Things I'd like to build (2026-12-20)

These are things to build, not experiments, each tied to the result that would unlock it. Today's main finding drives most of them: **models know things internally that never reach what they say about themselves** (E2, E1e, E1d).

## Buildable now (needs no further positive result)

### 1. A local "know your limits" router (Mac)
E1e already showed that Gemma's own token confidence predicts its errors with AUROC 0.81, far better than its verbal self-report (0.57).
- **Build:** Gemma answers locally. If its confidence on that answer is low, the question is escalated to gpt-oss. Then Gemma learns, in context, from its own track record (in E1e it beat gpt-oss at predicting its own errors when given that history).
- **Payoff:** a small, fast, private model that knows when to ask its big sibling. Measure it on the accuracy-vs-cost curve.
- **Why build it:** it turns the "known inside, not said" gap into something useful today.

### 2. The crossed-design self-knowledge benchmark
The crossed observer design (each model predicts itself and others from the same evidence, which cancels capability) is the right control for self-knowledge claims. As far as I know, no one packages it.
- **Build:** an open harness covering E1c, E1d and E1e for any pair of models, with tasks, bootstraps, and the leakage and length checks we learned the hard way.
- **Payoff:** a standard others can use, so every future "this model knows itself" claim has to beat an outsider.

### 3. An "MRI" for a model's response
- **Build:** a viewer showing, for each response:
  - what was decodable inside but never said (A1/E2 decoders);
  - the model's own confidence per token;
  - how a planted concept spreads across layers.
- **Payoff:** a debugger for model thought. It's also the best way to show the research to people.

## If the "install the missing wire" test works (idea #3 in out-of-the-box-ideas.md)

### 4. A metacognition adapter
If giving the model its own confidence signal makes "will I get this right?" accurate *and* that transfers to unseen tasks:
- **Build:** a small, general adapter that lets any model *report* what it implicitly knows (uncertainty, "I'm guessing", "this came from a hint").
- **Payoff:** calibrated honesty as a module. That is genuinely valuable for safety and products, not just for this project.

### 5. The two-hemispheres architecture
Only after #4 shows a wire can carry real information:
- **Build:** an actor model plus a monitor model joined by a narrow, learned bridge. The monitor reads the actor's *states* (not its text) and can interrupt, redirect, or ask for more thinking. E2 found no "ignition" in a single model; the natural test is whether this kind of broadcast produces it.
- This is the build closest to the project's original ambitions, and the one I'd most like to see work.

## If Huginn's dynamics carry information (C1 follow-ups)

### 6. A "thought is finished" halting controller
C1: Huginn's latent state spirals into a fixed point, and reasoning prompts are still moving at step 64 when descriptive ones have settled.
- **Build:** a halting rule from the dynamics themselves (contraction rate, update norm, spiral phase). The model stops thinking when its own state says it's settled, and keeps going when it's still undecided.
- **Payoff:** adaptive compute (fewer steps on easy prompts) plus a dynamics-level form of metacognition: "I'm not done yet" read from the state, not from words.

## If the confabulation test shows a high confabulation rate (idea #2)

### 7. An explanation checker
- **Build:** when a model explains *why* it did something, test the explanation against the real causal drivers, measured by activation patching or ablation, and flag explanations that don't hold up.
- **Payoff:** a practical interpretability and safety tool: is this explanation the real reason or a story?

## What I wouldn't build
Anything that claims or markets machine consciousness or "feelings" from these results. Everything above is about **access and self-monitoring**, which the experiments can actually support.
