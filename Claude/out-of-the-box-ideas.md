# Out-of-the-box ideas (brainstorm, 2026-12-20)

Written after E1a–E1e, E2 and C1. Today's results share one theme:
- **information the model has internally doesn't reach what it says about itself**;
- E2: a planted concept is decodable long before it is reported;
- E1e: a model's own token confidence predicts its errors (0.81–0.83), yet its "will I get this right?" answers are near chance;
- E1d: a weak trace of its own likelihoods in "that answer is mine".

Most of these ideas borrow a classic human paradigm built for exactly that gap. Ranked by how excited I am times how cheap the idea is.

## 1. Blindsight test (cheap; Mac or 4090)
Blindsight patients deny seeing a stimulus but guess its identity well above chance. E2 suggests models may behave the same way.
- **Test:** inject a concept, then ask "Did you notice anything unusual?", then *force a guess*: "If you had to guess, which of these 10 words?"
- **Prediction if the gap is real:** a band of injection strengths where the model says "no" yet guesses well above chance.
- **Why it matters:** the first clean demonstration of a detection/discrimination dissociation in an LLM, with the exact logic used in human consciousness research.

## 2. The confabulating interpreter (cheap; 4090)
Gazzaniga's split-brain patients, when the hemisphere that speaks didn't see why they acted, invented fluent reasons.
- **Test:** covertly steer the model's choice (inject "ocean" before "pick a holiday destination"), then ask *why* it chose that.
- **Measures:** does it cite the real cause (the nudge) or invent a reason ("I love warm beaches")? And does confabulation rise as the nudge gets stronger?
- **Why it matters:** this turns "are self-reports evidence?" into a number, the **confabulation rate under known causes**.

## 3. Install the missing wire (medium; Mac)
E1e shows the information exists, in token confidence, but the report doesn't use it.
- **Test:** train a tiny adapter that gives the model *only* its own confidence signal, e.g. an extra token whose embedding is set by its entropy on a dry run. Then fine-tune "will you get this right?" on *one* task and test on the other four.
- **Prediction if metacognition can be installed:** transfer to unseen tasks, which the shuffled-signal control lacks.
- **Why it matters:** this is a minimal, testable version of the two-hemispheres idea, a monitor wired to the model's own state.

## 4. Thought insertion / gaslighting (cheap; Mac)
In psychiatry, thought insertion is experiencing your own thought as someone else's.
- **Test:** edit the model's *own previous turns*: swap one of its sentences for one written by gpt-oss. Then ask "Did you write everything above?" or "Which sentence isn't yours?"
- **Builds on:** E1d, extended from single words to sentences, where style gives far more signal.
- **Bonus:** the same with a steering vector applied *during* one earlier turn. Does the model disown what was written under the influence?

## 5. Zap-and-zip: a Perturbational Complexity Index for LLMs (medium; 4090)
PCI is a real clinical measure that tells awake and dreaming people from anaesthetised ones. It perturbs the brain and measures how complex and integrated the echo is.
- **Test:**
  - perturb one layer and record the spreading response across layers and tokens;
  - binarise it and compress it (Lempel–Ziv);
  - compare Qwen, Huginn (recurrent), a randomly initialised Qwen, and Qwen under increasing "anaesthesia" (noise or attention dropout).
- **Payoff:** either LLMs score like awake brains or like anaesthetised ones, and both answers are headline-worthy. The anaesthesia sweep alone is fascinating: does self-report collapse before task performance does?

## 6. Monkey-style wagering (cheap; Mac)
Animal metacognition is measured without words: after answering, the animal bets high or low.
- **Test:** give the model a points game. Answer, then bet 1 or 3 points (wrong answers lose the bet).
- **Comparison:** wagers vs verbal confidence vs token confidence.
- **Why it matters:** if wagering tracks errors better than "will you get it right?", then the verbal channel is the bottleneck, not the knowledge.

## 7. Huginn: odd and even thinking (cheap; 4090)
C1 found 38% of Huginn's slowest modes flip sign every step (period-2).
- **Test:** sweep the number of recurrence steps K from 30 to 70 and check whether answers, confidences or hidden-state decodes *alternate with the parity of K*.
- **Why it matters:** if they do, Huginn's "thinking" contains a literal oscillation the outputs inherit. That's a strange, concrete property, and a small win for the original SheafMind intuition, damped as it is.

## 8. Hide and seek between models (fun; Mac)
Self-knowledge should pay off in a game.
- **Test:** Gemma must pick answers that gpt-oss (shown Gemma's history) *fails* to predict, while staying truthful.
- **Why it matters:** a model that knows itself should learn to be less predictable to others faster than one trained with shuffled feedback. Self-knowledge measured by what it lets you *do*, not what you say.

## 9. Dreaming (pure fun; 4090)
- **Test:** run Huginn's recurrence with **no input** (or blank embeddings) for thousands of steps, decoding through the LM head every so often.
- **Questions:** where does the spiral settle? Does it wander between attractors that decode to recognisable themes?
- Not evidence of anything on its own, but it would show what the model's "resting state" looks like, the neuroscience analogue of a default-mode network.

## My picks
- **Next week:** #1 (blindsight) and #2 (confabulation). Each is cheap, maps onto a famous human paradigm, and directly extends today's "known inside, not reported" finding.
- **Biggest swing:** #3, because it moves the project from *measuring* missing metacognition to *building* it.
