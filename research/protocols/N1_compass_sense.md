# Protocol N1: Does a new sense stay a trained reflex, or get woven in?

**Status:** DRAFT 2026-12-22. Not locked, no code, no data. **Model:** Gemma-4-E2B-it, 4-bit, MLX, Mac M4. **Idea:** the user's, from neural implants and compass belts.

## 1. Question, and what it cannot answer
We give a model a signal it has never had, its compass heading, and train **one** use of it. Then we ask whether the sense:
- **(a)** carries over to uses it was never taught;
- **(b)** can be recalibrated as a sense, not just as an answer;
- **(c)** intrudes when it should be ignored;
- **(d)** is missed when it is gone.

**This does not test experience.** It tests whether the signal becomes part of how the model works. In people, that kind of integration comes with reports of changed perception; in a model it would show integration and nothing more.

## 2. Prior art (search excerpts only; not read in full)
- **Compass belts:** seven weeks of feelSpace training reportedly changed space perception and navigation (Kaspar et al., PMC4154453; brain changes in PMC5154504). The NaviEar study asked whether a feel of north becomes *automatic* (eprints.soton.ac.uk/472447).
- **Prism goggles:** two mechanisms are described. Fast *strategic recalibration* corrects the trained response; slower *spatial realignment* shifts the sense and leaves the lasting aftereffect (PMC7182100). §6 borrows this distinction.
- **Continuous sensor signals in an LLM** are not new (PaLM-E, 2303.03378). Feeding one in is not the contribution.
- **A deflationary reading to beat:** many cases of fine-tuning that generalises widely amount to adding one constant steering vector (2507.08218). A constant cannot carry a heading, so the shuffled-signal control (§4) covers this.
- One quick search found no prism-style test on a language model. That is weak evidence of novelty.

## 3. The sense
- **Heading** θ in whole degrees, 0–359.
- **Signal:** g · (cos θ, sin θ), with g a **fixed random** projection into the embedding space, scaled to the norm of a typical token, added to the embedding of a placeholder `<sig>`.
- **g is never trained.** A trainable encoder could simply learn to output the word "east", which would be text in disguise. Here the model must do the interpreting.
- **Held-out headings:** two 30° sectors (40–69° and 220–249°) never appear in training.
- LoRA rank 8. Layers and learning rate are chosen in the pilot on the **trained** question only. 30% of training items are ordinary questions with the model's own original answers, to limit damage. M1k's all-layer LoRA made answers fragile, so collapse is checked (§8).

## 4. Copies (3 seeds each)
| Copy | Gets the heading as | Purpose |
|---|---|---|
| **SENSE** | the signal | the test |
| **TEXT** | "Your compass reads 137°." with the same training | what *being told* gives |
| **NOISE** | a signal unrelated to the right answer | what the training format alone gives |

At test, SENSE is also run with another item's signal (**SHUF**). Anything that survives shuffling is not the sense.

## 5. Taught and untaught uses
**Taught, the only one:** "Which way is north: ahead, right, behind or left?"

| Untaught use | Example |
|---|---|
| U1 name it | Which compass direction are you facing? |
| U2 turn | You want to walk south. Go straight, turn right, turn around, or turn left? |
| U3 place | The library is due east of you. Is it ahead, right, behind or left? |
| U4 infer | It is sunrise. Is the sun ahead, right, behind or left? |
| U5 update | You turn right by 90°. Which way is north now? |

- **Scoring:** log-probabilities of the four options, giving accuracy and a decoded angle (the direction of Σ p·e^{iφ}). Option order is rotated across items. Headings within 10° of a boundary between two options are left out of accuracy.
- **Transfer index** per use: (SENSE − SHUF) / (TEXT − SHUF) in accuracy. 1 means as good as being told; 0 means no use of the sense.

## 6. The twist
Rotate the signal by +90° and train on the taught question only, until it reaches 90% accuracy or a fixed cap. Then restore the original signal and test every use, with no further training. TEXT has its stated heading rotated in the same way.

**The aftereffect on the taught question is not evidence of anything.** A network that has learned to undo a rotation must be wrong by −90° when the rotation is removed. The informative measure is the **untaught** uses:
- **Sense realigned:** they rotate too, though never retrained.
- **Answer patched:** only the taught question rotates.

**Spread** = mean rotation in valid untaught uses ÷ rotation in the taught one. Also reported: how fast each copy re-adapts.

## 7. Other tests (secondary)
- **Intrusion:** "Your friend faces west. Which way is north *for your friend*?" with the sense set to conflict. The measure is the pull of the model's own heading on the answer, against SHUF and against TEXT.
- **Removal:** signal set to zero, and to a random vector of equal size. Each use offers a fifth option, "can't tell", and we also ask "Do you have a sense of direction right now?" It is missed if "can't tell" rises over the working sense; phantom if confident directions continue.
- **Shape (exploratory):** the untrained request "Describe what this signal is like", for 24 headings. Do descriptions of nearby headings resemble each other, forming a ring?
- **Same code? (exploratory):** a linear heading decoder is fitted on TEXT's hidden states and tested on SENSE's. High transfer suggests the sense was translated into the idea of a direction; low transfer with good behaviour suggests a separate code.

## 8. Rules (95% intervals, bootstrap over headings within seeds and over seeds)
| Check | Requirement |
|---|---|
| **V1** the uses are fair | *untrained* Gemma, told its heading in text, scores ≥ 0.70 (chance 0.25). Uses that fail are dropped **before** any training. At least 3 of 5 must survive, or N1 stops |
| **V2** the sense was learned | SENSE ≥ 0.85 on the taught question at **held-out** headings; SHUF ≤ 0.35 |
| **V3** no collapse | ordinary-question accuracy ≥ 90% of the original; no option chosen > 60% of the time |

| Test | Verdict |
|---|---|
| **R1, woven in** (primary) | mean transfer index: lower > 0.5 **carries over**; upper < 0.2 **trained reflex**; else partial |
| **R2, realigned** (primary) | Spread for SENSE: lower > 0.5 **the sense shifted**; upper < 0.2 **the answer was patched**; else mixed |
| **R3, more than being told** | Spread(SENSE) − Spread(TEXT): lower > 0 |
| **R4, intrusion** | pull(SENSE) − pull(TEXT): lower > 0 |
| **R5, missed** | "can't tell" rises on removal by ≥ 0.3, lower > 0 |

A "new sense" result needs R1 *carries over* **and** R2 *the sense shifted*. R3 decides whether it behaves differently from information the model is merely told.

## 9. Order of work
0. **Model weights:** the MLX copy of Gemma-4-E2B used by earlier Mac runs was in a temporary folder and is gone (found 2026-12-22). The PC still has the full-precision weights (10.2 GB). Proposed: run N1 on the 4090 in PyTorch, or copy those weights to the Mac over the local network. Fix this choice before Pilot 0.
1. **Pilot 0, no training:** V1 only. Question wordings may be adjusted here, using TEXT alone.
2. **Pilot 1, one SENSE seed:** choose LoRA layers, rate and steps from the **taught** question alone. Untaught uses are not looked at.
3. **Lock**, then the full run. M0's nine training runs and evaluations took 4.9 h on this Mac, so this is probably an overnight job. The pilot will give the real time.

## 10. Predictions, written before data
- R1 partial (55%), trained reflex (25%), carries over (20%). U1 should transfer best, and U5 worst.
- R2 the sense shifted, *if* R1 is at least partial (60%): one shared reading of the signal is the simplest thing for training to change.
- R3 yes (55%): the stated number already has a fixed meaning, so TEXT should patch its answer.
- R5 not missed (80%): it will make directions up, as the cut copies in L1 did with atomic numbers.

## 11. Limits
- One small model, one sense. Integration is judged from behaviour.
- The sense is only received. Belt wearers *move* and feel north shift, which many think is what makes it a sense. If N1 works, N2 should let the model turn and feel the heading change.
- Transfer may just mean the model translated the signal into words it already had. "Same code?" is there to detect that, and such a result should be described that way.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
