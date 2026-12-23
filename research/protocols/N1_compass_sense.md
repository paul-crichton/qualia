# Protocol N1: Three new senses. Is there one point of view behind them?

**Status:** DRAFT 6, 2026-12-23. Not locked. Pilot 0 done (`research/results/N1_pilot0.md`); no trained copies yet. Replaces draft 1 (one sense; see git history).
**Model:** Gemma-4-E2B-it. **Machine:** proposed the 4090 in PyTorch, where the weights already are. Wait until the user says it is free.
**Idea:** the user's (new senses, from neural implants). The theory is in `Claude/relativity-of-minds.md`.

## 1. Question, and what it cannot answer
We give the model three senses it has never had. All three carry the same hidden heading, each in its own code. Then we ask:
1. **Loop:** if it learns A→B and B→C, does it know C→A?
2. **Impossible triangle:** given three links that cannot all be true from one viewpoint, does it bend them to fit, or learn each separately?
3. **Who moved?** When all three senses shift together and only A is corrected, do B and C correct themselves? And do they stay put when only A shifted?

**This does not test experience.** A short program can pass. A pass means the model has one working frame behind its new senses, and nothing more.

## 2. The senses
- **Heading** θ, whole degrees 0–359.
- **Signal** in sense s: g_s · (cos θ, sin θ), with g_s a **fixed random** projection scaled to a typical token's norm, added at a placeholder `<A>`, `<B>` or `<C>`. The g_s are independent and never trained, and are drawn afresh for each seed.
- **Held-out headings:** 40–69° and 220–249° never appear in training. All tests report them separately.
- LoRA rank 8. 30% of training items are ordinary questions with the model's own original answers.

## 3. Taught without words
If every sense were taught "you are facing north", the loop would close for free, because each sense would route through the same words. So links are taught as **matching**: "Here is an A signal. Which of these four B signals goes with it?" The options are signals at random angles, one of them right. No direction word appears.

| Copy (3 seeds each) | Matching taught | Then taught |
|---|---|---|
| **LINKED** | A→B, B→C | words, on **A only**: "Which way are you facing: north, east, south or west?" |
| **UNLINKED** | A→A, B→B, C→C (same amount) | the same words, on A only |
| **POSSIBLE** | A→B, B→C, C→A, consistent | – |
| **IMPOSSIBLE** | A→B, B→C, C→A, with 120° left over round the loop | – |
| **SEPARATE** | the same three links, 120° included, but over **six** senses (A→B, C→D, E→F), so none is shared | – |

While words are taught, the links stay in the mix so they aren't forgotten. The loop (T1) is read before any words.

SEPARATE shows whether the model has room for three unrelated links. The 120° is put on one link, chosen at random per seed.

## 4. Tests
Every choice is scored by `n1_score.py` as a **displacement**: how many degrees the answer sits from the target, by maximum likelihood.

### T1. Loop (LINKED)
Untaught: C→A, A→C and the reverses B→A, C→B. **Leftover** is the displacement of C→A. UNLINKED gives the floor.

### T2. Impossible triangle
One viewpoint cannot satisfy all three links, so the least bad answer is to be about 40° wrong on each. Separate links can all be learned perfectly.
- **Bend** = mean displacement toward closing ÷ 40°. 1 = shared out; 0 = separate.
- **Read at the end of long training,** at least 20 times the steps its POSSIBLE twin needs to reach 85%, and reported as a full curve. In toy networks nearly every one bends early and then splits (`research/results/N1t_toy_triangle.md`), so an early bend counts for nothing.
- Counts only if SEPARATE reaches 85% in the same time. Otherwise the model may simply lack room.
- **Lasting:** the last step with bend above 0.5, divided by POSSIBLE's steps to 85%. Toy networks ranged from 0 to 37.
- **Learning cost:** steps to 85% on taught links, IMPOSSIBLE ÷ POSSIBLE.

### T3. Meaning spreads
After words are taught on A only, ask the same question with B or C. LINKED should beat UNLINKED.

### T4. Who moved? (LINKED)
Signals shift by 90°. The copy then gets brief further training of two kinds, mixed:
- **Right headings for A alone.** These items are *identical* in ALL and ONE.
- **Matching items A→B and B→C, with no headings.** They show whether A still agrees with B.

**B and C are never shown with a right heading.** Afterwards each is asked for its heading alone.

| Condition | What shifts by 90° | What the matching items show | Right response for B, C |
|---|---|---|---|
| **ALL** | A, B and C | A, B and C still agree | shift too |
| **ONE** | A only | A no longer agrees with B | stay put |
| **NONE** | nothing | all agree | stay put |

- **Selectivity** = (B, C displacement in ALL − in ONE) ÷ 90°. Blind copying scores 0.
- **A must reach 90° ± 20° in both ALL and ONE,** or the correction didn't take and there is no verdict.
- **B and C must first name headings at ≥ 0.70.** If teaching words on A alone doesn't achieve that (T3), words are taught on all three before the shift, and this is reported.
- **A must have been corrected for a long time before reading.** B and C lag far behind A, so an early reading misses real sharing. Use at least 20 times the steps A needs, and report the whole curve.
- **Save LINKED copies twice:** when links first reach 85%, and at the end of long training. T4's verdict comes from the late copy; the early one shows the trend.
- **B and C separately.** In toys the correction fades along the chain (A, then B, then C). Report both.
- Tested on toy networks (`N1w_toy_who_moved.md`, `N1i_imperfect_learners.md` in `research/results/`). Three unconnected habits and a general network never passed or came close. **But networks that do share a heading often fall short after brief training or with noisy senses. So a pass is evidence; a failure is not evidence against sharing.**

### Secondary and exploratory
- **Loss:** remove A's signal. Does it lean on B and C, say "can't tell", or make a direction up?
- **Shape:** "Describe what this signal is like", for 24 headings, before any words are taught. Do nearby headings get similar descriptions?
- **Where is it?** Fit a heading decoder on hidden states for A, test it on B and C. If one shared code appears, at which layer?

## 5. Gates
| Gate | Requirement |
|---|---|
| **G1** fair in text | *Untrained* Gemma, with text gauges ("A reads 137°"), scores ≥ 0.70 on the naming question (chance 0.25) |
| ~~**G2**~~ | Tested the in-prompt version of T4. Failed in Pilot 0, so that version was dropped. No longer applies |
| **G3** links learned | LINKED and POSSIBLE ≥ 85% on taught links at held-out headings; shuffled signals ≤ 35% |
| **G4** no collapse | ordinary questions ≥ 90% of original accuracy; no option position chosen > 60% |
| **G5** answers mean something | fitted sharpness ≥ 1 wherever a displacement is used; otherwise "no information" |

## 6. Rules (95% intervals, resampling items within each seed; every seed must agree)
| Test | Verdict |
|---|---|
| **R1 loop** (shows shared matching, not one viewpoint) | accuracy on C→A: lower > 0.50 **and** leftover within ±30°, in every seed: **closes**; upper < 0.35: **does not**; else partial |
| **R2 triangle** (primary) | bend *at the end of long training*, with SEPARATE ≥ 85%: lower > 0.5 and all seeds > 0.5: **one frame**; upper < 0.25 and all seeds < 0.35: **separate links**; else mixed |
| **R3 meaning** | naming accuracy on B, C, LINKED − UNLINKED: lower > 0.15 |
| **R4 who moved** (primary) | selectivity: same cut-offs as R2: **moves only when it should** / **no selective carry-over** / mixed. If mixed, but the lower end and every seed are > 0.15: **partial selective carry-over**, meaning something is shared but private habits also remain. A pass also needs B and C to land within 45° of the *right* answer when ALL shifted. "No selective carry-over" is reported as *not found*, never as *no shared heading* |

"One point of view" needs R2 *one frame* **and** R4 *moves only when it should*.

**Scoring was tested on simulated models before any data** (60 runs per case, 3 seeds, 240 items per link):
- One shared frame, separate links, true viewpoints and patchers were all labelled correctly in 60 of 60.
- Links with random 25° errors and no frame were never called one frame.
- A blind shifter was never called a point of view.
- Random answers were always stopped by G5.
- A half-way case was called one frame in 5 of 60, so a bend near the cut-off should be read with care.

## 7. Order of work
1. **Pilot 0, no training:** G1 and G2 in text. Wording may be adjusted here only.
2. **Pilot 1, one LINKED seed:** choose LoRA layers, rate and steps from **taught** links alone. Untaught tests are not looked at. This gives the real run time.
3. ~~Toy test of T4.~~ Done.
4. ~~Rehearse the full run and analysis~~ (`n1_run.py`, `n1_analyse.py`) on tiny networks with known answers. Done: all verdicts matched how the networks were built (`research/results/N1_rehearsal.md`).
5. **Lock**, then the 15 trained copies.

If matching can't be learned at all, the senses are too foreign for this model. Stop and report that.

## 8. Predictions, written before data
- **G2 fails (60%).** Applying a correction from examples is hard for a small model even in text.
- **R1 closes (60%).** Composing two links is the kind of thing a shared direction code gives cheaply.
- **R2 separate links (75%), mixed (20%), one frame (5%).** Revised after the toy networks (was 35/50/15).
- **R3 yes (65%).**
- **R4 moves only when it should (30%), partial (30%), no selective carry-over (30%), other (10%).** Revised after N1i (was 45/–/30/25), since even toys that share a heading often fall short. E2B already has one idea of compass direction, and routing all three senses through it may be the easiest thing to learn.

*Change from draft 2's reasoning:* I had written that choosing to bend would be telling. The toy networks show it is only telling if it lasts.

## 9. Limits
- One small model. The copies share a starting point, so seeds aren't independent minds.
- Bending could reflect limited capacity (rank 8) rather than a viewpoint. If R2 comes out *one frame*, repeat at rank 32.
- The senses are received, not acted on. If this works, N2 should let the model turn and feel all three change.
- Heading is a concept Gemma already has. A follow-up should use a quantity with no familiar name.
- The animal comparison is a motivation. No animal has done this test.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
| 2026-12-23 | Details fixed by the code: SEPARATE carries the same 120°; links stay in the mix while words are taught; naming headings within 10° of a boundary between two words are left out | Needed to write the script; none was specified before | Before any trained copy |
| 2026-12-23 | T4 read late, on a long-trained copy; "partial" verdict added; a failure no longer counts against sharing | Toys with a shared heading scored only 0.5–0.6 after brief training (`N1i`) | Before any trained copy |
| 2026-12-22 | T4 redesigned: only A gets right headings; B and C appear only in matching items | In the draft design every toy network passed, including three unconnected habits | Before any trained copy |
| 2026-12-22 | Bend read after long training, not at the first 85%; SEPARATE copy added; R1 downgraded to a check | Toy networks nearly all bend early and then split, and all close the loop | Before any trained copy |
| 2026-12-22 | Naming question changed from "which way is north?" to "which way are you facing?" | Pilot 0: the first needs a mental rotation E2B can't do at once (28–32%, chance 25%) | After Pilot 0, before any training |
| 2026-12-22 | T4a dropped, T4b primary | G2 failed, as the protocol sets out | After Pilot 0, before any training |
| 2026-12-22 | R4 guard: opposite answers can't count as a correction | Pilot 0 gave a false selectivity of 1.8 this way | After Pilot 0, before any training |
| 2026-12-22 | G1 not met in degrees (0.53, needed 0.70); proposed to rely on G3 for the trained copies | Trained copies learn the four names from the signal, so they don't need degree arithmetic. With gauges in words E2B reads them back 0.89–1.00. **Agreed by the user, 2026-12-22** | After Pilot 0, before any training |
| 2026-12-22 | Draft 2: three senses, links taught without words, impossible triangle, ALL/ONE control. Dropped the one-sense twist, the untaught-uses battery and intrusion | The loop test needs several senses; teaching words on every sense would close it trivially | Before any data |
