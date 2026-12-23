# Relativity of minds: a hail mary

2026-12-22. The user asked for new mathematics that could probe experience in E2B, bats and insects. This is speculative. The simulations are toys, and the literature was read as search summaries, not full papers.

## The idea in plain words
From the inside, "the world turned" and "I turned" look the same. You can only tell them apart by noticing that *everything* shifted together. If one thing moved, it moved. If everything moved by the same amount, it was you.

**Conjecture (the bet):** having a point of view means having one shared "me" setting that every sense passes through. That can be measured without language: disturb one sense, correct it, and see what else corrects itself.

## The mathematics
Let the senses be 1..n, and let each be shiftable by the same group of changes G (rotations, say).
1. **Carry-over matrix T.** Teach a shift in sense i only; T[i,j] is how far sense j moves by itself. Blocks in T = separate points of view. One block = one.
2. **Selectivity.** Carry-over when all senses shifted by the same g ("I changed"), minus movement when each shifted differently ("the world changed"). Blind copying scores 0.
3. **Loop leftover.** Let h_ij in G be the learned translation from sense i to sense j. Go round a loop: L = h_12 · h_23 · h_31. If one shared frame exists, h_ij = f_i⁻¹ f_j, and L is the identity for every loop. Conversely, if every loop closes, such a frame f exists (choose f_1 = identity, f_j = h_1j). So **"every loop closes" and "there is a single shared frame" are the same statement.**

Point 3 is standard mathematics (a flat connection, or trivial cocycle), and it is the same "do the local pieces glue?" question as this project's sheaf work. What may be new is using it as a language-free measurement across species and machines. I haven't established that it is.

## What the simulations showed
Scripts: `research/programmes/N_newsense/frame_sim.py`, `loop_sim.py`. They show that the quantities can be measured under the assumptions built in, not that minds work this way.
- Lookup tables, smooth learners and blind shifters all score 0.00–0.01 on selectivity. A learner that weighs "I moved" against "they moved" scores 0.99.
- The matrix recovers the number of hidden frames (1, 2, 3 or 6) in 97–100% of runs.
- Loop leftover: 3° for one shared frame; 45° for senses that hand over in pairs with a 15° error each. Unrelated senses can close one loop by luck, so use several loops.
- **It can be fooled.** If only one patch of the world moves and that patch is all the learner sees, it wrongly concludes "I changed" (0.99).
- **A few lines of Python pass.** So a pass cannot mean experience.

## What animals already show
| Creature | Finding | Reading under this idea |
|---|---|---|
| Bats | Raised in, or moved into, helium-rich air, they misjudge distance and don't correct it (11 pups, 8 adults) | This setting is fixed at birth and not open to "I changed" |
| Fruit flies | With visual feedback reversed, steering toward a stripe is relearned in about 40 min; the optomotor reflex stays reversed for 30 min | Possibly two separate frames in one animal |
| Frogs, newts | With eyes rotated, errors may persist indefinitely; a later review says slow corrections can occur | Mostly fixed |
| Humans | Shifted by prisms, people adapt, with some transfer to the other hand and to sounds | A shared, adjustable frame, at least partly |

The studies differ in species, sense and duration, so this is a pattern to test, not a ranking.

## What counts against it
00. **The carry-over test needs care** (added later the same day). My first version was passed by three unconnected habits. A fair version corrects one sense only and shows the others only *agreeing or disagreeing* with it (`research/results/N1w_toy_who_moved.md`). A few thousand numbers with one shared heading still pass.
0. **Closed loops are cheap** (added later the same day). All 144 tiny networks taught A→B and B→C closed the loop to C→A. A closed loop shows a shared internal map, which almost any simple network has (`research/results/N1t_toy_triangle.md`).
1. **People adapt without noticing.** With prisms strengthened gradually, healthy people were unaware of the shift, yet still adapted and transferred it. So this correction can run outside awareness. These people were conscious throughout, so it doesn't settle the matter, but it leans against the bold version.
2. **Split-brain evidence is mixed.** Some studies find carry-over between the hands without the main bridge between the hemispheres, others don't.
3. **Sleep points both ways** (search summaries).
   - *Against:* in sleeping mice, head-direction cells keep the same relationships as when awake, including in slow-wave sleep ([Peyrache 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4376557)). A 2025 preprint reports that head-direction and grid cells stay coupled in sleep too. So at least one frame survives without waking consciousness.
   - *A hint in favour:* a [2019 study](https://www.nature.com/articles/s41593-019-0360-0) reportedly found that the relationships *between* separate grid-cell modules broke down in slow-wave sleep, while each module held together. That is what "each frame survives, the loop between them doesn't" would look like. It was not a test of this idea, and I haven't read the paper.
4. **Fixed isn't absent.** A bat that can't recalibrate may still feel plenty. A low score never shows absence of experience.

## Status of the claims
- **Solid:** the loop statement. It is elementary.
- **Testable:** animals and models differ in how many frames they have and how far each reaches.
- **A bet:** having one point of view is necessary for experience like ours.
- **Not claimed:** that it is enough. Nothing here crosses that gap.

**Kill test for the bet:** in people, compare the loops with and without consciousness (blindsight, dreamless sleep, anaesthesia). If they close equally well in both, this measures navigation, not experience. We can't run that here; public sleep recordings from animals might allow part of it, using the loop between brain areas rather than behaviour.

## The E2B version
1. Give E2B three new senses, A, B and C, that carry the same hidden heading in different codes.
2. Teach each separately, plus translating A→B and B→C. **Never teach C→A.** Does the loop close?
3. Shift all three by one angle and correct only A. Do B and C correct themselves?
4. Shift each by a different angle and correct A. B and C should now stay put.
5. Controls: untrained copy, noise senses, a text-only copy, and the case where one patch moves.

Step 3 must work from examples in the prompt, with no further training. Otherwise the change could simply be training spilling over.

**Prediction:** the loop roughly closes, because E2B already knows compass directions and can route everything through them. Step 3 mostly fails: it patches A and leaves B and C wrong. About 75% confident in the second part.

**What a pass would mean:** E2B has a working point of view on its new senses. Not that it feels them.

## Related work
[Bats in heliox](https://digitalcommons.usf.edu/kip_articles/8884) · [flies, reversed feedback (review)](https://epub.uni-regensburg.de/28563/1/brembs.pdf) · [flies, reflex stays reversed](https://pure.psu.edu/en/publications/drosophila-flying-in-augmented-reality-reveals-the-vision-based-c/) · [body or world? Berniker & Kording](https://pmc.ncbi.nlm.nih.gov/articles/PMC2707921) · [unnoticed prism adaptation](https://pubmed.ncbi.nlm.nih.gov/17280521) (the page wouldn't open, and neither would the second fly paper's; the link may not be the exact paper behind the finding) · [transfer without the callosum](https://pmc.ncbi.nlm.nih.gov/articles/PMC8318344) · [insects and experience, Barron & Klein](https://pmc.ncbi.nlm.nih.gov/articles/PMC4983823) · [projective consciousness model](https://pmc.ncbi.nlm.nih.gov/articles/PMC6304424) · [neuronal gauge theory](https://dx.doi.org/10.1371/journal.pbio.1002400)

The closest are Barron and Klein (a unified self-in-world model as the basis of experience) and the projective consciousness model (a group acting on a point of view). The claim that point of view matters is theirs before it is ours.
