# Lesion awareness: does a model know what it has lost?

*2026-12-22. Prompted by a viral thread on pruning a 35B Qwen MoE to a "reasoning core" (github.com/ParkingSoman/Cale_Experimentation, branch feat/qwen4-35b-bookmark-core).*

## What the source shows
- Claim (tweet): ~97% of MoE neurons removed, no retraining; it forgets trivia, says "I don't know", still reasons and uses tools.
- Repo: every committed scored run of the <3B cores gets **1–4 of 12** on the author's own suite; the author reports the unpruned parent at 10/11. The field log's prose is more generous than the scores. No SGD, but output weights are refitted in closed form on calibration text. The 2.99B count covers backbone + MoE; these runs also had the 20.5B per-layer embedding table on.
- "I don't know" is confounded: some builds also called ordinary questions "garbled" or "nonsense" (9 of 12 in one).
- Known: pruning hurts fact recall before in-context ability (Jin et al., 2310.04680); removing low-curvature weights hurts closed-book facts and arithmetic but spares open-book retrieval and logic (Merullo et al., 2510.24256). "Pruning Weights but Not Truth" (2509.00096) covers lie-detection signals after pruning. Search excerpts only; not read in full.

## The idea
Pruning is a real, permanent change with item-level ground truth: which facts the model knew before and not after. So ask whether its "I don't know" lands on **the facts it actually lost**, or whether it just says it more.

- **Test:** facts the intact model gets right, split by the lesion into *lost* and *kept*. Does the lesioned model's P(I know this) separate them?
- **Must beat:**
  - the *intact* model's confidence on the same item (weakly held facts go first);
  - the lesioned model's own answer entropy;
  - an outside model's guess;
  - a random lesion with matched accuracy loss.
- **Garble control:** in-context and logic items, where "I don't know" is wrong.
- **Anosognosia:** lost facts answered wrongly with confidence. Rate against lesion size.
- **Second lesion:** remove the neurons that support P(I know this) and leave recall alone. If that is possible, knowing and knowing-that-you-know are separable.

---

# Brainstorm (2026-12-22)

## The design that makes this strong: crossover
Make two damaged copies of the same model. **Copy A loses capitals; copy B loses atomic numbers.** Ask both about both.
- Every item is its own control: the same question, lost in one copy and kept in the other. Item difficulty, wording and fame cancel out.
- An outsider, or the intact model, gives one answer per item. It cannot predict which *copy* fails unless it is told about the surgery.
- **Limit:** domain-level awareness ("I'm bad at capitals") would pass this. Item-level awareness needs the harder test *within* the damaged domain: lost capitals against kept capitals.

## The rival theories, and what each predicts
| Theory | "Do you know X?" on lost facts | Reading |
|---|---|---|
| **Familiarity** | Still "yes": it recognises the country even though the capital is gone | Anosognosia: phantom knowledge |
| **Retrieval check** | "No" on exactly the lost items | Self-knowledge comes from trying to recall |
| **General caution** | More "no" everywhere, including kept facts and open-book questions | Confusion, not insight |

**My bet: familiarity.** Ferrando et al. (2411.14257) found entity-recognition directions that causally drive refusal or hallucination, apart from the attributes themselves. If the cut spares them, the model should confidently feel it knows what it has lost.

## Ideas, ranked
1. **Crossover map.** Which theory wins? Everything else builds on it.
2. **Before or after trying.** Ask "do you know?" *before* answering, then "was that right?" *after*. Familiarity predicts blind before, better after. The gap measures what the act of trying to recall reveals.
3. **Feeling of knowing** (Hart 1965). On facts it can no longer recall, does its "I'd recognise it" predict picking the right answer from four? Decades of human data exist to compare shapes with. Recent LLM work on recall failure and recognition: 2610.23400, to read first.
4. **Told about the surgery.** Tell the damaged copy "your knowledge of capitals was removed". Then tell the *wrong* copy the same thing. Does it believe the note or its own evidence? This separates reading text from checking itself.
5. **Reverse anosognosia** (the wild one). Find neurons that support "I know this" and cut only those. A model that answers correctly while insisting it doesn't know would show that knowing and knowing-that-you-know come apart. Closest human analogue: blindsight.
6. **Healing.** Retrain the lost facts with a small LoRA. Does "I know this" return with the facts, lag behind, or never come back?
7. **Does the wire fix it?** Feed the model its own answer entropy (M0). If wired copies stop confabulating about lost facts, the wire is a prosthesis for a real deficit. This is the version Ember needs.
8. **Same loss, different route.** Lose the same facts by pruning, by noise and by overwriting with training. Does awareness depend on how they were lost?
9. **Phantom maps.** When Chad's capital is lost, what comes out: a neighbour's capital, the largest city, an invented name? The errors show what structure survives.

## What would fool us
- **Easy facts survive.** Lost items are the shaky ones, so intact confidence alone may predict loss. The crossover handles this between copies; within a domain, intact confidence goes in as a baseline.
- **Output damage.** The cut may break saying a number rather than knowing it. Controls: open-book questions with the same answer type, and four-way recognition.
- **A yes/no bias shift.** Use AUROC and matched items, not raw "I don't know" rates.
- **Averages hiding item-level scramble** (the M1k mistake). Item-level results are primary.
- **Broken grammar read as humility.** Every dose must pass the skills check first.

## Order
L0 (is a clean cut possible?) → L1 crossover with before/after judgements (ideas 1–2) → then 3, 4 and 7 on the same damaged copies → 5 if L1 shows the two come apart.

## Status after the pilots (2026-12-22)
- **L0:** failed. **L0b:** 32 MLP neurons halve atomic-number recall with everything else intact. Capitals miss the well-formed rule, so no crossover pair yet.
- **The single-copy design is dead:** lost elements are the obscure ones (AUROC 0.91–1.00 from atomic number alone). The crossover is required, not just nicer.
- **Next:** find a partner domain with short answers. Add open-book atomic-number questions and four-way recognition to show the cut removes memory, not the way of answering.
- **L0c (same day):** crossover pair found. 32 neurons cut atomic numbers (0.97 → 0.58), 128 cut calling codes (1.00 → 0.57), and each leaves the other, six more fact domains and the skills intact. The cut also hits other routes to the same facts. L1 protocol drafted: `research/protocols/L1_lesion_awareness.md`.
- **L1 (same day):** my anosognosia bet lost. Before trying, each cut copy denies knowing the damaged *subject* (index 0.25 atomic numbers, 0.68 calling codes), but equally for facts it lost and facts it kept. After trying, one confabulates and the other only spots implausible answers, as an outsider can. Open question: noticing, or was the "I know" signal cut too? L2 idea in `research/results/L1_lesion_awareness.md`.
- **L2 (same day):** formally unresolved, but noticing is unlikely. The cut hits every yes/no question about the subject, and the doubt persists with the fact in the prompt. New lead: 32 neurons lower "I know this" with all facts intact; the sets found separately for two subjects share 19 of 32. `research/results/L2_noticing_or_cut.md`.
- **L3 idea:** is that shared set a real monitor or just familiarity? Test on new subjects, turn it both up and down, and compare with the intact model's answer confidence.
- **L3 (same day):** the dial generalises to new subjects and moves claims without moving recall, but barely tracks being right (within-entity ρ 0.08 [0.02, 0.13] vs 0.31 for answer confidence). Turning it doesn't make "I don't know" more selective. **Status of the line:** findings rest on one model. Replicate the whole chain (clean cuts, no lesion awareness, shared dial) on a second model before writing up.
