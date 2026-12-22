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
