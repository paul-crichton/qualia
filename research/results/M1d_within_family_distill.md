# M1d results: from the question alone, Qwen-7B cannot learn which items it will be unsure about

**Protocol:** `protocols/M1d_within_family_distill.md` (locked; M1c plus a within-family target and 4 epochs).
**Run:** `runs/M1d_distill/20261221-001804` (RTX 4090, 8 min).

## Result
**All three seeds collapsed** under the pre-registered rule: test SD(z) 0.08, 0.08 and 0.06 against the 0.25 threshold. The D1/D2 verdicts are therefore void. The untrained arm and the positive control reproduce M1c exactly:

| | AUROC |
|---|---|
| Untrained, clean | 0.659 |
| Confidence, clean | 0.784 |
| Confidence-drop damage control | 0.676 |

The decisive number is the training loss.
- The within-family target has variance 4 (SD 2), so a constant prediction would score MSE 4.
- Loss went from about 8.4 to 4.5–5.2, at or *above* the constant baseline after 4 epochs over 840 items.
- The LoRA found no question-level feature that predicts the model's within-family answer confidence, and settled on a constant.

## Reading
- **Taken with M1c:** almost all of the *prospectively learnable* structure in Qwen-7B's confidence is between task families. Once family is removed, which *item* the model will be unsure about can't be learned from the question by a rank-8 LoRA on the prospective prompt.
- **So the item-level self-information** (the part that beats every same-size outsider in P1/P1b) **is created during the answer computation itself.** It's not latent in how the model represents the question. That matches P1, where every question-only (predict) outsider was below self.
- **Consequence for the adapter plan:** a prospective "do I know this?" report can't be trained to carry item-level privilege. The report must come *after* (or be wired to) the answer computation, i.e. retrospective, or reading the answer pass's internal signal (D1 in M0). The prospective self-report programme should drop the item-level target.
- **Caveat:** a larger adapter, a probe on internal states, or more data might find question-level features that this LoRA didn't. This is a negative result for the recipe, which is suggestive, not a proof of absence.
