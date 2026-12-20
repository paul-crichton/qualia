# Assessment of ChatGPT's `ChatGPT/qualia/foresight.md` (2026-12-20)

**Overall:** the best-reasoned planning document in the repo, but it rests on results that didn't survive review, and most of its ten proposals drift away from the project's question.

## Good
- Its caution is real: everything is labelled as a proposal, each idea has a control, end-to-end cost is counted, and it refuses to call Exp 95 a "lie detector".
- It's honest about failures: Exp 96 review fixed 1 error and broke 3 correct answers; confidence beat geometry in Exp 86.
- Its closing question is exactly right: *what can a system learn about its own activity that another system, given the same words, cannot?* This is the same question as Programme E, reached independently.

## Problems
1. **Premises that failed review:**
   - Exp 80: not supported (a constant-mean predictor matches it).
   - Exp 85: invalid.
   - Exp 86: holds only in part.
   - Exp 78B (87.5%): invalid (simulator snapshot; a linear classifier beats Gemma).
   - Exp 77B: not supported (a trivial rule beats it).
   - Exp 93 (0.43 → 0.58): overstated (non-independent pairs, no controls).
   - Exp 71 accuracy and Exp 89 hold up.
   - It leaves out Exp 100's failed latent handoff (33%, R² −2.0), the closest existing test of its §1 idea.
2. **Drift into capability engineering** in 8 of 10 proposals: layer skipping, model stitching, continual learning, fault localisation and replay. Each is an established field with strong baselines; we have no edge there.
3. **Too broad**: ten new experiments (107–116) on a thin evidence base.
4. **Numbering clash**: it reserves 97–106, but the repo already uses Exp 97–106.

## Keep
- The closing question, as the organising question (Programme E).
- **108 + 97, reframed as E1c**: one model reading another's state vs its own. This is the real-outsider control E1b lacks. Its control set (equal-size text summary, memory from the wrong run) is good.
- **110**, the verification-budget test, as a small pre-registered experiment against a least-confident-first baseline.
- SheafScope's essential-controls table, as a checklist.

Drop or defer 107, 109, 111, 112, 114, 115 and 116.

**Rule to adopt:** future plans cite only results that passed review, or rerun the result first.
