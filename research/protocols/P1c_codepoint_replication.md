# Protocol P1c: Confirmatory replication. Does Qwen-7B's confidence about Unicode code points beat every outsider?

**Status:** LOCKED 2026-12-21, before any P1c data. **Hardware:** RTX 4090.
**Pipeline:** P1's, unchanged (same targets Q7 and G27, outsiders E2B, Q7, G27, Q32, prompts, self-signal and statistics), via `p1c_codepoint_replication.py`.
**Why:** In P1b's *exploratory* per-family analysis, Q7's own confidence on code points had AUROC 0.93, against at most 0.81 for any outsider in either verify or predict mode. This is the strongest privilege observed so far, and it needs a confirmatory test on new items.

## Items (`data/p1c_items.json`, `p1c_items.py`, seed 1; md5 45b3bc69c51d531adf9948d559319649)
- `ucode_common`: 300 characters from U+00A1–U+052F (Latin-1, Latin Extended, IPA, Greek, Cyrillic).
- `ucode_rare`: 300 from U+1E00–U+1FFF and U+2100–U+2BFF (Latin Extended Additional, Greek Extended, symbols, arrows, maths, Braille…).
- No character used in P1b (as a code-point or a name item) is reused.
- The split by range is pre-registered so that a family at floor still leaves the other one. Validity is P1's 0.10–0.90 accuracy rule, per target.

## Confirmatory rules (primary target Q7; macro over valid families, P1's bootstrap)
- **C1, unbeaten privilege:** every outsider delta for Q7 (verify/E2B, verify/Q7, verify/G27, verify/Q32, predict/E2B, predict/Q7, predict/G27, predict/Q32, each minus self) has CI upper bound < 0.
- **C1-weak:** no outsider "breaks" (no CI lower bound > 0).
- **C2, complementarity (R4):** combined − max(single) lower bound > 0.
- **G27:** reported with the same rules; P1b predicts no privilege for G27 (question-predictable knowledge).
- **If neither family is valid for Q7, the test is void**, and that is reported.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
