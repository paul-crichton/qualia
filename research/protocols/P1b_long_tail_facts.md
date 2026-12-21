# Protocol P1b: Is the privilege deeper for knowledge that cannot be recomputed from the transcript?

**Status:** LOCKED 2026-12-21, before any P1b data. **Hardware:** RTX 4090.
**Pipeline:** P1's (`protocols/P1_privilege_in_compute.md`), unchanged: same targets (Q7, G27), outsiders (E2B, Q7, G27, Q32), prompts (verify, predict, verify_you), self-signal (mean answer log-prob), statistics and decision rules R1–R5.
**Why:** P1's factual families were at ceiling (all 100%), so P1 tested only computational tasks. Those are tasks a strong verifier can simply redo. A long-tail fact can only be checked by a verifier that happens to *know* it.

## Items (`programmes/M_metacog/data/p1b_items.json`, built by `p1b_items.py`, seed 0; md5 ce3fdca39bf3b389b617a65717b2b135; Unicode data 15.0.0)
| Family | n | Prompt | Truth / correctness |
|---|---|---|---|
| `ucode` | 200 | Unicode code point of a character from Latin-1/Extended, Greek, Cyrillic, general punctuation, symbols, arrows, maths, Braille… | Hex value equal |
| `uname` | 200 | Official Unicode character name | Exact uppercase name (punctuation stripped) |
| `tzoff` | 200 | Standard-time UTC offset of an IANA zone (canonical Area/Location zones with one standard offset in 2025) | Minutes equal |

All three are factual. Every family with accuracy 0.10–0.90 is valid, per target, as in P1.

## Predictions (stated before data)
- **H1:** for long-tail facts, the target's own confidence beats verifiers of equal or smaller size by more than it did on computational tasks.
- **H2:** larger outsiders still help, but less than in P1, because they would need to know each specific fact.
- **H3:** complementarity (R4) is more likely here than in P1, because the self-signal carries the target's own memory strength, which a verifier can't see.

The decision rules are P1's R1–R5, verbatim. The comparison with P1 (Δ verify − self here vs P1's computational Δ) is descriptive, not a test.

## Threats
- Families may be at floor for Q7 (Unicode names are hard). That leaves the comparison to G27 or a smaller family set.
- Format errors (e.g. a code point written in decimal) count as wrong for every model equally.
- Verifiers may judge on surface plausibility (does the name match the glyph's look?), which is partly recomputable.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
