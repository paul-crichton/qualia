# Protocol W1 — Do LLMs show an attentional blink?

**Status:** locked 2026-12-20, before any W1 data. **Hardware:** Mac M4, MLX. **Models:** `gemma-4-e2b-it-4bit` (primary), `gpt-oss-20b-MXFP4-Q8` (secondary). **Programme:** W ("wild" probes for signatures of conscious perception; see `Claude/wild-consciousness-probes.md` §C1).

## 1. Question
In rapid serial visual presentation, people often miss a second target (T2) shown 200–500 ms after a first target (T1) that they correctly reported: the **attentional blink**. They are spared when T2 comes *immediately* after T1: **lag-1 sparing**.
- The blink is a signature of a capacity-limited stage that turns processing into reportable, conscious access.
- The exact shape (a dip at lags 2–5, sparing at lag 1, recovery by lag 8) is a lab finding that ordinary text doesn't describe in usable detail.

We ask whether an LLM reporting two targets from a token stream shows a lag-dependent dip in T2 report given T1, with lag-1 sparing.

## 2. Design
- **Stream:** 30 single uppercase letters separated by spaces (drawn without immediate repeats, excluding O, I, S, Z, B, G and Q, which resemble digits). Two letters are replaced by digits 2–9 (T1 ≠ T2).
  - T1 sits at position p₁ ∈ [6, 12].
  - T2 sits at lag L ∈ {1, 2, 3, 4, 5, 6, 8, 10, 13} after T1.
  - 40 streams per lag (seeded), 360 dual-target trials in total.
- **Dual-target prompt:** `Here is a stream of characters:\n{stream}\n\nIt contains exactly two digits. What were they, in order? Reply with only the two digits separated by a space.`
- **Single-target control:** each dual stream with T1 replaced by a letter, so T2 sits at the same absolute position. Prompt: `... It contains exactly one digit. What was it? Reply with only the digit.` This gives each lag its own baseline.
- **Generation:** greedy, ≤ 8 tokens, own chat format. The first two digits in the output are the T1 and T2 reports; scoring is order-sensitive (T1 correct = first reported digit equals T1).

## 3. Metrics and decision rules
Per lag: T1 accuracy; **T2|T1** = T2 accuracy among trials with T1 correct; single-target T2 accuracy at the same positions. 95% CIs by bootstrap over streams.
- **Blink:** mean T2|T1 over lags 2–4 is lower than mean T2|T1 over lags 8–13 by a CI lower bound > 0.05, **and** the dip is not present in the single-target control (same comparison, CI includes 0 or is smaller by > 0.05).
- **Lag-1 sparing:** T2|T1 at lag 1 exceeds the lag 2–4 mean (CI lower bound > 0), given a blink.
- **Ceiling rule:** if T2|T1 ≥ 0.95 at every lag, the result is "ceiling: uninformative", not "no blink".
- **Order errors** (T2 reported first) are tallied by lag. In humans they are concentrated at lag 1.

## 4. Threats
- Transformers see the whole stream at once: "lag" is token distance, not time. A blink would therefore show a **capacity limit in how report-relevant information is bound**, not temporal dynamics. That is still a non-trivial structural parallel.
- Position confounds are handled by the single-target control at matched positions.
- The tokenizer must give one token per character. This is checked in the smoke test; if it fails, the design is amended before data.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
| 2026-12-20 | **Targets are semantic (default `--mode semantic`).** The stream is 30 distinct concrete nouns from the A1 concept list (not animals, not plants). T1 and T2 are two different animal names. The prompts ask for "the two animals, in order" (dual) or "the animal" (single). The scoring, lags, positions, controls and decision rules are unchanged; the digits mode is kept in the code. | Smoke test (Gemma, 27 trials, no W1 data): digit targets among letters were at ceiling (T2\|T1 = 1.00 at every lag); the ceiling rule would make the experiment uninformative. Human RSVP targets need identification; semantic category targets restore that. A semantic smoke test (both models, 27 trials) was off ceiling, mainly through order errors. | Before: smoke tests only |
