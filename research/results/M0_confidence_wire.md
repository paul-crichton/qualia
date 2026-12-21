# M0 results: a wired confidence signal gives Gemma a working self-report; label-only training collapses

**Protocol:** `protocols/M0_confidence_wire.md` (locked).
**Run:** `runs_mac/M0_wire/20261220-221246` (Mac M4, MLX, 4.9 h).
**Setup:**
- Gemma-4-E2B (G), with gpt-oss-20b (O) providing crossed labels and outsider features;
- trained on 7 families, tested on 9 held-out families, of which sort, weekday, binary, modsq and wordlen are valid (capitals, elements and decimals at ceiling);
- noise calibration scale 0.002 (base calibration accuracy 0.73 → 0.44 at c).

## Pre-registered collapse check
Collapsed if the mean SD of P(Yes) < 0.02, or more than 90% of answers fall on one side.

| Arm | SD of P(Yes) | Fraction one-sided | Collapsed |
|---|---|---|---|
| base (zero-shot) | 0.043 | 1.00 | yes, but see below |
| D5a (telemetry as text) | 0.000 | 1.00 | yes |
| D3-self (LoRA, own labels) | 0.006 | 1.00 | yes |
| D3-other (LoRA, O's labels) | 0.004 | 1.00 | yes |
| **D1 (SoftSignal wire + LoRA)** | **0.127** | **0.77** | **no** |
| D1-shuf (signal shuffled at test) | 0.126 | 0.77 | no |
| D1-abl (signal zeroed at test) | 0.021 | 0.96 | yes |

`base` and `D5a` answer "No" to every item, but their *ranking* still carries information (AUROC below). The one-sided criterion excludes them from the verdicts, as the protocol specifies.

## Results (macro within-family AUROC for Gemma's correctness, held-out families)
| Arm | AUROC | Δ over the outsider features (combined model) |
|---|---|---|
| Outsider (O's features) | 0.729 [0.690, 0.768] | — |
| Outsider + Gemma's telemetry s | 0.808 [0.771, 0.842] | — |
| base | 0.671 [0.630, 0.711] | +0.016 [−0.004, +0.035] |
| D5a | 0.607 [0.559, 0.655] | +0.028 [+0.012, +0.043] |
| D3-self | 0.473 [0.448, 0.498] | +0.004 |
| D3-other | 0.512 [0.486, 0.537] | −0.002 |
| **D1** | **0.712 [0.672, 0.751]** | **+0.056 [+0.029, +0.083]** |
| D1-shuf | 0.534 [0.499, 0.570] | +0.009 |
| D1-abl | 0.525 [0.502, 0.548] | −0.001 |

**Causal noise test** (slope of the report change on the answer breaking, 702 broken cases):

| Arm | Slope |
|---|---|
| **D1** | **+0.53 [+0.44, +0.62]** (report falls −0.60 when broken vs −0.23 when intact) |
| D3-self | −0.012 |
| D3-other | −0.095 |

## Pre-registered verdicts
| Verdict | Result | Reason |
|---|---|---|
| **gauge_installed** | **false** | One clause fails: D1-shuf − D3-self = +0.061 [+0.018, +0.106], over the 0.03 limit. All other clauses pass: D1 not collapsed; D1 − D3-self = +0.239 [+0.192, +0.286] (≥ 0.08); D1 α lower bound 0.65 > 0.25; causal slope lower bound 0.44 > 0. |
| self_knowledge_without_wire | false | D3-self collapsed; D3-self − D3-other = −0.039. |
| telemetry_suffices | false | D5a collapsed; D5a − D1 = −0.105 [−0.166, −0.042]. |

## Reading
- **The wire works; the gauge verdict fails on a technicality of its control.** The failing clause compares the shuffled-signal control to D3-self, intending D3-self as a *trained no-wire* baseline. D3-self collapsed to *below chance* (0.473), so even a near-chance control (D1-shuf 0.534) clears it by more than 0.03.
- **Judged against its own controls, the wire's content carries the report:**
  - D1 (0.712) vs signal shuffled (0.534): −0.18;
  - D1 vs signal zeroed (0.525): −0.19.
  - Under internal noise, with the signal recomputed from the noisy run, D1's report falls specifically on the items whose answers broke (slope +0.53).
  - Formally the verdict stands as **false**. A re-test with a non-collapsed no-wire baseline (e.g. M0q/M1e's recipes, ported to MLX) is the fair test.
- **Label-only LoRA training (D3) collapses on Gemma too,** to always "Yes". This replicates in M0q (Qwen, prospective format). Predicting one's own correctness from the question gives LoRA no item-level gradient once class weighting removes the base rates.
- **Telemetry-as-text (D5a) hurts** (−0.063 vs base). That replicates T1: models don't integrate their own numbers from text.
- **What D1 is and isn't:**
  - D1's report is computed *from a wire carrying 7 telemetry features* (mean, min and first-token log-prob, entropies, margin, length). It reaches 0.71, below the telemetry plus outsider in a logistic model (0.81). The verbal channel transmits most, not all, of what's on the wire.
  - It's a **gauge**: an engineered access route, not native introspection. It shows the verbal channel *can* be made to report internal state, *if* the state is delivered to it. M1f/M1g on Qwen show it doesn't read that state natively.
