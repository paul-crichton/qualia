# Metacognition adapter: engineering designs

*Design memo by a subagent, 2026-12-20, written against our code and hardware. Condensed. Prior-art mentions in it are from memory; for checked citations see `adapter-prior-art.md`.*

## Shared setup
- **Access fraction α = ΔLL_R / ΔLL_S** on held-out families, using cross-fitted logistic regressions:
  - ΔLL_R: log-likelihood gain on correctness from adding the report R to the outsider score O;
  - ΔLL_S: the same gain from adding the internal signal S.
  - α ≈ 0 means "known inside, not said".
  - Report it alongside macro within-family AUROC and meta-d′/d′.
- **Families.**
  - Train (7): mult, add, sub, count, nth, vowels, reverse.
  - Held out (9): sort, weekday, shift, plus six new ones: binary conversion, a² mod m, capitals of lesser-known countries, element symbols, decimal comparison ("0.9 vs 0.11"), word length.
  - The factual families test whether the adapter generalises from computation errors to knowledge errors.
- **Signal vector s (7 features, from a dry run):** mean, min and first-token log-prob; mean and first-token entropy; top-1/top-2 margin; number of answer tokens. Standardised on the train split.
- **Lessons from E1b:**
  - lr 2e-5;
  - balance Yes/No within each family;
  - about 30% object-level examples, to avoid the "always No" collapse;
  - the LoRA enabled only for the report pass, with the fraction of changed answers logged.

## Designs
| | What is trained | What D minus the difficulty-only baseline isolates | Key extra control | Prior |
|---|---|---|---|---|
| **D1 confidence wire** | MLP s → soft token `<sig>` (about 130k parameters), plus a rank-8 LoRA. D1b: a scaled learned direction | the signal's path to speech | shuffled s within family and length decile; s ablated to the mean; noise-at-layers causal slope | passes, mostly as thresholding |
| **D2 probe-readback** | layer-ℓ logistic probe (trained first, then frozen) → readback, plus LoRA | privileged *prospective* state | **white-box outsider**: the same probe on Gemma's states trained on gpt-oss's labels (the crossed design for probes) | probe roughly equals white-box outsider |
| **D3 LoRA-only calibration** | LoRA on self-reports | native self-knowledge | **D3-other**: the same training on gpt-oss's labels | self ≈ other (it learns difficulty) |
| **D3-retro** | as D3, with the answer shown | native access through the answer tokens | **forced-answer test**: two wrong candidates; the report should prefer the higher own-probability one | the interesting unknown |
| **D4 two hemispheres** | actor residuals (gpt-oss, 3 taps) → low-rank bridge → monitor (Gemma) soft tokens, plus monitor LoRA (about 2M parameters) | cross-model state reading | answer-text-only monitor (the verification baseline); factual families, where recomputing the answer is impossible | works if D2 works |
| **D5 telemetry-as-text** | nothing (D5a), or LoRA (D5b); D5c uses self-consistency over 8 samples | a cue-based report (Koriat) | shuffled telemetry; "unknown" numbers | D5a may work zero-shot |
| **D6 Huginn felt effort** | C1 convergence statistics as s | depth sensing | waits for the C2 result | — |

## Failure modes to watch
- Thresholding: R is just a thresholded s. Compare against logistic(s + O): that outcome would be "a gauge was installed", not integration.
- Family-level calibration shortcuts: use within-family macro AUROC.
- Answer-length confound: include length in the outsider.
- The probe learns difficulty, so the white-box outsider equals self. A real finding, not a bug.
- The bridge decodes the answer and the monitor recomputes it.

## Suggested code layout (`research/programmes/M_metacog/`)
- `m0_tasks.py`: reuse `build`/`correct` from E1e and E1e-r, plus the 6 new families.
- `m0_dryrun.py`: the `LM` class from E1c, extending `greedy_with_conf` to return per-token log-probs, entropies, margins and the layer-ℓ state.
- `m0_train.py`: generalise E1b's `train_lora` with an optional `SoftSignal` that wraps `embed_tokens` at `<sig>`. Inject after Gemma's √d scaling; the per-layer embedding stays fixed.
- `m0_eval.py`: `LM._yn`, harness statistics, the α estimator, and leakage checks.
