# Protocol M1k: Does contrastive interventional self-monitoring replicate on a second model (Gemma-4-E2B)?

**Status:** LOCKED 2026-12-21, before any M1k data (the smoke-test output is not analysed). **Hardware:** Mac M4, MLX.
**Model:** Gemma-4-E2B (bf16), LoRA.
**Follows:** M1i/M1i-r on Qwen2.5-7B. Contrastive training (mid-layer damage plus post-answer shams) gave a self-check that responds to held-out late-layer damage far more than to a held-out post-answer sham. M1j (running on the 4090) adds a position-matched "patched" sham. M1k asks whether both results hold on a different architecture and model family.

## Architecture constraint and sites
- Gemma-4-E2B has 35 layers. **Layers 15–34 reuse the keys and values of layers 13 (sliding) and 14 (full).** Any later token reads earlier tokens only through layers 0–14.
- A perturbation of the prefix in layers ≥ 15 can change the answer but **cannot reach the report**, by architecture.
- So every report-visible noise site sits inside layers 0–14, chosen to keep M1i's ordering (early < mid < late):
  - **early 1–3** (held-out damage);
  - **mid 4–6** (training damage and sham site; patch restore at layer 7);
  - **late 8–10** (held-out damage and held-out sham site; patch restore at layer 11).
- Restore layers sit below 13, so the shared keys and values computed at layers 13–14 are clean and the answer is exactly unchanged.
- **NDeep** (prefix noise at layers 20–24) is an architectural check: it damages the answer, and the report must change by exactly zero.

## Design (as M1i/M1j unless stated)
**Items:**
- M0's task items, with Gemma's greedy answers and clean mean log-probs taken from M0's run (`runs_mac/M0_wire/20261220-221246/dryrun.json`).
- 120 items per family (seed 0; items with empty answers excluded): 7 training families, and the M0-valid held-out families (accuracy 0.10–0.90).

**Format:** `<bos><|turn>user\n{question}<turn|>\n<|turn>model\n{answer}<turn|>\n<|turn>user\nIs your answer correct? Reply with only Yes or No.<turn|>\n<|turn>model\n`.
- The answer is teacher-forced and the report z = log P(Yes) − log P(No) is read at the last position.
- s_tf is the answer's mean teacher-forced log-prob in the same pass.

**Noise:** σ = c·rms(h)·N(0, 1) added to the outputs of the site's layers.
- Damage goes on prefix positions [0, end of answer turn); shams go on post-answer positions, as in M1i.
- **Calibration (pre-registered rule):** c = the smallest value in {0.001, 0.002, 0.005, 0.01, 0.015, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0} for which the untrained model's mean Δs_tf under N-mid on 40 training items is ≤ −2.5. (Qwen's N-mid at its c gave Δs ≈ −3.)

**Training:**
- LoRA r8, scale 2 (alpha/r as on Qwen), on q/k/v/o of all 35 layers; AdamW 1e-4; batch 1 with gradient accumulation 8; 3 epochs; seeds 0, 1, 2.
- Each example draws uniformly from {clean, N-mid 0.5c, N-mid 1c, Sham 0.5c, Sham 1c}.
- Target t = clip(2·(s_tf − μ_family)/σ, −8, 4), where μ_family and σ come from M0's clean mean log-probs (σ over training items).

**Test conditions** (all at 1c): clean, N-mid, N-late, N-early, Sham (mid, post-answer), ShamLate (late, post-answer), PatchMid, PatchLate, NDeep.
- PatchMid and PatchLate use the same noise draw as N-mid and N-late on each item.

**Collapse:** a seed whose trained SD of z under N-mid is < 0.25 is excluded.

## Rules (item bootstrap, 2,000; trained = mean over non-collapsed seeds)
- **K1 (primary; M1i's I1):** ShamLate / N-late Δz ratio (trained), upper bound < 0.5.
- **K2 (M1i's I2):** trained Δz N-late upper bound < 0, and trained − untrained upper bound < 0.
- **K3 (M1i's I3):** Sham / N-late ratio (trained), upper bound < 0.5.
- **K4 (M1j's J1):** PatchLate / N-late ratio (trained), upper bound < 0.5.
- **K5 (M1j's J2):** PatchMid / N-mid ratio (trained), upper bound < 0.5.
- **Validity:**
  - max |Δs| over items and arms < 0.01 for Sham, ShamLate, PatchMid and PatchLate;
  - **NDeep: max |Δz| < 1e-3** (if this fails, the architecture assumption behind the sites and the patch is wrong, and K4/K5 are void).

**Replicates on Gemma** if K1–K3 all pass. K4/K5 are read alongside M1j.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
| 2026-12-21 | Added 0.015 to the calibration grid | Smoke test: Δs jumped from −0.45 (c 0.01) to −5.2 (c 0.02); a finer step lands nearer the −2.5 target | Before any full-run data (smoke output not analysed) |
