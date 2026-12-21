# Protocol M1j: Position-matched "patched" sham. Does the contrastively trained self-check respond to damage, or to perturbation before the answer?

**Status:** LOCKED 2026-12-21, before any M1j data. **Hardware:** RTX 4090. **Model:** Qwen2.5-7B-Instruct, bf16, LoRA.
**Follows:** M1i and M1i-r. Contrastive training (mid-layer damage plus post-answer shams) gives a self-check that responds to held-out late-layer damage much more than to a held-out post-answer sham (ratios 0.46, 0.36). **The open confound:** damage always sits on *prefix* positions (question and answer), shams on *post-answer* positions. The report may have learned "perturbation before the answer" rather than "my answer was damaged".

## The patched sham
For an item and a damage condition (N-mid 1c or N-late 1c):
1. Run a clean forward and save the residual output of the **restore layer** (15 for mid, 25 for late) at all prefix positions [0, upto).
2. Run the damage condition with **the identical noise draw** (same seed, same layers, same positions). At the restore layer's output, overwrite the prefix positions with the saved clean values.

**Effect:**
- Every prefix position is exactly clean from the restore layer up, so the answer's log-prob s_tf is **unchanged** (Δs = 0 up to numerics).
- The report positions still attend to the perturbed prefix keys and values in the noised layers and the restore layer (layers 11–15 for PatchMid, 21–25 for PatchLate).

The sham matches the damage in source, positions and layers. It differs only in whether the perturbation propagates to the answer (and so to prefix representations in the layers above the restore layer).

## Design
- **Training:** M1i's contrastive recipe, unchanged, with **LoRA seeds 6, 7, 8** (fresh; M1i used 0–2, M1i-r used 3–5).
- **Test noise seeds:** offset 9,500,000 + 10,000·k + item. PatchMid and PatchLate use the k of N-mid 1c and N-late 1c, so draws are identical per item.
- **Test conditions:** clean, N-mid 1c, N-late 1c, N-early 1c, Sham, ShamLate, **PatchMid**, **PatchLate**.
- 600 held-out-family items; collapse rule, statistics and bootstrap as in M1i.

## Rules (item bootstrap, 2,000)
- **J1 (primary):** trained Δz PatchLate / Δz N-late 1c, **upper bound < 0.5**. Held-out site; the patch sham was never trained.
- **J2:** trained Δz PatchMid / Δz N-mid 1c, upper bound < 0.5. Training site, untrained sham type.
- **Validity:** max over items and arms of |Δs| < 0.01 for both patch conditions.
- **Secondary:** I1–I3 from M1i re-evaluated (a third replication with fresh seeds).
- **Reported:** untrained patch / damage ratios, and every Δz and Δs.

## Interpretation
- **J1 and J2 pass:** the report doesn't respond merely to perturbation at prefix positions in the layers it can read. It responds to perturbation that reaches the answer's computation. The positional confound is ruled out.
  - **Limit, stated in advance:** damage necessarily perturbs the prefix in the layers above the restore layer, and the patch removes exactly that. So "tracks damage" here means "tracks the perturbation's consequences in the answer's own computation", which is what monitoring one's processing of the answer means operationally.
- **J1 and J2 fail** (ratio near 1): the report detects perturbation upstream of, or alongside, the answer, regardless of whether it changes the answer. M1i's discrimination was positional.
- **J2 passes, J1 fails:** specificity holds where trained but not at the held-out site.

## Amendments
| Date | Change | Reason | Before/after results? |
|---|---|---|---|
