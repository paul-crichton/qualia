# C3 results: is Huginn's recurrence depth readable from its states?

**Protocol:** `protocols/C3_huginn_depth_decodability.md` (locked, no amendments).
**Run:** `runs/C3_huginn_depth/20261220-220733` (RTX 4090).
**Setup:** 40 prompts (20 reasoning, 20 control); K ∈ {4, 8, 16, 32} for depth; K ∈ {8, 9, 16, 17, 32, 33, 64, 65} for parity.
**States:** the prompt's last-token latent (a), and the final-norm output at C2's effort-report position (b).

## Pre-registered results
| Measure | Result | Null 95th pct | Verdict |
|---|---|---|---|
| Depth from prompt state (a), within-prompt Spearman | 0.695 [0.590, 0.795] | 0.19 | **Decodable** |
| Depth at the report position (b) | 0.555 [0.405, 0.695] | 0.17 | **Decodable** |
| (b), reasoning prompts / control prompts | 0.66 [0.48, 0.82] / 0.45 [0.22, 0.66] | — | — |
| Parity (K mod 2) from (a), LOPO accuracy | 0.500 [0.500, 0.500] | — | **Not decodable** |
| Parity by j = 4, 8, 16, 32 | 0.50 / 0.50 / 0.50 / 0.50 | — | — |

**Deviation, analysis invalid:** the protocol's "content-matched" analysis added each state's cosine to its K = 64 reference state as a regressor. That cosine rises monotonically with K (0.73, 0.94, 0.996, 0.9995), so the covariate leaks the label (ρ = 0.995), and that row is uninformative. The exploratory check below replaces it.

## Exploratory, not pre-registered
**1. Pairwise depth ordering.** Leave-one-prompt-out ridge on two depths at a time: does the probe rank the deeper state higher?

| Pair | Prompt state (a) | Report position (b) |
|---|---|---|
| K4 vs K8 (content differs: cosine 0.73 vs 0.94) | 1.00 | 0.88 [0.78, 0.98] |
| K8 vs K16 | 0.85 [0.73, 0.95] | 0.55 [0.40, 0.70] (chance) |
| K16 vs K32 (content nearly identical: 0.996 vs 0.9995) | 0.60 [0.45, 0.75] (chance) | 0.30 [0.18, 0.45] (below chance; unexplained) |

**2. Why parity is null.**
- The states converge fast: ‖x(2j) − x(2j + 1)‖/‖x‖ is 0.21, 0.040, 0.0025 and 0.0005 for j = 4, 8, 16, 32.
- The one-step difference points in no shared direction across prompts. The mean squared resultant of unit difference vectors is 0.065, 0.034, 0.028 and 0.027, against about 0.025 for random directions.
- Within-prompt centring doesn't help: parity accuracy is 0.51.
- The 0.500 exactly reflects a probe that predicts one class for every state. The PCA is dominated by between-prompt variance; within-prompt variance is 3.5% of the total.

## Reading
- **Huginn has no clock, only convergence.** "Depth" is readable only while the latent is still moving (K ≤ 8 at the prompt state, K ≤ 4–8 at the report). Once it reaches its fixed point (K ≥ 16), the state carries no trace of how many steps it took, at either site.
- **At the report position, depth information is weaker still and lasts less long.** Even where it exists, it is content: an under-converged latent produces a different reading of the prompt.
- **C2 revisited.** The effort self-report didn't track depth. C3 shows there was almost no depth-specific information to report beyond "the content is less converged at K = 4". C2's null was not "known but not said"; there was little to know.
- **The period-2 prediction fails.** The adapter maths memo predicted parity from negative-real eigenmodes (from C1). It isn't there at the last-token state: any oscillating component decays below detectability within a few steps and has no shared direction across prompts.
- **For M3 (the Huginn modal monitor):** a monitor of "how much thinking happened" can't read it from the final state. It would need the trajectory (step-to-step change norms), which is an outsider-computable quantity, not a privileged one.

**Limits:**
- linear probes on PCA-10;
- 40 prompts;
- only one report suffix;
- the last token only (other positions might carry phase).
