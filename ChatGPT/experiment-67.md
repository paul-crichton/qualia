# Experiment 67 — evidence and replication plan

19 December 2026 · [Overview](README.md) · [Literature review](literature-review.md)

## Results and provenance

The [Experiment 64 script](../experiments/wave12_exact_horizon/run_exp64_to_66.py), [data generator](../experiments/wave5_frontier/run_exp39_to_41.py) and [results JSON](../experiments/wave12_exact_horizon/results/exp64_to_66_wave12.json) establish the baseline. The [Experiment 67 script](../experiments/wave13_matrixexp_llm3d/run_exp67_68.py) and [Wave 13 results](../experiments/wave13_matrixexp_llm3d/results/exp67_68_wave13.json) establish the comparison. Counts follow from the scripts and aggregate accuracies. No experiments were rerun for this review.

| Sequence length | Test sequences per model | v4 accuracy | v4.5 reported accuracy |
| ---: | ---: | ---: | ---: |
| 8 | 400 | 100% | 100% |
| 64 | 400 | 100% | 100% |
| 128 | 400 | 100% | 100% |
| 256 | 400 | 100% | 100% |
| 512 | 400 | 98.75% | 100% |
| 1,024 | 400 | 81.00% | 100% |
| 2,048 | 160 | 36.88% | 100% |
| 4,096 | 160 | 14.37% | 100% |
| 8,192 | 160 | 1.25% | 100% |

Both runs used 3,000 sampled examples at each of lengths 2, 4, 6 and 8. Each independent token selected the identity, one of four adjacent swaps, a five-cycle, a three-cycle or a four-cycle with equal probability. Each operation acts on the left. The model predicts one of 120 final permutations. The composition table generates labels. The recurrent evaluation loop accumulates in FP64 after constructing token matrices.

The reported change replaces a Cayley parameterization and reflection gate in dimension 10 with $R_t=\exp(g_t A_t)$ in $SO(12)$, where $A_t^\top=-A_t$, and adds high-precision polishing. A reflection can be represented in one extra dimension by mapping $Q$ to $\operatorname{diag}(Q,\det Q)$. For a hyperplane reflection this gives a half-turn. Representability alone does not show that training found this embedding.

The 8,893-parameter $S_5$ run disables the activation gate, sets the PyTorch seed to 6701 and uses 140 initial epochs followed by 200 polishing epochs. The coefficient on the geometric loss rises from 2 to 12. Training and test samples differ between versions. All 2,880 sampled final labels across nine lengths were correct for v4.5.

The dual-register entry in the JSON is a different model. The [67B follow-up](../experiments/wave13_matrixexp_llm3d/run_exp67b_68_fix.py) replaces that entry with Cayley plus detached polishing, scoring 15% at 8,192. Do not attribute that score to MatrixExp or extend the $S_5$ result to both tasks.

## Proposed experiments

These numbers are suggestions for planning. None of the following runs is claimed as completed.

| Proposed ID | Question | Test |
| --- | --- | --- |
| 69 | Does the result reproduce? | Run 10–20 independent training seeds with fresh held-out sequences. Publish counts per length and seed, including failed runs. |
| 70 | How well does a reflection model perform? | Compare DeltaProduct and a purely multiplicative Householder baseline under the same supervision. |
| 71 | What does the architecture add to path development? | Match the token alphabet, state dimension, readout, training budget and final-state targets. Report parameter counts. |
| 72 | Which change matters? | Cross Cayley plus reflection versus exponential with polishing on and off. Repeat at dimensions 10 and 12. Give unpolished controls equal optimization time. |
| 73 | Does the model learn a consistent group action? | Check equivalent words, inverse pairs, repeated cycles and all 120 × 8 state transitions. Separate hidden-state error from classification error. |
| 74 | Can short-path measurements predict failure? | Fit competing scaling models on a subset of seeds and predict failure lengths on held-out seeds. |
| 75 | Where does accuracy fall? | Extend in powers of two from 16,384 through 1,048,576. Include repeated operations and identity loops alongside random inputs. |
| 76 | How sensitive is the result to precision? | Vary precision separately for matrix construction, recurrent accumulation and polishing. Keep the checkpoint fixed for inference comparisons. |
| 77 | Does the effect transfer? | Repeat on the dual-register task and then other finite groups such as $A_6$ and $S_6$. Specify generators, state coverage and readout size. |

## Measurements to save

1. **Accuracy.** Save correct and total counts for final states, individual prefixes and entire trajectories. Report uncertainty across test samples and variation across training seeds separately. For illustration, zero errors in 160 independent trials still allows an error rate up to about 1.85% at a one-sided 95% confidence level. This applies separately to the longest v4.5 test under independent sampling.
2. **Orthogonality.** Record $\lVert R^\top R-I\rVert_F$ per symbol, together with the aggregation rule and dtype. A wrong rotation can preserve all lengths.
3. **Path spread.** Both scripts return the square root of the final training minibatch’s mean squared distance to normalized class prototypes. The logged value is sensitive to batch composition. Recompute it on identical held-out paths at each length. For a separate consistency check, compare hidden states reached by different words with the same product. Use held-out paths to avoid measuring memorization of the prototypes.
4. **Group action.** Choose a representative word for each element and compose its learned matrices to define $M_g$. Compare $M_{gh}$ with $M_g M_h$ over all 14,400 pairs under the same multiplication convention. Repeat with alternate representatives. Report both full-matrix discrepancies and discrepancies on reachable states, since unused dimensions can inflate the former.
5. **Failure length.** Predefine a threshold such as the first tested length below 99% final-state accuracy. Record runs still above threshold at the largest test as lower bounds. Compare inverse-spread and inverse-square-spread predictions against held-out data. A single successful horizon cannot determine the exponent.

Archive the source revision, configuration, hardware and software versions, data seeds, checkpoints, raw per-seed metrics and evaluation command. Keep all long-horizon test data out of polishing and checkpoint selection.
