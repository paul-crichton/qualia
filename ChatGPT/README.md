# SheafLM-v4.5 and long-range permutation tracking

Research notes · 19 December 2026 · [Literature review](literature-review.md) · [Replication and follow-up experiments](experiment-67.md) · [LLM memory proposal](llm-geometric-memory.md)

**RTX 4090 pilot** · [Run instructions](SheafMemoryPilot/HANDOFF.md) · [Three-tier memory and model comparison plan](SheafMemoryPilot/README.md)

**The most promising question is whether geometric polishing helps a learned rotation model compose thousands of operations accurately after training on at most eight.** Earlier work already covers both learned products of matrix exponentials and successful orthogonal recurrent models for permutation tracking. The combination and the reported extrapolation warrant a controlled comparison.

## What the current evidence supports

The [reviewed revision](https://github.com/paul-crichton/qualia/tree/08199d0c8e2e7eacc95e60a2d167965b90ec573e) contains the training scripts and aggregate results for both models. The reported 100% at 8,192 corresponds to 160 correct final labels in one run. Independent replication remains open.

| Final state on $S_5$ | Experiment 64, recorded | Experiment 67, reported |
| --- | ---: | ---: |
| Accuracy at 8,192 operations | 1.25% (2/160) | 100% (160/160) |
| RMS path spread | 0.059469 | 0.000108 |
| Orthogonality error | 0.00000167 | 0.00000454 |

The recorded final-minibatch RMS distance to the class prototype fell by about 551× while orthogonality error increased. That observation motivates a test of which quantity predicts failure at longer lengths. The two runs alone cannot tell us whether the improvement came from the parameterization, the polishing stage, model width, or another training choice.

## Scope of the claim

The reported 1,024× factor divides the longest test sequence by the longest training sequence. It measures extrapolation within a fixed 120-state problem. A correct final label does not certify every intermediate state, zero numerical error, or correctness on arbitrary inputs.

The standard $S_5$ word problem is $NC^1$-complete. Proving it outside $TC^0$ would require a complexity separation that remains open. The [Experiment 64 implementation](../experiments/wave12_exact_horizon/run_exp64_to_66.py) applies one recurrent update per operation, so its depth grows with input length. The benchmark gives no evidence of an advance in breaking encryption.

Suggested manuscript title — **Beyond Orthogonality — Algebraic Consistency and Length Generalization in Neural State Tracking**
