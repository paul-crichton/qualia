# Prior work on geometric sequence models and state tracking

19 December 2026 · [Overview](README.md) · [Experiment notes](experiment-67.md)

## Finding

Three papers define the closest comparisons. Lou et al. already learn ordered products of matrix exponentials. Siems et al. learn the $S_5$ task through products of reflections. Howe reports perfect median accuracy on a related $S_5$ benchmark after removing an additive update. The open empirical question is what the proposed high-precision training stage adds when the data, readout, numerical precision and evaluation protocol are held fixed.

This targeted review covered arXiv, OpenReview, conference proceedings and author project pages. Search terms combined “S5”, “group word problem”, “state tracking”, “length generalization”, “Householder”, “orthogonal RNN”, “path development”, “matrix exponential” and “state regularization”. It did not identify a matching 8-to-8,192 run with the reported training procedure. This is a limited search and cannot establish priority.

## Closest comparisons

| Work | What the authors demonstrated | What to compare in SheafLM |
| --- | --- | --- |
| [Lou, Li & Ni, Path Development Network with Finite-dimensional Lie Group](https://openreview.net/pdf?id=YoWBLu74TL) · TMLR 2024, Eq. 6 | A trainable layer maps successive input increments to Lie algebra elements and multiplies their exponentials in order. | Treat each token as a path increment. Compare a development layer with the same dimension, initial state and readout. |
| [Siems et al., DeltaProduct](https://proceedings.neurips.cc/paper_files/paper/2025/hash/e1ea2520fbf9cd1600b287dde67e0a3c-Abstract-Conference.html) · NeurIPS 2025, [§5.2 and Appendix C.1](https://openreview.net/pdf?id=SoRiaijTGr) | Trained on 128 permutations and evaluated through 512. Four generalized Householder factors per token gave reliable single-layer extrapolation on $S_5$ in their setup. | Train the same four-factor baseline on the repository's eight symbols and final-state labels. Their original study used two million training examples. |
| [Howe, The Automaton Underneath](https://arxiv.org/abs/2609.18966) · 2026 preprint, abstract | Reports median accuracy 1.00 at 16× training length (32 to 512) on tasks including $S_5$ with input-dependent orthogonal updates and no additive injection. | Compare multiplicative-only updates. Verify the output representation before comparing accuracy. A tracked object and a full permutation have different label spaces. |

The connection to path development is especially direct. If each token contributes a one-hot path increment, a learned linear map can assign one skew-symmetric matrix to each symbol. Exponentiating and composing those matrices already implements a token-specific rotation sequence. Acting on one initial vector instead of retaining the whole product changes what the classifier observes. A new contribution would need to identify what further constraints, training objective or empirical behavior the model supplies.

## Supporting literature

- **Parameterization.** [Lezcano-Casado & Martínez-Rubio, Cheap Orthogonal Constraints in Neural Networks](https://proceedings.mlr.press/v97/lezcano-casado19a.html) (ICML 2019) introduced expRNN and developed exponential parameterizations for orthogonal and unitary networks. A shared recurrent rotation and a token-dependent rotation play different roles.
- **Finite-state prototypes.** [Wang et al., State-Regularized Recurrent Neural Networks](https://proceedings.mlr.press/v97/wang19j.html) (ICML 2019) use a finite set of learned states. Check whether prototypes affect each inference step or only the training loss. This distinction changes how errors accumulate.
- **Learned representations.** [Chughtai, Chan & Nanda, A Toy Model of Universality](https://arxiv.org/abs/2302.03025) (2023) analyze learned algorithms for finite-group operations. Their representation analysis motivates testing multiplication identities beyond classification accuracy.
- **Complexity.** [Merrill, Petty & Sabharwal, The Illusion of State in State-Space Models](https://arxiv.org/abs/2404.08819) (ICML 2024) explain the role of non-solvable groups and the limitations of restricted sequence architectures. The complexity argument depends on the allowed computation.
- **Long-horizon stability.** [Length-Independent State Tracking Under a Parallel Scan](https://arxiv.org/abs/2609.32447) (2026 preprint) studies recovery from perturbations. The [authors' results](https://julienbrandoit.github.io/length-independent-state-tracking/) include million-step tests with discrete state restoration. These results concern different tasks and do not establish the same full-permutation result on $S_5$.

## What would support a novelty claim?

A matched study could show whether training on short sequences yields a more consistent group action, whether that consistency predicts extrapolation across seeds, and whether the effect transfers to other parameterizations. If Householder or path-development baselines improve equally after polishing, the training method becomes the principal finding. If only one architecture improves, report the interaction.

Until those tests are complete, describe the observed performance with its sample counts and protocol. Avoid claims of first discovery, unbounded correctness, or superiority based solely on ratios of test length to training length.
