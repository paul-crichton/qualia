"""Shared evaluation harness for SheafMind research runs.

Every experiment in research/ goes through this module, so the failure modes found in the
2026-12-20 review are checked automatically:

- leakage:   no supplied feature may determine the label (Exp 4, 15, 68E, 78B, 100 ...)
- baselines: majority / length / category / shuffled controls always reported (Exp 1, 54, 98 ...)
- learning:  a comparison against a baseline that fails in-distribution is void (Exp 16, 39, 51 ...)
- stats:     bootstrap CIs, paired deltas, >= 3 seeds
- records:   per-item outputs, never overwrite, git commit + protocol hash in every file
"""
from .leakage import LeakageError, assert_no_leakage, leakage_report
from .baselines import trivial_baselines
from .stats import auroc, bootstrap_ci, paired_bootstrap_delta, summarize_seeds
from .records import RunRecorder, protocol_hash
from .checks import assert_learns_in_distribution, BaselineFailedError

__all__ = [
    "LeakageError",
    "assert_no_leakage",
    "leakage_report",
    "trivial_baselines",
    "auroc",
    "bootstrap_ci",
    "paired_bootstrap_delta",
    "summarize_seeds",
    "RunRecorder",
    "protocol_hash",
    "assert_learns_in_distribution",
    "BaselineFailedError",
]
