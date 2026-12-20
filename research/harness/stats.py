"""Statistics: AUROC, bootstrap CIs, paired deltas, seed summaries. numpy only."""
from __future__ import annotations

from typing import Callable, Dict, Iterable, Optional, Sequence

import numpy as np


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Mann-Whitney AUROC with ties counted as 0.5. labels in {0,1}."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # rank-based, O(n log n)
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv), dtype=float)
    sorted_v = allv[order]
    i = 0
    while i < len(sorted_v):
        j = i
        while j + 1 < len(sorted_v) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def bootstrap_ci(
    values: Sequence,
    stat: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, float]:
    """Percentile bootstrap over items. `values` may be 1-D or rows of a 2-D array."""
    v = np.asarray(values)
    rng = np.random.default_rng(seed)
    n = len(v)
    boots = np.array([stat(v[rng.integers(0, n, n)]) for _ in range(n_boot)])
    boots = boots[np.isfinite(boots)]
    return {
        "estimate": float(stat(v)),
        "lo": float(np.quantile(boots, alpha / 2)),
        "hi": float(np.quantile(boots, 1 - alpha / 2)),
        "n": int(n),
    }


def paired_bootstrap_delta(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    labels: Sequence[int],
    n_boot: int = 2000,
    seed: int = 0,
) -> Dict[str, float]:
    """AUROC(a) - AUROC(b) on the same items, resampling items jointly (Ferrara-style)."""
    a, b, y = (np.asarray(x) for x in (scores_a, scores_b, labels))
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d = auroc(a[idx], y[idx]) - auroc(b[idx], y[idx])
        if np.isfinite(d):
            deltas.append(d)
    deltas = np.asarray(deltas)
    return {
        "delta": float(auroc(a, y) - auroc(b, y)),
        "lo": float(np.quantile(deltas, 0.025)),
        "hi": float(np.quantile(deltas, 0.975)),
        "n": int(n),
    }


def summarize_seeds(per_seed: Dict[int, float], min_seeds: int = 3) -> Dict[str, object]:
    """Mean, sd and range across seeds. Flags runs with fewer than `min_seeds`."""
    vals = np.asarray(list(per_seed.values()), dtype=float)
    return {
        "n_seeds": int(len(vals)),
        "mean": float(vals.mean()) if len(vals) else float("nan"),
        "sd": float(vals.std(ddof=1)) if len(vals) > 1 else float("nan"),
        "min": float(vals.min()) if len(vals) else float("nan"),
        "max": float(vals.max()) if len(vals) else float("nan"),
        "per_seed": {int(k): float(v) for k, v in per_seed.items()},
        "underpowered": bool(len(vals) < min_seeds),
    }
