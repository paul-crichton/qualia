"""Trivial baselines that every result must be reported next to.

For classification-style evaluations: majority class, prompt length, category lookup, and a
shuffled-label control. Scores are AUROC for binary labels and accuracy otherwise.
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from .stats import auroc


def _cv_lookup_accuracy(feature: Sequence, labels: Sequence, k: int = 5, seed: int = 0) -> float:
    n = len(labels)
    idx = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(idx, k)
    hits = 0
    for f in range(k):
        te = folds[f]
        tr = np.concatenate([folds[g] for g in range(k) if g != f])
        table: Dict = {}
        for i in tr:
            table.setdefault(feature[i], {}).setdefault(labels[i], 0)
            table[feature[i]][labels[i]] += 1
        glob = {}
        for i in tr:
            glob[labels[i]] = glob.get(labels[i], 0) + 1
        fallback = max(glob, key=glob.get)
        for i in te:
            c = table.get(feature[i])
            pred = max(c, key=c.get) if c else fallback
            hits += int(pred == labels[i])
    return hits / n


def _cv_lookup_scores(feature: Sequence, labels: Sequence, k: int = 5, seed: int = 0) -> np.ndarray:
    """Out-of-fold P(label=1 | feature value) for AUROC."""
    n = len(labels)
    y = np.asarray(labels, dtype=int)
    idx = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(idx, k)
    out = np.zeros(n)
    for f in range(k):
        te = folds[f]
        tr = np.concatenate([folds[g] for g in range(k) if g != f])
        prior = y[tr].mean()
        stats: Dict = {}
        for i in tr:
            s = stats.setdefault(feature[i], [0, 0])
            s[0] += y[i]
            s[1] += 1
        for i in te:
            s = stats.get(feature[i])
            out[i] = (s[0] + prior) / (s[1] + 1) if s else prior
    return out


def trivial_baselines(
    labels: Sequence,
    prompts: Optional[Sequence[str]] = None,
    categories: Optional[Sequence] = None,
    extra_scalar_features: Optional[Mapping[str, Sequence[float]]] = None,
    seed: int = 0,
) -> Dict[str, float]:
    """Return trivial-baseline scores. Binary labels -> AUROC; multiclass -> accuracy."""
    y = list(labels)
    binary = set(y) <= {0, 1}
    out: Dict[str, float] = {}
    vals, counts = np.unique(np.array([repr(v) for v in y]), return_counts=True)
    out["majority_rate"] = float(counts.max() / len(y))
    rng = np.random.default_rng(seed)
    feats: Dict[str, Sequence] = dict(extra_scalar_features or {})
    if prompts is not None:
        feats["prompt_words"] = [len(p.split()) for p in prompts]
        feats["prompt_chars"] = [len(p) for p in prompts]
        feats["caps_ratio"] = [sum(c.isupper() for c in p) / max(1, len(p)) for p in prompts]
    if binary:
        ya = np.asarray(y, dtype=int)
        for name, f in feats.items():
            a = auroc(f, ya)
            out[f"auroc_{name}"] = float(max(a, 1 - a))  # direction-free: reported as best case for the baseline
        if categories is not None:
            out["auroc_category_lookup_cv"] = auroc(_cv_lookup_scores(list(categories), y, seed=seed), ya)
        out["auroc_shuffled_label"] = auroc(rng.permutation(ya).astype(float), ya)
    else:
        if categories is not None:
            out["acc_category_lookup_cv"] = _cv_lookup_accuracy(list(categories), y, seed=seed)
        for name, f in feats.items():
            # bucket scalar features into quintiles, then lookup
            q = np.quantile(f, [0.2, 0.4, 0.6, 0.8])
            out[f"acc_{name}_quintile_lookup_cv"] = _cv_lookup_accuracy(list(np.digitize(f, q)), y, seed=seed)
    return out
