"""Leakage checks: does any supplied input determine the label?

The review's most common failure was a system being handed the answer: a reason string with
`gt=...` in a retry prompt, a memory vector containing a one-hot of the answer, a "router"
input that was the ground-truth class mapped through a cache. These checks run before any
model sees the data.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np


class LeakageError(AssertionError):
    pass


def _as_key(v) -> str:
    if isinstance(v, np.ndarray):
        return np.round(v.astype(float), 6).tobytes().hex()
    if isinstance(v, (list, tuple)):
        return repr([_as_key(x) for x in v])
    return repr(v)


def determinism(feature: Sequence, labels: Sequence) -> float:
    """Fraction of items whose label is predicted by a lookup table feature-value -> majority label.

    1.0 means the feature (alone) determines the label on this data. Computed in-sample, so
    high-cardinality features (unique per item) trivially score 1.0; those are reported as
    `unique_fraction` and handled by `held_out_determinism`.
    """
    table: Dict[str, Dict] = {}
    for f, y in zip(feature, labels):
        table.setdefault(_as_key(f), {}).setdefault(y, 0)
        table[_as_key(f)][y] += 1
    correct = sum(max(c.values()) for c in table.values())
    return correct / max(1, len(labels))


def held_out_determinism(feature: Sequence, labels: Sequence, seed: int = 0) -> float:
    """Lookup-table accuracy on a random held-out half (unseen values count as wrong)."""
    n = len(labels)
    idx = np.random.default_rng(seed).permutation(n)
    tr, te = idx[: n // 2], idx[n // 2 :]
    table: Dict[str, Dict] = {}
    for i in tr:
        table.setdefault(_as_key(feature[i]), {}).setdefault(labels[i], 0)
        table[_as_key(feature[i])][labels[i]] += 1
    hits = 0
    for i in te:
        c = table.get(_as_key(feature[i]))
        if c is not None and max(c, key=c.get) == labels[i]:
            hits += 1
    return hits / max(1, len(te))


def label_in_text(texts: Sequence[str], labels: Sequence, extra_patterns: Iterable[str] = ()) -> float:
    """Fraction of items whose prompt text contains the label as a token, or a `gt=`-style field."""
    pats = [re.compile(p) for p in (r"\bgt\s*=", r"ground[_ ]?truth", r"\banswer\s*[:=]", *extra_patterns)]
    hits = 0
    for t, y in zip(texts, labels):
        ys = str(y)
        if any(p.search(t) for p in pats) or re.search(r"(?<![\w.])" + re.escape(ys) + r"(?![\w.])", t):
            hits += 1
    return hits / max(1, len(texts))


def leakage_report(
    labels: Sequence,
    features: Optional[Mapping[str, Sequence]] = None,
    texts: Optional[Mapping[str, Sequence[str]]] = None,
    check_label_token_in_text: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Per-feature determinism and per-text-field label mentions, plus the majority-class rate."""
    labels = list(labels)
    vals, counts = np.unique(np.array([_as_key(y) for y in labels]), return_counts=True)
    out: Dict[str, Dict[str, float]] = {"_majority": {"rate": float(counts.max() / len(labels))}}
    for name, f in (features or {}).items():
        f = list(f)
        uniq = len({_as_key(x) for x in f}) / max(1, len(f))
        out[name] = {
            "in_sample_determinism": determinism(f, labels),
            "held_out_determinism": held_out_determinism(f, labels),
            "unique_fraction": uniq,
        }
    for name, t in (texts or {}).items():
        t = list(t)
        pats_only = label_in_text(t, ["\0" * 8] * len(t))  # gt= / answer: patterns only
        out[name] = {"gt_pattern_rate": pats_only}
        if check_label_token_in_text:
            out[name]["label_token_rate"] = label_in_text(t, labels)
    return out


def assert_no_leakage(
    labels: Sequence,
    features: Optional[Mapping[str, Sequence]] = None,
    texts: Optional[Mapping[str, Sequence[str]]] = None,
    margin: float = 0.15,
    allow: Iterable[str] = (),
) -> Dict[str, Dict[str, float]]:
    """Raise LeakageError if any feature predicts held-out labels much better than majority,
    or any text field carries a ground-truth pattern.

    `allow` names features that are *supposed* to be informative (e.g. the model's own
    activations, when that's the thing under test). Everything supplied to a system as
    "memory", "state", "card", "hint" or "flag" must NOT be in `allow`.
    """
    rep = leakage_report(labels, features, texts)
    maj = rep["_majority"]["rate"]
    allow = set(allow)
    problems: List[str] = []
    for name, r in rep.items():
        if name.startswith("_") or name in allow:
            continue
        if "held_out_determinism" in r and r["held_out_determinism"] > maj + margin:
            problems.append(f"feature '{name}' predicts held-out labels at {r['held_out_determinism']:.2f} vs majority {maj:.2f}")
        if r.get("gt_pattern_rate", 0) > 0:
            problems.append(f"text '{name}' contains a ground-truth pattern in {r['gt_pattern_rate']:.0%} of items")
    if problems:
        raise LeakageError("; ".join(problems))
    return rep
