"""Regression test for the conjugation bug in experiments/exp3_huginn_holonomy/run_exp3.py.

Before the fix, fit_complex_transport returned conj(T): a perfect, noiseless unitary
transport scored R^2 = 0. Run with:  python3 -m pytest research/tests -q
"""
import importlib.util
import pathlib
import sys
import types

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "experiments" / "exp3_huginn_holonomy" / "run_exp3.py"


def _load_fit():
    # Extract only the pure-numpy helpers so the test doesn't need torch/transformers.
    text = SRC.read_text()
    start = text.index("def fit_complex_transport")
    end = text.index("def sheaf_cycle_invariants")
    mod = types.ModuleType("exp3_fit")
    exec("import numpy as np\nfrom typing import Tuple\n" + text[start:end], mod.__dict__)
    return mod.fit_complex_transport


def _random_unitary(rng):
    q, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    return q


def test_recovers_exact_unitary():
    fit = _load_fit()
    rng = np.random.default_rng(0)
    for _ in range(20):
        U = _random_unitary(rng)
        xu = rng.normal(size=(64, 2)) + 1j * rng.normal(size=(64, 2))
        xv = (U @ xu.T).T
        T, r2 = fit(xu, xv)
        assert np.abs(T - U).max() < 1e-4
        assert r2 > 0.999


def test_recovers_general_complex_map_with_noise():
    fit = _load_fit()
    rng = np.random.default_rng(1)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    xu = rng.normal(size=(500, 2)) + 1j * rng.normal(size=(500, 2))
    xv = (A @ xu.T).T + 0.01 * (rng.normal(size=(500, 2)) + 1j * rng.normal(size=(500, 2)))
    T, r2 = fit(xu, xv)
    assert np.abs(T - A).max() < 0.01
    assert r2 > 0.99


if __name__ == "__main__":
    test_recovers_exact_unitary()
    test_recovers_general_complex_map_with_noise()
    print("ok")
