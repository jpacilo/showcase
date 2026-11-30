"""Theorem 1's construction and the minimum-norm facts behind Section 7."""

import numpy as np
import pytest

from rethink.expressivity import construct, evaluate, n_weights
from rethink.linear import KernelInterpolator, min_norm_lstsq


@pytest.mark.parametrize("n,d", [(5, 2), (60, 10), (200, 3)])
def test_theorem1_fits_any_labels(n, d):
    rng = np.random.default_rng(n)
    Z, y = rng.normal(size=(n, d)), rng.normal(size=n) * 5
    net = construct(Z, y, rng)
    A = net["A"]
    assert np.allclose(A, np.tril(A)) and np.all(np.diag(A) > 0)  # Lemma 1
    assert np.max(np.abs(evaluate(net, Z) - y)) < 1e-6 * max(1, np.abs(y).max())
    assert len(net["a"]) + len(net["b"]) + len(net["w"]) == n_weights(n, d) == 2 * n + d


def test_min_norm_solution_lies_in_the_span_of_the_data():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(20, 50)), rng.normal(size=20)
    w = min_norm_lstsq(X, y)
    assert np.allclose(X @ w, y)
    alpha = np.linalg.solve(X @ X.T, y)  # the kernel-trick solution of Section 5
    assert np.allclose(w, X.T @ alpha)
    # any other interpolant is longer
    null = rng.normal(size=50)
    null -= X.T @ np.linalg.lstsq(X.T, null, rcond=None)[0]
    assert np.linalg.norm(w + null) > np.linalg.norm(w)


def test_kernel_interpolation_is_exact():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 5))
    Y = np.eye(3)[rng.integers(0, 3, 100)]
    k = KernelInterpolator(X, gamma=0.5, jitter=0)
    alpha, norm, pred = k.fit(Y)
    assert np.allclose(k.predict(alpha, X), Y, atol=1e-6)
    assert norm > 0
