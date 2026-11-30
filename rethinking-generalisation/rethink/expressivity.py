"""Theorem 1 of Zhang et al. (2017): finite-sample expressivity.

A depth-two ReLU network with 2n + d weights,

    c(x) = sum_j w_j * max(<a, x> - b_j, 0),

can take any values y on any n distinct points in R^d. Project the points
onto a direction a, place the biases b_j so they interleave the projections
(b_1 < x_1 < b_2 < x_2 < ... < b_n < x_n), and the system y = A w has a
lower-triangular matrix A_ij = max(x_i - b_j, 0) with a positive diagonal,
so it always has a unique solution (Lemma 1).
"""

import numpy as np
from scipy.linalg import solve_triangular


def construct(Z, y, rng=None, a=None):
    """Weights (a, b, w) of a 2n + d network with c(Z[i]) = y[i] exactly.

    Returns the projections x sorted ascending and the permutation used.
    """
    Z = np.asarray(Z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = Z.shape
    rng = np.random.default_rng(0) if rng is None else rng
    if a is None:
        a = rng.normal(size=d)
        a /= np.linalg.norm(a)
    x = Z @ a
    order = np.argsort(x)
    xs = x[order]
    if np.any(np.diff(xs) <= 0):
        raise ValueError("projections are not distinct; draw another direction a")
    # b_1 sits below x_1; each later b_j sits halfway between x_{j-1} and x_j.
    gaps = np.diff(xs)
    b = np.empty(n)
    b[0] = xs[0] - (gaps.min() if n > 1 else 1.0)
    b[1:] = xs[:-1] + gaps / 2
    A = np.maximum(xs[:, None] - b[None, :], 0.0)  # lower-triangular
    w = solve_triangular(A, y[order], lower=True)
    return {"a": a, "b": b, "w": w, "x_sorted": xs, "order": order, "A": A}


def evaluate(net, Z):
    x = np.asarray(Z, dtype=np.float64) @ net["a"]
    return np.maximum(x[:, None] - net["b"][None, :], 0.0) @ net["w"]


def evaluate_projection(net, x):
    """c as a function of the 1-D projection <a, x>, for plotting."""
    x = np.asarray(x, dtype=np.float64)
    return np.maximum(x[:, None] - net["b"][None, :], 0.0) @ net["w"]


def n_weights(n, d):
    return 2 * n + d
