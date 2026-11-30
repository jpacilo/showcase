"""Section 5 of Zhang et al. (2017): implicit regularisation in linear models.

SGD started at zero on a linear model stays in the span of the data, so if it
interpolates it lands on the minimum-norm solution w = X^T alpha with
X X^T alpha = y. Replacing X X^T by a kernel matrix K gives kernel
"ridgeless" regression: solve K alpha = y, no regulariser.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def sq_dists(A, B):
    a2 = (A * A).sum(1)[:, None]
    b2 = (B * B).sum(1)[None, :]
    return np.maximum(a2 + b2 - 2.0 * A @ B.T, 0.0)


def gaussian_kernel(A, B, gamma):
    return np.exp(-gamma * sq_dists(A, B))


def median_gamma(X, rng, m=2000):
    """1 / median squared distance on a sample: a standard, label-free bandwidth."""
    idx = rng.choice(len(X), size=min(m, len(X)), replace=False)
    D = sq_dists(X[idx], X[idx])
    return 1.0 / np.median(D[np.triu_indices(len(idx), 1)])


def one_hot(y, k=10):
    Y = np.zeros((len(y), k))
    Y[np.arange(len(y)), y] = 1.0
    return Y


class KernelInterpolator:
    """Exact interpolation K alpha = Y with a Gaussian kernel, factorised once per training set."""

    def __init__(self, X, gamma, jitter=1e-8):
        self.X, self.gamma = X, gamma
        K = gaussian_kernel(X, X, gamma)
        K[np.diag_indices_from(K)] += jitter
        self.K = K
        self.factor = cho_factor(K, lower=True, overwrite_a=False)

    def fit(self, Y):
        alpha = cho_solve(self.factor, Y)
        # RKHS norm of the interpolant, summed over the output columns
        norm = float(np.sqrt(np.einsum("ik,ik->", alpha, self.K @ alpha)))
        train_pred = (self.K @ alpha).argmax(1)
        return alpha, norm, train_pred

    def predict(self, alpha, Xq, batch=2000):
        out = []
        for i in range(0, len(Xq), batch):
            out.append(gaussian_kernel(Xq[i:i + batch], self.X, self.gamma) @ alpha)
        return np.concatenate(out)


def min_norm_lstsq(Phi, Y):
    """Minimum-norm least-squares solution (pseudo-inverse), for either p < n or p > n."""
    coef, *_ = np.linalg.lstsq(Phi, Y, rcond=None)
    return coef
