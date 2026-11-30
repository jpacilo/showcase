"""Linear-model and expressivity experiments (NumPy/SciPy, CPU).

    python -m experiments.linear kernel        # min-norm Gaussian-kernel interpolation, n up to 20,000
    python -m experiments.linear theorem       # Theorem 1 constructions (toy + CIFAR-10)

Writes results/kernel.json and results/theorem1.json.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from rethink import data
from rethink.expressivity import construct, evaluate, evaluate_projection, n_weights
from rethink.linear import KernelInterpolator, gaussian_kernel, median_gamma, one_hot
from rethink.mlp import flat_inputs

RESULTS = Path(__file__).resolve().parent.parent / "results"
CORRUPTION = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def load_flat():
    Xtr_raw, ytr = data.load_cifar("train")
    Xte_raw, yte = data.load_cifar("test")
    return flat_inputs(Xtr_raw).astype(np.float64), ytr, flat_inputs(Xte_raw).astype(np.float64), yte


def kernel():
    Xtr, ytr, Xte, yte = load_flat()
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(ytr))
    gamma = median_gamma(Xtr, rng)
    sizes = [500, 1000, 2000, 5000, 10000, 20000]
    out = {"kernel": "gaussian", "gamma": gamma, "bandwidth_rule": "1 / median squared distance",
           "n_test": len(yte), "sizes": sizes, "corruption": CORRUPTION, "runs": []}
    for n in sizes:
        idx = perm[:n]
        X, y_true = Xtr[idx], ytr[idx]
        t0 = time.time()
        interp = KernelInterpolator(X, gamma)
        # check interpolation on a sample of training rows without keeping K in memory twice
        chk = rng.choice(n, size=min(500, n), replace=False)
        Kchk = gaussian_kernel(X[chk], X, gamma)
        for p in CORRUPTION:
            y = data.corrupt_labels(y_true, p, np.random.default_rng(1)) if p > 0 else y_true
            Y = one_hot(y)
            alpha, norm, _ = interp.fit(Y)
            train_acc = 100.0 * np.mean((Kchk @ alpha).argmax(1) == y[chk])
            residual = float(np.abs(Kchk @ alpha - Y[chk]).max())
            test_acc = 100.0 * np.mean(interp.predict(alpha, Xte).argmax(1) == yte)
            row = {"n": n, "corruption": p, "train_acc": round(train_acc, 2), "test_acc": round(test_acc, 2),
                   "norm": round(norm, 3), "max_residual": residual}
            print(row, flush=True)
            out["runs"].append(row)
        print(f"n={n} took {time.time() - t0:.1f}s", flush=True)
        del interp
        (RESULTS / "kernel.json").write_text(json.dumps(out, separators=(",", ":")))


def theorem():
    out = {"toy": [], "cifar": []}
    # Toy: n points in the plane with random class labels 0..9, for the interactive plot.
    for n in range(2, 13):
        for seed in range(6):
            rng = np.random.default_rng(1000 * n + seed)
            Z = rng.uniform(-1, 1, size=(n, 2))
            y = rng.integers(0, 10, n).astype(float)
            net = construct(Z, y, rng)
            xs = net["x_sorted"]
            pad = 0.15 * (xs[-1] - xs[0] + 1e-9)
            # c is piecewise linear with kinks at the biases b_j, so its knots draw it exactly
            knots = np.concatenate([[xs[0] - pad], net["b"][net["b"] > xs[0] - pad], [xs[-1] + pad]])
            out["toy"].append({
                "n": n, "seed": seed, "d": 2, "weights": n_weights(n, 2),
                "x": np.round(xs, 5).tolist(), "y": y[net["order"]].tolist(),
                "b": np.round(net["b"], 5).tolist(), "w": np.round(net["w"], 4).tolist(),
                "knots": np.round(knots, 5).tolist(), "c": np.round(evaluate_projection(net, knots), 4).tolist(),
                "max_error": float(np.abs(evaluate(net, Z) - y).max()),
            })
    # CIFAR-10: memorise random labels of n training images with exactly 2n + d weights.
    Xtr, ytr, Xte, yte = load_flat()
    rng = np.random.default_rng(0)
    for n in [100, 1000, 5000]:
        idx = rng.permutation(len(ytr))[:n]
        for labels in ["true", "random"]:
            y = ytr[idx] if labels == "true" else rng.integers(0, 10, n)
            net = construct(Xtr[idx], y.astype(float), np.random.default_rng(n))
            fit = evaluate(net, Xtr[idx])
            test = evaluate(net, Xte)
            row = {"n": n, "d": Xtr.shape[1], "labels": labels, "weights": n_weights(n, Xtr.shape[1]),
                   "train_acc": round(100.0 * np.mean(np.clip(np.rint(fit), 0, 9) == y), 2),
                   "max_error": float(np.abs(fit - y).max()),
                   "test_acc": round(100.0 * np.mean(np.clip(np.rint(test), 0, 9) == yte), 2),
                   "max_abs_w": float(np.abs(net["w"]).max())}
            print(row, flush=True)
            out["cifar"].append(row)
    (RESULTS / "theorem1.json").write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    for job in sys.argv[1:]:
        {"kernel": kernel, "theorem": theorem}[job]()
