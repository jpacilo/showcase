"""CIFAR-10 loading, the paper's preprocessing, and the randomisation tests.

Preprocessing follows Experimental Setup A of Zhang et al. (2017):
scale to [0, 1], centre-crop 32x32 -> 28x28, then standardise each image on
its own (TensorFlow's per_image_whitening, now per_image_standardization).
"""

import os
import pickle
from pathlib import Path

import numpy as np

from . import NUM_CLASSES

ROOT = Path(__file__).resolve().parent.parent
CIFAR_DIRS = [ROOT / ".cifar" / "cifar-10-batches-py", ROOT / "seed" / "cifar-10-batches-py"]
CROP = 2  # pixels removed from each side: 32 -> 28


def cifar_dir():
    env = os.environ.get("CIFAR_DIR")
    for d in ([Path(env)] if env else []) + CIFAR_DIRS:
        if (d / "test_batch").exists():
            return d
    raise FileNotFoundError("CIFAR-10 not found; run `python -m scripts.fetch_data` or set CIFAR_DIR")


def unpickle_file(path):
    """One CIFAR batch as (uint8 images NHWC, int labels)."""
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    X = np.asarray(d["data"], dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return X, np.asarray(d["labels"], dtype=np.int64)


def load_cifar(split="train"):
    """Raw CIFAR-10 as uint8 NHWC images and int64 labels."""
    d = cifar_dir()
    if split == "test":
        return unpickle_file(d / "test_batch")
    parts = [unpickle_file(d / f"data_batch_{i}") for i in range(1, 6)]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


# Preprocessing --------------------------------------------------------------

def scale(X):
    return X.astype(np.float32) / 255.0


def center_crop(X, crop=CROP):
    return X[..., crop:-crop, crop:-crop, :]


def per_image_standardization(X):
    """(x - mean) / max(std, 1/sqrt(N)), per image, over all pixels and channels.

    Matches tf.image.per_image_standardization; the floor on the standard
    deviation protects uniform images from division by zero.
    """
    X = np.asarray(X, dtype=np.float32)
    axes = tuple(range(X.ndim - 3, X.ndim))
    n = np.prod([X.shape[a] for a in axes])
    mean = X.mean(axis=axes, keepdims=True)
    std = X.std(axis=axes, keepdims=True)
    return ((X - mean) / np.maximum(std, np.float32(1.0 / np.sqrt(n)))).astype(np.float32)


def preprocess(X):
    """uint8 NHWC (or one HWC image) -> float32 standardised 28x28 crops."""
    return per_image_standardization(center_crop(scale(X)))


def to_nchw(X):
    return np.ascontiguousarray(X.transpose(0, 3, 1, 2))


# Randomisation tests (Section 2.1) -------------------------------------------

def corrupt_labels(y, p, rng, num_classes=NUM_CLASSES):
    """With probability p, replace each label by a uniformly random class.

    The replacement may equal the true class, so about p * 9/10 of labels change.
    """
    y = y.copy()
    mask = rng.random(len(y)) < p
    y[mask] = rng.integers(0, num_classes, mask.sum())
    return y


def shuffled_pixels(X, rng):
    """One random permutation of pixel positions, applied to every image."""
    n, h, w, c = X.shape
    perm = rng.permutation(h * w)
    return X.reshape(n, h * w, c)[:, perm].reshape(n, h, w, c)


def random_pixels(X, rng):
    """An independent random permutation of pixel positions for each image."""
    n, h, w, c = X.shape
    flat = X.reshape(n, h * w, c)
    idx = np.argsort(rng.random((n, h * w)), axis=1)
    return np.take_along_axis(flat, idx[:, :, None], axis=1).reshape(n, h, w, c)


def gaussian_images(X, rng):
    """Gaussian noise with the per-channel mean and variance of the real images."""
    Xf = X.astype(np.float32)
    mu = Xf.mean(axis=(0, 1, 2))
    sd = Xf.std(axis=(0, 1, 2))
    return rng.normal(mu, sd, size=X.shape).astype(np.float32)


INPUT_TRANSFORMS = {
    "true": lambda X, rng: X,
    "shuffled": shuffled_pixels,
    "random": random_pixels,
    "gaussian": gaussian_images,
}


def randomise(X_train, y_train, X_test, y_test, *, inputs="true", corruption=0.0, seed=0):
    """Apply one randomisation test to raw images (before preprocessing).

    As in the paper, a shuffled-pixel permutation is shared by train and test;
    random pixels and Gaussian noise are drawn per image; label corruption
    touches the training labels only.
    """
    rng = np.random.default_rng(seed)
    if inputs == "shuffled":
        n_tr = len(X_train)
        both = shuffled_pixels(np.concatenate([X_train, X_test]), rng)
        X_train, X_test = both[:n_tr], both[n_tr:]
    elif inputs in ("random", "gaussian"):
        X_train = INPUT_TRANSFORMS[inputs](X_train, rng)
        X_test = INPUT_TRANSFORMS[inputs](X_test, rng)
    elif inputs != "true":
        raise ValueError(f"unknown input transform {inputs!r}")
    if corruption > 0:
        y_train = corrupt_labels(y_train, corruption, rng)
    return X_train, y_train, X_test, y_test


def random_crop(X, rng, pad=2):
    """Data augmentation for the regulariser runs: random 28x28 crop of the 32x32 image."""
    n = len(X)
    out = np.empty((n, 32 - 2 * pad, 32 - 2 * pad, X.shape[-1]), dtype=X.dtype)
    ox = rng.integers(0, 2 * pad + 1, n)
    oy = rng.integers(0, 2 * pad + 1, n)
    for i in range(n):
        out[i] = X[i, oy[i]:oy[i] + 32 - 2 * pad, ox[i]:ox[i] + 32 - 2 * pad]
    return out
