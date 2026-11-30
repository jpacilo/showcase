"""The NumPy preprocessing matches the paper's description and TensorFlow's definition."""

import numpy as np

from rethink import data


def test_standardisation_formula():
    rng = np.random.default_rng(0)
    X = rng.random((5, 28, 28, 3)).astype(np.float32)
    Y = data.per_image_standardization(X)
    for x, y in zip(X, Y):
        expected = (x - x.mean()) / max(x.std(), 1 / np.sqrt(x.size))
        np.testing.assert_allclose(y, expected, rtol=1e-5, atol=1e-6)
        assert abs(y.mean()) < 1e-5 and abs(y.std() - 1) < 1e-4


def test_uniform_image_uses_the_floor():
    x = np.full((1, 28, 28, 3), 0.3, dtype=np.float32)
    y = data.per_image_standardization(x)
    assert np.all(np.isfinite(y)) and np.allclose(y, 0, atol=1e-5)


def test_crop_and_shape():
    X = np.random.default_rng(1).integers(0, 256, (4, 32, 32, 3), dtype=np.uint8)
    P = data.preprocess(X)
    assert P.shape == (4, 28, 28, 3) and P.dtype == np.float32
    np.testing.assert_array_equal(data.center_crop(X)[0], X[0, 2:30, 2:30])


def test_shuffled_pixels_share_one_permutation():
    rng = np.random.default_rng(2)
    X = rng.integers(0, 256, (3, 8, 8, 3), dtype=np.uint8)
    X[1] = X[0]
    S = data.shuffled_pixels(X, rng)
    np.testing.assert_array_equal(S[0], S[1])  # same input, same permutation
    assert not np.array_equal(S[0], X[0])


def test_random_pixels_keep_each_images_pixels():
    rng = np.random.default_rng(3)
    X = rng.integers(0, 256, (4, 8, 8, 3), dtype=np.uint8)
    R = data.random_pixels(X, rng)
    for a, b in zip(X, R):
        assert sorted(map(tuple, a.reshape(-1, 3))) == sorted(map(tuple, b.reshape(-1, 3)))


def test_label_corruption_rate():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 10, 100_000)
    for p in [0.2, 0.6, 1.0]:
        z = data.corrupt_labels(y, p, np.random.default_rng(5))
        assert abs(np.mean(z != y) - 0.9 * p) < 0.01  # a random class equals the true one 1 time in 10


def test_gaussian_matches_channel_statistics():
    rng = np.random.default_rng(6)
    X = rng.integers(0, 256, (500, 8, 8, 3), dtype=np.uint8)
    G = data.gaussian_images(X, rng)
    np.testing.assert_allclose(G.mean(axis=(0, 1, 2)), X.mean(axis=(0, 1, 2)), rtol=0.02)
    np.testing.assert_allclose(G.std(axis=(0, 1, 2)), X.std(axis=(0, 1, 2)), rtol=0.02)
