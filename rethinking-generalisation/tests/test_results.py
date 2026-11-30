"""Every number on the page, and the claims the prose makes about the experiments, hold in the logs."""

import pytest

from scripts import claims


def test_prose_numbers_match_the_data():
    assert claims.main(["--check"]) == 0


def test_random_labels_are_memorised(data):
    runs = data("runs")
    for k in ["random_labels", "shuffled_pixels", "random_pixels", "gaussian", "random_labels_wd"]:
        if k in runs:
            assert runs[k]["final"]["train_eval_acc"] >= 99.0, k
    if "random_labels" in runs:
        assert 8.5 <= runs["random_labels"]["final"]["test_acc"] <= 11.5  # chance is 10%


def test_true_labels_close_to_paper(data):
    r = data("runs")["true"]
    assert r["final"]["train_eval_acc"] >= 99.9
    assert abs(r["final"]["test_acc"] - 85.75) < 2  # paper, Table 1, no crop, no weight decay


def test_test_error_grows_with_corruption(data):
    runs = data("runs")
    names = ["true", "corrupt_0.2", "corrupt_0.4", "corrupt_0.6", "corrupt_0.8", "random_labels"]
    accs = [runs[k]["final"]["test_acc"] for k in names if k in runs]
    assert accs == sorted(accs, reverse=True)


def test_clean_examples_are_fitted_before_corrupted_ones(data):
    runs = data("runs")
    for k in ["corrupt_0.2", "corrupt_0.4", "corrupt_0.6", "corrupt_0.8"]:
        if k not in runs:
            continue
        E = runs[k]["epochs"]
        early = E[min(4, len(E) - 1)]
        assert early["train_acc_clean"] > early["train_acc_corrupted"] + 20, k


def test_theorem1_logs(data):
    t = data("theorem1")
    assert all(c["max_error"] < 1e-9 for c in t["toy"])
    for r in t["cifar"]:
        assert r["train_acc"] == 100.0 and r["test_acc"] < 15 and r["weights"] == 2 * r["n"] + r["d"]


def test_kernel_interpolates_and_noise_costs_norm(data):
    k = data("kernel")
    assert all(r["train_acc"] == 100.0 for r in k["runs"])
    for n in k["sizes"]:
        norms = [r["norm"] for r in k["runs"] if r["n"] == n]
        assert norms == sorted(norms), n


def test_dropout_study(data):
    d = data("dropout")
    assert [r["dropout"] for r in d["runs"]] == [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]
    for r in d["runs"]:
        assert abs(r["accuracy"] - r["epochs"][-1]["test_acc"]) < 0.01
