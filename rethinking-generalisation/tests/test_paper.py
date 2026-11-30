"""Figures the page quotes from Zhang et al. (2017), checked against the paper.

The values below are copied from the paper (arXiv:1611.03530v2); each comment
says where. If the page or js/figures.js quotes a different value, a test fails.
"""

import json
import re

from conftest import ROOT

PAGE = (ROOT / "index.html").read_text()
FIGURES_JS = (ROOT / "js" / "figures.js").read_text()

# Table 1, Inception rows: test accuracy (%) by setting.
TABLE1_INCEPTION = {"true": 85.75, "wd": 86.03, "crop": 89.31, "random_labels": 9.78}
# Table 1: parameter count of the small Inception network (no batch norm).
INCEPTION_PARAMS = "1,649,402"
# Section 5: a Gaussian kernel on CIFAR-10 pixels "achieves 46% test error".
KERNEL_CIFAR_ACC = 54
# Section 5: MNIST minimum-norm solution, l2 norm about 220 without and 390 with wavelet preprocessing.
MNIST_NORMS = (220, 390)
# Verbatim phrases the page quotes (abstract, Section 1 contributions).
QUOTES = [
    "deep neural networks easily fit random labels",
    "qualitatively unaffected by explicit regularization",
    "neither necessary nor by itself sufficient",
]


def test_regularisation_table_uses_table1():
    m = re.search(r"const PAPER = \{([^}]*)\}", FIGURES_JS)
    assert m, "PAPER constant not found in js/figures.js"
    quoted = {k: float(v) for k, v in re.findall(r"(\w+): ([\d.]+)", m.group(1))}
    assert quoted == TABLE1_INCEPTION


def test_prose_quotes_table1_test_accuracy():
    assert f"(paper: {TABLE1_INCEPTION['true']}%)" in PAGE


def test_parameter_count_matches_paper():
    arch = json.loads((ROOT / "data" / "architecture.json").read_text())
    assert f"{arch['params_no_bn']:,}" == INCEPTION_PARAMS
    assert "the exact count the paper reports" in PAGE


def test_kernel_and_mnist_figures():
    assert f"the paper reports {KERNEL_CIFAR_ACC}%" in PAGE
    assert f"from {MNIST_NORMS[0]} to {MNIST_NORMS[1]}" in PAGE


def test_quotes_are_verbatim():
    text = re.sub(r"<[^>]+>", "", PAGE).lower()
    for q in QUOTES:
        assert q in text, q
