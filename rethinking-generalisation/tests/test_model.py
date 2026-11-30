"""MiniGoogLeNet matches the paper's Figure 3 and parameter count, and the page's table matches the model."""

import torch

from rethink.model import MiniGoogLeNet, count_parameters
from rethink.shapes import calc_output_size, layer_table, total_params, traced_shapes


def test_parameter_count_matches_paper():
    # Table 1 of Zhang et al. (2017): Inception, 1,649,402 parameters
    assert count_parameters(MiniGoogLeNet(batchnorm=False)) == 1_649_402
    assert count_parameters(MiniGoogLeNet()) == 1_652_826
    assert total_params(batchnorm=False) == 1_649_402
    assert total_params() == count_parameters(MiniGoogLeNet())


def test_table_shapes_match_a_forward_pass():
    traced = traced_shapes()
    for row in layer_table():
        if row["name"] in traced:
            assert tuple(row["out"]) == traced[row["name"]], row["name"]


def test_output_size_formula():
    assert calc_output_size(28, 3, 1, 0) == 26
    assert calc_output_size(26, 3, 2, 0) == 12
    assert calc_output_size(12, 3, 2, 0) == 5
    assert calc_output_size(26, 3, 1, 1) == 26


def test_forward():
    out = MiniGoogLeNet(dropout=0.5).eval()(torch.zeros(2, 3, 28, 28))
    assert out.shape == (2, 10)
