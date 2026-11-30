"""Feature-map sizes and parameter counts for every layer of MiniGoogLeNet.

The analytic table (from the output-size formula) is the one the page shows;
`traced_shapes` runs a real forward pass so the tests can check the two agree.
"""

import torch

from .model import BLOCKS, STEM_CHANNELS, MiniGoogLeNet

INPUT = (28, 28, 3)


def calc_output_size(L, F, S, P):
    """Output width of a conv or pool: floor((L - F + 2P) / S) + 1.

    L: input width, F: kernel size, S: stride, P: zero padding.
    """
    return (L - F + 2 * P) // S + 1


def conv_params(c_in, c_out, k, batchnorm=True):
    """Weights + biases of a k x k conv, plus batch norm's scale and shift."""
    return c_in * c_out * k * k + c_out + (2 * c_out if batchnorm else 0)


def layer_table(batchnorm=True):
    """One row per block, each with its branches, sizes and parameter counts."""
    L, C = INPUT[0], INPUT[2]
    rows = []

    def branch(kind, k, s, p, c_out, c_in, L_in):
        out = calc_output_size(L_in, k, s, p)
        params = 0 if kind == "maxpool" else conv_params(c_in, c_out, k, batchnorm)
        return {"kind": kind, "k": k, "s": s, "p": p, "filters": c_out, "in": [L_in, L_in, c_in],
                "out": [out, out, c_out], "params": params,
                "formula": f"⌊({L_in} − {k} + 2·{p}) / {s}⌋ + 1 = {out}"}

    b = branch("conv", 3, 1, 0, STEM_CHANNELS, C, L)
    rows.append({"name": "conv1", "type": "conv", "label": "Conv module", "branches": [b],
                 "in": [L, L, C], "out": b["out"], "params": b["params"]})
    L, C = b["out"][0], b["out"][2]

    for name, kind, args in BLOCKS:
        if kind == "inception":
            ch1, ch3 = args
            br = [branch("conv", 1, 1, 0, ch1, C, L), branch("conv", 3, 1, 1, ch3, C, L)]
            label = f"Inception module · {ch1} + {ch3}"
        else:
            (ch3,) = args
            br = [branch("conv", 3, 2, 0, ch3, C, L), branch("maxpool", 3, 2, 0, C, C, L)]
            label = f"Downsample module · {ch3} + pool"
        out_L = br[0]["out"][0]
        assert all(x["out"][0] == out_L for x in br), f"{name}: branches disagree in size"
        out_C = sum(x["out"][2] for x in br)
        rows.append({"name": name, "type": kind, "label": label, "branches": br,
                     "in": [L, L, C], "out": [out_L, out_L, out_C], "params": sum(x["params"] for x in br)})
        L, C = out_L, out_C

    rows.append({"name": "global_avg_pool", "type": "pool", "label": "Global average pool", "branches": [],
                 "in": [L, L, C], "out": [1, 1, C], "params": 0})
    rows.append({"name": "fc", "type": "fc", "label": "Fully connected · 10-way", "branches": [],
                 "in": [1, 1, C], "out": [1, 1, 10], "params": C * 10 + 10})
    return rows


def total_params(batchnorm=True):
    return sum(r["params"] for r in layer_table(batchnorm))


def traced_shapes(batchnorm=True):
    """Output shape (H, W, C) of every top-level block from a real forward pass."""
    model = MiniGoogLeNet(batchnorm=batchnorm).eval()
    shapes = {}
    hooks = [getattr(model, name).register_forward_hook(
        lambda m, i, o, name=name: shapes.__setitem__(name, (o.shape[2], o.shape[3], o.shape[1])))
        for name in ["conv1"] + [b[0] for b in BLOCKS]]
    with torch.no_grad():
        model(torch.zeros(1, INPUT[2], INPUT[0], INPUT[1]))
    for h in hooks:
        h.remove()
    return shapes
