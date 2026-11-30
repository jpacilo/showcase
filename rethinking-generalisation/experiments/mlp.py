"""MLP experiments (CPU is fine).

    python -m experiments.mlp corruption   # MLP 1x512 on all of CIFAR-10, p = 0 ... 1

Writes results/mlp_corruption.json.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from rethink import data
from rethink.mlp import flat_inputs, train_mlp

RESULTS = Path(__file__).resolve().parent.parent / "results"
CORRUPTION = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def corruption():
    Xtr_raw, ytr_true = data.load_cifar("train")
    Xte_raw, yte = data.load_cifar("test")
    Xtr, Xte = flat_inputs(Xtr_raw), flat_inputs(Xte_raw)
    out = {"model": "MLP 1x512", "lr": 0.01, "lr_decay": 0.95, "batch_size": 128, "runs": []}
    for p in CORRUPTION:
        ytr = data.corrupt_labels(ytr_true, p, np.random.default_rng(1)) if p > 0 else ytr_true
        t0 = time.time()
        r = train_mlp(Xtr, ytr, Xte, yte, width=512, epochs=100, stop_at=99.9, clean=ytr == ytr_true, seed=0)
        r.pop("model")
        r.update(corruption=p, seconds=round(time.time() - t0, 1))
        print(f"p={p}: train {r['train_acc']} test {r['test_acc']} in {len(r['epochs'])} epochs, {r['seconds']}s", flush=True)
        out["runs"].append(r)
        (RESULTS / "mlp_corruption.json").write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    torch.set_num_threads(6)
    RESULTS.mkdir(exist_ok=True)
    {"corruption": corruption}[sys.argv[1]]()
