"""Turn experiment outputs into the compact JSON files the page reads (data/*.json).

    python -m scripts.export            # everything whose inputs exist
    python -m scripts.export explorer   # one part

Inputs: results/ (from experiments/), runs/*.pt (weights) and, for the
original dropout study, seed/results/*.csv when present (its export is kept
in data/ so the page does not need seed/).
"""

import base64
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

from rethink import LABELS, data
from rethink.shapes import layer_table, total_params

ROOT = Path(__file__).resolve().parent.parent
RESULTS, OUT, SEED = ROOT / "results", ROOT / "data", ROOT / "seed" / "results"
DROPOUTS = ["00", "01", "03", "05", "07", "09"]


def write(name, obj):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, separators=(",", ":"), ensure_ascii=False))
    print(f"wrote data/{name} ({(OUT / name).stat().st_size / 1024:.0f} KB)")


def b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()).decode()


def confusion(labels, preds, k=10):
    M = np.zeros((k, k), dtype=int)
    np.add.at(M, (labels, preds), 1)
    return M


# ---------------------------------------------------------------------------

def architecture():
    write("architecture.json", {
        "input": [28, 28, 3], "layers": layer_table(),
        "params": total_params(), "params_no_bn": total_params(batchnorm=False),
    })


def dropout():
    """The original dropout study: batch 16, lr 0.01 x0.95 per epoch, 20 epochs, test set as validation."""
    if not SEED.exists():
        print("seed/results missing; keeping existing data/dropout.json")
        return
    minutes = {m[0]: float(m[1]) for m in re.findall(r"dropout (\d\d): ([\d.]+) mins", (SEED / "time_elapsed__dropout_experiments.txt").read_text())}
    runs = []
    for key in DROPOUTS:
        with open(SEED / f"learning_curves__dropout_{key}.csv") as f:
            rows = list(csv.DictReader(f))
        with open(SEED / f"confusion_matrix__dropout_{key}.csv") as f:
            pl = np.array([[int(r["pred"]), int(r["label"])] for r in csv.DictReader(f)])
        M = confusion(pl[:, 1], pl[:, 0])
        runs.append({
            "dropout": int(key) / 10, "minutes": round(minutes[key], 2),
            "epochs": [{"epoch": int(r["epoch"]), "train_loss": round(float(r["train_loss"]), 4),
                        "test_loss": round(float(r["valid_loss"]), 4), "train_acc": round(float(r["train_acc"]), 2),
                        "test_acc": round(float(r["valid_acc"]), 2), "lr": float(r["lr"])} for r in rows],
            "accuracy": round(100 * np.trace(M) / M.sum(), 2),
        })
    write("dropout.json", {"labels": LABELS, "batch_size": 16, "lr": 0.01, "lr_decay": 0.95, "epochs": 20,
                           "device": "Apple M3 Pro (MPS)", "runs": runs})


def preprocessing():
    """One test image per class, at each preprocessing stage."""
    X, y = data.load_cifar("test")
    rng = np.random.default_rng(3)
    items = []
    for c in range(10):
        i = int(rng.choice(np.flatnonzero(y == c)))
        raw = X[i]
        scaled = data.scale(raw)
        crop = data.center_crop(scaled)
        std = data.per_image_standardization(crop)
        lo, hi = float(std.min()), float(std.max())
        items.append({
            "index": i, "label": LABELS[c],
            "raw": b64(raw), "crop": b64(np.rint(crop * 255)),
            # display only: map the standardised values back onto 0..255 (min-max per image)
            "std": b64(np.rint((std - lo) / (hi - lo) * 255)),
            "mean": round(float(crop.mean()), 4), "sd": round(float(crop.std()), 4),
            "std_min": round(lo, 3), "std_max": round(hi, 3),
        })
    # The randomisation tests applied to the first image (cropped, for display)
    rng = np.random.default_rng(0)
    base = X[items[3]["index"]][None]  # the cat
    stats = X.astype(np.float32)
    gauss = rng.normal(stats.mean(axis=(0, 1, 2)), stats.std(axis=(0, 1, 2)), size=base.shape)
    variants = {
        "true": base, "shuffled": data.shuffled_pixels(base, rng),
        "random": data.random_pixels(base, rng), "gaussian": np.clip(np.rint(gauss), 0, 255),
    }
    write("preprocessing.json", {"labels": LABELS, "items": items,
                                 "variants": {k: b64(v[0]) for k, v in variants.items()}, "variant_label": items[3]["label"]})


def runs():
    """MiniGoogLeNet runs: per-epoch logs, loss curves (thinned) and summaries."""
    files = sorted((RESULTS / "runs").glob("*.json"))
    if not files:
        print("no MiniGoogLeNet runs yet")
        return
    out = {}
    for f in files:
        r = json.loads(f.read_text())
        curve = r["loss_curve"]
        step = max(1, len(curve) // 400)
        out[f.stem] = {
            "config": {k: r["config"][k] for k in ["inputs", "corruption", "weight_decay", "random_crop", "dropout",
                                                   "batchnorm", "lr", "lr_decay", "batch_size", "max_epochs", "fit_at", "stop_at"]},
            "params": r["params"], "n_corrupted": r["n_corrupted"], "steps_per_epoch": r["steps_per_epoch"],
            "fit_step": r["fit_step"], "final": r["final"], "diverged": r.get("diverged", False),
            "loss_curve": curve[::step], "epochs": r["epochs"],
        }
    write("runs.json", out)


def copy_results():
    for name in ["mlp_corruption.json", "kernel.json", "theorem1.json"]:
        p = RESULTS / name
        if p.exists():
            obj = json.loads(p.read_text())
            write(name, obj)


def explorer(n_per_class=4):
    """Predictions of the true-label and random-label networks on sample training and test images."""
    import torch
    from rethink.model import MiniGoogLeNet

    w_true, w_rand = ROOT / "runs" / "true.pt", ROOT / "runs" / "random_labels.pt"
    if not (w_true.exists() and w_rand.exists()):
        print("weights for true / random_labels missing; skipping explorer")
        return
    models = {}
    for key, path in [("true", w_true), ("random", w_rand)]:
        m = MiniGoogLeNet()
        m.load_state_dict(torch.load(path, map_location="cpu"))
        models[key] = m.eval()

    Xtr, ytr = data.load_cifar("train")
    Xte, yte = data.load_cifar("test")
    # the random labels the random-label network was trained on (same seed as rethink.train)
    _, y_rand, _, _ = data.randomise(Xtr, ytr, Xte, yte, corruption=1.0, seed=0)
    rng = np.random.default_rng(5)

    def pick(y):
        return np.concatenate([rng.choice(np.flatnonzero(y == c), n_per_class, replace=False) for c in range(10)])

    def probs(m, X):
        with torch.no_grad():
            x = torch.from_numpy(data.to_nchw(data.preprocess(X)))
            return torch.softmax(m(x), 1).numpy()

    out = {"labels": LABELS, "sets": {}}
    for split, X, y, idx in [("train", Xtr, ytr, pick(ytr)), ("test", Xte, yte, pick(yte))]:
        P = {k: probs(m, X[idx]) for k, m in models.items()}
        items = []
        for j, i in enumerate(idx):
            items.append({
                "index": int(i), "label": int(y[i]), "img": b64(X[i]),
                "random_label": int(y_rand[i]) if split == "train" else None,
                "p_true": np.round(P["true"][j], 3).tolist(), "p_random": np.round(P["random"][j], 3).tolist(),
            })
        out["sets"][split] = items

    # whole-set agreement numbers for the captions
    def full_acc(m, X, y):
        hit = 0
        for i in range(0, len(X), 2000):
            hit += (probs(m, X[i:i + 2000]).argmax(1) == y[i:i + 2000]).sum()
        return round(100 * hit / len(X), 2)

    out["summary"] = {
        "true_on_test": full_acc(models["true"], Xte, yte),
        "random_on_test": full_acc(models["random"], Xte, yte),
        "random_on_its_train_labels": full_acc(models["random"], Xtr, y_rand),
        "random_on_true_train_labels": full_acc(models["random"], Xtr, ytr),
    }
    # average probability each network puts on its top class over the test set
    for key in ["true", "random"]:
        top = np.concatenate([probs(models[key], Xte[i:i + 2000]).max(1) for i in range(0, len(Xte), 2000)])
        out["summary"][f"{key}_test_confidence"] = round(100 * float(top.mean()), 1)
    write("explorer.json", out)


PARTS = {"architecture": architecture, "dropout": dropout, "preprocessing": preprocessing, "runs": runs,
         "results": copy_results, "explorer": explorer}

if __name__ == "__main__":
    for name in sys.argv[1:] or PARTS:
        PARTS[name]()
