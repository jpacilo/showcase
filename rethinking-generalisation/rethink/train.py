"""Train MiniGoogLeNet on CIFAR-10 under one randomisation or regularisation setting.

Defaults follow Appendix A of Zhang et al. (2017) for the small Inception:
SGD with momentum 0.9, initial learning rate 0.1, learning rate x0.95 each
epoch, no explicit regularisation. Each run writes a JSON log that the page
reads directly, so every curve on the page is a file in results/runs/.
"""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import data
from .model import MiniGoogLeNet, count_parameters

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "runs"
WEIGHTS = ROOT / "runs"


@dataclass
class Config:
    name: str
    inputs: str = "true"          # true | shuffled | random | gaussian
    corruption: float = 0.0       # label corruption probability p
    weight_decay: float = 0.0
    random_crop: bool = False
    dropout: float = 0.0
    batchnorm: bool = True
    lr: float = 0.1
    momentum: float = 0.9
    lr_decay: float = 0.95        # multiplicative, per epoch
    batch_size: int = 128
    max_epochs: int = 80
    stop_at: float = 99.9         # stop once an epoch's training accuracy reaches this (%)
    fit_at: float = 99.0          # "time to fit": first step whose epoch accuracy reaches this (%)
    seed: int = 0
    log_every: int = 50           # steps between loss samples
    tags: list = field(default_factory=list)


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def evaluate(model, X, y, batch=1000):
    model.eval()
    loss, correct = 0.0, 0
    for i in range(0, len(X), batch):
        out = model(X[i:i + batch])
        loss += F.cross_entropy(out, y[i:i + batch], reduction="sum").item()
        correct += (out.argmax(1) == y[i:i + batch]).sum().item()
    return loss / len(X), 100.0 * correct / len(X)


def prepare(cfg):
    Xtr, ytr = data.load_cifar("train")
    Xte, yte = data.load_cifar("test")
    y_true = ytr.copy()
    Xtr, ytr, Xte, yte = data.randomise(Xtr, ytr, Xte, yte, inputs=cfg.inputs, corruption=cfg.corruption, seed=cfg.seed)
    if cfg.inputs == "gaussian":  # already float noise on the 0..255 scale
        Xtr, Xte = np.clip(Xtr, 0, 255), np.clip(Xte, 0, 255)
    return Xtr, ytr, Xte, yte, y_true


def to_tensor(X, dev, crop=True):
    Xp = data.per_image_standardization(data.center_crop(data.scale(X)) if crop else data.scale(X))
    return torch.from_numpy(data.to_nchw(Xp)).to(dev)


def run(cfg: Config, verbose=True):
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed + 1)
    dev = device()

    Xtr_raw, ytr, Xte_raw, yte, y_true = prepare(cfg)
    clean = torch.from_numpy(ytr == y_true).to(dev)
    Xte = to_tensor(Xte_raw, dev)
    ytr_t, yte_t = torch.from_numpy(ytr).to(dev), torch.from_numpy(yte).to(dev)
    Xtr = None if cfg.random_crop else to_tensor(Xtr_raw, dev)

    model = MiniGoogLeNet(dropout=cfg.dropout, batchnorm=cfg.batchnorm).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.MultiplicativeLR(opt, lambda _: cfg.lr_decay)

    n = len(ytr)
    steps_per_epoch = (n + cfg.batch_size - 1) // cfg.batch_size
    log = {
        "config": asdict(cfg), "params": count_parameters(model), "device": dev.type,
        "n_train": n, "n_corrupted": int((~clean).sum().item()), "steps_per_epoch": steps_per_epoch,
        "loss_curve": [], "epochs": [], "fit_step": None,
    }
    step, t0 = 0, time.time()
    window = torch.zeros((), device=dev)

    for epoch in range(1, cfg.max_epochs + 1):
        if cfg.random_crop:  # fresh crops each epoch; labels stay fixed
            Xtr = to_tensor(data.random_crop(Xtr_raw, rng), dev, crop=False)
        model.train()
        perm = torch.randperm(n, device=dev)
        loss_sum = torch.zeros((), device=dev)
        hit = torch.zeros(n, dtype=torch.bool, device=dev)
        lr = opt.param_groups[0]["lr"]
        for b in range(steps_per_epoch):
            idx = perm[b * cfg.batch_size:(b + 1) * cfg.batch_size]
            out = model(Xtr[idx])
            loss = F.cross_entropy(out, ytr_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            ld = loss.detach()
            loss_sum += ld * len(idx)
            hit[idx] = out.argmax(1) == ytr_t[idx]
            window += ld
            if step % cfg.log_every == 0:  # mean training loss over the last log_every steps
                log["loss_curve"].append([step, round(window.item() / cfg.log_every, 5)])
                window.zero_()
        sched.step()

        train_loss = loss_sum.item() / n
        train_acc = 100.0 * hit.float().mean().item()
        clean_acc = 100.0 * hit[clean].float().mean().item() if clean.any() else None
        noisy_acc = 100.0 * hit[~clean].float().mean().item() if (~clean).any() else None
        test_loss, test_acc = evaluate(model, Xte, yte_t)
        sync(dev)
        row = {
            "epoch": epoch, "step": step, "lr": round(lr, 8),
            "train_loss": round(train_loss, 5), "train_acc": round(train_acc, 3),
            "train_acc_clean": None if clean_acc is None else round(clean_acc, 3),
            "train_acc_corrupted": None if noisy_acc is None else round(noisy_acc, 3),
            "test_loss": round(test_loss, 5), "test_acc": round(test_acc, 3),
            "seconds": round(time.time() - t0, 1),
        }
        log["epochs"].append(row)
        if log["fit_step"] is None and train_acc >= cfg.fit_at:
            log["fit_step"] = step
        if verbose:
            print(f"[{cfg.name}] ep {epoch:3d} step {step:6d} lr {lr:.4f} "
                  f"train {train_loss:.4f}/{train_acc:6.2f}%  test {test_loss:.4f}/{test_acc:6.2f}%  "
                  f"{row['seconds']:.0f}s", flush=True)
        if train_acc >= cfg.stop_at:
            break
        if not np.isfinite(train_loss):
            log["diverged"] = True
            break

    # Final accuracy on the whole (possibly randomised) training set in eval mode,
    # so "fits the training set" does not rest on running averages.
    Xeval = Xtr if not cfg.random_crop else to_tensor(Xtr_raw, dev)
    log["final"] = {
        "train_eval_loss": None, "train_eval_acc": None,
        "test_acc": log["epochs"][-1]["test_acc"],
        "best_test_acc": max(r["test_acc"] for r in log["epochs"]),
        "best_test_epoch": max(log["epochs"], key=lambda r: r["test_acc"])["epoch"],
        "epochs": len(log["epochs"]), "steps": step, "seconds": round(time.time() - t0, 1),
    }
    log["final"]["train_eval_loss"], log["final"]["train_eval_acc"] = map(lambda v: round(v, 4), evaluate(model, Xeval, ytr_t))

    RESULTS.mkdir(parents=True, exist_ok=True)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{cfg.name}.json").write_text(json.dumps(log, separators=(",", ":")))
    torch.save(model.state_dict(), WEIGHTS / f"{cfg.name}.pt")
    if verbose:
        print(f"[{cfg.name}] done: {log['final']}", flush=True)
    return log
