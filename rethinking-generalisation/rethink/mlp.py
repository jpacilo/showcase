"""One-hidden-layer perceptrons, the paper's simplest baseline ("MLP 1x512").

Used for the label-corruption sweep on all of CIFAR-10, to set beside MiniGoogLeNet.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, d_in, width, n_out):
        super().__init__()
        self.hidden = nn.Linear(d_in, width)
        self.out = nn.Linear(width, n_out)

    def forward(self, x):
        return self.out(F.relu(self.hidden(x)))


def n_params(d_in, width, n_out):
    return (d_in + 1) * width + (width + 1) * n_out


@torch.no_grad()
def accuracy(model, X, y, batch=5000):
    model.eval()
    hit = 0
    for i in range(0, len(X), batch):
        hit += (model(X[i:i + batch]).argmax(1) == y[i:i + batch]).sum().item()
    return 100.0 * hit / len(X)


def train_mlp(Xtr, ytr, Xte, yte, *, width=512, n_out=10, epochs=100, lr=0.01, momentum=0.9,
              lr_decay=0.95, batch_size=128, stop_at=100.0, seed=0, clean=None, device="cpu", verbose=False):
    """SGD on cross-entropy. Returns a per-epoch log and final eval-mode accuracies.

    `clean` (bool array, optional) marks training examples whose label is the
    true one, so the log can split training accuracy into clean and corrupted.
    """
    torch.manual_seed(seed)
    Xtr, Xte = torch.as_tensor(Xtr, device=device), torch.as_tensor(Xte, device=device)
    ytr, yte = torch.as_tensor(ytr, device=device), torch.as_tensor(yte, device=device)
    model = MLP(Xtr.shape[1], width, n_out).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    sched = torch.optim.lr_scheduler.MultiplicativeLR(opt, lambda _: lr_decay)
    n = len(ytr)
    clean_t = None if clean is None else torch.as_tensor(clean, device=device)
    log = []
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        loss_sum = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(idx)
        sched.step()
        with torch.no_grad():
            model.eval()
            pred = torch.cat([model(Xtr[i:i + 5000]).argmax(1) for i in range(0, n, 5000)])
            hit = pred == ytr
        row = {"epoch": epoch, "train_loss": round(loss_sum / n, 5),
               "train_acc": round(100.0 * hit.float().mean().item(), 3),
               "test_acc": round(accuracy(model, Xte, yte), 3)}
        if clean_t is not None:
            row["train_acc_clean"] = round(100.0 * hit[clean_t].float().mean().item(), 3) if clean_t.any() else None
            row["train_acc_corrupted"] = round(100.0 * hit[~clean_t].float().mean().item(), 3) if (~clean_t).any() else None
        log.append(row)
        if verbose:
            print(f"  w{width} ep {epoch} {row}", flush=True)
        if row["train_acc"] >= stop_at:
            break
    return {"epochs": log, "train_acc": log[-1]["train_acc"], "test_acc": log[-1]["test_acc"],
            "params": n_params(Xtr.shape[1], width, n_out), "model": model}


def flat_inputs(X_raw):
    """Paper preprocessing, then flatten each 28x28x3 image to a 2,352-vector."""
    from .data import preprocess
    Xp = preprocess(X_raw)
    return np.ascontiguousarray(Xp.reshape(len(Xp), -1))
