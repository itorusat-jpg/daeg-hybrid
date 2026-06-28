"""
benchmarks/hybrid_benchmark.py

Three-way comparison on a noisy digits classification task:
  - Pure Adam        (torch.optim.Adam)
  - DAEG PURE        (daeg-pure's DAEGOptimizer, as a gradient pre-processor on Adam)
  - DAEG HYBRID      (AdamWithDAEGModulation — the Adam drop-in)

Mirrors daeg-pure's benchmarks/noise_benchmark.py style: sweeps label noise,
reports test accuracy + last-epoch gradient-norm std, writes results CSV.

NOTE: DAEG PURE lives in the sibling project. We add it to sys.path explicitly
below so this benchmark can import it without installing daeg-pure as a package.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from daeg import AdamWithDAEGModulation

# --- Import DAEG PURE from the sibling project (read-only reference) -----------
PURE_PATH = r"D:\Daeg projects\daeg-pure"
if PURE_PATH not in sys.path:
    sys.path.insert(0, PURE_PATH)

NOISE_LEVELS = [0.0, 0.2, 0.4, 0.6]
SEED = 42
EPOCHS = 20
BATCH_SIZE = 32
LR = 0.005
DEVICE = "cpu"
N_CLASSES = 10


def inject_noise(y, noise, n_classes=N_CLASSES):
    rng = np.random.default_rng(SEED)
    y_np = y.copy()
    n_corrupt = int(noise * len(y_np))
    idx = rng.choice(len(y_np), size=n_corrupt, replace=False)
    y_np[idx] = rng.integers(0, n_classes, size=n_corrupt)
    return y_np


def make_model():
    torch.manual_seed(SEED)
    return nn.Sequential(
        nn.Linear(64, 64), nn.ReLU(),
        nn.Linear(64, 32), nn.ReLU(),
        nn.Linear(32, N_CLASSES),
    ).to(DEVICE)


def _batches(X, y, batch_size, rng):
    idx = rng.permutation(len(X))
    for start in range(0, len(X), batch_size):
        sel = idx[start:start + batch_size]
        yield X[sel], y[sel]


def _grad_norm(model):
    return float(np.sqrt(sum(
        p.grad.detach().pow(2).sum().item()
        for p in model.parameters() if p.grad is not None
    )))


def _evaluate(model, X_te, y_te):
    model.eval()
    with torch.no_grad():
        acc = float((model(X_te).argmax(dim=1) == y_te).float().mean().item())
    return acc


def train_adam(X_tr, y_tr, X_te, y_te, epochs=EPOCHS):
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rng = np.random.default_rng(SEED)
    last = []
    for epoch in range(epochs):
        gns = []
        for xb, yb in _batches(X_tr, y_tr, BATCH_SIZE, rng):
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            gns.append(_grad_norm(model))
            opt.step()
        if epoch == epochs - 1:
            last = gns
    return _evaluate(model, X_te, y_te), float(np.std(last)) if last else 0.0


def train_hybrid(X_tr, y_tr, X_te, y_te, epochs=EPOCHS):
    model = make_model()
    opt = AdamWithDAEGModulation(model.parameters(), lr=LR)
    rng = np.random.default_rng(SEED)
    last = []
    for epoch in range(epochs):
        gns = []
        for xb, yb in _batches(X_tr, y_tr, BATCH_SIZE, rng):
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            gns.append(_grad_norm(model))
            opt.step()
        if epoch == epochs - 1:
            last = gns
    return _evaluate(model, X_te, y_te), float(np.std(last)) if last else 0.0


def train_pure(X_tr, y_tr, X_te, y_te, epochs=EPOCHS):
    """DAEG PURE: modulate Adam's gradients via DAEGOptimizer pre-processor."""
    import copy
    from daeg.core import DAEGOptimizer
    from daeg.configs import CONFIG_DEFAULT

    cfg = copy.deepcopy(CONFIG_DEFAULT)
    n_batches = max(1, len(X_tr) // BATCH_SIZE)
    cfg["training"]["total_steps"] = epochs * n_batches
    cfg["model_params"]["base_lr"] = LR

    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    daeg = DAEGOptimizer(cfg)
    rng = np.random.default_rng(SEED)
    total_steps = cfg["training"]["total_steps"]
    step = 0
    last = []
    for epoch in range(epochs):
        gns = []
        for xb, yb in _batches(X_tr, y_tr, BATCH_SIZE, rng):
            opt.zero_grad()
            logits = model(xb)
            probs = F.softmax(logits, dim=1).mean(dim=0).detach()
            loss_t = F.cross_entropy(logits, yb)
            loss_t.backward()
            step += 1
            rhythm = min(1.0, step / total_steps)
            gns.append(_grad_norm(model))
            loss_val = float(loss_t.item())
            for p in model.parameters():
                if p.grad is None:
                    continue
                p.grad = daeg.modulate_gradient(p.grad, probs, loss_val, rhythm, id(p))
            opt.step()
        if epoch == epochs - 1:
            last = gns
    return _evaluate(model, X_te, y_te), float(np.std(last)) if last else 0.0


def run(output_dir=Path("results"), epochs=EPOCHS):
    output_dir.mkdir(exist_ok=True, parents=True)
    digits = load_digits()
    X_all, y_all = digits.data, digits.target.astype(np.int64)
    X_tr_raw, X_te_raw, y_tr_raw, y_te = train_test_split(
        X_all, y_all, test_size=0.25, random_state=SEED, stratify=y_all
    )
    scaler = StandardScaler().fit(X_tr_raw)
    X_tr_s = scaler.transform(X_tr_raw)
    X_te_s = scaler.transform(X_te_raw)
    X_test = torch.tensor(X_te_s, dtype=torch.float32, device=DEVICE)
    y_test = torch.tensor(y_te, dtype=torch.long, device=DEVICE)

    runners = [
        ("Adam", train_adam),
        ("DAEG_PURE", train_pure),
        ("DAEG_HYBRID", train_hybrid),
    ]

    results = []
    for noise in NOISE_LEVELS:
        y_tr_noisy = inject_noise(y_tr_raw, noise)
        X_train = torch.tensor(X_tr_s, dtype=torch.float32, device=DEVICE)
        y_train = torch.tensor(y_tr_noisy, dtype=torch.long, device=DEVICE)
        for name, fn in runners:
            acc, grad_std = fn(X_train, y_train, X_test, y_test, epochs=epochs)
            results.append({
                "noise": noise, "optimizer": name,
                "accuracy": acc, "grad_std": grad_std,
            })
            print(f"noise={noise:.1f} optimizer={name:12s} acc={acc:.4f} grad_std={grad_std:.4f}")

    path = output_dir / "hybrid_benchmark.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["noise", "optimizer", "accuracy", "grad_std"])
        writer.writeheader()
        writer.writerows(results)
    print(f"Wrote {path}")
    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--output-dir", type=Path, default=Path("results"))
    args = ap.parse_args()
    run(output_dir=args.output_dir, epochs=args.epochs)
