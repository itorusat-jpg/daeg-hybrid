"""
benchmark.py — single-file DAEG HYBRID + DAEG PURE benchmark for Google Colab / Kaggle.

Run:
    python benchmark.py

What it does:
    - pip installs everything needed
    - clones github.com/itorusat-jpg/daeg-hybrid and github.com/itorusat-jpg/daeg-pure
      next to this script (or reuses them if already present / already on sys.path)
    - compares 4 optimizers: Adam, AdamW, DAEG HYBRID (AdamWithDAEGModulation),
      DAEG PURE (SGD + DAEGOptimizer gradient modulation)
    - on 3 datasets: CIFAR-10 (ResNet-18), CIFAR-100 (ResNet-18), sklearn covtype (MLP)
    - 50 epochs, batch=128 (CIFAR) / batch=256 (tabular), seeds 42/123/456
    - saves results.csv incrementally (after every dataset, and after every run)
    - prints progress every 10 epochs
    - prints a final summary table: accuracy mean±std, grad_std, time
"""

# ───────────────────────── 0. pip install ─────────────────────────
import subprocess
import sys


def _pip_install(pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)


_pip_install([
    "torch", "torchvision", "numpy", "scikit-learn", "pandas",
])

# ───────────────────────── 1. clone DAEG repos ─────────────────────────
import os
import shutil

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
HYBRID_DIR = os.path.join(REPO_DIR, "daeg-hybrid")
PURE_DIR = os.path.join(REPO_DIR, "daeg-pure")


def _ensure_repo(path, url):
    if os.path.isdir(os.path.join(path, "daeg")):
        return  # already present (e.g. this script lives inside daeg-hybrid already)
    if shutil.which("git") is None:
        raise RuntimeError("git is required to clone DAEG repos but was not found on PATH")
    subprocess.run(["git", "clone", "--depth", "1", url, path], check=True)


# If this file is already running from inside a checkout of daeg-hybrid, reuse it.
if os.path.isdir(os.path.join(REPO_DIR, "daeg")) and os.path.isfile(
    os.path.join(REPO_DIR, "daeg", "hybrid.py")
):
    HYBRID_DIR = REPO_DIR
else:
    _ensure_repo(HYBRID_DIR, "https://github.com/itorusat-jpg/daeg-hybrid.git")

_ensure_repo(PURE_DIR, "https://github.com/itorusat-jpg/daeg-pure.git")

# DAEG HYBRID's daeg/hybrid.py takes priority on sys.path; DAEG PURE's daeg package
# is imported under an alias to avoid colliding with daeg-hybrid's own `daeg` package
# (both repos use the top-level package name `daeg`).
sys.path.insert(0, HYBRID_DIR)

import importlib.util as _ilu


def _load_module_from_path(mod_name, file_path):
    spec = _ilu.spec_from_file_location(mod_name, file_path)
    mod = _ilu.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_package_as(alias, pkg_dir):
    """Load a whole `daeg` package directory under a different top-level name
    (`daeg_pure`), so it doesn't collide with daeg-hybrid's `daeg` package."""
    init_path = os.path.join(pkg_dir, "daeg", "__init__.py")
    spec = _ilu.spec_from_file_location(
        alias, init_path, submodule_search_locations=[os.path.join(pkg_dir, "daeg")]
    )
    mod = _ilu.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


daeg_pure_pkg = _load_package_as("daeg_pure", PURE_DIR)
DAEGOptimizer = daeg_pure_pkg.DAEGOptimizer
CONFIG_DEFAULT = daeg_pure_pkg.CONFIG_DEFAULT

from daeg.hybrid import AdamWithDAEGModulation  # noqa: E402  (daeg-hybrid's own package)

# ───────────────────────── 2. imports ─────────────────────────
import copy
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RESULTS_DIR = Path(REPO_DIR) / "results"
RESULTS_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[setup] device = {DEVICE}")

SEEDS = [42, 123, 456]
LR = 1e-3
EPOCHS_IMG = 50
EPOCHS_TAB = 50
BATCH_CIFAR = 128
BATCH_TAB = 256
PROGRESS_EVERY = 10

OPTIMIZER_NAMES = ["Adam", "AdamW", "DAEG_HYBRID", "DAEG_PURE"]


# ───────────────────────── 3. incremental CSV helpers ─────────────────────────

def _csv_path(dataset_name):
    return RESULTS_DIR / f"results_{dataset_name}.csv"


FIELDNAMES = [
    "dataset", "optimizer", "seed", "batch_size", "epochs",
    "final_acc", "best_acc", "grad_std", "train_minutes",
]


def _append_run_result(dataset_name, row):
    path = _csv_path(dataset_name)
    file_exists = path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def _already_done(dataset_name, optimizer, seed):
    path = _csv_path(dataset_name)
    if not path.exists():
        return False
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["optimizer"] == optimizer and int(r["seed"]) == seed:
                return True
    return False


def _load_dataset_rows(dataset_name):
    path = _csv_path(dataset_name)
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ───────────────────────── 4. optimizer factory ─────────────────────────

def make_base_optimizer(name, model_params, lr):
    """Adam / AdamW / DAEG_HYBRID -> a torch.optim.Optimizer.
    DAEG_PURE returns (sgd_optimizer, daeg_modulator) -- handled separately."""
    if name == "Adam":
        return torch.optim.Adam(model_params, lr=lr)
    if name == "AdamW":
        return torch.optim.AdamW(model_params, lr=lr)
    if name == "DAEG_HYBRID":
        return AdamWithDAEGModulation(model_params, lr=lr)
    raise ValueError(name)


def make_daeg_pure(model_params, lr, total_steps):
    cfg = copy.deepcopy(CONFIG_DEFAULT)
    cfg["training"]["total_steps"] = total_steps
    cfg["model_params"]["base_lr"] = lr
    opt = torch.optim.SGD(model_params, lr=lr)
    daeg = DAEGOptimizer(cfg)
    return opt, daeg


def grad_norm(model):
    sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            sq += float(p.grad.detach().pow(2).sum().item())
    return float(np.sqrt(sq))


# ───────────────────────── 5. generic train/eval loop ─────────────────────────

def run_training(
    dataset_name, optimizer_name, seed, model_fn, train_loader_fn, test_eval_fn,
    epochs, lr, n_batches_per_epoch,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = model_fn().to(DEVICE)

    daeg_pure_modulator = None
    if optimizer_name == "DAEG_PURE":
        opt, daeg_pure_modulator = make_daeg_pure(
            model.parameters(), lr, total_steps=epochs * n_batches_per_epoch
        )
    else:
        opt = make_base_optimizer(optimizer_name, model.parameters(), lr)

    best_acc = 0.0
    last_epochs_grad_norms = []
    n_grad_track_epochs = max(1, epochs // 10)  # last ~10% of epochs, min 1
    step = 0
    total_steps = epochs * n_batches_per_epoch

    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        epoch_grad_norms = []
        for xb, yb in train_loader_fn():
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            step += 1

            if optimizer_name == "DAEG_PURE":
                probs = F.softmax(logits, dim=1).mean(dim=0).detach()
                rhythm = min(1.0, step / max(1, total_steps))
                loss_val = float(loss.item())
                for p in model.parameters():
                    if p.grad is None:
                        continue
                    p.grad = daeg_pure_modulator.modulate_gradient(
                        p.grad, probs, loss_val, rhythm, id(p)
                    )

            gn = grad_norm(model)
            epoch_grad_norms.append(gn)
            opt.step()

        if epoch >= epochs - n_grad_track_epochs:
            last_epochs_grad_norms.extend(epoch_grad_norms)

        acc = test_eval_fn(model)
        best_acc = max(best_acc, acc)

        if (epoch + 1) % PROGRESS_EVERY == 0 or epoch == epochs - 1:
            elapsed = (time.time() - t0) / 60.0
            print(
                f"[{dataset_name}][{optimizer_name}][seed={seed}] "
                f"epoch {epoch + 1}/{epochs}  acc={acc:.4f}  best={best_acc:.4f}  "
                f"loss={loss.item():.4f}  elapsed={elapsed:.1f}min"
            )

    train_minutes = (time.time() - t0) / 60.0
    final_acc = test_eval_fn(model)
    g_std = float(np.std(last_epochs_grad_norms)) if last_epochs_grad_norms else 0.0

    return {
        "final_acc": final_acc,
        "best_acc": best_acc,
        "grad_std": g_std,
        "train_minutes": train_minutes,
    }


# ───────────────────────── 6. CIFAR-10 / CIFAR-100 ─────────────────────────

def _resnet18(num_classes):
    import torchvision
    m = torchvision.models.resnet18(weights=None, num_classes=num_classes)
    # adapt stem for 32x32 inputs (standard small-image ResNet adjustment)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    return m


def _cifar_loaders(which, batch_size, seed):
    import torchvision
    import torchvision.transforms as T

    root = str(Path(REPO_DIR) / "data")
    mean_std = {
        "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    }[which]
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(*mean_std),
    ])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(*mean_std)])

    ds_cls = torchvision.datasets.CIFAR10 if which == "cifar10" else torchvision.datasets.CIFAR100
    train_ds = ds_cls(root=root, train=True, download=True, transform=train_tf)
    test_ds = ds_cls(root=root, train=False, download=True, transform=test_tf)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=2,
        drop_last=True, generator=g,
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=512, shuffle=False, num_workers=2,
    )
    return train_loader, test_loader


def _make_test_eval_fn(test_loader):
    def _eval(model):
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                pred = model(xb).argmax(dim=1)
                correct += int((pred == yb).sum().item())
                total += yb.size(0)
        return correct / total
    return _eval


def _oom_safe_batch(which, num_classes, batch_size, seed):
    """Try the requested batch size, halve on CUDA OOM, retry."""
    bs = batch_size
    while bs >= 8:
        try:
            train_loader, test_loader = _cifar_loaders(which, bs, seed)
            # quick forward/backward smoke test to trigger OOM early if it will happen
            model = _resnet18(num_classes).to(DEVICE)
            xb, yb = next(iter(train_loader))
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            model(xb)  # forward only smoke test
            del model, xb, yb
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
            return train_loader, test_loader, bs
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"[oom] batch_size={bs} OOM on {which}, halving...")
                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache()
                bs //= 2
                continue
            raise
    raise RuntimeError(f"Could not fit {which} on GPU even at batch_size=8")


def run_cifar(which, num_classes, dataset_label):
    print(f"\n{'=' * 70}\n  DATASET: {dataset_label}\n{'=' * 70}")
    for optimizer_name in OPTIMIZER_NAMES:
        for seed in SEEDS:
            if _already_done(dataset_label, optimizer_name, seed):
                print(f"[skip] {dataset_label}/{optimizer_name}/seed={seed} already done")
                continue
            try:
                train_loader, test_loader, bs = _oom_safe_batch(
                    which, num_classes, BATCH_CIFAR, seed
                )
                test_eval_fn = _make_test_eval_fn(test_loader)
                n_batches = len(train_loader)

                def loader_fn():
                    return train_loader

                result = run_training(
                    dataset_label, optimizer_name, seed,
                    model_fn=lambda: _resnet18(num_classes),
                    train_loader_fn=loader_fn,
                    test_eval_fn=test_eval_fn,
                    epochs=EPOCHS_IMG, lr=LR, n_batches_per_epoch=n_batches,
                )
                row = {
                    "dataset": dataset_label, "optimizer": optimizer_name, "seed": seed,
                    "batch_size": bs, "epochs": EPOCHS_IMG, **result,
                }
                _append_run_result(dataset_label, row)
                print(f"[done] {dataset_label}/{optimizer_name}/seed={seed} -> "
                      f"final_acc={result['final_acc']:.4f} best={result['best_acc']:.4f}")
            except Exception as e:
                msg = f"{dataset_label}/{optimizer_name}/seed={seed}: {type(e).__name__}: {e}"
                print(f"[ERROR] {msg}")
                with open(RESULTS_DIR / "errors.log", "a") as f:
                    f.write(msg + "\n")
            finally:
                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache()

    _print_dataset_summary(dataset_label)


# ───────────────────────── 7. tabular (covtype) ─────────────────────────

def _mlp(in_dim, n_classes):
    return nn.Sequential(
        nn.Linear(in_dim, 256), nn.ReLU(),
        nn.Linear(256, 128), nn.ReLU(),
        nn.Linear(128, n_classes),
    )


def _load_covtype():
    from sklearn.datasets import fetch_covtype
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    data = fetch_covtype()
    X = data.data.astype(np.float32)
    y = (data.target - 1).astype(np.int64)  # covtype labels are 1..7
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler().fit(X_tr)
    X_tr = scaler.transform(X_tr).astype(np.float32)
    X_te = scaler.transform(X_te).astype(np.float32)
    return X_tr, y_tr, X_te, y_te, X.shape[1], int(y.max() + 1)


def run_tabular():
    dataset_label = "tabular_covtype"
    print(f"\n{'=' * 70}\n  DATASET: {dataset_label}\n{'=' * 70}")
    X_tr, y_tr, X_te, y_te, in_dim, n_classes = _load_covtype()
    X_tr_t = torch.tensor(X_tr)
    y_tr_t = torch.tensor(y_tr)
    X_te_t = torch.tensor(X_te).to(DEVICE)
    y_te_t = torch.tensor(y_te).to(DEVICE)

    def test_eval_fn(model):
        model.eval()
        with torch.no_grad():
            pred = model(X_te_t).argmax(dim=1)
            return float((pred == y_te_t).float().mean().item())

    for optimizer_name in OPTIMIZER_NAMES:
        for seed in SEEDS:
            if _already_done(dataset_label, optimizer_name, seed):
                print(f"[skip] {dataset_label}/{optimizer_name}/seed={seed} already done")
                continue
            try:
                rng = np.random.default_rng(seed)

                def loader_fn():
                    idx = rng.permutation(len(X_tr_t))
                    for start in range(0, len(idx), BATCH_TAB):
                        sel = idx[start:start + BATCH_TAB]
                        yield X_tr_t[sel], y_tr_t[sel]

                n_batches = max(1, len(X_tr_t) // BATCH_TAB)
                result = run_training(
                    dataset_label, optimizer_name, seed,
                    model_fn=lambda: _mlp(in_dim, n_classes),
                    train_loader_fn=loader_fn,
                    test_eval_fn=test_eval_fn,
                    epochs=EPOCHS_TAB, lr=LR, n_batches_per_epoch=n_batches,
                )
                row = {
                    "dataset": dataset_label, "optimizer": optimizer_name, "seed": seed,
                    "batch_size": BATCH_TAB, "epochs": EPOCHS_TAB, **result,
                }
                _append_run_result(dataset_label, row)
                print(f"[done] {dataset_label}/{optimizer_name}/seed={seed} -> "
                      f"final_acc={result['final_acc']:.4f} best={result['best_acc']:.4f}")
            except Exception as e:
                msg = f"{dataset_label}/{optimizer_name}/seed={seed}: {type(e).__name__}: {e}"
                print(f"[ERROR] {msg}")
                with open(RESULTS_DIR / "errors.log", "a") as f:
                    f.write(msg + "\n")

    _print_dataset_summary(dataset_label)


# ───────────────────────── 8. summaries ─────────────────────────

def _print_dataset_summary(dataset_label):
    rows = _load_dataset_rows(dataset_label)
    if not rows:
        print(f"[summary] no results yet for {dataset_label}")
        return
    print(f"\n--- {dataset_label} summary (mean ± std across seeds) ---")
    print(f"{'optimizer':<14} {'final_acc':<18} {'best_acc':<18} {'grad_std':<14} {'minutes':<10}")
    for opt_name in OPTIMIZER_NAMES:
        sub = [r for r in rows if r["optimizer"] == opt_name]
        if not sub:
            print(f"{opt_name:<14} {'(no data)'}")
            continue
        fa = np.array([float(r["final_acc"]) for r in sub])
        ba = np.array([float(r["best_acc"]) for r in sub])
        gs = np.array([float(r["grad_std"]) for r in sub])
        mn = np.array([float(r["train_minutes"]) for r in sub])
        print(
            f"{opt_name:<14} {fa.mean():.4f}±{fa.std():.4f}    "
            f"{ba.mean():.4f}±{ba.std():.4f}    {gs.mean():<14.4f} {mn.mean():<10.2f}"
        )
    print()


def _print_final_summary():
    datasets = [("cifar10", "CIFAR-10"), ("cifar100", "CIFAR-100"), ("tabular_covtype", "Tabular")]
    table = {opt: {} for opt in OPTIMIZER_NAMES}
    grad_stds = {opt: [] for opt in OPTIMIZER_NAMES}

    for ds_key, ds_label in datasets:
        rows = _load_dataset_rows(ds_key)
        for opt_name in OPTIMIZER_NAMES:
            sub = [r for r in rows if r["optimizer"] == opt_name]
            if sub:
                fa = np.array([float(r["final_acc"]) for r in sub])
                table[opt_name][ds_label] = f"{fa.mean():.4f}±{fa.std():.4f}"
                grad_stds[opt_name].extend(float(r["grad_std"]) for r in sub)
            else:
                table[opt_name][ds_label] = "NaN"

    print(f"\n{'=' * 90}\n  FINAL SUMMARY — DAEG HYBRID + PURE benchmark\n{'=' * 90}")
    header = f"{'Optimizer':<14} {'CIFAR-10 acc':<20} {'CIFAR-100 acc':<20} {'Tabular acc':<20} {'avg grad_std':<14}"
    print(header)
    print("-" * len(header))
    combined_rows = []
    for opt_name in OPTIMIZER_NAMES:
        avg_gs = np.mean(grad_stds[opt_name]) if grad_stds[opt_name] else float("nan")
        print(
            f"{opt_name:<14} {table[opt_name]['CIFAR-10']:<20} "
            f"{table[opt_name]['CIFAR-100']:<20} {table[opt_name]['Tabular']:<20} {avg_gs:<14.4f}"
        )
        combined_rows.append({
            "optimizer": opt_name,
            "cifar10_acc": table[opt_name]["CIFAR-10"],
            "cifar100_acc": table[opt_name]["CIFAR-100"],
            "tabular_acc": table[opt_name]["Tabular"],
            "avg_grad_std": avg_gs,
        })

    with open(RESULTS_DIR / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["optimizer", "cifar10_acc", "cifar100_acc", "tabular_acc", "avg_grad_std"]
        )
        writer.writeheader()
        writer.writerows(combined_rows)
    print(f"\nFinal combined table saved to: {RESULTS_DIR / 'results.csv'}")


# ───────────────────────── 9. main ─────────────────────────

if __name__ == "__main__":
    t_start = time.time()

    run_cifar("cifar10", 10, "cifar10")
    run_cifar("cifar100", 100, "cifar100")
    run_tabular()

    _print_final_summary()

    total_min = (time.time() - t_start) / 60.0
    print(f"\nTotal wall-clock time: {total_min:.1f} minutes")
