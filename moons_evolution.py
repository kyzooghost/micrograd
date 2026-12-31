"""Track Two Moons decision boundary evolution and learning curves.

Trains each architecture for 2000 epochs and snapshots the decision boundary
at epochs 0, 50, 200, 500, 1000, 2000. Saves:
  - results/evolution/<name>_boundaries.png  (6-panel evolution)
  - results/evolution/<name>_curves.png      (train/val loss and accuracy)
  - results/evolution/<name>_metrics.json    (metrics over time)

Usage:
  python3 moons_evolution.py --arch medium --seed 1 --out results/evolution
"""

import argparse
import gc
import json
import math
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from micrograd.engine import Value
from micrograd.nn import MLP
from two_moons import ARCHS, bce_with_logits, evaluate, make_data, sigmoid

NOISE = 0.15
LR = 0.1
BATCH_SIZE = 32
EPOCHS = 2000
SNAPSHOTS = (0, 50, 200, 500, 1000, 2000)
METRIC_EVERY = 10
GRID_N = 60


def predict_logit(model, x):
    """Pure-float forward pass matching Neuron.__call__ (Leaky ReLU)."""
    inputs = x
    for layer in model.layers:
        outs = []
        for neuron in layer.neurons:
            pre = neuron.b.data
            for wi, xi in zip(neuron.w, inputs):
                pre += wi.data * xi
            if neuron.nonlin:
                if pre > 0:
                    out = pre
                else:
                    out = neuron.alpha * pre
            else:
                out = pre
            outs.append(out)
        inputs = outs if len(outs) > 1 else outs[0]
    return inputs


def evaluate_fast(model, X, y):
    n = len(X)
    total_loss = 0.0
    correct = 0
    for x, t in zip(X, y):
        z = predict_logit(model, x)
        loss = max(z, 0.0) - z * t + math.log1p(math.exp(-abs(z)))
        total_loss += loss
        pred = 1.0 if z > 0.0 else 0.0
        if pred == t:
            correct += 1
    return total_loss / n, correct / n


def snapshot_grid(model, gx, gy):
    probs = np.zeros_like(gx)
    for i in range(gx.shape[0]):
        for j in range(gx.shape[1]):
            z = predict_logit(model, [float(gx[i, j]), float(gy[i, j])])
            probs[i, j] = sigmoid(z)
    return probs


def train_evolution(arch, seed, data, out_dir, epochs=EPOCHS):
    X_train, y_train, X_val, y_val, X_test, y_test = data
    random.seed(seed)
    np.random.seed(seed)
    model = MLP(2, arch, activation="leaky_relu", alpha=0.2)

    all_x = np.array(X_train + X_val + X_test)
    pad = 0.25
    x_min, x_max = all_x[:, 0].min() - pad, all_x[:, 0].max() + pad
    y_min, y_max = all_x[:, 1].min() - pad, all_x[:, 1].max() + pad
    gx, gy = np.meshgrid(
        np.linspace(x_min, x_max, GRID_N),
        np.linspace(y_min, y_max, GRID_N),
    )

    def metrics():
        tr_loss, tr_acc = evaluate_fast(model, X_train, y_train)
        va_loss, va_acc = evaluate_fast(model, X_val, y_val)
        te_loss, te_acc = evaluate_fast(model, X_test, y_test)
        return {
            "train_loss": tr_loss, "train_acc": tr_acc,
            "val_loss": va_loss, "val_acc": va_acc,
            "test_loss": te_loss, "test_acc": te_acc,
        }

    history = []
    snapshots = {}
    indices = list(range(len(X_train)))
    t_start = time.time()

    m = metrics()
    m["epoch"] = 0
    history.append(m)
    snapshots[0] = snapshot_grid(model, gx, gy)
    print(
        f"epoch 0: train_acc={m['train_acc']:.3f} val_acc={m['val_acc']:.3f} "
        f"val_loss={m['val_loss']:.4f}",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        np.random.shuffle(indices)
        for start in range(0, len(indices), BATCH_SIZE):
            batch = indices[start:start + BATCH_SIZE]
            loss = sum(
                bce_with_logits(model(X_train[i]), y_train[i]) for i in batch
            ) / len(batch)
            model.zero_grad()
            loss.backward()
            for p in model.parameters():
                p.data -= LR * p.grad
        gc.collect()

        if epoch % METRIC_EVERY == 0:
            m = metrics()
            m["epoch"] = epoch
            history.append(m)

        if epoch in SNAPSHOTS:
            m = metrics()
            m["epoch"] = epoch
            # avoid duplicates in history
            history = [h for h in history if h["epoch"] != epoch]
            history.append(m)
            history.sort(key=lambda h: h["epoch"])
            snapshots[epoch] = snapshot_grid(model, gx, gy)
            print(
                f"epoch {epoch}: train_acc={m['train_acc']:.3f} "
                f"val_acc={m['val_acc']:.3f} val_loss={m['val_loss']:.4f} "
                f"test_acc={m['test_acc']:.3f} test_loss={m['test_loss']:.4f} "
                f"elapsed={time.time() - t_start:.1f}s",
                flush=True,
            )

    os.makedirs(out_dir, exist_ok=True)
    name = arch_name(arch)
    with open(os.path.join(out_dir, f"{name}_metrics.json"), "w") as fh:
        json.dump({
            "arch": arch, "noise": NOISE, "seed": seed,
            "lr": LR, "batch_size": BATCH_SIZE, "epochs": epochs,
            "history": history,
        }, fh)

    plot_boundaries(
        arch, seed, snapshots, X_train, y_train, gx, gy,
        os.path.join(out_dir, f"{name}_boundaries.png"),
    )
    plot_curves(arch, history, os.path.join(out_dir, f"{name}_curves.png"))
    return history, snapshots


def arch_name(arch):
    return "x".join(str(v) for v in arch)


def plot_boundaries(arch, seed, snapshots, X_train, y_train, gx, gy, path):
    X = np.array(X_train)
    y = np.array(y_train)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    for ax, epoch in zip(axes.flat, SNAPSHOTS):
        probs = snapshots[epoch]
        ax.contourf(
            gx, gy, probs, levels=np.linspace(0, 1, 21),
            cmap="coolwarm", alpha=0.55, vmin=0, vmax=1,
        )
        ax.contour(gx, gy, probs, levels=[0.5], colors="black", linewidths=1.8)
        for cls in (0, 1):
            ax.scatter(
                X[y == cls, 0], X[y == cls, 1],
                c="blue" if cls == 0 else "red",
                edgecolors="black", linewidths=0.4,
                marker="o" if cls == 0 else "^", s=14, zorder=3,
            )
        ax.set_title(f"epoch {epoch}")
        ax.set_xlim(gx.min(), gx.max())
        ax.set_ylim(gy.min(), gy.max())
    fig.suptitle(f"Two Moons decision boundary evolution | arch={arch} | seed={seed}", fontsize=12)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_curves(arch, history, path):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), constrained_layout=True)
    ax = axes[0]
    ax.plot(epochs, [h["train_loss"] for h in history], label="train")
    ax.plot(epochs, [h["val_loss"] for h in history], label="val")
    ax.set_title("Loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("BCE loss")
    ax.legend()
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.plot(epochs, [h["train_acc"] for h in history], label="train")
    ax.plot(epochs, [h["val_acc"] for h in history], label="val")
    ax.set_title("Accuracy")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0.4, 1.01)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.suptitle(f"Two Moons learning curves | arch={arch}", fontsize=12)
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=list(ARCHS), required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--out", default="results/evolution")
    args = parser.parse_args()

    data = make_data(NOISE, 42)
    train_evolution(ARCHS[args.arch], args.seed, data, args.out, epochs=args.epochs)
