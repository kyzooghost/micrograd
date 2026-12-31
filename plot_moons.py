"""Train a Two Moons MLP and plot its decision boundary.

Usage:
  python3 plot_moons.py --arch medium --seed 1 --noise 0.15 --out results/plots/medium.png
"""

import argparse
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from two_moons import ARCHS, make_data, train, sigmoid


def plot(arch, seed, noise, out_path):
    data = make_data(noise, 42)
    X_train, y_train, X_val, y_val, X_test, y_test = data

    model, result = train_and_return_model(arch, seed, data, noise)

    all_x = np.array(X_train + X_val + X_test)
    pad = 0.25
    x_min, x_max = all_x[:, 0].min() - pad, all_x[:, 0].max() + pad
    y_min, y_max = all_x[:, 1].min() - pad, all_x[:, 1].max() + pad
    grid_n = 70
    gx, gy = np.meshgrid(
        np.linspace(x_min, x_max, grid_n),
        np.linspace(y_min, y_max, grid_n),
    )
    probs = np.zeros_like(gx)
    for i in range(grid_n):
        for j in range(grid_n):
            logit = model([float(gx[i, j]), float(gy[i, j])]).data
            probs[i, j] = sigmoid(logit)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    for panel, (title, X, y) in enumerate(
        [("Training set", X_train, y_train), ("Test set", X_test, y_test)]
    ):
        ax = axes[panel]
        ax.contourf(
            gx, gy, probs, levels=np.linspace(0, 1, 21),
            cmap="coolwarm", alpha=0.55, vmin=0, vmax=1,
        )
        ax.contour(gx, gy, probs, levels=[0.5], colors="black", linewidths=2)
        X = np.array(X)
        y = np.array(y)
        for cls, marker, size in [(0, "o", 22), (1, "^", 22)]:
            ax.scatter(
                X[y == cls, 0], X[y == cls, 1],
                c="blue" if cls == 0 else "red",
                edgecolors="black", linewidths=0.5,
                marker=marker, s=size, label=f"class {cls}", zorder=3,
            )
        ax.set_title(title)
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
    axes[0].legend(loc="upper right", fontsize=8)

    fig.suptitle(
        f"Two Moons decision boundary | arch={arch} | noise={noise} | seed={seed} | "
        f"train_acc={result['train_acc']:.2f} val_acc={result['val_acc']:.2f} "
        f"test_acc={result['test_acc']:.2f} | "
        f"train_loss={result['train_loss']:.3f} test_loss={result['test_loss']:.3f}",
        fontsize=9,
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(
        f"saved {out_path}: train_acc={result['train_acc']:.3f} "
        f"val_acc={result['val_acc']:.3f} test_acc={result['test_acc']:.3f} "
        f"test_loss={result['test_loss']:.4f}",
        flush=True,
    )
    return result


def train_and_return_model(arch, seed, data, noise, epochs=200, lr=0.1,
                           batch_size=32):
    import gc
    import random
    import time
    import numpy as np
    from micrograd.nn import MLP
    from two_moons import bce_with_logits, evaluate

    X_train, y_train, X_val, y_val, X_test, y_test = data
    random.seed(seed)
    np.random.seed(seed)
    model = MLP(2, arch, activation="leaky_relu", alpha=0.2)
    indices = list(range(len(X_train)))
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        np.random.shuffle(indices)
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            loss = sum(
                bce_with_logits(model(X_train[i]), y_train[i]) for i in batch
            ) / len(batch)
            model.zero_grad()
            loss.backward()
            for p in model.parameters():
                p.data -= lr * p.grad
        gc.collect()

    train_loss, train_acc = evaluate(model, X_train, y_train)
    val_loss, val_acc = evaluate(model, X_val, y_val)
    test_loss, test_acc = evaluate(model, X_test, y_test)
    return model, {
        "train_loss": train_loss, "train_acc": train_acc,
        "val_loss": val_loss, "val_acc": val_acc,
        "test_loss": test_loss, "test_acc": test_acc,
        "total_time": time.time() - t0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=list(ARCHS), required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--noise", type=float, default=0.15)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    plot(ARCHS[args.arch], args.seed, args.noise, args.out)
