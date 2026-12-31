"""Two Moons dataset-size experiment (pure Python, PyPy friendly).

Training sizes: 20, 50, 100, 200, full (320)
Architectures: [8, 1], [8, 8, 1], [32, 1]
Activation: Leaky ReLU alpha=0.2
Loss: BCE with logits
Batch size: 32, lr: 0.1, epochs: 2000, seeds 0-4

Validation set is fixed (80 samples). The fresh test set (2000 samples) is
evaluated only once, at the end of training.
"""

import argparse
import gc
import json
import math
import random
import time

from micrograd.engine import Value
from micrograd.nn import MLP

LR = 0.1
BATCH_SIZE = 32
EPOCHS = 2000
ALPHA = 0.2
CHECKPOINTS = (0, 50, 200, 500, 1000, 2000)


def sigmoid(z):
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1 + ez)


def bce_with_logits(logit, target):
    z = logit.data
    loss = max(z, 0.0) - z * target + math.log1p(math.exp(-abs(z)))
    out = Value(loss, (logit,), "BCE")

    def _backward():
        logit.grad += (sigmoid(z) - target) * out.grad

    out._backward = _backward
    return out


def predict_logit(model, x):
    """Pure-float forward pass (identical math, no graph allocation)."""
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


def evaluate(model, X, y):
    n = len(X)
    total_loss = 0.0
    correct = 0
    for x, t in zip(X, y):
        z = predict_logit(model, x)
        total_loss += max(z, 0.0) - z * t + math.log1p(math.exp(-abs(z)))
        if (1.0 if z > 0.0 else 0.0) == t:
            correct += 1
    return total_loss / n, correct / n


def get_dataset(data, size, seed):
    if size == "full":
        return data["X_train"], data["y_train"]
    sel = data["subsets"][f"{size}_{seed}"]
    return (
        [data["X_train"][i] for i in sel],
        [data["y_train"][i] for i in sel],
    )


def run(arch, size, seed, data, epochs=EPOCHS):
    X_train, y_train = get_dataset(data, size, seed)
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    random.seed(seed)
    model = MLP(2, arch, activation="leaky_relu", alpha=ALPHA)
    rng = random.Random(seed + 100000)

    history = []
    t0 = time.time()

    def record(epoch):
        tr_loss, tr_acc = evaluate(model, X_train, y_train)
        va_loss, va_acc = evaluate(model, X_val, y_val)
        history.append({
            "epoch": epoch,
            "train_loss": tr_loss, "train_acc": tr_acc,
            "val_loss": va_loss, "val_acc": va_acc,
        })

    record(0)
    indices = list(range(len(X_train)))
    for epoch in range(1, epochs + 1):
        rng.shuffle(indices)
        for start in range(0, len(indices), BATCH_SIZE):
            batch = indices[start:start + BATCH_SIZE]
            loss = sum(
                bce_with_logits(model(X_train[i]), y_train[i]) for i in batch
            ) / len(batch)
            model.zero_grad()
            loss.backward()
            for p in model.parameters():
                p.data -= LR * p.grad
        if epoch % 20 == 0:
            gc.collect()
        if epoch in CHECKPOINTS:
            record(epoch)

    tr_loss, tr_acc = evaluate(model, X_train, y_train)
    va_loss, va_acc = evaluate(model, X_val, y_val)
    te_loss, te_acc = evaluate(model, X_test, y_test)
    elapsed = time.time() - t0
    first100 = None
    for h in history:
        if h["train_acc"] == 1.0 and h["val_acc"] == 1.0:
            first100 = h["epoch"]
            break
    return {
        "arch": arch,
        "size": size,
        "n_train": len(X_train),
        "seed": seed,
        "epochs": epochs,
        "lr": LR,
        "batch_size": BATCH_SIZE,
        "activation": "leaky_relu",
        "alpha": ALPHA,
        "history": history,
        "train_loss": tr_loss, "train_acc": tr_acc,
        "val_loss": va_loss, "val_acc": va_acc,
        "test_loss": te_loss, "test_acc": te_acc,
        "elapsed": elapsed,
        "first_train_val_100": first100,
        "n_val": len(X_val),
        "n_test": len(X_test),
    }


ARCHS = {
    "8x1": [8, 1],
    "8x8x1": [8, 8, 1],
    "32x1": [32, 1],
}
SIZES = [20, 50, 100, 200, "full"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="results/moons_data.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--arch", required=True, choices=list(ARCHS))
    parser.add_argument("--size", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    with open(args.data) as fh:
        data = json.load(fh)

    arch = ARCHS[args.arch]
    sizes = [args.size] if args.size else SIZES
    seeds = [args.seed] if args.seed is not None else [0, 1, 2, 3, 4]

    with open(args.out, "a") as out:
        for size in sizes:
            if size != "full":
                size = int(size)
            for seed in seeds:
                r = run(arch, size, seed, data, epochs=args.epochs)
                out.write(json.dumps(r) + "\n")
                out.flush()
                print(
                    f"{args.arch} n={r['n_train']:>3} seed={seed} "
                    f"train_acc={r['train_acc']:.3f} val_acc={r['val_acc']:.3f} "
                    f"test_acc={r['test_acc']:.3f} test_loss={r['test_loss']:.4f} "
                    f"elapsed={r['elapsed']:.1f}s",
                    flush=True,
                )
