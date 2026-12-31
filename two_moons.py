"""Two Moons classification with micrograd.

Comparisons:
  - architectures: linear, narrow, medium, wide, deep
  - noise levels
Uses Leaky ReLU (alpha 0.2), BCE with logits, mini-batches.
"""

import argparse
import gc
import json
import math
import random
import time

import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

from micrograd.engine import Value
from micrograd.nn import MLP

LR = 0.1
BATCH_SIZE = 32
EPOCHS = 300
ACTIVATION = "leaky_relu"
ALPHA = 0.2
CHECKPOINTS = (0, 50, 100, 200)

ARCHS = {
    "linear": [1],
    "narrow": [2, 1],
    "medium": [8, 1],
    "wide": [32, 1],
    "deep": [8, 8, 1],
}


def sigmoid(z):
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1 + ez)


def bce_with_logits(logit, target):
    z = logit.data
    loss = max(z, 0) - z * target + math.log1p(math.exp(-abs(z)))
    out = Value(loss, (logit,), "BCE")

    def _backward():
        logit.grad += (sigmoid(z) - target) * out.grad

    out._backward = _backward
    return out


def apply_activation(neuron, pre):
    if not neuron.nonlin:
        return pre
    if neuron.activation == "relu":
        return pre.relu()
    if neuron.activation == "leaky_relu":
        return pre.leaky_relu(neuron.alpha)
    if neuron.activation == "tanh":
        return pre.tanh()
    raise ValueError(f"unknown activation: {neuron.activation}")


def make_data(noise, random_state):
    X, y = make_moons(n_samples=500, noise=noise, random_state=random_state)
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, random_state=42,
        stratify=y_train_full
    )
    return (
        X_train.tolist(), y_train.tolist(),
        X_val.tolist(), y_val.tolist(),
        X_test.tolist(), y_test.tolist(),
    )


def evaluate(model, X, y):
    n = len(X)
    total_loss = 0.0
    correct = 0
    for x, t in zip(X, y):
        logit = model(x)
        total_loss += bce_with_logits(logit, t).data
        if (1.0 if logit.data > 0.0 else 0.0) == t:
            correct += 1
    return total_loss / n, correct / n


def inspect_neurons(model, X):
    """Measure zero-activation neurons and gradient magnitudes.

    For ReLU, a neuron is dead if its activation is zero for all sampled inputs.
    For Leaky ReLU there is no exact dead state, so count neurons whose
    activation (and pre-activation) is negative for every sampled input.
    """
    layers = model.layers[:-1]
    sample = X[:min(len(X), 64)]

    layer_acts = [[] for _ in layers]
    for x in sample:
        inp = x
        for li, layer in enumerate(layers):
            outs = []
            for neuron in layer.neurons:
                pre = sum((wi * xi for wi, xi in zip(neuron.w, inp)), neuron.b)
                out = apply_activation(neuron, pre)
                outs.append(out)
            layer_acts[li].append([v.data for v in outs])
            inp = outs if len(outs) > 1 else outs[0]

    result = []
    for li, layer in enumerate(layers):
        n = len(layer.neurons)
        dead = 0
        all_negative = 0
        for ni, neuron in enumerate(layer.neurons):
            acts = [row[ni] for row in layer_acts[li]]
            if all(a == 0 for a in acts):
                dead += 1
            if all(a < 0 for a in acts):
                all_negative += 1
        grads = [abs(p.grad) for neuron in layer.neurons for p in neuron.parameters()]
        zero_grad = sum(
            1 for neuron in layer.neurons
            if all(abs(p.grad) == 0 for p in neuron.parameters())
        )
        result.append({
            "layer": li,
            "n": n,
            "dead": dead,
            "all_negative": all_negative,
            "zero_grad_neurons": zero_grad,
            "mean_abs_grad": sum(grads) / len(grads),
        })
    return result


def train(arch, seed, data, noise, epochs=EPOCHS, lr=LR, batch_size=BATCH_SIZE):
    X_train, y_train, X_val, y_val, X_test, y_test = data
    random.seed(seed)
    np.random.seed(seed)
    model = MLP(2, arch, activation=ACTIVATION, alpha=ALPHA)

    # initial evaluation
    checkpoints = {}
    if 0 in CHECKPOINTS:
        train_loss, train_acc = evaluate(model, X_train, y_train)
        val_loss, val_acc = evaluate(model, X_val, y_val)
        checkpoints[0] = {
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc,
            "layers": inspect_neurons(model, X_train),
        }
    indices = list(range(len(X_train)))
    epoch_times = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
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
        # Break reference cycles in micrograd's scalar graph each epoch.
        gc.collect()
        epoch_times.append(time.time() - t0)

        if epoch in CHECKPOINTS:
            # inspect after last batch gradient (before zeroing)
            stats = inspect_neurons(model, X_train)
            train_loss, train_acc = evaluate(model, X_train, y_train)
            val_loss, val_acc = evaluate(model, X_val, y_val)
            checkpoints[epoch] = {
                "train_loss": train_loss, "train_acc": train_acc,
                "val_loss": val_loss, "val_acc": val_acc,
                "layers": stats,
            }

    train_loss, train_acc = evaluate(model, X_train, y_train)
    val_loss, val_acc = evaluate(model, X_val, y_val)
    test_loss, test_acc = evaluate(model, X_test, y_test)

    return {
        "arch": arch,
        "seed": seed,
        "noise": noise,
        "activation": ACTIVATION,
        "alpha": ALPHA,
        "lr": lr,
        "batch_size": batch_size,
        "epochs": epochs,
        "train_loss": train_loss,
        "train_acc": train_acc,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "checkpoints": checkpoints,
        "epoch_time_mean": sum(epoch_times) / len(epoch_times),
        "total_time": sum(epoch_times),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--noise", type=float, default=0.15)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--arch", default=None)
    parser.add_argument("--data-seed", type=int, default=42)
    args = parser.parse_args()

    data = make_data(args.noise, args.data_seed)
    arch_names = [args.arch] if args.arch else list(ARCHS)

    with open(args.out, "w") as fh:
        for name in arch_names:
            arch = ARCHS[name]
            t0 = time.time()
            for seed in range(args.seeds):
                result = train(arch, seed, data, args.noise, epochs=args.epochs)
                result["name"] = name
                fh.write(json.dumps(result) + "\n")
                fh.flush()
                print(
                    f"arch={name} seed={seed} "
                    f"train_acc={result['train_acc']:.3f} val_acc={result['val_acc']:.3f} "
                    f"test_acc={result['test_acc']:.3f} loss={result['test_loss']:.4f} "
                    f"time={result['total_time']:.2f}s",
                    flush=True,
                )
            print(f"done {name} in {time.time() - t0:.1f}s", flush=True)
