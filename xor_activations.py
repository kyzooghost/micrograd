import math
import random

from micrograd.engine import Value
from micrograd.nn import MLP

xs = [
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0],
]
ys = [0.0, 1.0, 1.0, 0.0]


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


def evaluate(model):
    ypred = [model(x) for x in xs]
    loss = sum(bce_with_logits(y, t) for y, t in zip(ypred, ys)) / len(ys)
    preds = [1.0 if y.data > 0.0 else 0.0 for y in ypred]
    acc = sum(p == t for p, t in zip(preds, ys)) / len(ys)
    return loss.data, acc


def run(arch, activation, alpha, seed, epochs_list, lr=0.1):
    random.seed(seed)
    model = MLP(2, arch, activation=activation, alpha=alpha)
    results = {}
    for epoch in range(1, max(epochs_list) + 1):
        ypred = [model(x) for x in xs]
        loss = sum(bce_with_logits(y, t) for y, t in zip(ypred, ys)) / len(ys)
        model.zero_grad()
        loss.backward()
        for p in model.parameters():
            p.data -= lr * p.grad
        if epoch in epochs_list:
            results[epoch] = evaluate(model)
    return results


ARCHS = [[2, 2, 1], [4, 4, 1], [2, 2, 2, 1], [2, 2, 2, 2, 1]]
CONFIGS = [
    ("relu", 0.01),
    ("leaky_relu", 0.01),
    ("leaky_relu", 0.1),
    ("leaky_relu", 0.2),
    ("tanh", 0.01),
]
EPOCHS = [200, 2000]
SEEDS = range(20)

if __name__ == "__main__":
    for arch in ARCHS:
        for activation, alpha in CONFIGS:
            label = activation if activation != "leaky_relu" else f"leaky_{alpha}"
            by_epoch = {e: [] for e in EPOCHS}
            for seed in SEEDS:
                res = run(arch, activation, alpha, seed, EPOCHS)
                for e in EPOCHS:
                    by_epoch[e].append(res[e])
            for e in EPOCHS:
                res = by_epoch[e]
                solved = sum(acc == 1.0 for _, acc in res)
                mean_acc = sum(acc for _, acc in res) / len(res)
                mean_loss = sum(loss for loss, _ in res) / len(res)
                print(
                    f"arch={arch} act={label:9s} epochs={e:4d} "
                    f"solved={solved:2d}/{len(res)} "
                    f"mean_acc={mean_acc:.2f} mean_loss={mean_loss:.4f}",
                    flush=True,
                )
