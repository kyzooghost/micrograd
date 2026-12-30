import math
import random

from micrograd.engine import Value
from micrograd.nn import MLP

random.seed(42)


def sigmoid(z):
    if z >= 0:
        return 1 / (1 + math.exp(-z))

    ez = math.exp(z)
    return ez / (1 + ez)


def bce_with_logits(logit, target):
    z = logit.data

    # Numerically stable BCE
    loss = (
        max(z, 0)
        - z * target
        + math.log1p(math.exp(-abs(z)))
    )

    out = Value(loss, (logit,), "BCE")

    # Derivative of BCE with respect to logit
    def _backward():
        logit.grad += (sigmoid(z) - target) * out.grad

    out._backward = _backward

    return out


# Training data
xs = [
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0],
]

ys = [0.0, 1.0, 1.0, 0.0]

# 2 inputs -> 4 hidden neurons -> 1 output
model = MLP(2, [4, 1])

print(model)

lr = 0.1
epochs = 200

for epoch in range(epochs):

    # Forward pass
    ypred = [model(x) for x in xs]

    loss = sum(
        bce_with_logits(yout, ygt)
        for ygt, yout in zip(ys, ypred)
    ) / len(ys)

    # Backward pass
    model.zero_grad()
    loss.backward()

    # Gradient descent
    for p in model.parameters():
        p.data -= lr * p.grad

    # Report performance
    if epoch % 20 == 0 or epoch == epochs - 1:
        acc = sum(
            (1.0 if y.data > 0.0 else 0.0) == t
            for y, t in zip(ypred, ys)
        ) / len(ys)

        print(
            f"epoch {epoch:3d}  "
            f"loss {loss.data:.4f}  "
            f"acc {acc:.2f}"
        )

print("\nFinal predictions:")

for x, ygt in zip(xs, ys):
    logit = model(x).data
    prob = sigmoid(logit)
    pred = int(prob > 0.5)

    print(
        f"input {x}  "
        f"target {ygt}  "
        f"logit {logit:+.4f}  "
        f"prob {prob:.4f}  "
        f"class {pred}"
    )

print("\nLearned parameters:")

for i, p in enumerate(model.parameters()):
    print(f"p{i} = {p.data:+.4f}")
