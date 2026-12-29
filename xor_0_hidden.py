import random

from micrograd.engine import Value
from micrograd.nn import MLP

random.seed(42)

xs = [
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0],
]
ys = [0.0, 1.0, 1.0, 0.0]

# 2 inputs -> 0 hidden layers -> 1 output neuron
model = MLP(2, [1])
print(model)

lr = 0.1
epochs = 200

for epoch in range(epochs):
    # forward pass
    ypred = [model(x) for x in xs]
    loss = sum((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred)) / len(ys)

    # backward pass
    model.zero_grad()
    loss.backward()

    # gradient descent update
    for p in model.parameters():
        p.data -= lr * p.grad

    if epoch % 20 == 0 or epoch == epochs - 1:
        acc = sum((1.0 if y.data > 0.5 else 0.0) == t for y, t in zip(ypred, ys)) / len(ys)
        print(f"epoch {epoch:3d}  loss {loss.data:.4f}  acc {acc:.2f}")

print("\nFinal predictions:")
for x, ygt, ypred in zip(xs, ys, [model(x) for x in xs]):
    print(f"  input {x}  target {ygt}  pred {ypred.data:+.4f}")

print("\nLearned parameters:")
for name, p in zip(["w1", "w2", "b"], model.parameters()):
    print(f"  {name} = {p.data:+.4f}")
