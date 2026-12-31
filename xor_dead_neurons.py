"""Dead-neuron and activation-health experiments for XOR on micrograd.

Experiments:
  A  single hidden layer widths 2,4,8,16, ReLU, seeds 0..99, 2000 epochs
  C  deeper architectures, ReLU, per-layer dead-neuron tracking
  D  activation comparison (ReLU / Leaky ReLU 0.01,0.1,0.2 / Tanh)

Each run writes one JSON line with per-checkpoint, per-layer, per-neuron
statistics (activations, pre-activations, gradient magnitudes).
"""

import argparse
import json
import math
import random
import time

from micrograd.engine import Value
from micrograd.nn import MLP

XS = [
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0],
]
YS = [0.0, 1.0, 1.0, 0.0]

LR = 0.1
EPOCHS = 2000
CHECKPOINTS = (0, 1, 10, 50, 100, 200, 500, 1000, 2000)
SATURATION_THRESHOLD = 0.99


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


def forward_trace(model, x):
    """Return per-layer (preactivations, activations) for one input."""
    inputs = x
    trace = []
    for layer in model.layers:
        pres, outs = [], []
        for neuron in layer.neurons:
            pre = sum((wi * xi for wi, xi in zip(neuron.w, inputs)), neuron.b)
            out = apply_activation(neuron, pre)
            pres.append(pre)
            outs.append(out)
        trace.append((pres, outs))
        inputs = outs if len(outs) > 1 else outs[0]
    return trace


def inspect(model):
    """Collect per-neuron activation and gradient statistics for hidden layers.

    Must be called after loss.backward() with gradients populated.
    """
    per_input_traces = [forward_trace(model, x) for x in XS]
    layers_stats = []
    for layer_idx, layer in enumerate(model.layers[:-1]):
        neurons_stats = []
        for neuron_idx, neuron in enumerate(layer.neurons):
            acts = [
                per_input_traces[i][layer_idx][1][neuron_idx].data
                for i in range(len(XS))
            ]
            preacts = [
                per_input_traces[i][layer_idx][0][neuron_idx].data
                for i in range(len(XS))
            ]
            grads = [abs(p.grad) for p in neuron.parameters()]
            zero_all = all(a == 0 for a in acts)
            neg_count = sum(1 for p in preacts if p < 0)
            sat_count = sum(1 for a in acts if abs(a) > SATURATION_THRESHOLD)
            neurons_stats.append({
                "neuron": neuron_idx,
                "activations": acts,
                "preactivations": preacts,
                "zero_all": zero_all,
                "neg_preact_count": neg_count,
                "all_neg_preact": neg_count == len(preacts),
                "saturated_count": sat_count,
                "all_saturated": sat_count == len(acts),
                "mean_abs_grad": sum(grads) / len(grads),
                "max_abs_grad": max(grads),
            })

        n = len(neurons_stats)
        dead = sum(1 for s in neurons_stats if s["zero_all"])
        dead_idx = [s["neuron"] for s in neurons_stats if s["zero_all"]]
        layers_stats.append({
            "layer": layer_idx,
            "n": n,
            "dead": dead,
            "dead_frac": dead / n,
            "dead_idx": dead_idx,
            "all_dead": dead == n,
            "zero_grad_neurons": sum(
                1 for s in neurons_stats if s["max_abs_grad"] == 0
            ),
            "mean_abs_grad": sum(s["mean_abs_grad"] for s in neurons_stats) / n,
            "max_abs_grad": max(s["max_abs_grad"] for s in neurons_stats),
            "mean_neg_preact_frac": sum(
                s["neg_preact_count"] for s in neurons_stats
            ) / (n * len(XS)),
            "all_neg_preact_neurons": sum(
                1 for s in neurons_stats if s["all_neg_preact"]
            ),
            "saturated_neurons": sum(
                1 for s in neurons_stats if s["all_saturated"]
            ),
            "neurons": neurons_stats,
        })

    total = sum(l["n"] for l in layers_stats)
    total_dead = sum(l["dead"] for l in layers_stats)
    return {
        "total_neurons": total,
        "total_dead": total_dead,
        "dead_frac": total_dead / total if total else 0.0,
        "dead_layers": sum(1 for l in layers_stats if l["all_dead"]),
        "layers": layers_stats,
    }


def accuracy(ypred):
    preds = [1.0 if y.data > 0.0 else 0.0 for y in ypred]
    return sum(p == t for p, t in zip(preds, YS)) / len(YS)


def forward_loss_backward(model):
    ypred = [model(x) for x in XS]
    loss = sum(
        bce_with_logits(y, t) for y, t in zip(ypred, YS)
    ) / len(YS)
    model.zero_grad()
    loss.backward()
    return ypred, loss


def run(arch, activation, alpha, seed, epochs=EPOCHS, lr=LR):
    random.seed(seed)
    model = MLP(2, arch, activation=activation, alpha=alpha)

    checkpoints = {}
    ypred, loss = forward_loss_backward(model)
    acc = accuracy(ypred)
    first_epoch_100 = 0 if acc == 1.0 else None
    if 0 in CHECKPOINTS:
        checkpoints["0"] = inspect(model)

    for epoch in range(1, epochs + 1):
        for p in model.parameters():
            p.data -= lr * p.grad
        ypred, loss = forward_loss_backward(model)
        acc = accuracy(ypred)
        if acc == 1.0 and first_epoch_100 is None:
            first_epoch_100 = epoch
        if epoch in CHECKPOINTS:
            checkpoints[str(epoch)] = inspect(model)

    final = checkpoints[str(epochs)]
    return {
        "arch": arch,
        "activation": activation,
        "alpha": alpha,
        "seed": seed,
        "lr": lr,
        "epochs": epochs,
        "checkpoints": checkpoints,
        "final_loss": loss.data,
        "final_accuracy": acc,
        "success": acc == 1.0,
        "first_epoch_100": first_epoch_100,
        "initial_dead": checkpoints["0"]["total_dead"],
        "final_dead": final["total_dead"],
        "initial_dead_by_layer": [l["dead"] for l in checkpoints["0"]["layers"]],
        "final_dead_by_layer": [l["dead"] for l in final["layers"]],
        "initial_dead_frac": checkpoints["0"]["dead_frac"],
        "final_dead_frac": final["dead_frac"],
    }


EXPERIMENTS = {
    # name: (list of (arch, activation, alpha), seeds)
    "A": (
        [([2, 1], "relu", 0.01), ([4, 1], "relu", 0.01),
         ([8, 1], "relu", 0.01), ([16, 1], "relu", 0.01)],
        range(100),
    ),
    "C": (
        [([2, 2, 1], "relu", 0.01), ([4, 4, 1], "relu", 0.01),
         ([2, 2, 2, 1], "relu", 0.01), ([2, 2, 2, 2, 1], "relu", 0.01)],
        range(100),
    ),
    "D": (
        [([8, 1], act, alpha) for act, alpha in
         [("relu", 0.01), ("leaky_relu", 0.01), ("leaky_relu", 0.1),
          ("leaky_relu", 0.2), ("tanh", 0.01)]]
        + [([4, 4, 1], act, alpha) for act, alpha in
           [("relu", 0.01), ("leaky_relu", 0.01), ("leaky_relu", 0.1),
            ("leaky_relu", 0.2), ("tanh", 0.01)]],
        range(50),
    ),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=sorted(EXPERIMENTS))
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds", type=int, default=None,
                        help="number of seeds to use (0..n-1)")
    parser.add_argument("--arch", default=None,
                        help="only run configs whose arch matches, e.g. 8,1")
    args = parser.parse_args()

    configs, default_seeds = EXPERIMENTS[args.experiment]
    if args.arch is not None:
        wanted = [int(v) for v in args.arch.split(",")]
        configs = [c for c in configs if c[0] == wanted]
    seeds = list(default_seeds)
    if args.seeds is not None:
        seeds = seeds[:args.seeds]

    start = time.time()
    with open(args.out, "w") as fh:
        for arch, activation, alpha in configs:
            label = activation if activation != "leaky_relu" else f"leaky_{alpha}"
            t0 = time.time()
            for seed in seeds:
                result = run(arch, activation, alpha, seed)
                fh.write(json.dumps(result) + "\n")
                fh.flush()
            print(
                f"done arch={arch} act={label} seeds={len(seeds)} "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )
    print(f"total elapsed={time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
