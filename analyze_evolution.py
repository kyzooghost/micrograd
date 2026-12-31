"""Summarize Two Moons evolution runs: checkpoint metrics and learning curves."""
import glob
import json
import os


def smooth(xs, k=5):
    out = []
    for i in range(len(xs)):
        lo = max(0, i - k)
        hi = min(len(xs), i + k + 1)
        out.append(sum(xs[lo:hi]) / (hi - lo))
    return out


def load(path):
    with open(path) as fh:
        return json.load(fh)


for path in sorted(glob.glob("results/evolution/*_metrics.json")):
    d = load(path)
    arch = d["arch"]
    hist = d["history"]
    by_epoch = {h["epoch"]: h for h in hist}
    print("=" * 80)
    print(f"arch={arch} seed={d['seed']} noise={d['noise']}")
    print("checkpoints:")
    for ep in (0, 50, 200, 500, 1000, 2000):
        if ep in by_epoch:
            h = by_epoch[ep]
            print(
                f"  ep {ep:>4}: train_acc={h['train_acc']:.3f} "
                f"val_acc={h['val_acc']:.3f} test_acc={h['test_acc']:.3f} "
                f"train_loss={h['train_loss']:.4f} "
                f"val_loss={h['val_loss']:.4f} test_loss={h['test_loss']:.4f}"
            )
    val_losses = [h["val_loss"] for h in hist]
    epochs = [h["epoch"] for h in hist]
    min_i = min(range(len(val_losses)), key=lambda i: val_losses[i])
    print(
        f"  min val_loss={val_losses[min_i]:.4f} at epoch {epochs[min_i]}; "
        f"val_loss at end={val_losses[-1]:.4f}"
    )
    # last 500 epochs slope
    tail = [(e, v) for e, v in zip(epochs, val_losses) if e >= 1500]
    if len(tail) > 1:
        print(
            f"  val_loss trend 1500->2000: {tail[0][1]:.4f} -> {tail[-1][1]:.4f}"
        )
    te_acc = [h["test_acc"] for h in hist]
    tr_acc = [h["train_acc"] for h in hist]
    print(
        f"  best test_acc={max(te_acc):.3f} at epoch "
        f"{epochs[te_acc.index(max(te_acc))]}; final gap train-test "
        f"acc={tr_acc[-1] - te_acc[-1]:+.3f}"
    )
