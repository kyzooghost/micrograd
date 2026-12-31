"""Summarize Two Moons experiment JSONL files."""
import glob
import json
import sys
from collections import defaultdict


def load(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def std(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def summarize_file(path):
    rows = load(path)
    if not rows:
        return
    by_noise = defaultdict(list)
    for r in rows:
        by_noise[(r["noise"], r.get("name", str(r["arch"])))].append(r)
    for (noise, name), rs in sorted(by_noise.items()):
        arch = rs[0]["arch"]
        print(f"\n### {name} arch={arch} noise={noise} seeds={len(rs)}")
        for key in ("train_acc", "val_acc", "test_acc", "train_loss", "val_loss", "test_loss"):
            vals = [r[key] for r in rs]
            print(f"  {key:11s}: {mean(vals):.4f} +/- {std(vals):.4f}  "
                  f"(min {min(vals):.3f}, max {max(vals):.3f})")
        gaps = [r["train_acc"] - r["test_acc"] for r in rs]
        print(f"  train-test acc gap: {mean(gaps):.4f}")
        print(f"  total time: mean {mean([r['total_time'] for r in rs]):.1f}s, "
              f"min {min(r['total_time'] for r in rs):.1f}s, "
              f"max {max(r['total_time'] for r in rs):.1f}s")
        print(f"  mean epoch time: {mean([r['epoch_time_mean'] for r in rs]):.4f}s")
        # checkpoints
        cps = sorted(int(k) for k in rs[0]["checkpoints"].keys())
        print("  checkpoint curve (mean over seeds):")
        for cp in cps:
            tr_accs = [r["checkpoints"][str(cp)]["train_acc"] for r in rs]
            va_accs = [r["checkpoints"][str(cp)]["val_acc"] for r in rs]
            va_loss = [r["checkpoints"][str(cp)]["val_loss"] for r in rs]
            # layer health
            nlayers = len(rs[0]["checkpoints"][str(cp)]["layers"])
            dead = mean([sum(l["dead"] for l in r["checkpoints"][str(cp)]["layers"]) for r in rs])
            neg = mean([sum(l["all_negative"] for l in r["checkpoints"][str(cp)]["layers"]) for r in rs])
            zg = mean([sum(l["zero_grad_neurons"] for l in r["checkpoints"][str(cp)]["layers"]) for r in rs])
            grad = mean([
                mean([l["mean_abs_grad"] for l in r["checkpoints"][str(cp)]["layers"]])
                for r in rs
            ])
            print(f"    ep {cp:>4}: train_acc={mean(tr_accs):.3f} val_acc={mean(va_accs):.3f} "
                  f"val_loss={mean(va_loss):.4f} dead={dead:.2f} all_neg={neg:.2f} "
                  f"zero_grad={zg:.2f} mean|grad|={grad:.5f}")
        # per layer final
        last = str(cps[-1])
        nlayers = len(rs[0]["checkpoints"][last]["layers"])
        for li in range(nlayers):
            n = rs[0]["checkpoints"][last]["layers"][li]["n"]
            dead = mean([r["checkpoints"][last]["layers"][li]["dead"] for r in rs])
            neg = mean([r["checkpoints"][last]["layers"][li]["all_negative"] for r in rs])
            grad = mean([r["checkpoints"][last]["layers"][li]["mean_abs_grad"] for r in rs])
            print(f"  final layer {li} (n={n}): dead={dead:.2f} all_neg={neg:.2f} mean|grad|={grad:.5f}")


if __name__ == "__main__":
    paths = sys.argv[1:] or sorted(glob.glob("results/moons_*.jsonl"))
    for p in paths:
        print("=" * 90)
        print(p)
        print("=" * 90)
        summarize_file(p)
