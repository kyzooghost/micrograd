"""Summarize Two Moons dataset-size experiment."""
import json
import sys
from collections import defaultdict
from statistics import mean, pstdev


def load(paths):
    rows = []
    for p in paths:
        try:
            with open(p) as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        except FileNotFoundError:
            pass
    return rows


def arch_str(arch):
    return "x".join(str(v) for v in arch)


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(arch_str(r["arch"]), r["n_train"])].append(r)

    print("=" * 100)
    print("Dataset-size experiment summary (mean +/- std over seeds)")
    print("=" * 100)
    header = (
        f"{'arch':>8} {'n_train':>7} {'seeds':>5} | "
        f"{'train_acc':>15} {'val_acc':>15} {'test_acc':>15} | "
        f"{'train_loss':>11} {'val_loss':>10} {'test_loss':>10} | {'time_s':>8}"
    )
    print(header)
    print("-" * len(header))
    arch_order = ["8x1", "8x8x1", "32x1"]
    for arch in arch_order:
        sizes = sorted(
            n for (a, n) in groups if a == arch
        )
        for n in sizes:
            rs = groups[(arch, n)]
            def fmt(key):
                vals = [r[key] for r in rs]
                return f"{mean(vals):.3f} +/- {pstdev(vals):.3f}"
            tr = fmt("train_acc")
            va = fmt("val_acc")
            te = fmt("test_acc")
            tl = mean([r["train_loss"] for r in rs])
            vl = mean([r["val_loss"] for r in rs])
            tel = mean([r["test_loss"] for r in rs])
            t = mean([r["elapsed"] for r in rs])
            print(
                f"{arch:>8} {n:>7} {len(rs):>5} | {tr:>15} {va:>15} {te:>15} | "
                f"{tl:>11.4f} {vl:>10.4f} {tel:>10.4f} | {t:>8.1f}"
            )
        print()

    print("=" * 100)
    print("Checkpoint curves (mean over seeds): train/val loss and accuracy")
    print("=" * 100)
    for arch in arch_order:
        sizes = sorted(n for (a, n) in groups if a == arch)
        for n in sizes:
            rs = groups[(arch, n)]
            cps = [0, 50, 200, 500, 1000, 2000]
            print(f"\narch={arch} n_train={n} seeds={len(rs)}")
            for cp in cps:
                tr_acc, va_acc, tr_loss, va_loss = [], [], [], []
                for r in rs:
                    h = next((x for x in r["history"] if x["epoch"] == cp), None)
                    if h is None:
                        continue
                    tr_acc.append(h["train_acc"])
                    va_acc.append(h["val_acc"])
                    tr_loss.append(h["train_loss"])
                    va_loss.append(h["val_loss"])
                if not tr_acc:
                    continue
                print(
                    f"  ep {cp:>4}: train_acc={mean(tr_acc):.3f} "
                    f"val_acc={mean(va_acc):.3f} "
                    f"train_loss={mean(tr_loss):.4f} "
                    f"val_loss={mean(va_loss):.4f}"
                )
            # gap
            gaps = [r["train_acc"] - r["test_acc"] for r in rs]
            print(
                f"  final train-test acc gap: {mean(gaps):+.3f} "
                f"(per-seed: {', '.join(f'{g:+.2f}' for g in gaps)})"
            )
            print(
                f"  final test_acc per-seed: "
                f"{', '.join(f'{r['test_acc']:.2f}' for r in rs)}"
            )
            if any(r["first_train_val_100"] is not None for r in rs):
                fe = [r["first_train_val_100"] for r in rs if r["first_train_val_100"] is not None]
                print(
                    f"  seeds reaching train&val 100%: {len(fe)}/{len(rs)} "
                    f"(epochs {fe})"
                )

    print("\n" + "=" * 100)
    print("Val loss at end and minimum val loss")
    print("=" * 100)
    for arch in arch_order:
        sizes = sorted(n for (a, n) in groups if a == arch)
        for n in sizes:
            rs = groups[(arch, n)]
            end = mean([r["val_loss"] for r in rs])
            mins = []
            ep_mins = []
            for r in rs:
                best = min(r["history"], key=lambda h: h["val_loss"])
                mins.append(best["val_loss"])
                ep_mins.append(best["epoch"])
            print(
                f"{arch:>8} n={n:>3}: val_loss_end={end:.4f} "
                f"min_val_loss={mean(mins):.4f} at median epoch "
                f"{sorted(ep_mins)[len(ep_mins)//2]}"
            )


if __name__ == "__main__":
    paths = sys.argv[1:] or [
        "results/size_8x1.jsonl",
        "results/size_8x8x1.jsonl",
        "results/size_32x1.jsonl",
    ]
    summarize(load(paths))
