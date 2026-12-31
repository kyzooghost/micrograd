"""Create fixed datasets for the Two Moons dataset-size experiment.

Split (CPython, scikit-learn):
  - original make_moons(500, noise=0.15, random_state=42):
      test_size=0.2 -> 400 train_full, 100 test (old)
      train_full split 0.2 -> 320 train, 80 validation (fixed)
  - fresh test: make_moons(2000, noise=0.15, random_state=2025), never used before
  - training subsets: for each size n and seed s, stratified sample from the
    320 training pool with random_state=s.

Writes results/moons_data.json for training scripts.
"""

import json
import os

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

X, y = make_moons(n_samples=500, noise=0.15, random_state=42)
X_train_full, X_old_test, y_train_full, y_old_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=42,
    stratify=y_train_full
)

X_fresh_test, y_fresh_test = make_moons(
    n_samples=2000, noise=0.15, random_state=2025
)

print("original train_full:", len(X_train_full))
print("original old test:", len(X_old_test))
print("train:", len(X_train), "validation:", len(X_val))
print("fresh test:", len(X_fresh_test))

# Stratified subsets for each (size, seed)
subsets = {}
for n in (20, 50, 100, 200):
    for seed in range(5):
        idx = list(range(len(X_train)))
        # train_test_split with stratify returns a stratified selection of n
        sel, _ = train_test_split(
            idx, train_size=n, random_state=seed, stratify=y_train
        )
        subsets[f"{n}_{seed}"] = sorted(int(i) for i in sel)

data = {
    "X_train": X_train.tolist(),
    "y_train": [int(v) for v in y_train],
    "X_val": X_val.tolist(),
    "y_val": [int(v) for v in y_val],
    "X_test": X_fresh_test.tolist(),
    "y_test": [int(v) for v in y_fresh_test],
    "subsets": subsets,
    "sizes": [20, 50, 100, 200, "full"],
    "seeds": [0, 1, 2, 3, 4],
}
os.makedirs("results", exist_ok=True)
with open("results/moons_data.json", "w") as fh:
    json.dump(data, fh)
print("wrote results/moons_data.json")
