"""Replication R1: accuracy of gzip+kNN on the test samples whose text is NOT in the
training set, from the distance matrices already recorded by the original code."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score  # scripts/score.py (same loaders, same tie rules)

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True)
p.add_argument("--data_dir", default="data")
p.add_argument("--distance_dir", required=True)
p.add_argument("--out", required=True)
args = p.parse_args()

train, test = score.load(args.dataset, args.data_dir)
train_lab = np.array([str(l) for l, _ in train])
test_text = [t for _, t in test]
test_lab = np.array([str(l) for l, _ in test])
train_set = set(t for _, t in train)
clean = np.array([t not in train_set for t in test_text])

neigh = []
for d in score.load_distances(args.distance_dir):
    idx = np.argsort(d, axis=1)[:, :5]          # numpy default sort, as in the original code
    neigh.append(train_lab[idx])
neigh = np.concatenate(neigh)
n = len(test_lab)
assert n == len(neigh)

res = {"dataset": args.dataset, "n_test": int(n), "n_clean_test": int(clean.sum())}
for k in (1, 3, 5):
    ok = np.array([score.predict_decrement(list(neigh[i]), k) == test_lab[i] for i in range(n)])
    res["knn%d_all_test" % k] = float(ok.mean())
    res["knn%d_clean_test_only" % k] = float(ok[clean].mean()) if clean.any() else None

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))