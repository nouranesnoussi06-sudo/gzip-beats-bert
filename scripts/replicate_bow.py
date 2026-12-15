"""Replication: replace the gzip distance by a plain bag-of-words (TF-IDF, cosine) kNN.
Reports the accuracy on the whole test set and on the 'clean' test samples only
(test texts that do not appear in the training set)."""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score  # scripts/score.py (same loaders as the reproduction)

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True)
p.add_argument("--data_dir", default="data")
p.add_argument("--out", required=True)
args = p.parse_args()

train, test = score.load(args.dataset, args.data_dir)
train_lab = [str(l) for l, _ in train]
test_text = [t for _, t in test]
test_lab = np.array([str(l) for l, _ in test])
train_set = set(t for _, t in train)
clean = np.array([t not in train_set for t in test_text])

vec = TfidfVectorizer()
xtr = vec.fit_transform([t for _, t in train])
xte = vec.transform(test_text)

res = {"dataset": args.dataset, "n_train": len(train_lab), "n_test": len(test_lab),
       "n_clean_test": int(clean.sum())}
for k in (1, 3, 5):
    clf = KNeighborsClassifier(n_neighbors=k, metric="cosine", algorithm="brute")
    clf.fit(xtr, train_lab)
    ok = clf.predict(xte) == test_lab
    res["tfidf_knn%d" % k] = float(np.mean(ok))
    res["tfidf_knn%d_clean_only" % k] = float(np.mean(ok[clean])) if clean.any() else None

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))