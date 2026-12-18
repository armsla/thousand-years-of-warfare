import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import joblib
from pathlib import Path

rows = [json.loads(l) for l in open("data/processed/events.jsonl", encoding="utf-8")]
texts = [r["text"] for r in rows]
years = np.array([r["year"] for r in rows])

bounds = [1000, 1500, 1700, 1800, 1900, 1950, 2027]
old_era = np.digitize(years, bounds)
Xtr, Xte, ytr, yte, _, ete = train_test_split(
    texts, years, old_era, test_size=0.2, stratify=old_era, random_state=1)


bins = [1000, 1300, 1500, 1650, 1750, 1850, 1915, 1945, 1990, 2027]
mids = np.array([(a + b) / 2 for a, b in zip(bins, bins[1:])])
ltr = np.digitize(ytr, bins[1:-1])
lte = np.digitize(yte, bins[1:-1])
print("train bin counts:", np.bincount(ltr))

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
clf = LogisticRegression(C=10, max_iter=1000).fit(vec.fit_transform(Xtr), ltr)
proba = clf.predict_proba(vec.transform(Xte))
top = proba.argmax(1)

pred = proba @ mids
err = np.abs(pred - yte)
print(f"top-1 acc: {(top == lte).mean():.3f}")
print(f"within 1 bin: {(np.abs(top - lte) <= 1).mean():.3f}")
print(f"overall MAE (expected year): {err.mean():.1f} (median {np.median(err):.1f})")
for e in sorted(set(ete)):
    m = ete == e
    print(f"{bounds[e-1]}-{bounds[e]}: n={m.sum():4d}  MAE={err[m].mean():6.1f}")

Path("model/artifacts").mkdir(exist_ok=True)
joblib.dump({"vec": vec, "model": clf, "bins": bins, "mids": mids},
            "model/artifacts/logreg.joblib", compress=3)