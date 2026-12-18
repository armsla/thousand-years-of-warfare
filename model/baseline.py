import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
import joblib
from pathlib import Path

rows = [json.loads(l) for l in open("data/processed/events.jsonl", encoding="utf-8")]
texts = [r["text"] for r in rows]
years = np.array([r["year"] for r in rows])

bounds = [1000, 1500, 1700, 1800, 1900, 1950, 2027]
era = np.digitize(years, bounds)

Xtr, Xte, ytr, yte, _, ete = train_test_split(
    texts, years, era, test_size=0.2, stratify=era, random_state=1)

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
model = Ridge(alpha=0.2).fit(vec.fit_transform(Xtr), ytr)
pred = model.predict(vec.transform(Xte))

err = np.abs(pred - yte)
print(f"overall MAE: {err.mean():.1f} years (median {np.median(err):.1f})")
for e in sorted(set(ete)):
    m = ete == e
    print(f"{bounds[e-1]}-{bounds[e]}: n={m.sum():4d}  MAE={err[m].mean():6.1f}")


print(np.abs(np.median(ytr) - yte).mean())

Path("model/artifacts").mkdir(exist_ok=True)
joblib.dump({"vec": vec, "model": model}, "model/artifacts/ridge.joblib", compress=3)