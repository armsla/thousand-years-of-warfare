import json
import numpy as np, torch
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification

rows = [json.loads(l) for l in open("data/processed/events.jsonl", encoding="utf-8")]
texts = [r["text"] for r in rows]
years = np.array([r["year"] for r in rows])

bounds = [1000, 1500, 1700, 1800, 1900, 1950, 2027]
old_era = np.digitize(years, bounds)
Xtr, Xte, ytr, yte, _, ete = train_test_split(
    texts, years, old_era, test_size=0.2, stratify=old_era, random_state=1)

bins = [1000, 1300, 1500, 1650, 1750, 1850, 1915, 1945, 1990, 2027]
mids = np.array([(a + b) / 2 for a, b in zip(bins, bins[1:])])
ltr = np.digitize(ytr, bins[1:-1]); lte = np.digitize(yte, bins[1:-1])

NAME, EPOCHS, BS, LR = "distilbert-base-uncased", 4, 8, 3e-5
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=9).to(dev)

def enc(batch):
    return {k: v.to(dev) for k, v in
            tok(batch, truncation=True, max_length=256, padding=True, return_tensors="pt").items()}

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
steps = EPOCHS * ((len(Xtr) + BS - 1) // BS)
sched = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.0, total_iters=steps)

for ep in range(EPOCHS):
    model.train()
    perm = np.random.RandomState(ep).permutation(len(Xtr))
    for i in range(0, len(perm), BS):
        idx = perm[i:i + BS]
        out = model(**enc([Xtr[j] for j in idx]),
                    labels=torch.tensor(ltr[idx]).to(dev))
        out.loss.backward(); opt.step(); sched.step(); opt.zero_grad()
    print(f"epoch {ep+1} done, last loss {out.loss.item():.3f}")

model.save_pretrained("model/saved")
tok.save_pretrained("model/saved")

model.eval(); probs = []
with torch.no_grad():
    for i in range(0, len(Xte), 64):
        logits = model(**enc(Xte[i:i + 64])).logits
        probs.append(torch.softmax(logits, -1).cpu().numpy())
proba = np.vstack(probs)
np.save("transformer_proba.npy", proba)

top = proba.argmax(1)
err = np.abs(proba @ mids - yte)
print(f"top-1 acc: {(top == lte).mean():.3f}")
print(f"within 1 bin: {(np.abs(top - lte) <= 1).mean():.3f}")
print(f"overall MAE (expected year): {err.mean():.1f} (median {np.median(err):.1f})")
for e in sorted(set(ete)):
    m = ete == e
    print(f"{bounds[e-1]}-{bounds[e]}: n={m.sum():4d}  MAE={err[m].mean():6.1f}")